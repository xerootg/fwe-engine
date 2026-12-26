//! Scenario tables for the slot scheduling decisions, ported from the fork's
//! `tools/server/tests/unit/test_ctx_per_slot.py` (its `--ctx-per-slot`, client-class, reserve
//! and prefill-turn scenarios, decided here over slot snapshots instead of a live server).

use super::*;

type TestResult = Result<(), Box<dyn std::error::Error>>;

const SIMILARITY: f32 = 0.1;
const HEADROOM: usize = 16;

fn classes(text: &str) -> Result<ClientClasses, String> {
    ClientClasses::parse(text)
}

fn tokens(n: usize, first: u32) -> Vec<u32> {
    (first..first + n as u32).collect()
}

/// Scenario table rows: `(name, slot n_ctx values, prompt tokens, n_predict, expected slot)` for
/// requests placed with [`select`] among empty slots.
type FitCase = (&'static str, &'static [usize], usize, Option<usize>, usize);

/// `(name, slot n_ctx values, busy slot ids, expected destination)` for a conversation that
/// outgrows slot 0.
type MoveCase = (
    &'static str,
    &'static [usize],
    &'static [usize],
    Option<usize>,
);

#[test]
fn smallest_slot_that_fits() -> TestResult {
    let cases: &[FitCase] = &[
        (
            "short prompt fits the small slot",
            &[256, 512],
            8,
            Some(32),
            0,
        ),
        (
            "long prompt needs the large slot",
            &[256, 512],
            226,
            Some(64),
            1,
        ),
        ("equal slots never filter", &[256, 256], 226, Some(64), 0),
        (
            "larger than every slot still gets one",
            &[256, 512],
            600,
            Some(64),
            1,
        ),
    ];
    for (name, ctxs, n_prompt, n_predict, want) in cases {
        let prompts: Vec<Vec<u32>> = ctxs.iter().map(|&c| tokens(c, 1)).collect();
        let slots: Vec<SlotInfo<'_>> = ctxs
            .iter()
            .enumerate()
            .map(|(i, &c)| SlotInfo {
                id: i,
                n_ctx: c,
                prompt_tokens: &prompts[i],
                ..SlotInfo::default()
            })
            .collect();
        let task = tokens(*n_prompt, 1000);
        let choice = select(
            &slots,
            &TaskFit {
                id_slot: None,
                prompt_tokens: &task,
                n_predict: *n_predict,
            },
            SIMILARITY,
            HEADROOM,
        );
        let got = match choice {
            SlotChoice::Run(plan) => plan.id_slot,
            other => return Err(format!("{name}: expected a slot, got {other:?}").into()),
        };
        assert_eq!(got, *want, "{name}");
    }
    Ok(())
}

/// From `test_move_on_outgrow` and `test_no_larger_slot_free`: a generating conversation that
/// fills its slot continues in the smallest larger free slot, or stops when none is free.
#[test]
fn outgrown_conversation_moves_to_the_smallest_larger_free_slot() -> TestResult {
    let cases: &[MoveCase] = &[
        // (name, slot n_ctx values, busy slot ids, expected destination)
        ("moves to the one larger slot", &[256, 512], &[], Some(1)),
        (
            "skips smaller and equal slots",
            &[256, 256, 512],
            &[],
            Some(2),
        ),
        (
            "smallest larger wins over recency",
            &[256, 384, 512],
            &[],
            Some(1),
        ),
        (
            "no larger slot free stops the conversation",
            &[256, 512],
            &[1],
            None,
        ),
    ];
    for (name, ctxs, busy, want) in cases {
        let prompts: Vec<Vec<u32>> = ctxs.iter().map(|&c| tokens(c - 1, 1)).collect();
        let slots: Vec<SlotInfo<'_>> = ctxs
            .iter()
            .enumerate()
            .map(|(i, &c)| {
                // Slot 0 is the conversation that outgrew its slot; the busy ids mark the other
                // slots a candidate must not come from.
                let run = if i == 0 || busy.contains(&i) {
                    SlotRun::Generating
                } else {
                    SlotRun::Idle
                };
                SlotInfo {
                    id: i,
                    n_ctx: c,
                    run,
                    prompt_tokens: &prompts[i],
                    ..SlotInfo::default()
                }
            })
            .collect();
        assert!(
            outgrows_slot(&slots[0]),
            "{name}: slot 0 should be outgrown"
        );
        assert_eq!(
            larger_free_slot(&slots, 0, 0, &ClientClasses::default()),
            *want,
            "{name}"
        );
    }
    Ok(())
}

/// From `test_prefix_moves_to_larger_slot`: the continuation of a conversation whose start fits
/// the small slot takes the large slot, with the prefix handed over from the small one.
#[test]
fn prefix_moves_to_the_larger_slot() -> TestResult {
    let small_prompt = tokens(113, 1);
    let task = tokens(226, 1);
    let empty: Vec<u32> = Vec::new();
    let slots = [
        SlotInfo {
            id: 0,
            n_ctx: 256,
            prompt_tokens: &small_prompt,
            ..SlotInfo::default()
        },
        SlotInfo {
            id: 1,
            n_ctx: 512,
            prompt_tokens: &empty,
            ..SlotInfo::default()
        },
    ];
    let choice = select(
        &slots,
        &TaskFit {
            id_slot: None,
            prompt_tokens: &task,
            n_predict: Some(64),
        },
        SIMILARITY,
        HEADROOM,
    );
    match choice {
        SlotChoice::Run(plan) => {
            assert_eq!(plan.id_slot, 1);
            assert_eq!(plan.id_slot_src, Some(0));
        }
        other => return Err(format!("expected a move plan, got {other:?}").into()),
    }
    // The slot that fits keeps its own prefix; nothing is moved.
    let fitting = tokens(100, 1);
    let choice = select(
        &slots,
        &TaskFit {
            id_slot: None,
            prompt_tokens: &fitting,
            n_predict: Some(8),
        },
        SIMILARITY,
        HEADROOM,
    );
    match choice {
        SlotChoice::Run(plan) => {
            assert_eq!(plan.id_slot, 0);
            assert_eq!(plan.id_slot_src, None);
        }
        other => return Err(format!("expected the small slot, got {other:?}").into()),
    }
    Ok(())
}

/// From `test_move_keeps_reserved_slot`: with the reserve on, a lower-class conversation does not
/// take the last free slot; the top class does.
#[test]
fn reserve_keeps_the_last_free_slot_for_the_top_class() -> TestResult {
    let cls = classes("key-top 1 top\nkey-low 0 low\n")?;
    let empty: Vec<u32> = Vec::new();
    let filling = tokens(255, 1);
    let mk = |task_priority: i32| {
        [
            SlotInfo {
                id: 0,
                n_ctx: 256,
                run: SlotRun::Generating,
                prompt_tokens: &filling,
                task_tokens: filling.len(),
                task_priority,
                ..SlotInfo::default()
            },
            SlotInfo {
                id: 1,
                n_ctx: 512,
                prompt_tokens: &empty,
                ..SlotInfo::default()
            },
        ]
    };
    let low = mk(0);
    let top = mk(1);
    assert!(outgrows_slot(&low[0]));
    assert_eq!(
        larger_free_slot(&low, 0, 1, &cls),
        None,
        "the reserve holds the last free slot against the lower class"
    );
    assert_eq!(
        larger_free_slot(&top, 0, 1, &cls),
        Some(1),
        "the top class moves"
    );

    let defer_cases: &[(usize, usize, i32, bool)] = &[
        (1, 1, 0, true),
        (2, 1, 0, false),
        (0, 1, 0, true),
        (1, 2, 0, true),
        (1, 1, 1, false),
        (1, 0, 0, false),
    ];
    for (n_free, reserve, prio, want) in defer_cases {
        assert_eq!(reserve_defers(*n_free, *reserve, *prio, &cls), *want);
    }
    assert!(
        !reserve_defers(1, 1, 0, &ClientClasses::default()),
        "no classes: nothing is reserved"
    );
    Ok(())
}

/// From `test_top_class_slot_goes_last`: a slot holding a top-class conversation is taken by a
/// lower class only when no other slot is free, even when it is the smallest that fits.
#[test]
fn top_class_slot_goes_last() -> TestResult {
    let top_prompt = tokens(12, 1);
    let empty: Vec<u32> = Vec::new();
    let task = tokens(15, 500);
    let slots = [
        SlotInfo {
            id: 0,
            n_ctx: 256,
            prompt_tokens: &top_prompt,
            last_priority: 1,
            keep_for_top: true,
            ..SlotInfo::default()
        },
        SlotInfo {
            id: 1,
            n_ctx: 512,
            prompt_tokens: &empty,
            ..SlotInfo::default()
        },
    ];
    let free = free_slots(&slots, 2, None, n_ctx_need(task.len(), Some(8), HEADROOM));
    assert_eq!(free, vec![1, 0], "the kept slot goes last");
    let choice = select(
        &slots,
        &TaskFit {
            id_slot: None,
            prompt_tokens: &task,
            n_predict: Some(8),
        },
        SIMILARITY,
        HEADROOM,
    );
    match choice {
        SlotChoice::Run(plan) => assert_eq!(plan.id_slot, 1),
        other => return Err(format!("expected the empty slot, got {other:?}").into()),
    }
    Ok(())
}

#[test]
fn free_slot_order() -> TestResult {
    let empty: Vec<u32> = Vec::new();
    let held = tokens(10, 1);
    // (name, slots in id order, expected free order)
    let cases: &[(&str, &[SlotInfo<'_>], &[usize])] = &[
        (
            "empty slot first",
            &[
                SlotInfo {
                    id: 0,
                    n_ctx: 256,
                    prompt_tokens: &held,
                    t_last_used: 9,
                    ..SlotInfo::default()
                },
                SlotInfo {
                    id: 1,
                    n_ctx: 256,
                    prompt_tokens: &empty,
                    t_last_used: 3,
                    ..SlotInfo::default()
                },
            ],
            &[1, 0],
        ),
        (
            "least recently used first",
            &[
                SlotInfo {
                    id: 0,
                    n_ctx: 256,
                    prompt_tokens: &held,
                    t_last_used: 9,
                    ..SlotInfo::default()
                },
                SlotInfo {
                    id: 1,
                    n_ctx: 256,
                    prompt_tokens: &held,
                    t_last_used: 3,
                    ..SlotInfo::default()
                },
            ],
            &[1, 0],
        ),
        (
            "the smallest slot that fits first",
            &[
                SlotInfo {
                    id: 0,
                    n_ctx: 512,
                    prompt_tokens: &empty,
                    t_last_used: 3,
                    ..SlotInfo::default()
                },
                SlotInfo {
                    id: 1,
                    n_ctx: 256,
                    prompt_tokens: &empty,
                    t_last_used: 9,
                    ..SlotInfo::default()
                },
            ],
            &[1, 0],
        ),
        (
            "the slot kept for the top class goes last",
            &[
                SlotInfo {
                    id: 0,
                    n_ctx: 256,
                    prompt_tokens: &empty,
                    keep_for_top: true,
                    ..SlotInfo::default()
                },
                SlotInfo {
                    id: 1,
                    n_ctx: 512,
                    prompt_tokens: &empty,
                    ..SlotInfo::default()
                },
            ],
            &[1, 0],
        ),
    ];
    for (name, slots, want) in cases {
        let free = free_slots(slots, slots.len(), None, 32);
        assert_eq!(&free, want, "{name}");
    }
    let slots = &[
        SlotInfo {
            id: 0,
            n_ctx: 256,
            prompt_tokens: &empty,
            ..SlotInfo::default()
        },
        SlotInfo {
            id: 1,
            n_ctx: 256,
            prompt_tokens: &empty,
            ..SlotInfo::default()
        },
    ];
    let free = free_slots(slots, 2, Some(0), 32);
    assert_eq!(free, vec![1], "the excluded slot is not a candidate");
    Ok(())
}

#[test]
fn requested_slot() -> TestResult {
    let empty: Vec<u32> = Vec::new();
    let slots = [
        SlotInfo {
            id: 0,
            n_ctx: 256,
            prompt_tokens: &empty,
            ..SlotInfo::default()
        },
        SlotInfo {
            id: 1,
            n_ctx: 512,
            run: SlotRun::Generating,
            prompt_tokens: &empty,
            task_tokens: 10,
            ..SlotInfo::default()
        },
    ];
    let cases: &[(usize, SlotChoice)] = &[
        (
            0,
            SlotChoice::Run(SlotPlan {
                id_slot: 0,
                id_slot_src: None,
            }),
        ),
        (1, SlotChoice::RequestedBusy(1)),
        (
            2,
            SlotChoice::Run(SlotPlan {
                id_slot: 0,
                id_slot_src: None,
            }),
        ),
    ];
    for (requested, want) in cases {
        let got = select(
            &slots,
            &TaskFit {
                id_slot: Some(*requested),
                prompt_tokens: &empty,
                n_predict: Some(8),
            },
            SIMILARITY,
            HEADROOM,
        );
        assert_eq!(&got, want, "requested slot {requested}");
    }
    Ok(())
}

#[test]
fn client_class_table() -> TestResult {
    let cls = classes("# ranks\nkey-top 1 top\nkey-low 0\nkey-mid 2 mid\n")?;
    assert!(cls.enabled());
    assert_eq!(cls.top(), 2);
    assert_eq!(cls.priority(Some("key-top")), 1);
    assert_eq!(cls.priority(Some("key-low")), 0);
    assert_eq!(cls.priority(Some("key-mid")), 2);
    assert_eq!(cls.priority(Some("no-such-key")), 0);
    assert_eq!(cls.priority(None), 0);
    assert_eq!(
        classes("k 3\n")?.priority(Some("k")),
        3,
        "a class without a name gets the default"
    );
    assert!(ClientClasses::parse("key without a priority").is_err());
    assert!(!ClientClasses::parse("# only comments\n")?.enabled());
    Ok(())
}

#[test]
fn context_need() -> TestResult {
    let cases: &[(usize, Option<usize>, usize, usize)] = &[
        (8, Some(32), 16, 40),
        (226, Some(64), 16, 290),
        (100, None, 4096, 100 + 4096),
    ];
    for (n_tokens, n_predict, headroom, want) in cases {
        assert_eq!(n_ctx_need(*n_tokens, *n_predict, *headroom), *want);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn turn_slot<'a>(
    id: usize,
    run: SlotRun,
    task_seq: u64,
    prompt_turn: u64,
    task_tokens: usize,
    task_priority: i32,
    resident: &'a [u32],
) -> SlotInfo<'a> {
    SlotInfo {
        id,
        run,
        task_seq,
        prompt_turn,
        task_tokens,
        task_priority,
        prompt_tokens: resident,
        ..SlotInfo::default()
    }
}

#[test]
fn prompt_turn_order() -> TestResult {
    let none: Vec<u32> = Vec::new();
    let a = turn_slot(0, SlotRun::PromptRunning, 10, 2, 100, 0, &none);
    let b = turn_slot(1, SlotRun::PromptQueued, 11, 5, 100, 0, &none);
    // Without short-first: a prompt that has not started goes first, then the oldest turn.
    assert!(prompt_turn_before(false, &b, &a, 64));
    assert!(!prompt_turn_before(false, &a, &b, 64));
    // Ties: the older request.
    let a2 = turn_slot(0, SlotRun::PromptQueued, 4, 0, 100, 0, &none);
    let b2 = turn_slot(1, SlotRun::PromptQueued, 9, 0, 100, 0, &none);
    assert!(prompt_turn_before(false, &a2, &b2, 64));
    // With short-first: a prompt whose rest fits in one piece goes first, fewest left first.
    let short_resident = tokens(90, 1);
    let shorter_resident = tokens(95, 1);
    let short = turn_slot(0, SlotRun::PromptRunning, 10, 5, 100, 0, &short_resident);
    let long = turn_slot(1, SlotRun::PromptRunning, 5, 1, 1000, 0, &none);
    assert!(prompt_turn_before(true, &short, &long, 64));
    assert!(!prompt_turn_before(true, &long, &short, 64));
    let shorter = turn_slot(1, SlotRun::PromptRunning, 11, 9, 100, 0, &shorter_resident);
    assert!(
        prompt_turn_before(true, &shorter, &short, 64),
        "fewest tokens left first"
    );
    // Both short with the same rest, or both long: the turn order decides.
    let short_late = turn_slot(1, SlotRun::PromptRunning, 1, 7, 100, 0, &short_resident);
    assert!(prompt_turn_before(true, &short, &short_late, 64));
    Ok(())
}

fn share_limits() -> Result<ShareLimits, String> {
    ShareLimits::new(0.12, 0.0, 0, false)
}

#[test]
fn share_limits_validate() -> TestResult {
    assert!(ShareLimits::new(0.0, 0.0, 0, false).is_err());
    assert!(ShareLimits::new(0.95, 0.0, 0, false).is_err());
    assert!(ShareLimits::new(0.12, 0.95, 0, false).is_err());
    assert!(
        ShareLimits::new(0.12, -1.0, 0, false).is_ok(),
        "0 or less turns the same-class share off"
    );
    Ok(())
}

fn gen_slot(id: usize, prio: i32) -> SlotInfo<'static> {
    SlotInfo {
        id,
        run: SlotRun::Generating,
        task_priority: prio,
        task_tokens: 10,
        ..SlotInfo::default()
    }
}

#[test]
fn prompt_budget_against_a_higher_class() -> TestResult {
    let limits = share_limits()?;
    let mut accounts = ShareAccounts::default();
    let hi = [gen_slot(0, 1)];
    let lower = gen_slot(1, 0);
    // Nothing accounted yet: the piece runs.
    assert!(accounts.prompt_budget_ok(&hi, &limits, &lower));
    accounts.record_decode(100, false);
    // 0.12 of the time against 0.88: the pieces may use 0.12/0.88 of the decode time.
    accounts.record_prompt(13, true);
    assert!(accounts.prompt_budget_ok(&hi, &limits, &lower));
    accounts.record_prompt(1, true);
    assert!(!accounts.prompt_budget_ok(&hi, &limits, &lower));
    // A higher class's own prompt never waits, and without contention nothing waits.
    assert!(accounts.prompt_budget_ok(&hi, &limits, &gen_slot(1, 1)));
    let idle = [SlotInfo::default()];
    assert!(accounts.prompt_budget_ok(&idle, &limits, &idle[0]));
    Ok(())
}

#[test]
fn same_class_share_and_short_rest() -> TestResult {
    let limits = ShareLimits::new(0.5, 0.5, 0, false)?;
    let mut accounts = ShareAccounts::default();
    let none: Vec<u32> = Vec::new();
    let hi = [
        SlotInfo {
            id: 0,
            run: SlotRun::Generating,
            task_priority: 1,
            ..SlotInfo::default()
        },
        SlotInfo {
            id: 1,
            run: SlotRun::PromptRunning,
            piece_pending: true,
            task_priority: 1,
            task_tokens: 100,
            prompt_tokens: &none,
            ..SlotInfo::default()
        },
    ];
    // Same class with a share: held like any contending prompt. The first call starts the
    // regime; the accounts then keep what the steps record.
    assert!(accounts.prompt_budget_ok(&hi, &limits, &hi[1]));
    accounts.record_decode(10, false);
    accounts.record_prompt(11, true);
    assert!(!accounts.prompt_budget_ok(&hi, &limits, &hi[1]));
    // A short rest is read at once among clients of one class.
    let limits_free = ShareLimits::new(0.5, 0.5, 50, false)?;
    let rest = [
        hi[0],
        SlotInfo {
            task_tokens: 40,
            ..hi[1]
        },
    ];
    assert!(accounts.prompt_budget_ok(&rest, &limits_free, &rest[1]));
    Ok(())
}

#[test]
fn regime_resets_when_the_top_generating_class_changes() -> TestResult {
    let limits = share_limits()?;
    let mut accounts = ShareAccounts::default();
    let hi = [gen_slot(0, 1)];
    assert!(accounts.prompt_budget_ok(&hi, &limits, &gen_slot(1, 0)));
    accounts.record_prompt(20, true);
    assert!(!accounts.prompt_budget_ok(&hi, &limits, &gen_slot(1, 0)));
    // The contention ends; a new one starts: the accounts start over.
    let idle = [SlotInfo::default()];
    assert!(accounts.prompt_budget_ok(&idle, &limits, &idle[0]));
    assert!(accounts.prompt_budget_ok(&hi, &limits, &gen_slot(1, 0)));
    Ok(())
}

#[test]
fn lower_class_turn_between_prompts_and_decode() -> TestResult {
    let limits = ShareLimits::new(0.12, 0.5, 0, true)?;
    let mut accounts = ShareAccounts::default();
    let hi = [gen_slot(0, 1), gen_slot(1, 0)];
    accounts.lower_prompt_us = 10;
    accounts.lower_decode_us = 10;
    assert!(accounts.lower_prompt_turn(&hi, &limits, 0));
    accounts.lower_prompt_us = 11;
    assert!(!accounts.lower_prompt_turn(&hi, &limits, 0));
    // Without a lower class generating there is nothing to share with.
    let solo = [gen_slot(0, 1)];
    accounts.lower_prompt_us = 99;
    assert!(accounts.lower_prompt_turn(&solo, &limits, 0));
    assert_eq!(
        accounts.lower_prompt_us, 0,
        "nobody to share with: nothing to account"
    );
    // Without the decode share the prompt always goes next.
    let limits_no_dec = ShareLimits::new(0.12, 0.5, 0, false)?;
    accounts.lower_prompt_us = 99;
    assert!(accounts.lower_prompt_turn(&hi, &limits_no_dec, 0));
    Ok(())
}

#[test]
fn waiting_and_pending_prompts() -> TestResult {
    let limits = ShareLimits::new(0.12, 0.0, 0, false)?;
    let slots = [
        gen_slot(0, 1),
        SlotInfo {
            id: 1,
            run: SlotRun::PromptQueued,
            task_priority: 0,
            ..SlotInfo::default()
        },
    ];
    assert!(higher_prompt_waiting(&slots, -1));
    assert!(!higher_prompt_waiting(&slots, 0));
    assert!(!higher_prompt_waiting(&slots, 1));
    assert!(lower_prompt_waiting(&slots, &limits, 1));
    assert!(!lower_prompt_waiting(&slots, &limits, 0));
    // A piece already pending is not waiting for a turn.
    let pending = [SlotInfo {
        id: 0,
        run: SlotRun::PromptRunning,
        piece_pending: true,
        task_priority: 2,
        ..SlotInfo::default()
    }];
    assert!(!higher_prompt_waiting(&pending, 1));
    // With the decode share, a lower class decoding counts as contention.
    let limits_dec = ShareLimits::new(0.12, 0.0, 0, true)?;
    let lower_gen = [gen_slot(0, 1), gen_slot(1, 0)];
    assert!(lower_prompt_waiting(&lower_gen, &limits_dec, 1));
    assert!(!lower_prompt_waiting(&lower_gen, &limits, 1));
    Ok(())
}

#[test]
fn prompt_piece_pick() -> TestResult {
    let cls = classes("key-top 2 top\nkey-mid 1 mid\n")?;
    let none: Vec<u32> = Vec::new();
    let low = turn_slot(0, SlotRun::PromptRunning, 1, 3, 100, 0, &none);
    let high = turn_slot(1, SlotRun::PromptQueued, 2, 0, 100, 2, &none);
    // The top class's prompt goes first, even between the pieces of another prompt.
    assert_eq!(
        pick_prompt_piece(&[low, high], &cls, false, true, false, 64),
        Some(1)
    );
    let low = turn_slot(0, SlotRun::PromptRunning, 1, 3, 100, 0, &none);
    let high = turn_slot(1, SlotRun::PromptQueued, 2, 0, 100, 2, &none);
    // With hold-prompts, a lower class's prompt waits while a higher class generates.
    assert_eq!(
        pick_prompt_piece(&[low, high, gen_slot(2, 2)], &cls, true, true, false, 64),
        Some(1)
    );
    let low = turn_slot(0, SlotRun::PromptRunning, 1, 3, 100, 0, &none);
    let high = turn_slot(1, SlotRun::PromptQueued, 2, 0, 100, 2, &none);
    // Without hold-prompts the lower class's prompt still competes by its turn.
    assert_eq!(
        pick_prompt_piece(&[low, high, gen_slot(2, 2)], &cls, false, true, false, 64),
        Some(1)
    );
    // Same class: turns order, else a piece already pending first, then the older request.
    let a = turn_slot(0, SlotRun::PromptRunning, 1, 3, 100, 0, &none);
    let b = turn_slot(1, SlotRun::PromptQueued, 2, 0, 100, 0, &none);
    assert_eq!(
        pick_prompt_piece(&[a, b], &cls, false, true, false, 64),
        Some(1)
    );
    let c = turn_slot(0, SlotRun::PromptRunning, 5, 1, 100, 0, &none);
    let d = turn_slot(1, SlotRun::PromptRunning, 2, 1, 100, 0, &none);
    assert_eq!(
        pick_prompt_piece(&[c, d], &cls, false, false, false, 64),
        Some(1),
        "a piece already pending runs first"
    );
    let c = turn_slot(0, SlotRun::PromptRunning, 5, 1, 100, 0, &none);
    let d = turn_slot(1, SlotRun::PromptRunning, 2, 1, 100, 0, &none);
    assert_eq!(
        pick_prompt_piece(&[c, d], &cls, false, true, true, 64),
        Some(1),
        "short-first also applies between same-class prompts"
    );
    assert_eq!(
        pick_prompt_piece(&[SlotInfo::default()], &cls, false, false, false, 64),
        None
    );
    Ok(())
}

#[test]
fn piece_may_run_accounts_for_shares() -> TestResult {
    let limits = share_limits()?;
    let mut accounts = ShareAccounts::default();
    let none: Vec<u32> = Vec::new();
    let slots = [
        gen_slot(0, 1),
        SlotInfo {
            id: 1,
            run: SlotRun::PromptRunning,
            piece_pending: true,
            task_priority: 0,
            task_tokens: 100,
            prompt_tokens: &none,
            ..SlotInfo::default()
        },
    ];
    assert!(accounts.piece_may_run(&slots, &limits, &slots[1]));
    accounts.record_prompt(20, true);
    assert!(!accounts.piece_may_run(&slots, &limits, &slots[1]));
    // A higher class's prompt waiting outranks the budget: it gets the next turn.
    let with_higher = [
        gen_slot(0, 1),
        SlotInfo {
            id: 1,
            run: SlotRun::PromptQueued,
            task_priority: 0,
            ..SlotInfo::default()
        },
        SlotInfo {
            id: 2,
            run: SlotRun::PromptQueued,
            task_priority: 2,
            ..SlotInfo::default()
        },
    ];
    assert!(accounts.piece_may_run(&with_higher, &limits, &with_higher[1]));
    Ok(())
}
