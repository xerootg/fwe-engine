//! Scenario tables for the slot scheduling decisions.
//!
//! Two kinds of rows, and the header says which is which:
//!
//! - **Ported** from the fork's `tools/server/tests/unit/test_ctx_per_slot.py`: the slot-fit,
//!   outgrow-move, prefix-move, reserve and top-class-slot scenarios. Each such test names the
//!   Python case it ports in its doc comment.
//! - **Derived** from the fork's C++ (the Python test does not cover them): the free-slot order,
//!   requested slot, class table, context need, turn order, time shares and piece pick. Each
//!   such test names the fork function the expected values were worked out from in a comment,
//!   with its file (`server-slot-sched.cpp` or `server-context.cpp`) and, for some, the line it
//!   starts at in the fork revision the port was read from.

use super::*;

type TestResult = Result<(), Box<dyn std::error::Error>>;

const SIMILARITY: f32 = 0.1;
const HEADROOM: usize = 16;

fn no_classes() -> ClientClasses {
    ClientClasses::default()
}

fn classes(text: &str) -> Result<ClientClasses, String> {
    ClientClasses::parse(text)
}

fn tokens(n: usize, first: u32) -> Vec<u32> {
    (first..first + n as u32).collect()
}

fn fit(slots: &[SlotInfo<'_>], task: &TaskFit<'_>, classes: &ClientClasses) -> SlotChoice {
    select(slots, task, SIMILARITY, HEADROOM, classes, 0)
}

/// `(name, slot n_ctx values, prompt tokens, n_predict, expected slot)`.
type FitCase = (&'static str, &'static [usize], usize, Option<usize>, usize);

/// Ported from `test_smallest_slot_that_fits`: with `--ctx-per-slot` a request takes the
/// smallest slot whose context fits it. The last two rows are derived from the fork's
/// `slot_fits`: equal slots never filter anything, and a request larger than every slot is
/// placed anyway on the largest.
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
        let choice = fit(
            &slots,
            &TaskFit {
                pin: None,
                prompt_tokens: &task,
                prompt_spans: &[],
                n_predict: *n_predict,
            },
            &no_classes(),
        );
        let got = match choice {
            SlotChoice::Run(plan) => plan.id_slot,
            other => return Err(format!("{name}: expected a slot, got {other:?}").into()),
        };
        assert_eq!(got, *want, "{name}");
    }
    Ok(())
}

/// `(name, slot n_ctx values, t_last_used per slot, busy slot ids, expected destination)`.
type MoveCase = (
    &'static str,
    &'static [usize],
    &'static [u64],
    &'static [usize],
    Option<usize>,
);

/// Ported from `test_move_on_outgrow` and `test_no_larger_slot_free`: a generating conversation
/// that fills its slot continues in the smallest larger free slot, or stops when none is free.
#[test]
fn outgrown_conversation_moves_to_the_smallest_larger_free_slot() -> TestResult {
    let cases: &[MoveCase] = &[
        (
            "moves to the one larger slot",
            &[256, 512],
            &[0, 0],
            &[],
            Some(1),
        ),
        (
            "skips smaller and equal slots",
            &[256, 256, 512],
            &[0, 0, 0],
            &[],
            Some(2),
        ),
        // the 384 slot is the more recent one: only the smallest-larger rule picks it
        (
            "smallest larger wins over recency",
            &[256, 384, 512],
            &[0, 9, 3],
            &[],
            Some(1),
        ),
        // both larger slots have the same size: the less recently used one goes
        (
            "recency breaks a size tie",
            &[256, 384, 384],
            &[0, 9, 3],
            &[],
            Some(2),
        ),
        (
            "no larger slot free stops the conversation",
            &[256, 512],
            &[0, 0],
            &[1],
            None,
        ),
    ];
    for (name, ctxs, t_last, busy, want) in cases {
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
                    t_last_used: t_last[i],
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
            larger_free_slot(&slots, 0, 0, &no_classes()),
            *want,
            "{name}"
        );
    }
    Ok(())
}

/// Ported from `test_move_on_outgrow`, second step: after the move the small slot still holds a
/// copy of the conversation and the large slot holds it at full length; re-sending the
/// conversation's short prefix lands back in the small slot, chosen by similarity — the first of
/// two equally similar slots wins. (The Python test further asserts the cache kept all but one
/// token of the prompt; fwe has no prompt cache yet, so only the choice is asserted.)
#[test]
fn outgrown_conversation_prefix_is_reused_from_the_old_slot() -> TestResult {
    let copy = tokens(255, 1);
    let full = tokens(300, 1);
    let mut task = tokens(100, 1);
    task.extend(9001..9009);
    let slots = [
        SlotInfo {
            id: 0,
            n_ctx: 256,
            prompt_tokens: &copy,
            ..SlotInfo::default()
        },
        SlotInfo {
            id: 1,
            n_ctx: 512,
            prompt_tokens: &full,
            ..SlotInfo::default()
        },
    ];
    let choice = fit(
        &slots,
        &TaskFit {
            pin: None,
            prompt_tokens: &task,
            prompt_spans: &[],
            n_predict: Some(8),
        },
        &no_classes(),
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

/// Ported from `test_single_slot`: with one slot a conversation that outgrows it has nowhere to
/// go and stops.
#[test]
fn single_slot_conversation_stops_when_it_outgrows() -> TestResult {
    let prompt = tokens(255, 1);
    let slots = [SlotInfo {
        id: 0,
        n_ctx: 256,
        run: SlotRun::Generating,
        prompt_tokens: &prompt,
        ..SlotInfo::default()
    }];
    assert!(outgrows_slot(&slots[0]));
    assert_eq!(larger_free_slot(&slots, 0, 0, &no_classes()), None);
    Ok(())
}

/// Ported from `test_no_larger_slot_free`, second half: the large slot is taken by a request that
/// named it by id, so the outgrown conversation has nowhere to move and a request pinned to that
/// slot is refused.
#[test]
fn the_outgrown_move_waits_for_a_slot_taken_by_id() -> TestResult {
    let prompts: Vec<Vec<u32>> = [256, 512].iter().map(|&c| tokens(c - 1, 1)).collect();
    let slots = [
        SlotInfo {
            id: 0,
            n_ctx: 256,
            run: SlotRun::Generating,
            prompt_tokens: &prompts[0],
            ..SlotInfo::default()
        },
        SlotInfo {
            id: 1,
            n_ctx: 512,
            run: SlotRun::PromptQueued,
            task_tokens: 10,
            prompt_tokens: &prompts[1],
            ..SlotInfo::default()
        },
    ];
    assert_eq!(larger_free_slot(&slots, 0, 0, &no_classes()), None);
    // Derived from the fork's `server_slot_sched::select`: in the Python test the id-1 request
    // finds its slot free; here it is busy, and the pinned request is refused.
    assert_eq!(
        fit(
            &slots,
            &TaskFit {
                pin: Some(SlotPin { seq: 1, epoch: 0 }),
                prompt_tokens: &prompts[1],
                prompt_spans: &[],
                n_predict: None
            },
            &no_classes()
        ),
        SlotChoice::Refused(PinRefusal::Conflict(SlotConflict {
            seq: 1,
            sent_epoch: 0,
            epoch: 0,
            busy: true,
            too_small: None,
        }))
    );
    Ok(())
}

/// Derived from `larger_free_slot` in the fork: among the larger free slots, a slot kept for the
/// top class loses to a bigger free one, even though it is the smaller of the two.
#[test]
fn the_move_skips_a_slot_kept_for_the_top_class() -> TestResult {
    let cls = classes("key-top 1 top\nkey-low 0 low\n")?;
    let held = tokens(10, 1);
    let conversation = tokens(255, 1);
    let empty: Vec<u32> = Vec::new();
    let slots = [
        SlotInfo {
            id: 0,
            n_ctx: 256,
            run: SlotRun::Generating,
            prompt_tokens: &conversation,
            task_priority: 0,
            ..SlotInfo::default()
        },
        SlotInfo {
            id: 1,
            n_ctx: 384,
            prompt_tokens: &held,
            last_priority: 1,
            ..SlotInfo::default()
        },
        SlotInfo {
            id: 2,
            n_ctx: 512,
            prompt_tokens: &empty,
            ..SlotInfo::default()
        },
    ];
    assert!(outgrows_slot(&slots[0]));
    assert_eq!(larger_free_slot(&slots, 0, 0, &cls), Some(2));
    Ok(())
}

/// First half ported from `test_prefix_moves_to_larger_slot`; the second half is derived from the
/// fork's `server_slot_sched::select`: similarity must beat the free-slot order, so here the slot
/// holding the prefix is the larger one, which the smallest-fitting rule would not pick.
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
    let choice = fit(
        &slots,
        &TaskFit {
            pin: None,
            prompt_tokens: &task,
            prompt_spans: &[],
            n_predict: Some(64),
        },
        &no_classes(),
    );
    match choice {
        SlotChoice::Run(plan) => {
            assert_eq!(plan.id_slot, 1);
            assert_eq!(plan.id_slot_src, Some(0));
        }
        other => return Err(format!("expected a move plan, got {other:?}").into()),
    }
    // The slot that shares the whole prompt keeps it, even though the free-slot order would hand
    // out the smaller empty slot first.
    let large_prompt = tokens(113, 1);
    let fitting = tokens(100, 1);
    let slots = [
        SlotInfo {
            id: 0,
            n_ctx: 512,
            prompt_tokens: &large_prompt,
            ..SlotInfo::default()
        },
        SlotInfo {
            id: 1,
            n_ctx: 256,
            prompt_tokens: &empty,
            ..SlotInfo::default()
        },
    ];
    let choice = fit(
        &slots,
        &TaskFit {
            pin: None,
            prompt_tokens: &fitting,
            prompt_spans: &[],
            n_predict: Some(8),
        },
        &no_classes(),
    );
    match choice {
        SlotChoice::Run(plan) => {
            assert_eq!(plan.id_slot, 0);
            assert_eq!(plan.id_slot_src, None);
        }
        other => return Err(format!("expected the similar slot, got {other:?}").into()),
    }
    Ok(())
}

/// Ported from `test_move_keeps_reserved_slot`: with the reserve on, a lower-class conversation
/// does not take the last free slot; the top class does; a request that named its slot by id is
/// never held back.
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

    let defer_cases: &[(bool, usize, usize, i32, bool)] = &[
        (false, 1, 1, 0, true),
        (false, 2, 1, 0, false),
        (false, 0, 1, 0, true),
        (false, 1, 2, 0, true),
        (false, 1, 1, 1, false),
        (false, 1, 0, 0, false),
        (true, 1, 1, 0, false),
    ];
    for (pinned, n_free, reserve, prio, want) in defer_cases {
        assert_eq!(
            reserve_defers(*pinned, *n_free, *reserve, *prio, &cls),
            *want
        );
    }
    assert!(
        !reserve_defers(false, 1, 1, 0, &no_classes()),
        "no classes: nothing is reserved"
    );
    Ok(())
}

/// Ported from `test_top_class_slot_goes_last`: a slot holding a top-class conversation is taken
/// by a lower class only when no other slot is free, even when it is the smallest that fits. The
/// kept state is worked out from the slot's `last_priority`; the caller sets nothing.
#[test]
fn top_class_slot_goes_last() -> TestResult {
    let cls = classes("key-top 1 top\nkey-low 0 low\n")?;
    let top_prompt = tokens(12, 1);
    let empty: Vec<u32> = Vec::new();
    let task = tokens(15, 500);
    let slots = [
        SlotInfo {
            id: 0,
            n_ctx: 256,
            prompt_tokens: &top_prompt,
            last_priority: 1,
            ..SlotInfo::default()
        },
        SlotInfo {
            id: 1,
            n_ctx: 512,
            prompt_tokens: &empty,
            ..SlotInfo::default()
        },
    ];
    let free = free_slots(
        &slots,
        2,
        None,
        n_ctx_need(task.len(), Some(8), HEADROOM),
        &cls,
        0,
    );
    assert_eq!(free, vec![1, 0], "the kept slot goes last");
    let choice = fit(
        &slots,
        &TaskFit {
            pin: None,
            prompt_tokens: &task,
            prompt_spans: &[],
            n_predict: Some(8),
        },
        &cls,
    );
    match choice {
        SlotChoice::Run(plan) => assert_eq!(plan.id_slot, 1),
        other => return Err(format!("expected the empty slot, got {other:?}").into()),
    }
    Ok(())
}

/// Derived from the fork's `get_free_slot_infos`: kept slots last, then the smallest that fits,
/// then empty slots first, then the least recently used.
#[test]
fn free_slot_order() -> TestResult {
    let cls = classes("key-top 1 top\nkey-low 0 low\n")?;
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
                    prompt_tokens: &held,
                    last_priority: 1,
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
        let free = free_slots(slots, slots.len(), None, 32, &cls, 0);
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
    let free = free_slots(slots, 2, Some(0), 32, &no_classes(), 0);
    assert_eq!(free, vec![1], "the excluded slot is not a candidate");
    Ok(())
}

/// A pinned request runs in its slot only while that slot is idle at the pinned epoch; a moved
/// epoch, a busy slot or an id past the slot count is refused, never queued and never wrapped.
/// This is the fwe pin rule, not the fork's `id_slot` (which waits and wraps).
#[test]
fn a_pinned_slot_runs_only_at_its_epoch() -> TestResult {
    let empty: Vec<u32> = Vec::new();
    let slots = [
        SlotInfo {
            id: 0,
            n_ctx: 256,
            prompt_tokens: &empty,
            t_last_used: 9,
            epoch: 4,
            ..SlotInfo::default()
        },
        SlotInfo {
            id: 1,
            n_ctx: 256,
            prompt_tokens: &empty,
            t_last_used: 3,
            epoch: 2,
            ..SlotInfo::default()
        },
        SlotInfo {
            id: 2,
            n_ctx: 256,
            run: SlotRun::Generating,
            prompt_tokens: &empty,
            task_tokens: 10,
            epoch: 7,
            ..SlotInfo::default()
        },
    ];
    let pin = |seq: usize, epoch: u64| Some(SlotPin { seq, epoch });
    let cases: &[(Option<SlotPin>, SlotChoice)] = &[
        (
            pin(0, 4),
            SlotChoice::Run(SlotPlan {
                id_slot: 0,
                id_slot_src: None,
            }),
        ),
        (
            pin(0, 3),
            SlotChoice::Refused(PinRefusal::Conflict(SlotConflict {
                seq: 0,
                sent_epoch: 3,
                epoch: 4,
                busy: false,
                too_small: None,
            })),
        ),
        (
            pin(2, 7),
            SlotChoice::Refused(PinRefusal::Conflict(SlotConflict {
                seq: 2,
                sent_epoch: 7,
                epoch: 7,
                busy: true,
                too_small: None,
            })),
        ),
        (
            pin(2, 6),
            SlotChoice::Refused(PinRefusal::Conflict(SlotConflict {
                seq: 2,
                sent_epoch: 6,
                epoch: 7,
                busy: true,
                too_small: None,
            })),
        ),
        (pin(3, 0), SlotChoice::Refused(PinRefusal::NoSuchSlot(3))),
    ];
    for (p, want) in cases {
        let got = fit(
            &slots,
            &TaskFit {
                pin: *p,
                prompt_tokens: &empty,
                prompt_spans: &[],
                n_predict: Some(8),
            },
            &no_classes(),
        );
        assert_eq!(&got, want, "pin {:?}", p);
    }
    Ok(())
}

/// A pin decides over similarity and slot size: the task's own prompt is resident in the smaller
/// slot, so unpinned it stays there, but pinned it runs in the slot it names.
#[test]
fn a_pin_overrides_similarity_and_size() -> TestResult {
    let resident = tokens(100, 1);
    let empty: Vec<u32> = Vec::new();
    let slots = [
        SlotInfo {
            id: 0,
            n_ctx: 256,
            prompt_tokens: &resident,
            epoch: 1,
            ..SlotInfo::default()
        },
        SlotInfo {
            id: 1,
            n_ctx: 512,
            prompt_tokens: &empty,
            epoch: 5,
            ..SlotInfo::default()
        },
    ];
    let task = tokens(100, 1);
    assert_eq!(
        fit(
            &slots,
            &TaskFit {
                pin: None,
                prompt_tokens: &task,
                prompt_spans: &[],
                n_predict: Some(8),
            },
            &no_classes()
        ),
        SlotChoice::Run(SlotPlan {
            id_slot: 0,
            id_slot_src: None,
        }),
        "unpinned, the slot holding the whole prompt keeps it"
    );
    assert_eq!(
        fit(
            &slots,
            &TaskFit {
                pin: Some(SlotPin { seq: 1, epoch: 5 }),
                prompt_tokens: &task,
                prompt_spans: &[],
                n_predict: Some(8),
            },
            &no_classes()
        ),
        SlotChoice::Run(SlotPlan {
            id_slot: 1,
            id_slot_src: None,
        }),
        "the pin decides"
    );
    Ok(())
}

/// Derived from the fork's `get_slot_infos` and `release`: a slot whose prompt piece is still
/// pending is busy even though no request occupies it any more (a request cancelled mid-piece
/// leaves the piece pending), so a new request waits for it — placed freely or pinned (refused).
#[test]
fn a_slot_with_a_pending_piece_is_not_free() -> TestResult {
    let empty: Vec<u32> = Vec::new();
    let slots = [
        SlotInfo {
            id: 0,
            piece_pending: true,
            prompt_tokens: &empty,
            t_last_used: 9,
            ..SlotInfo::default()
        },
        SlotInfo {
            id: 1,
            run: SlotRun::Generating,
            prompt_tokens: &empty,
            task_tokens: 10,
            ..SlotInfo::default()
        },
    ];
    let task = tokens(8, 500);
    assert_eq!(
        fit(
            &slots,
            &TaskFit {
                pin: None,
                prompt_tokens: &task,
                prompt_spans: &[],
                n_predict: Some(8)
            },
            &no_classes()
        ),
        SlotChoice::Wait
    );
    assert_eq!(
        fit(
            &slots,
            &TaskFit {
                pin: Some(SlotPin { seq: 0, epoch: 0 }),
                prompt_tokens: &task,
                prompt_spans: &[],
                n_predict: Some(8)
            },
            &no_classes()
        ),
        SlotChoice::Refused(PinRefusal::Conflict(SlotConflict {
            seq: 0,
            sent_epoch: 0,
            epoch: 0,
            busy: true,
            too_small: None,
        }))
    );
    Ok(())
}

/// Derived from the fork's `server_client_classes_load`: `key priority [name]` lines, `#`
/// comments, and the top class is the highest priority read, even a negative one.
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
    let negative = classes("k -5\n")?;
    assert_eq!(
        negative.top(),
        -5,
        "the top class is the first priority read, then the max"
    );
    assert!(
        !reserve_defers(false, 1, 1, -5, &negative),
        "the top class itself is never held"
    );
    assert!(reserve_defers(false, 1, 1, -6, &negative));

    // A later line for the same key replaces its class, so `top()` reflects the active maximum
    // rather than an overwritten higher entry, and `Debug` never leaks key strings.
    let overwritten = classes("secret-alpha 10 high\nsecret-beta 3 mid\nsecret-alpha 1 low\n")?;
    assert_eq!(overwritten.len(), 2);
    assert_eq!(
        overwritten.keys(),
        &["secret-alpha".to_owned(), "secret-beta".to_owned()]
    );
    assert_eq!(overwritten.priority(Some("secret-alpha")), 1);
    assert_eq!(overwritten.top(), 3);
    let dbg = format!("{overwritten:?}");
    assert!(!dbg.contains("secret-alpha"), "{dbg}");
    assert!(!dbg.contains("secret-beta"), "{dbg}");
    Ok(())
}

#[test]
fn select_whole_prefix_requires_full_resident_match_and_checks_pinned_ctx() -> TestResult {
    let cls = classes("key-top 1 top\nkey-low 0 low\n")?;
    let empty: Vec<u32> = Vec::new();
    let short_whole = tokens(40, 1);
    let mut longer_diverged = tokens(80, 1);
    longer_diverged.push(9999);
    let probe = tokens(120, 1);

    let slots = [
        SlotInfo {
            id: 0,
            n_ctx: 256,
            prompt_tokens: &longer_diverged,
            ..SlotInfo::default()
        },
        SlotInfo {
            id: 1,
            n_ctx: 256,
            prompt_tokens: &short_whole,
            ..SlotInfo::default()
        },
    ];
    assert_eq!(
        select_whole_prefix(
            &slots,
            &TaskFit {
                pin: None,
                prompt_tokens: &probe,
                prompt_spans: &[],
                n_predict: Some(16),
            },
            HEADROOM,
            &no_classes(),
            0,
        ),
        SlotChoice::Run(SlotPlan {
            id_slot: 1,
            id_slot_src: None,
        }),
        "whole resident prefix must beat a longer partial overlap"
    );

    // When the whole-prefix slot is too small for `n_need`, the request lands in the larger
    // fitting slot and leaves the undersized idle slot untouched; a pinned request fits at
    // `n_ctx - 1` prompt tokens and is refused with `too_small` at `n_ctx`.
    let sized_slots = [
        SlotInfo {
            id: 0,
            n_ctx: 128,
            prompt_tokens: &short_whole,
            epoch: 2,
            ..SlotInfo::default()
        },
        SlotInfo {
            id: 1,
            n_ctx: 512,
            prompt_tokens: &empty,
            epoch: 0,
            ..SlotInfo::default()
        },
    ];
    assert_eq!(
        select_whole_prefix(
            &sized_slots,
            &TaskFit {
                pin: None,
                prompt_tokens: &probe,
                prompt_spans: &[],
                n_predict: Some(64),
            },
            HEADROOM,
            &cls,
            0,
        ),
        SlotChoice::Run(SlotPlan {
            id_slot: 1,
            id_slot_src: None,
        })
    );
    let exact_fit_for_small = tokens(127, 1);
    assert_eq!(
        select_whole_prefix(
            &sized_slots,
            &TaskFit {
                pin: Some(SlotPin { seq: 0, epoch: 2 }),
                prompt_tokens: &exact_fit_for_small,
                prompt_spans: &[],
                n_predict: Some(8),
            },
            HEADROOM,
            &cls,
            0,
        ),
        SlotChoice::Run(SlotPlan {
            id_slot: 0,
            id_slot_src: None,
        })
    );
    let too_long_for_small = tokens(128, 1);
    assert_eq!(
        select_whole_prefix(
            &sized_slots,
            &TaskFit {
                pin: Some(SlotPin { seq: 0, epoch: 2 }),
                prompt_tokens: &too_long_for_small,
                prompt_spans: &[],
                n_predict: Some(8),
            },
            HEADROOM,
            &cls,
            0,
        ),
        SlotChoice::Refused(PinRefusal::Conflict(SlotConflict {
            seq: 0,
            sent_epoch: 2,
            epoch: 2,
            busy: false,
            too_small: Some((128, 128)),
        }))
    );

    // Equal whole-prefix lengths break ties by avoiding top-class resident slots first,
    // then preferring the smallest fitting `n_ctx`, then the lowest slot id.
    let tie_slots = [
        SlotInfo {
            id: 0,
            n_ctx: 256,
            prompt_tokens: &short_whole,
            last_priority: 1,
            ..SlotInfo::default()
        },
        SlotInfo {
            id: 1,
            n_ctx: 512,
            prompt_tokens: &short_whole,
            last_priority: 0,
            ..SlotInfo::default()
        },
        SlotInfo {
            id: 2,
            n_ctx: 256,
            prompt_tokens: &short_whole,
            last_priority: 0,
            ..SlotInfo::default()
        },
        SlotInfo {
            id: 3,
            n_ctx: 256,
            prompt_tokens: &short_whole,
            last_priority: 0,
            ..SlotInfo::default()
        },
    ];
    assert_eq!(
        select_whole_prefix(
            &tie_slots,
            &TaskFit {
                pin: None,
                prompt_tokens: &probe,
                prompt_spans: &[],
                n_predict: Some(16),
            },
            HEADROOM,
            &cls,
            0,
        ),
        SlotChoice::Run(SlotPlan {
            id_slot: 2,
            id_slot_src: None,
        }),
        "non-top-class 256-ctx slot 2 beats top-class slot 0, 512-ctx slot 1, and higher-id slot 3"
    );
    // With zero headroom and no explicit token limit, the `+ 1` floor (`prompt_len + 1`)
    // prevents an unpinned 128-token prompt from landing in a 128-token slot with zero room
    // to decode.
    assert_eq!(
        select_whole_prefix(
            &sized_slots,
            &TaskFit {
                pin: None,
                prompt_tokens: &too_long_for_small,
                prompt_spans: &[],
                n_predict: None,
            },
            0,
            &cls,
            0,
        ),
        SlotChoice::Run(SlotPlan {
            id_slot: 1,
            id_slot_src: None,
        })
    );
    Ok(())
}

/// Derived from the fork's `server_slot_sched::n_ctx_need`: the token limit counts only when
/// positive, and the sum saturates instead of overflowing.
#[test]
fn context_need() -> TestResult {
    let cases: &[(usize, Option<usize>, usize, usize)] = &[
        (8, Some(32), 16, 40),
        (226, Some(64), 16, 290),
        (100, None, 4096, 100 + 4096),
        (100, Some(0), 4096, 100 + 4096),
        (usize::MAX, Some(1), 16, usize::MAX),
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

/// Derived from the fork's `pp_turn_before`: without short-first a prompt that has not started
/// goes first, then the oldest turn, ties by the older request; with short-first a prompt whose
/// rest fits in one piece goes first, fewest left first.
#[test]
fn prompt_turn_order() -> TestResult {
    let none: Vec<u32> = Vec::new();
    let a = turn_slot(0, SlotRun::PromptRunning, 10, 2, 100, 0, &none);
    let b = turn_slot(1, SlotRun::PromptQueued, 11, 5, 100, 0, &none);
    assert!(prompt_turn_before(false, &b, &a, 64));
    assert!(!prompt_turn_before(false, &a, &b, 64));
    let a2 = turn_slot(0, SlotRun::PromptQueued, 4, 0, 100, 0, &none);
    let b2 = turn_slot(1, SlotRun::PromptQueued, 9, 0, 100, 0, &none);
    assert!(
        prompt_turn_before(false, &a2, &b2, 64),
        "ties: the older request"
    );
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
    // A prompt that has not started is not short: its resident tokens are not known yet, so its
    // rest is the whole prompt.
    let resident90 = tokens(90, 1);
    let resident50 = tokens(50, 1);
    let queued_resident = turn_slot(0, SlotRun::PromptQueued, 1, 0, 100, 0, &resident90);
    let running_half = turn_slot(1, SlotRun::PromptRunning, 2, 1, 100, 0, &resident50);
    assert!(
        !prompt_turn_before(true, &queued_resident, &running_half, 64),
        "the whole unstarted prompt is not a short rest"
    );
    Ok(())
}

/// Derived from the fork's share parsing (`pp_share`, `pp_share_same`): the fork clamps a share
/// into 0.01..=0.9; here an out-of-range share is rejected so the caller sees the mistake, and a
/// `share_same` of 0.0 or less turns the same-class share off.
#[test]
fn share_limits_validate() -> TestResult {
    assert!(ShareLimits::new(0.0, 0.0, 0, false).is_err());
    assert!(ShareLimits::new(0.95, 0.0, 0, false).is_err());
    assert!(ShareLimits::new(0.12, 0.95, 0, false).is_err());
    assert!(ShareLimits::new(0.12, 1.0, 0, false).is_err());
    assert!(ShareLimits::new(f64::NAN, 0.0, 0, false).is_err());
    assert!(
        ShareLimits::new(0.12, -1.0, 0, false).is_ok(),
        "0 or less turns the same-class share off"
    );
    Ok(())
}

fn share_limits() -> Result<ShareLimits, String> {
    ShareLimits::new(0.12, 0.0, 0, false)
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

/// A decode step of the top class alone.
fn decode(dt_us: u64) -> StepRecord {
    StepRecord {
        dt_us,
        work: StepWork::Decode { top: 1, lower: 0 },
    }
}

/// A decode step that `lower` lower-class sequences joined next to `top` of the top class.
fn joint_step(dt_us: u64, lower: u32, top: u32) -> StepRecord {
    StepRecord {
        dt_us,
        work: StepWork::Decode { top, lower },
    }
}

fn prompt(dt_us: u64, slot: usize, chunk: PromptChunk) -> StepRecord {
    StepRecord {
        dt_us,
        work: StepWork::Prompt { slot, chunk },
    }
}

/// A prompt ubatch run whole in `slot`, not the prompt's last.
fn whole(dt_us: u64, slot: usize) -> StepRecord {
    prompt(dt_us, slot, PromptChunk::Whole)
}

/// Derived from the fork's `pp_budget_ok` and the step accounting in `update_slots`: a lower
/// class's pieces may use `share` of the time the higher class spends decoding, and a piece of a
/// class that does not share never waits. The pieces are ubatches the prompt continues after
/// (a last one alone would restart the accounts).
#[test]
fn prompt_budget_against_a_higher_class() -> TestResult {
    let limits = share_limits()?;
    let mut accounts = ShareAccounts::default();
    let none: Vec<u32> = Vec::new();
    let slots = [
        gen_slot(0, 1),
        SlotInfo {
            id: 1,
            run: SlotRun::PromptRunning,
            task_priority: 0,
            task_tokens: 100,
            prompt_tokens: &none,
            ..SlotInfo::default()
        },
    ];
    let lower = turn_slot(1, SlotRun::PromptRunning, 1, 0, 100, 0, &none);
    // Nothing accounted yet: the piece runs.
    assert!(accounts.prompt_budget_ok(&slots, &limits, &lower));
    accounts.record_step(&slots, &limits, decode(100_000));
    // 0.12 of the time against 0.88: the pieces may use 0.12/0.88 of the decode time.
    accounts.record_step(&slots, &limits, whole(13_000, 1));
    assert!(accounts.prompt_budget_ok(&slots, &limits, &lower));
    accounts.record_step(&slots, &limits, whole(1_000, 1));
    assert!(!accounts.prompt_budget_ok(&slots, &limits, &lower));
    // The generating class's own prompt without a same-class share never waits, nor does a
    // higher class's, and without contention nothing waits.
    assert!(accounts.prompt_budget_ok(&slots, &limits, &gen_slot(2, 1)));
    let higher = turn_slot(2, SlotRun::PromptQueued, 2, 0, 100, 2, &none);
    assert!(accounts.prompt_budget_ok(&slots, &limits, &higher));
    let idle = [SlotInfo::default()];
    assert!(accounts.prompt_budget_ok(&idle, &limits, &idle[0]));
    Ok(())
}

/// Derived from the decode-step accounting in the fork's `update_slots`: a step with no
/// contention zeroes the accounts, so decoding alone earns no debt and the next prompt burst is
/// refused at once.
#[test]
fn decoding_alone_earns_no_debt() -> TestResult {
    let limits = share_limits()?;
    let mut accounts = ShareAccounts::default();
    let none: Vec<u32> = Vec::new();
    let alone = [gen_slot(0, 1)];
    accounts.record_step(&alone, &limits, decode(10_000_000));
    let burst = [
        gen_slot(0, 1),
        SlotInfo {
            id: 1,
            run: SlotRun::PromptRunning,
            task_priority: 0,
            task_tokens: 1_000_000,
            prompt_tokens: &none,
            ..SlotInfo::default()
        },
    ];
    let lower = turn_slot(1, SlotRun::PromptRunning, 1, 0, 1_000_000, 0, &none);
    accounts.record_step(&burst, &limits, whole(1_000_000, 1));
    assert!(
        !accounts.prompt_budget_ok(&burst, &limits, &lower),
        "no decode time was shared, so the burst has no budget"
    );
    Ok(())
}

/// Derived from the decode-step accounting in the fork's `update_slots` (`pp_pended`): a piece
/// pending in a slot is not contention on its own — while the top class decodes, the accounts
/// stay at zero, so a prompt that arrives later gets one piece, not a burst.
#[test]
fn a_pending_piece_alone_is_not_contention() -> TestResult {
    let limits = share_limits()?;
    let mut accounts = ShareAccounts::default();
    let none: Vec<u32> = Vec::new();
    let waiting = [
        gen_slot(0, 1),
        SlotInfo {
            id: 1,
            run: SlotRun::PromptRunning,
            piece_pending: true,
            task_priority: 1,
            prompt_tokens: &none,
            ..SlotInfo::default()
        },
    ];
    for _ in 0..100 {
        accounts.record_step(&waiting, &limits, decode(100_000));
    }
    let lower = turn_slot(1, SlotRun::PromptQueued, 1, 0, 1_000_000, 0, &none);
    let burst = [
        waiting[0],
        waiting[1],
        SlotInfo {
            id: 2,
            run: SlotRun::PromptRunning,
            task_priority: 0,
            task_tokens: 1_000_000,
            prompt_tokens: &none,
            ..SlotInfo::default()
        },
    ];
    assert!(
        accounts.prompt_budget_ok(&burst, &limits, &lower),
        "the first piece fits: nothing was shared yet"
    );
    accounts.record_step(&burst, &limits, whole(1_000_000, 2));
    assert!(
        !accounts.prompt_budget_ok(&burst, &limits, &lower),
        "one piece, not a burst"
    );
    Ok(())
}

/// Derived from the fork's `pp_step`: a piece whose task is gone (its slot is idle — the request
/// was released while its prompt ubatch was pending in pieces) runs at once (`must`), never
/// counts as a waiting prompt, and is never accounted.
#[test]
fn a_leftover_piece_runs_at_once_and_holds_nothing() -> TestResult {
    let limits = share_limits()?;
    let mut accounts = ShareAccounts::default();
    let none: Vec<u32> = Vec::new();
    let sharing = [
        gen_slot(0, 1),
        turn_slot(1, SlotRun::PromptRunning, 1, 0, 1_000_000, 0, &none),
    ];
    accounts.record_step(&sharing, &limits, whole(2_000_000, 1));
    accounts.record_step(&sharing, &limits, decode(1_000_000));
    let leftover = SlotInfo {
        id: 2,
        piece_pending: true,
        ..SlotInfo::default()
    };
    let slots = [gen_slot(0, 1), leftover];
    assert!(
        !lower_prompt_waiting(&slots, &limits, 1),
        "an idle slot's pending piece is not a waiting prompt"
    );
    assert!(
        !lower_class_prompt(&slots, 1),
        "an idle slot's pending piece is not a lower-class prompt"
    );
    assert!(
        accounts.piece_may_run(&slots, &limits, &leftover),
        "the fork runs a taskless piece at once"
    );
    Ok(())
}

/// Derived from the reset in the fork's decode accounting: a whole prompt ubatch that shares
/// nothing with the generating class also restarts the accounts, so a lower prompt arriving
/// after it starts fresh instead of inheriting the decode credit of the class decoding before.
#[test]
fn a_prompt_step_that_shares_nothing_restarts_the_accounts() -> TestResult {
    let limits = share_limits()?;
    let mut accounts = ShareAccounts::default();
    let none: Vec<u32> = Vec::new();
    let busy = [
        gen_slot(0, 1),
        turn_slot(1, SlotRun::PromptRunning, 1, 0, 1_000_000, 0, &none),
    ];
    accounts.record_step(&busy, &limits, whole(10_000, 1));
    accounts.record_step(&busy, &limits, decode(10_000_000));
    let same_class = [
        gen_slot(0, 1),
        turn_slot(1, SlotRun::PromptRunning, 1, 0, 1_000_000, 1, &none),
    ];
    accounts.record_step(&same_class, &limits, whole(10_000, 1));
    let arrived = [
        gen_slot(0, 1),
        turn_slot(1, SlotRun::PromptRunning, 1, 0, 1_000_000, 1, &none),
        turn_slot(2, SlotRun::PromptQueued, 1, 0, 1_000_000, 0, &none),
    ];
    accounts.record_step(&arrived, &limits, whole(10_000, 2));
    assert!(
        !accounts.prompt_budget_ok(&arrived, &limits, &arrived[2]),
        "the accounts restarted: the first piece already used the fresh budget"
    );
    Ok(())
}

/// Derived from the reset in the fork's decode accounting: the first chunk of a split prompt
/// ubatch (`pended`) is itself the contention — it is accounted as a piece and does not reset,
/// so the budget it spent stays spent.
#[test]
fn a_split_prompts_first_piece_does_not_restart_the_accounts() -> TestResult {
    let limits = share_limits()?;
    let mut accounts = ShareAccounts::default();
    let none: Vec<u32> = Vec::new();
    let busy = [
        gen_slot(0, 1),
        turn_slot(1, SlotRun::PromptRunning, 1, 0, 1_000_000, 0, &none),
    ];
    accounts.record_step(&busy, &limits, whole(1_000_000, 1));
    accounts.record_step(&busy, &limits, decode(1_000_000));
    let split = [
        gen_slot(0, 1),
        turn_slot(1, SlotRun::PromptRunning, 1, 0, 1_000_000, 1, &none),
    ];
    accounts.record_step(&split, &limits, prompt(10_000, 1, PromptChunk::FirstPiece));
    let arrived = [
        gen_slot(0, 1),
        turn_slot(1, SlotRun::PromptRunning, 1, 0, 1_000_000, 1, &none),
        turn_slot(2, SlotRun::PromptQueued, 1, 0, 1_000_000, 0, &none),
    ];
    assert!(
        !accounts.prompt_budget_ok(&arrived, &limits, &arrived[2]),
        "the split ubatch was the contention: its budget stays spent"
    );
    Ok(())
}

/// Derived from `pp_step` in the fork: a continuation piece of a split prompt ubatch never
/// resets the accounts (the reset lives in the decode loop, which a continuation skips).
#[test]
fn a_continuation_piece_does_not_restart_the_accounts() -> TestResult {
    let limits = share_limits()?;
    let mut accounts = ShareAccounts::default();
    let none: Vec<u32> = Vec::new();
    let busy = [
        gen_slot(0, 1),
        turn_slot(1, SlotRun::PromptRunning, 1, 0, 1_000_000, 0, &none),
    ];
    accounts.record_step(&busy, &limits, whole(1_000_000, 1));
    accounts.record_step(&busy, &limits, decode(1_000_000));
    let split = [
        gen_slot(0, 1),
        turn_slot(1, SlotRun::PromptRunning, 1, 0, 1_000_000, 1, &none),
    ];
    accounts.record_step(&split, &limits, prompt(10_000, 1, PromptChunk::NextPiece));
    let arrived = [
        gen_slot(0, 1),
        turn_slot(1, SlotRun::PromptRunning, 1, 0, 1_000_000, 1, &none),
        turn_slot(2, SlotRun::PromptQueued, 1, 0, 1_000_000, 0, &none),
    ];
    assert!(
        !accounts.prompt_budget_ok(&arrived, &limits, &arrived[2]),
        "the continuation piece did not restart the accounts"
    );
    Ok(())
}

/// Derived from `pp_step` in the fork: a leftover piece is never accounted and never resets
/// (`pp_contends(INT_MAX, hi)` is false, and `pp_step` never touches the reset).
#[test]
fn a_leftover_piece_is_never_accounted() -> TestResult {
    let limits = share_limits()?;
    let mut accounts = ShareAccounts::default();
    let none: Vec<u32> = Vec::new();
    let busy = [
        gen_slot(0, 1),
        turn_slot(1, SlotRun::PromptRunning, 1, 0, 1_000_000, 0, &none),
    ];
    accounts.record_step(&busy, &limits, whole(2_000_000, 1));
    accounts.record_step(&busy, &limits, decode(1_000_000));
    let quiet = [
        gen_slot(0, 1),
        turn_slot(1, SlotRun::PromptRunning, 1, 0, 1_000_000, 1, &none),
        SlotInfo {
            id: 2,
            piece_pending: true,
            ..SlotInfo::default()
        },
    ];
    accounts.record_step(&quiet, &limits, prompt(5_000, 2, PromptChunk::NextPiece));
    let arrived = [
        gen_slot(0, 1),
        turn_slot(1, SlotRun::PromptRunning, 1, 0, 1_000_000, 1, &none),
        turn_slot(2, SlotRun::PromptQueued, 1, 0, 1_000_000, 0, &none),
    ];
    assert!(
        !accounts.prompt_budget_ok(&arrived, &limits, &arrived[2]),
        "the leftover piece neither accounts nor restarts"
    );
    Ok(())
}

/// Derived from the fork's join gate (`server-context.cpp` :4836): the lower classes' decode
/// steps may join a higher class's step when the decode share is on, the share is not used up,
/// and a solo step of the higher class is timed.
#[test]
fn the_lower_decode_join_gate() -> TestResult {
    let limits = ShareLimits::new(0.12, 0.5, 0, true)?;
    let mut accounts = ShareAccounts::default();
    let none: Vec<u32> = Vec::new();
    let slots = [
        gen_slot(0, 1),
        turn_slot(1, SlotRun::PromptQueued, 1, 0, 1_000_000, 0, &none),
    ];
    assert!(
        !accounts.lower_decode_may_join(&slots, &limits),
        "no solo step timed yet: a joint step cannot be split"
    );
    accounts.record_step(&slots, &limits, decode(10_000));
    assert!(
        accounts.lower_decode_may_join(&slots, &limits),
        "a solo step timed and nothing is used up"
    );
    let mut spent = ShareAccounts::default();
    spent.record_step(&slots, &limits, whole(2_000_000, 1));
    spent.record_step(&slots, &limits, decode(1_000_000));
    assert!(
        !spent.lower_decode_may_join(&slots, &limits),
        "the share is used up"
    );
    let off = ShareLimits::new(0.12, 0.5, 0, false)?;
    assert!(
        !accounts.lower_decode_may_join(&slots, &off),
        "the decode share is off"
    );
    Ok(())
}

/// Derived from the fork's keep-for-top rule (`server-context.cpp` :2429-2430): a slot is kept
/// for the top class only while it still holds tokens; two empty slots tie, and the least
/// recently used goes first.
#[test]
fn only_slots_holding_tokens_are_kept_for_the_top_class() -> TestResult {
    let cls = classes("key-top 1 top\nkey-low 0 low\n")?;
    let none: Vec<u32> = Vec::new();
    let held = SlotInfo {
        id: 0,
        n_ctx: 256,
        prompt_tokens: &none,
        last_priority: 1,
        t_last_used: 1,
        ..SlotInfo::default()
    };
    let other = SlotInfo {
        id: 1,
        n_ctx: 256,
        prompt_tokens: &none,
        last_priority: 0,
        t_last_used: 2,
        ..SlotInfo::default()
    };
    assert_eq!(
        free_slots(&[held, other], 2, None, 8, &cls, 0),
        vec![0, 1],
        "neither slot holds tokens: neither is kept, the least recently used goes first"
    );
    Ok(())
}

/// Derived from the fork's short-rest exemption (`server-context.cpp` :4264): the boundary is
/// inclusive — a rest of exactly `same_free` tokens is read at once.
#[test]
fn a_short_rest_at_the_boundary_is_exempt() -> TestResult {
    let limits = ShareLimits::new(0.12, 0.5, 64, true)?;
    let mut accounts = ShareAccounts::default();
    let resident = tokens(36, 1);
    let slots = [
        gen_slot(0, 1),
        turn_slot(1, SlotRun::PromptRunning, 1, 0, 100, 1, &resident),
    ];
    accounts.record_step(&slots, &limits, decode(10_000));
    accounts.record_step(&slots, &limits, whole(30_000, 1));
    assert!(
        accounts.prompt_budget_ok(&slots, &limits, &slots[1]),
        "the rest is exactly same_free: read at once"
    );
    Ok(())
}

/// Derived from the fork's similarity loop (`server-slot-sched.cpp` :1620): a too-small slot
/// becomes the copy source only when its similarity also beats the threshold, not merely the
/// other candidates.
#[test]
fn a_source_slot_below_the_similarity_threshold_is_not_used() -> TestResult {
    let none: Vec<u32> = Vec::new();
    let shared = tokens(4, 1);
    let small = SlotInfo {
        id: 0,
        n_ctx: 256,
        prompt_tokens: &shared,
        ..SlotInfo::default()
    };
    let large = SlotInfo {
        id: 1,
        n_ctx: 512,
        prompt_tokens: &none,
        ..SlotInfo::default()
    };
    let prompt = tokens(100, 1);
    let task = TaskFit {
        pin: None,
        prompt_tokens: &prompt,
        prompt_spans: &[],
        n_predict: Some(200),
    };
    let choice = fit(&[small, large], &task, &no_classes());
    assert!(
        matches!(
            choice,
            SlotChoice::Run(SlotPlan {
                id_slot: 1,
                id_slot_src: None,
                ..
            })
        ),
        "the small slot is 4/100 similar, under the threshold: nothing to copy"
    );
    Ok(())
}

/// Derived from the fork's regime reset (`server-context.cpp` :4209): a change of the top
/// generating class zeroes the solo yardstick too, so a joint step right after it banks
/// nothing.
#[test]
fn a_regime_change_also_restarts_the_solo_yardstick() -> TestResult {
    let limits = ShareLimits::new(0.12, 0.0, 0, true)?;
    let mut accounts = ShareAccounts::default();
    let none: Vec<u32> = Vec::new();
    let solo = [
        gen_slot(0, 1),
        turn_slot(1, SlotRun::PromptQueued, 1, 0, 1_000_000, 0, &none),
    ];
    accounts.record_step(&solo, &limits, decode(10_000));
    let regime = [
        gen_slot(0, 2),
        turn_slot(1, SlotRun::PromptQueued, 1, 0, 1_000_000, 0, &none),
    ];
    let joint = |dt_us: u64| joint_step(dt_us, 1, 1);
    accounts.record_step(&regime, &limits, joint(20_000));
    assert!(
        accounts.prompt_budget_ok(&regime, &limits, &regime[1]),
        "the regime change restarted the accounts: the old solo step is no yardstick"
    );
    Ok(())
}

/// Derived from the fork's piece accounting (`server-context.cpp` :4305): only a piece of a
/// lower class adds to the lower classes' prompt account; a same-class piece adds nothing.
#[test]
fn same_class_pieces_do_not_credit_the_lower_classes() -> TestResult {
    let limits = ShareLimits::new(0.12, 0.5, 0, true)?;
    let mut accounts = ShareAccounts::default();
    let none: Vec<u32> = Vec::new();
    let slots = [
        gen_slot(0, 1),
        gen_slot(1, 0),
        turn_slot(2, SlotRun::PromptRunning, 1, 0, 1_000_000, 1, &none),
    ];
    accounts.record_step(&slots, &limits, decode(10_000));
    accounts.record_step(&slots, &limits, whole(40_000, 2));
    assert!(
        accounts.lower_prompt_turn(&slots, &limits, 0),
        "a same-class piece adds nothing to the lower classes' prompt account"
    );
    Ok(())
}

/// Derived from the fork's `pp_lower_prompt_turn` (`server-context.cpp` :4237): a prompt of the
/// generating class itself goes next without the lower-turn check.
#[test]
fn the_same_class_prompt_goes_next_without_the_turn_check() -> TestResult {
    let limits = ShareLimits::new(0.12, 0.5, 0, true)?;
    let mut accounts = ShareAccounts::default();
    let none: Vec<u32> = Vec::new();
    let slots = [
        gen_slot(0, 1),
        gen_slot(1, 0),
        turn_slot(2, SlotRun::PromptQueued, 1, 0, 1_000_000, 0, &none),
        turn_slot(3, SlotRun::PromptRunning, 1, 0, 1_000_000, 1, &none),
    ];
    accounts.record_step(&slots, &limits, decode(10_000));
    let joint = |dt_us: u64| joint_step(dt_us, 1, 1);
    accounts.record_step(&slots, &limits, joint(20_000));
    accounts.record_step(&slots, &limits, whole(20_000, 2));
    assert!(
        accounts.lower_prompt_turn(&slots, &limits, 1),
        "a prompt of the generating class itself goes next"
    );
    Ok(())
}

/// Derived from the reset in the fork's `update_slots`: after contention ends, the top class
/// decoding alone zeroes the accounts, so a lower prompt that arrives then starts fresh instead
/// of paying for the earlier contention.
#[test]
fn decoding_alone_after_contention_earns_no_debt() -> TestResult {
    let limits = share_limits()?;
    let mut accounts = ShareAccounts::default();
    let none: Vec<u32> = Vec::new();
    let contending = [
        gen_slot(0, 1),
        SlotInfo {
            id: 1,
            run: SlotRun::PromptRunning,
            task_priority: 0,
            task_tokens: 100,
            prompt_tokens: &none,
            ..SlotInfo::default()
        },
    ];
    accounts.record_step(&contending, &limits, whole(20_000, 1));
    let solo = [gen_slot(0, 1)];
    accounts.record_step(&solo, &limits, decode(30_000));
    let lower = turn_slot(1, SlotRun::PromptQueued, 1, 0, 100, 0, &none);
    let again = [
        gen_slot(0, 1),
        SlotInfo {
            id: 1,
            run: SlotRun::PromptQueued,
            task_priority: 0,
            task_tokens: 100,
            prompt_tokens: &none,
            ..SlotInfo::default()
        },
    ];
    assert!(
        accounts.prompt_budget_ok(&again, &limits, &lower),
        "the solo decode earned no debt for the new prompt"
    );
    Ok(())
}

/// Derived from the joint-step accounting in the fork's `update_slots`: what a joint step took
/// beyond the higher class's own solo step is the other classes' time (at least half their
/// sequences' part of it), and it lands in the prompt account.
#[test]
fn joint_step_splits_the_others_time() -> TestResult {
    let limits = ShareLimits::new(0.12, 0.0, 0, true)?;
    let none: Vec<u32> = Vec::new();
    let slots = [
        gen_slot(0, 1),
        SlotInfo {
            id: 1,
            run: SlotRun::PromptQueued,
            task_priority: 0,
            task_tokens: 100,
            prompt_tokens: &none,
            ..SlotInfo::default()
        },
    ];
    let lower = turn_slot(1, SlotRun::PromptQueued, 1, 0, 100, 0, &none);
    let joint = |dt_us: u64, n_lower: u32, n_all: u32| joint_step(dt_us, n_lower, n_all - n_lower);
    let mut accounts = ShareAccounts::default();
    accounts.record_step(&slots, &limits, decode(10_000));
    // a joint step barely longer than the solo step: only the sequences' part is the others' time
    accounts.record_step(&slots, &limits, joint(10_050, 1, 100));
    assert!(
        accounts.prompt_budget_ok(&slots, &limits, &lower),
        "50us of prompt time against 10050us of decode time is within the share"
    );
    accounts.record_step(&slots, &limits, joint(10_050, 1, 100));
    assert!(accounts.prompt_budget_ok(&slots, &limits, &lower));
    // a joint step far beyond the solo step: the rest is the others' time
    accounts.record_step(&slots, &limits, joint(40_000, 50, 100));
    assert!(!accounts.prompt_budget_ok(&slots, &limits, &lower));
    // the sequences' half floors the split, so an overestimated solo step cannot let the others
    // join for free
    let mut accounts = ShareAccounts::default();
    accounts.record_step(&slots, &limits, decode(10_000));
    accounts.record_step(&slots, &limits, joint(10_000, 1, 2));
    assert!(!accounts.prompt_budget_ok(&slots, &limits, &lower));
    Ok(())
}

/// Derived from the joint-step accounting in the fork's `update_slots`: a joint step with no
/// lower prompt waiting restarts the lower classes' accounts — their decode credit is not
/// banked for a prompt that shows up later.
#[test]
fn joint_steps_without_a_lower_prompt_bank_nothing() -> TestResult {
    let limits = ShareLimits::new(0.12, 0.5, 0, true)?;
    let mut accounts = ShareAccounts::default();
    let none: Vec<u32> = Vec::new();
    let queued = SlotInfo {
        id: 2,
        run: SlotRun::PromptQueued,
        task_priority: 0,
        task_tokens: 100,
        prompt_tokens: &none,
        ..SlotInfo::default()
    };
    let with_prompt = [gen_slot(0, 1), gen_slot(1, 0), queued];
    let no_prompt = [gen_slot(0, 1), gen_slot(1, 0)];
    let joint = |dt_us: u64| joint_step(dt_us, 1, 1);
    accounts.record_step(&with_prompt, &limits, decode(10_000));
    accounts.record_step(&with_prompt, &limits, joint(20_000));
    accounts.record_step(&no_prompt, &limits, joint(20_000));
    accounts.record_step(&with_prompt, &limits, whole(10_000, 2));
    assert!(
        !accounts.lower_prompt_turn(&with_prompt, &limits, 0),
        "the joint step without a lower prompt restarted the lower accounts"
    );
    Ok(())
}

/// Derived from the joint-step accounting in the fork's `update_slots`: the solo yardstick is a
/// moving average of the top class's own decode steps, updated only by them — a run of joint
/// steps cannot walk it away from the solo steps, and the others' time is what a joint step
/// took beyond that average.
#[test]
fn the_solo_yardstick_is_a_moving_average_of_solo_steps() -> TestResult {
    let limits = ShareLimits::new(0.12, 0.0, 0, true)?;
    let mut accounts = ShareAccounts::default();
    let none: Vec<u32> = Vec::new();
    let slots = [
        gen_slot(0, 1),
        SlotInfo {
            id: 1,
            run: SlotRun::PromptQueued,
            task_priority: 0,
            task_tokens: 100,
            prompt_tokens: &none,
            ..SlotInfo::default()
        },
    ];
    let lower = turn_slot(1, SlotRun::PromptQueued, 1, 0, 100, 0, &none);
    let joint = |dt_us: u64| joint_step(dt_us, 1, 99);
    accounts.record_step(&slots, &limits, decode(10_000));
    accounts.record_step(&slots, &limits, decode(20_000));
    accounts.record_step(&slots, &limits, joint(20_050));
    for _ in 0..3 {
        accounts.record_step(&slots, &limits, joint(12_000));
    }
    assert!(
        !accounts.prompt_budget_ok(&slots, &limits, &lower),
        "the joint steps spent the others' time beyond the solo average"
    );
    Ok(())
}

/// Derived from the solo-step accounting: the solo yardstick starts at the first solo decode
/// step, so joint steps before one have no yardstick and bank nothing for the others.
#[test]
fn the_solo_yardstick_starts_at_the_first_solo_step() -> TestResult {
    let limits = ShareLimits::new(0.12, 0.0, 0, true)?;
    let mut accounts = ShareAccounts::default();
    let none: Vec<u32> = Vec::new();
    let queued = SlotInfo {
        id: 1,
        run: SlotRun::PromptQueued,
        task_priority: 0,
        task_tokens: 100,
        prompt_tokens: &none,
        ..SlotInfo::default()
    };
    let slots = [gen_slot(0, 1), queued];
    let joint = |dt_us: u64| joint_step(dt_us, 1, 1);
    accounts.record_step(&slots, &limits, joint(20_000));
    accounts.record_step(&slots, &limits, joint(30_000));
    assert!(
        accounts.prompt_budget_ok(&slots, &limits, &slots[1]),
        "no solo step has run: the joint steps cannot say what the others took"
    );
    Ok(())
}

/// Derived from the fork's `pp_budget_ok` and the step accounting in `update_slots`: with a
/// same-class share, a prompt of the generating class itself is held like any contending prompt,
/// and a short rest is read at once.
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
    accounts.record_step(&hi, &limits, decode(10_000));
    accounts.record_step(&hi, &limits, prompt(11_000, 1, PromptChunk::NextPiece));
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

/// Derived from the regime accounting in the fork's `update_slots` (`pp_regime`): the accounts
/// belong to one generating class and start over when it changes; the solo-step yardstick starts
/// over with them.
#[test]
fn regime_resets_when_the_top_generating_class_changes() -> TestResult {
    let limits = share_limits()?;
    let mut accounts = ShareAccounts::default();
    let none: Vec<u32> = Vec::new();
    let hi = [
        gen_slot(0, 1),
        SlotInfo {
            id: 1,
            run: SlotRun::PromptQueued,
            task_priority: 0,
            task_tokens: 100,
            prompt_tokens: &none,
            ..SlotInfo::default()
        },
    ];
    let lower = turn_slot(1, SlotRun::PromptQueued, 1, 0, 100, 0, &none);
    accounts.record_step(&hi, &limits, decode(10_000));
    accounts.record_step(&hi, &limits, whole(20_000, 1));
    assert!(!accounts.prompt_budget_ok(&hi, &limits, &lower));
    // The contention ends; a new one starts: the accounts start over.
    let idle = [SlotInfo::default()];
    assert!(accounts.prompt_budget_ok(&idle, &limits, &idle[0]));
    assert!(accounts.prompt_budget_ok(&hi, &limits, &lower));
    Ok(())
}

/// Derived from the fork's `pp_lower_prompt_turn`: with the decode share on, the lower classes'
/// share of the time is split between their prompt pieces and their decode steps by
/// `share_same`; without a lower class generating there is nothing to share with, and without
/// the decode share the prompt always goes next.
#[test]
fn lower_class_turn_between_prompts_and_decode() -> TestResult {
    let limits = ShareLimits::new(0.12, 0.5, 0, true)?;
    let mut accounts = ShareAccounts::default();
    let none: Vec<u32> = Vec::new();
    let slots = [
        gen_slot(0, 1),
        gen_slot(1, 0),
        SlotInfo {
            id: 2,
            run: SlotRun::PromptQueued,
            task_priority: 0,
            task_tokens: 100,
            prompt_tokens: &none,
            ..SlotInfo::default()
        },
    ];
    let joint = |dt_us: u64| joint_step(dt_us, 1, 1);
    accounts.record_step(&slots, &limits, decode(10_000));
    accounts.record_step(&slots, &limits, whole(10_000, 2));
    assert!(
        !accounts.lower_prompt_turn(&slots, &limits, 0),
        "no lower decode time shared yet: the decode steps go next"
    );
    accounts.record_step(&slots, &limits, joint(20_000));
    assert!(
        accounts.lower_prompt_turn(&slots, &limits, 0),
        "the lower decode steps had their half of the lower time: the prompt goes next"
    );
    // Without a lower class generating there is nothing to share with.
    let solo = [
        gen_slot(0, 1),
        SlotInfo {
            id: 2,
            run: SlotRun::PromptQueued,
            task_priority: 0,
            task_tokens: 100,
            prompt_tokens: &none,
            ..SlotInfo::default()
        },
    ];
    assert!(accounts.lower_prompt_turn(&solo, &limits, 0));
    // Without the decode share the prompt always goes next, and the top class never waits.
    let limits_no_dec = ShareLimits::new(0.12, 0.5, 0, false)?;
    assert!(accounts.lower_prompt_turn(&slots, &limits_no_dec, 0));
    assert!(accounts.lower_prompt_turn(&slots, &limits, 1));
    Ok(())
}

/// Derived from `pp_lower_prompt_turn` in the fork: the lower classes' turn accounts restart
/// when there is no lower class to share with, so a prompt that arrives later is not held by
/// the shares of an earlier round.
#[test]
fn the_lower_turn_restarts_without_a_lower_class() -> TestResult {
    let limits = ShareLimits::new(0.12, 0.75, 0, true)?;
    let mut accounts = ShareAccounts::default();
    let none: Vec<u32> = Vec::new();
    let queued = || SlotInfo {
        id: 2,
        run: SlotRun::PromptQueued,
        task_priority: 0,
        task_tokens: 100,
        prompt_tokens: &none,
        ..SlotInfo::default()
    };
    let full = [gen_slot(0, 1), gen_slot(1, 0), queued()];
    let joint = |dt_us: u64| joint_step(dt_us, 1, 1);
    accounts.record_step(&full, &limits, decode(10_000));
    accounts.record_step(&full, &limits, whole(40_000, 2));
    accounts.record_step(&full, &limits, joint(20_000));
    assert!(!accounts.lower_prompt_turn(&full, &limits, 0));
    let solo = [gen_slot(0, 1), queued()];
    assert!(
        accounts.lower_prompt_turn(&solo, &limits, 0),
        "no lower class is generating: nothing to share with"
    );
    accounts.record_step(&full, &limits, whole(25_000, 2));
    accounts.record_step(&full, &limits, joint(20_000));
    assert!(
        accounts.lower_prompt_turn(&full, &limits, 0),
        "the accounts restarted: 25000us of prompt against 10000us of lower decode is within the share"
    );
    Ok(())
}

/// Derived from the fork's `pp_higher_prompt_waiting` and `pp_lower_prompt`: which waiting
/// prompts count as contention, and that a piece already pending is not waiting for a turn.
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
    let pending = [SlotInfo {
        id: 0,
        run: SlotRun::PromptRunning,
        piece_pending: true,
        task_priority: 2,
        ..SlotInfo::default()
    }];
    assert!(!higher_prompt_waiting(&pending, 1));
    let limits_dec = ShareLimits::new(0.12, 0.0, 0, true)?;
    let lower_gen = [gen_slot(0, 1), gen_slot(1, 0)];
    assert!(lower_prompt_waiting(&lower_gen, &limits_dec, 1));
    assert!(!lower_prompt_waiting(&lower_gen, &limits, 1));
    Ok(())
}

/// Derived from the prefill pick in the fork's `update_slots`: with classes, the top class's
/// prompt first; without turns a prompt already being read goes before a waiting one, then the
/// older request; hold-prompts makes a lower class's prompt wait while a higher class generates
/// (expecting no pick at all when only it remains); without classes the turn order or the first
/// running prompt by slot index decides, class or not.
#[test]
fn prompt_piece_pick() -> TestResult {
    let cls = classes("key-top 2 top\nkey-mid 1 mid\n")?;
    let none: Vec<u32> = Vec::new();
    // A prompt already being read goes first, even one that joined later.
    let running_late = turn_slot(0, SlotRun::PromptRunning, 5, 3, 100, 0, &none);
    let queued_early = turn_slot(1, SlotRun::PromptQueued, 3, 0, 100, 0, &none);
    assert_eq!(
        pick_prompt_piece(&[running_late, queued_early], &cls, false, false, false, 64),
        Some(0)
    );
    let queued_early = turn_slot(0, SlotRun::PromptQueued, 3, 0, 100, 0, &none);
    let running_late = turn_slot(1, SlotRun::PromptRunning, 5, 3, 100, 0, &none);
    assert_eq!(
        pick_prompt_piece(&[queued_early, running_late], &cls, false, false, false, 64),
        Some(1),
        "the prompt already being read also displaces an earlier waiting one"
    );
    // The top class's prompt goes first, even between the pieces of another prompt.
    let low = turn_slot(0, SlotRun::PromptRunning, 1, 3, 100, 0, &none);
    let high = turn_slot(1, SlotRun::PromptQueued, 2, 0, 100, 2, &none);
    assert_eq!(
        pick_prompt_piece(&[low, high], &cls, false, true, false, 64),
        Some(1)
    );
    // With hold-prompts a lower class's prompt waits while a higher class generates: only the
    // higher class's own prompt is picked.
    let low = turn_slot(0, SlotRun::PromptRunning, 1, 3, 100, 0, &none);
    let high = turn_slot(1, SlotRun::PromptQueued, 2, 0, 100, 2, &none);
    assert_eq!(
        pick_prompt_piece(&[low, high, gen_slot(2, 2)], &cls, true, true, false, 64),
        Some(1)
    );
    let low = turn_slot(0, SlotRun::PromptQueued, 1, 0, 100, 0, &none);
    assert_eq!(
        pick_prompt_piece(&[low, gen_slot(1, 2)], &cls, true, true, false, 64),
        None
    );
    let low = turn_slot(0, SlotRun::PromptQueued, 1, 0, 100, 0, &none);
    // Without hold-prompts the same slots let the lower class's prompt through.
    assert_eq!(
        pick_prompt_piece(&[low, gen_slot(1, 2)], &cls, false, true, false, 64),
        Some(0)
    );
    // Same class with turns: the turn order decides, and short-first applies between the turns.
    let a = turn_slot(0, SlotRun::PromptRunning, 1, 3, 100, 0, &none);
    let b = turn_slot(1, SlotRun::PromptQueued, 2, 0, 100, 0, &none);
    assert_eq!(
        pick_prompt_piece(&[a, b], &cls, false, true, false, 64),
        Some(1)
    );
    let short_resident = tokens(50, 1);
    let long_rest = turn_slot(0, SlotRun::PromptRunning, 5, 1, 100, 0, &none);
    let short_rest = turn_slot(1, SlotRun::PromptRunning, 2, 3, 100, 0, &short_resident);
    assert_eq!(
        pick_prompt_piece(&[long_rest, short_rest], &cls, false, true, true, 64),
        Some(1),
        "the prompt with a short rest goes first even though its turn is later"
    );
    // Without classes and without turns: the first prompt already being read, by slot index.
    let queued = turn_slot(0, SlotRun::PromptQueued, 1, 0, 100, 0, &none);
    let running = turn_slot(1, SlotRun::PromptRunning, 9, 5, 100, 0, &none);
    assert_eq!(
        pick_prompt_piece(&[queued, running], &no_classes(), false, false, false, 64),
        Some(1)
    );
    // Without classes the turn order ignores the class: the earlier turn wins even though it
    // belongs to the lower class.
    let low_early = turn_slot(0, SlotRun::PromptRunning, 1, 1, 100, 0, &none);
    let high_late = turn_slot(1, SlotRun::PromptRunning, 2, 5, 100, 2, &none);
    assert_eq!(
        pick_prompt_piece(
            &[low_early, high_late],
            &no_classes(),
            false,
            true,
            false,
            64
        ),
        Some(0)
    );
    assert_eq!(
        pick_prompt_piece(&[SlotInfo::default()], &cls, false, false, false, 64),
        None
    );
    Ok(())
}

/// Derived from the fork's `pp_step`: a pending piece runs unless a higher class's prompt waits
/// or the share budget is spent.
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
    accounts.record_step(&slots, &limits, prompt(20_000, 1, PromptChunk::NextPiece));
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

/// The four time accounts: prompt, decode, the lower classes' prompt, their decode.
fn accounts_of(accounts: &ShareAccounts) -> (u64, u64, u64, u64) {
    (
        accounts.prompt_us,
        accounts.decode_us,
        accounts.lower_prompt_us,
        accounts.lower_decode_us,
    )
}

/// Derived from the reset in the fork's decode accounting, taken after the decode: the batch
/// build has set a slot whose last ubatch runs whole to `SLOT_STATE_DONE_PROMPT`, so when it was
/// the only contention the step resets and accounts nothing for that ubatch.
#[test]
fn a_last_ubatch_that_was_the_only_contention_restarts_the_accounts() -> TestResult {
    let limits = share_limits()?;
    let mut accounts = ShareAccounts::default();
    let none: Vec<u32> = Vec::new();
    let slots = [
        gen_slot(0, 1),
        turn_slot(1, SlotRun::PromptRunning, 1, 0, 100, 0, &none),
    ];
    accounts.record_step(&slots, &limits, decode(1_000_000));
    accounts.record_step(&slots, &limits, prompt(50_000, 1, PromptChunk::Last));
    assert_eq!(accounts_of(&accounts), (0, 0, 0, 0));
    Ok(())
}

/// The same with a same-class share: the generating class's own prompt finishing whole was the
/// only contention.
#[test]
fn a_same_class_last_ubatch_alone_restarts_the_accounts() -> TestResult {
    let limits = ShareLimits::new(0.12, 0.5, 0, false)?;
    let mut accounts = ShareAccounts::default();
    let none: Vec<u32> = Vec::new();
    let slots = [
        gen_slot(0, 1),
        turn_slot(1, SlotRun::PromptRunning, 1, 0, 100, 1, &none),
    ];
    accounts.record_step(&slots, &limits, decode(100_000));
    accounts.record_step(&slots, &limits, prompt(20_000, 1, PromptChunk::Last));
    assert_eq!(accounts_of(&accounts), (0, 0, 0, 0));
    Ok(())
}

/// With the decode share, the finished prompt's slot then joins the top class's step: only that
/// joint step is accounted, not the credit of the decode step before the last ubatch.
#[test]
fn a_joint_step_after_a_last_ubatch_starts_from_zero() -> TestResult {
    let limits = ShareLimits::new(0.12, 0.5, 0, true)?;
    let mut accounts = ShareAccounts::default();
    let none: Vec<u32> = Vec::new();
    let reading = [
        gen_slot(0, 1),
        turn_slot(1, SlotRun::PromptRunning, 1, 0, 100, 0, &none),
    ];
    accounts.record_step(&reading, &limits, decode(10_000));
    accounts.record_step(&reading, &limits, prompt(40_000, 1, PromptChunk::Last));
    let joined = [gen_slot(0, 1), gen_slot(1, 0)];
    accounts.record_step(&joined, &limits, joint_step(30_000, 1, 1));
    // others = max(30000 * 1 / (2 * 2), 30000 - 10000) = 20000
    assert_eq!(accounts_of(&accounts), (20_000, 10_000, 0, 0));
    Ok(())
}

/// Derived from the decode accounting: a last ubatch with another lower prompt queued is still
/// contention, and is accounted as a lower-class piece.
#[test]
fn a_last_ubatch_next_to_another_lower_prompt_is_accounted() -> TestResult {
    let limits = share_limits()?;
    let mut accounts = ShareAccounts::default();
    let none: Vec<u32> = Vec::new();
    let slots = [
        gen_slot(0, 1),
        turn_slot(1, SlotRun::PromptRunning, 1, 0, 100, 0, &none),
        turn_slot(2, SlotRun::PromptQueued, 2, 0, 100, 0, &none),
    ];
    accounts.record_step(&slots, &limits, decode(1_000_000));
    accounts.record_step(&slots, &limits, prompt(50_000, 1, PromptChunk::Last));
    assert_eq!(accounts_of(&accounts), (50_000, 1_000_000, 50_000, 0));
    Ok(())
}

/// Derived from the decode accounting and `pp_step`: a split ubatch's first piece is accounted
/// without the reset check; after the request is cancelled its leftover piece is neither
/// accounted nor a reset; the next decode step with nothing contending resets the prompt and
/// decode accounts but keeps the lower classes' one, which only a regime change clears.
#[test]
fn a_cancelled_split_prompt_through_a_regime_change() -> TestResult {
    let limits = share_limits()?;
    let mut accounts = ShareAccounts::default();
    let none: Vec<u32> = Vec::new();
    let reading = [
        gen_slot(0, 1),
        turn_slot(1, SlotRun::PromptRunning, 1, 0, 100, 0, &none),
    ];
    accounts.record_step(&reading, &limits, decode(100_000));
    accounts.record_step(
        &reading,
        &limits,
        prompt(10_000, 1, PromptChunk::FirstPiece),
    );
    assert_eq!(accounts_of(&accounts), (10_000, 100_000, 10_000, 0));
    let cancelled = [
        gen_slot(0, 1),
        SlotInfo {
            id: 1,
            piece_pending: true,
            ..SlotInfo::default()
        },
    ];
    accounts.record_step(
        &cancelled,
        &limits,
        prompt(5_000, 1, PromptChunk::NextPiece),
    );
    assert_eq!(accounts_of(&accounts), (10_000, 100_000, 10_000, 0));
    let quiet = [gen_slot(0, 1), SlotInfo::default()];
    accounts.record_step(&quiet, &limits, decode(20_000));
    assert_eq!(accounts_of(&accounts), (0, 0, 10_000, 0));
    assert!(
        accounts.solo_us > 0.0,
        "the reset leaves the solo yardstick"
    );
    let higher = [gen_slot(0, 2), SlotInfo::default()];
    accounts.record_step(&higher, &limits, decode(30_000));
    assert_eq!(accounts_of(&accounts), (0, 0, 0, 0));
    assert!(
        accounts.solo_us == 0.0,
        "the regime change clears the solo yardstick"
    );
    Ok(())
}

/// Derived from the decode accounting and `pp_step` with a same-class share: a split ubatch of
/// the generating class's own prompt adds every piece to the prompt account and nothing to the
/// lower classes'.
#[test]
fn a_same_class_split_ubatch_accounts_every_piece() -> TestResult {
    let limits = ShareLimits::new(0.12, 0.5, 0, false)?;
    let mut accounts = ShareAccounts::default();
    let none: Vec<u32> = Vec::new();
    let reading = [
        gen_slot(0, 1),
        turn_slot(1, SlotRun::PromptRunning, 1, 0, 100, 1, &none),
    ];
    accounts.record_step(&reading, &limits, decode(100_000));
    accounts.record_step(
        &reading,
        &limits,
        prompt(10_000, 1, PromptChunk::FirstPiece),
    );
    let pending = [
        reading[0],
        SlotInfo {
            piece_pending: true,
            ..reading[1]
        },
    ];
    accounts.record_step(&pending, &limits, prompt(10_000, 1, PromptChunk::NextPiece));
    accounts.record_step(&pending, &limits, prompt(10_000, 1, PromptChunk::NextPiece));
    assert_eq!(accounts_of(&accounts), (30_000, 100_000, 0, 0));
    Ok(())
}

/// Derived from the decode accounting: a higher class's prompt ubatch does not contend, so it
/// adds nothing; whether it resets depends on the other slots alone.
#[test]
fn a_higher_class_prompt_step_adds_nothing() -> TestResult {
    let limits = share_limits()?;
    let none: Vec<u32> = Vec::new();
    let waiting = [
        gen_slot(0, 1),
        turn_slot(1, SlotRun::PromptQueued, 1, 0, 100, 0, &none),
        turn_slot(2, SlotRun::PromptRunning, 2, 0, 100, 2, &none),
    ];
    for chunk in [PromptChunk::Whole, PromptChunk::Last] {
        let mut accounts = ShareAccounts::default();
        accounts.record_step(&waiting, &limits, decode(100_000));
        accounts.record_step(&waiting, &limits, prompt(50_000, 2, chunk));
        assert_eq!(
            accounts_of(&accounts),
            (0, 100_000, 0, 0),
            "a lower prompt waits: no reset, and the higher prompt is not accounted"
        );
    }
    let alone = [waiting[0], waiting[2]];
    let mut accounts = ShareAccounts::default();
    accounts.record_step(&waiting, &limits, decode(100_000));
    accounts.record_step(&alone, &limits, whole(50_000, 2));
    assert_eq!(
        accounts_of(&accounts),
        (0, 0, 0, 0),
        "nothing contends: reset"
    );
    Ok(())
}

/// Derived from the joint-step accounting: an idle slot's leftover piece is not a lower-class
/// prompt, so a joint step next to it clears the lower classes' accounts.
#[test]
fn a_joint_step_next_to_a_leftover_piece_clears_the_lower_accounts() -> TestResult {
    let limits = ShareLimits::new(0.12, 0.5, 0, true)?;
    let mut accounts = ShareAccounts::default();
    let none: Vec<u32> = Vec::new();
    let leftover = SlotInfo {
        id: 2,
        piece_pending: true,
        ..SlotInfo::default()
    };
    let with_prompt = [
        gen_slot(0, 1),
        gen_slot(1, 0),
        leftover,
        turn_slot(3, SlotRun::PromptQueued, 1, 0, 100, 0, &none),
    ];
    accounts.record_step(&with_prompt, &limits, decode(10_000));
    accounts.record_step(&with_prompt, &limits, joint_step(30_000, 1, 1));
    assert_eq!(accounts_of(&accounts), (20_000, 20_000, 0, 20_000));
    let leftover_only = [gen_slot(0, 1), gen_slot(1, 0), leftover];
    accounts.record_step(&leftover_only, &limits, joint_step(30_000, 1, 1));
    assert_eq!(accounts_of(&accounts), (40_000, 30_000, 0, 0));
    Ok(())
}

/// Derived from the joint-step split: half the lower sequences' part of the step floors the
/// others' time when the step took no longer than the solo step.
#[test]
fn the_sequences_half_floors_the_joint_split() -> TestResult {
    let limits = ShareLimits::new(0.12, 0.0, 0, true)?;
    let mut accounts = ShareAccounts::default();
    let none: Vec<u32> = Vec::new();
    let slots = [
        gen_slot(0, 1),
        turn_slot(1, SlotRun::PromptQueued, 1, 0, 100, 0, &none),
    ];
    accounts.record_step(&slots, &limits, decode(10_000));
    accounts.record_step(&slots, &limits, joint_step(10_000, 1, 1));
    // others = max(10000 * 1 / (2 * 2), 10000 - 10000) = 2500; a lower prompt waits, so the
    // others' time is also the lower classes' decode time
    assert_eq!(accounts_of(&accounts), (2_500, 17_500, 0, 2_500));
    Ok(())
}

/// Derived from the joint-step accounting: a joint step with no lower prompt clears a lower
/// prompt account that pieces had already filled.
#[test]
fn a_joint_step_without_a_lower_prompt_clears_banked_pieces() -> TestResult {
    let limits = ShareLimits::new(0.12, 0.5, 0, true)?;
    let mut accounts = ShareAccounts::default();
    let none: Vec<u32> = Vec::new();
    let with_prompt = [
        gen_slot(0, 1),
        gen_slot(1, 0),
        turn_slot(2, SlotRun::PromptQueued, 1, 0, 100, 0, &none),
    ];
    accounts.record_step(&with_prompt, &limits, decode(10_000));
    accounts.record_step(&with_prompt, &limits, whole(10_000, 2));
    assert_eq!(accounts.lower_prompt_us, 10_000);
    let no_prompt = [gen_slot(0, 1), gen_slot(1, 0)];
    accounts.record_step(&no_prompt, &limits, joint_step(20_000, 1, 1));
    assert_eq!((accounts.lower_prompt_us, accounts.lower_decode_us), (0, 0));
    Ok(())
}

/// Derived from the fork's short-rest exemption: with `same_free` off, a prompt with nothing
/// left is still held to the same-class share.
#[test]
fn no_short_rest_exemption_without_same_free() -> TestResult {
    let limits = ShareLimits::new(0.5, 0.5, 0, false)?;
    let mut accounts = ShareAccounts::default();
    let resident = tokens(36, 1);
    let slots = [
        gen_slot(0, 1),
        turn_slot(1, SlotRun::PromptRunning, 1, 0, 36, 1, &resident),
    ];
    assert_eq!(slots[1].prompt_left(), 0);
    accounts.record_step(&slots, &limits, decode(10_000));
    accounts.record_step(&slots, &limits, whole(30_000, 1));
    assert!(!accounts.prompt_budget_ok(&slots, &limits, &slots[1]));
    Ok(())
}

/// Derived from the fork's join marking: without the decode share no sequence is marked lower,
/// so a step with lower-class sequences is the top class's own step and times the yardstick.
#[test]
fn without_the_decode_share_every_decode_step_is_solo() -> TestResult {
    let limits = share_limits()?;
    let mut accounts = ShareAccounts::default();
    let none: Vec<u32> = Vec::new();
    let slots = [
        gen_slot(0, 1),
        turn_slot(1, SlotRun::PromptQueued, 1, 0, 100, 0, &none),
    ];
    accounts.record_step(&slots, &limits, joint_step(20_000, 1, 1));
    accounts.record_step(&slots, &limits, joint_step(30_000, 1, 1));
    assert_eq!(accounts_of(&accounts), (0, 50_000, 0, 0));
    assert!((accounts.solo_us - 21_000.0).abs() < 1e-9);
    Ok(())
}

/// Derived from the joint-step accounting: `pp_lower_class_prompt` looks for a class below the
/// top one only, so a waiting prompt of the top class itself does not keep the lower classes'
/// decode credit.
#[test]
fn a_same_class_prompt_does_not_bank_lower_decode_time() -> TestResult {
    let limits = ShareLimits::new(0.12, 0.5, 0, true)?;
    let mut accounts = ShareAccounts::default();
    let none: Vec<u32> = Vec::new();
    let same_class = turn_slot(2, SlotRun::PromptQueued, 1, 0, 100, 1, &none);
    let with_lower = [
        gen_slot(0, 1),
        gen_slot(1, 0),
        same_class,
        turn_slot(3, SlotRun::PromptQueued, 2, 0, 100, 0, &none),
    ];
    accounts.record_step(&with_lower, &limits, decode(10_000));
    accounts.record_step(&with_lower, &limits, joint_step(30_000, 1, 1));
    assert_eq!(accounts.lower_decode_us, 20_000);
    let same_only = [gen_slot(0, 1), gen_slot(1, 0), same_class];
    accounts.record_step(&same_only, &limits, joint_step(30_000, 1, 1));
    assert_eq!(accounts_of(&accounts), (40_000, 30_000, 0, 0));
    Ok(())
}

/// Derived from the fork's short-rest exemption: it holds among clients of one class only; a
/// lower class's short rest is still held to the share against the higher class.
#[test]
fn the_short_rest_exemption_is_for_the_same_class_only() -> TestResult {
    let limits = ShareLimits::new(0.12, 0.5, 64, false)?;
    let mut accounts = ShareAccounts::default();
    let resident = tokens(36, 1);
    let slots = [
        gen_slot(0, 1),
        turn_slot(1, SlotRun::PromptRunning, 1, 0, 100, 0, &resident),
    ];
    assert_eq!(slots[1].prompt_left(), 64);
    accounts.record_step(&slots, &limits, decode(10_000));
    accounts.record_step(&slots, &limits, whole(30_000, 1));
    assert!(!accounts.prompt_budget_ok(&slots, &limits, &slots[1]));
    Ok(())
}

/// Derived from `pp_budget_ok`: the generating class's own prompt is held to `share_same`, a
/// lower class's to `share`.
#[test]
fn each_class_is_held_to_its_own_share() -> TestResult {
    let limits = ShareLimits::new(0.12, 0.5, 0, false)?;
    let none: Vec<u32> = Vec::new();
    for (class, within) in [(1, true), (0, false)] {
        let mut accounts = ShareAccounts::default();
        let slots = [
            gen_slot(0, 1),
            turn_slot(1, SlotRun::PromptRunning, 1, 0, 100, class, &none),
        ];
        accounts.record_step(&slots, &limits, decode(10_000));
        accounts.record_step(&slots, &limits, whole(5_000, 1));
        // 5000us against 10000us: within 0.5/0.5, beyond 0.12/0.88
        assert_eq!(
            accounts.prompt_budget_ok(&slots, &limits, &slots[1]),
            within,
            "class {class}"
        );
    }
    Ok(())
}

/// Derived from `pp_lower_prompt_turn` and `pp_step`: the lower classes' turn holds a lower
/// piece back even with the share against the higher class free, and applies only with the
/// decode share and a same-class share both on.
#[test]
fn the_lower_turn_holds_a_lower_piece() -> TestResult {
    let limits = ShareLimits::new(0.12, 0.5, 0, true)?;
    let mut accounts = ShareAccounts::default();
    let none: Vec<u32> = Vec::new();
    let pending = SlotInfo {
        piece_pending: true,
        ..turn_slot(2, SlotRun::PromptRunning, 1, 0, 100, 0, &none)
    };
    let slots = [gen_slot(0, 1), gen_slot(1, 0), pending];
    accounts.record_step(&slots, &limits, decode(100_000));
    accounts.record_step(&slots, &limits, prompt(10_000, 2, PromptChunk::NextPiece));
    assert_eq!(accounts_of(&accounts), (10_000, 100_000, 10_000, 0));
    assert!(
        accounts.prompt_budget_ok(&slots, &limits, &slots[2]),
        "10000us against 100000us is within 0.12/0.88"
    );
    assert!(
        !accounts.lower_prompt_turn(&slots, &limits, 0),
        "no lower decode time yet: the lower decode steps go next"
    );
    assert!(!accounts.piece_may_run(&slots, &limits, &slots[2]));
    let no_decode_share = ShareLimits::new(0.12, 0.5, 0, false)?;
    assert!(accounts.lower_prompt_turn(&slots, &no_decode_share, 0));
    let no_same_share = ShareLimits::new(0.12, 0.0, 0, true)?;
    assert!(accounts.lower_prompt_turn(&slots, &no_same_share, 0));
    Ok(())
}

/// Derived from the fork's `pp_regime`, which the decode side and `pp_step` call even when no
/// class is generating: the top class's answer ends while a lower prompt waits, a step runs with
/// nothing generating, and when a class generates again the accounts start from zero.
#[test]
fn a_step_with_nothing_generating_restarts_the_regime() -> TestResult {
    let limits = share_limits()?;
    let mut accounts = ShareAccounts::default();
    let none: Vec<u32> = Vec::new();
    let prompt_slot = turn_slot(1, SlotRun::PromptRunning, 1, 0, 1_000_000, 0, &none);
    let contending = [gen_slot(0, 1), prompt_slot];
    accounts.record_step(&contending, &limits, decode(100_000));
    accounts.record_step(&contending, &limits, whole(10_000, 1));
    assert_eq!(accounts_of(&accounts), (10_000, 100_000, 10_000, 0));
    let nothing_generating = [SlotInfo::default(), prompt_slot];
    accounts.record_step(&nothing_generating, &limits, whole(10_000, 1));
    accounts.record_step(&contending, &limits, whole(10_000, 1));
    assert_eq!(accounts_of(&accounts), (10_000, 0, 10_000, 0));
    Ok(())
}

/// A slot whose sequence checkpoints prefix the request beats an empty slot, an equal-length
/// whole-resident match beats a checkpoint match, and a prompt equal to the newest checkpoint
/// reuses an earlier checkpoint instead of the whole prompt.
#[test]
fn unpinned_placement_prefers_checkpoints_over_empty_and_whole_prefix_over_checkpoints()
-> TestResult {
    let resident = tokens(60, 1);
    let mut diverged = resident.clone();
    diverged.extend_from_slice(&[500, 501, 502]);
    let probe = tokens(80, 1);

    // Slot 0 holds no resident prefix but a 40-token checkpoint; slot 1 is empty. The
    // checkpoint match wins over the empty slot.
    let checkpointed = tokens(40, 1);
    let slots = [
        SlotInfo {
            id: 0,
            n_ctx: 256,
            prompt_tokens: &diverged,
            latest_checkpoint_tokens: &checkpointed,
            checkpoint_lengths: &[20, 40],
            ..SlotInfo::default()
        },
        SlotInfo {
            id: 1,
            n_ctx: 256,
            ..SlotInfo::default()
        },
    ];
    assert_eq!(
        select_unpinned_whole_prefix(&slots, &probe, &[], Some(16), HEADROOM, &no_classes(), 0),
        Some(0),
        "a matching checkpoint beats an empty slot"
    );

    // Slot 1 holds a whole resident prefix of the same 40 tokens: it beats the checkpoint
    // match (restoring a checkpoint would roll the resident cache back needlessly).
    let slots = [
        SlotInfo {
            id: 0,
            n_ctx: 256,
            prompt_tokens: &diverged,
            latest_checkpoint_tokens: &checkpointed,
            checkpoint_lengths: &[40],
            ..SlotInfo::default()
        },
        SlotInfo {
            id: 1,
            n_ctx: 256,
            prompt_tokens: &checkpointed,
            ..SlotInfo::default()
        },
    ];
    assert_eq!(
        select_unpinned_whole_prefix(&slots, &probe, &[], Some(16), HEADROOM, &no_classes(), 0),
        Some(1),
        "an equal-token whole-resident match beats a checkpoint match"
    );

    // The largest checkpointed prefix that still leaves a prompt token to evaluate wins: a
    // prompt equal to the newest 40-token checkpoint reuses the 20-token one.
    let equal_prompt = checkpointed.clone();
    let slots = [SlotInfo {
        id: 0,
        n_ctx: 256,
        prompt_tokens: &diverged,
        latest_checkpoint_tokens: &checkpointed,
        checkpoint_lengths: &[20, 40],
        ..SlotInfo::default()
    }];
    let got = select_unpinned_whole_prefix(
        &slots,
        &equal_prompt,
        &[],
        Some(16),
        HEADROOM,
        &no_classes(),
        0,
    );
    assert_eq!(
        got,
        Some(0),
        "the checkpointed slot is still the only match"
    );
    let longer_probe = tokens(41, 1);
    assert_eq!(
        select_unpinned_whole_prefix(
            &slots,
            &longer_probe,
            &[],
            Some(16),
            HEADROOM,
            &no_classes(),
            0
        ),
        Some(0)
    );
    // A prompt sharing nothing with the checkpoints falls through to the free-slot path and
    // takes the smaller empty slot, leaving the checkpointed one alone.
    let foreign = tokens(24, 9000);
    let with_empty = [
        slots[0],
        SlotInfo {
            id: 1,
            n_ctx: 128,
            ..SlotInfo::default()
        },
    ];
    assert_eq!(
        select_unpinned_whole_prefix(
            &with_empty,
            &foreign,
            &[],
            Some(16),
            HEADROOM,
            &no_classes(),
            0
        ),
        Some(1),
        "no checkpoint or resident match falls through to the smallest fitting free slot"
    );

    // Equal-length matches break ties toward the smaller fitting `n_ctx` (preserving larger
    // slots for deeper conversations), and `n <= ckpt_lcp` matches at exact equality.
    let ckpt20 = tokens(20, 1);
    let exact_ckpt_vs_smaller_empty = [
        SlotInfo {
            id: 0,
            n_ctx: 256,
            prompt_tokens: &diverged,
            latest_checkpoint_tokens: &ckpt20,
            checkpoint_lengths: &[20],
            ..SlotInfo::default()
        },
        SlotInfo {
            id: 1,
            n_ctx: 128,
            ..SlotInfo::default()
        },
    ];
    assert_eq!(
        select_unpinned_whole_prefix(
            &exact_ckpt_vs_smaller_empty,
            &tokens(25, 1),
            &[],
            Some(16),
            HEADROOM,
            &no_classes(),
            0,
        ),
        Some(0),
        "checkpoint length equal to ckpt_lcp (20 == 20) matches and beats an empty smaller slot"
    );
    let tie_n_ctx = [
        SlotInfo {
            id: 0,
            n_ctx: 256,
            prompt_tokens: &diverged,
            latest_checkpoint_tokens: &ckpt20,
            checkpoint_lengths: &[20],
            ..SlotInfo::default()
        },
        SlotInfo {
            id: 1,
            n_ctx: 128,
            prompt_tokens: &diverged,
            latest_checkpoint_tokens: &ckpt20,
            checkpoint_lengths: &[20],
            ..SlotInfo::default()
        },
    ];
    assert_eq!(
        select_unpinned_whole_prefix(
            &tie_n_ctx,
            &tokens(25, 1),
            &[],
            Some(16),
            HEADROOM,
            &no_classes(),
            0,
        ),
        Some(1),
        "equal checkpoint matches pick the smaller fitting n_ctx"
    );

    // Strict `max_reuse = prompt.len() - 1` caps BOTH `ckpt_lcp` and `whole_resident`:
    // 1. Against a 40-token prompt (`max_reuse = 39`), a `[20, 40]` checkpointed slot can only
    //    reuse `20`, so a sibling slot holding a `30`-token whole-resident prefix wins (`30 > 20`).
    let resident30 = tokens(30, 1);
    let cap_ckpt_slots = [
        SlotInfo {
            id: 0,
            n_ctx: 256,
            prompt_tokens: &diverged,
            latest_checkpoint_tokens: &checkpointed,
            checkpoint_lengths: &[20, 40],
            ..SlotInfo::default()
        },
        SlotInfo {
            id: 1,
            n_ctx: 256,
            prompt_tokens: &resident30,
            ..SlotInfo::default()
        },
    ];
    assert_eq!(
        select_unpinned_whole_prefix(
            &cap_ckpt_slots,
            &equal_prompt,
            &[],
            Some(16),
            HEADROOM,
            &no_classes(),
            0,
        ),
        Some(1),
        "40-token checkpoint exceeds max_reuse=39 so 30-token whole-resident slot 1 beats 20-token fallback"
    );
    // 2. Against that same 40-token prompt, a 40-token whole-resident slot without checkpoints
    //    cannot reuse all 40 tokens (`0` reusable), so a 20-token checkpointed slot wins.
    let cap_whole_slots = [
        SlotInfo {
            id: 0,
            n_ctx: 256,
            prompt_tokens: &checkpointed,
            ..SlotInfo::default()
        },
        SlotInfo {
            id: 1,
            n_ctx: 256,
            prompt_tokens: &diverged,
            latest_checkpoint_tokens: &ckpt20,
            checkpoint_lengths: &[20],
            ..SlotInfo::default()
        },
    ];
    assert_eq!(
        select_unpinned_whole_prefix(
            &cap_whole_slots,
            &equal_prompt,
            &[],
            Some(16),
            HEADROOM,
            &no_classes(),
            0,
        ),
        Some(1),
        "an identical 40-token whole-resident slot has 0 strict reuse, losing to a 20-token checkpoint"
    );

    // `holds_cached_tokens` counts checkpoint-only slots (e.g. after `cache_dirty` cleared
    // `prompt_tokens` while keeping prefill checkpoints): `free_slots` picks a truly empty slot
    // even when the empty slot was used more recently.
    let ckpt_only_vs_empty = [
        SlotInfo {
            id: 0,
            n_ctx: 256,
            t_last_used: 1,
            latest_checkpoint_tokens: &ckpt20,
            checkpoint_lengths: &[20],
            ..SlotInfo::default()
        },
        SlotInfo {
            id: 1,
            n_ctx: 256,
            t_last_used: 9,
            ..SlotInfo::default()
        },
    ];
    assert_eq!(
        select_unpinned_whole_prefix(
            &ckpt_only_vs_empty,
            &foreign,
            &[],
            Some(16),
            HEADROOM,
            &no_classes(),
            0,
        ),
        Some(1),
        "free_slots must prefer truly empty slot 1 over checkpoint-bearing slot 0"
    );
    Ok(())
}

#[test]
fn select_unpinned_whole_prefix_prefers_matching_image_span_over_mismatched_same_tokens() {
    use crate::serve::vision::ImageSpan;

    let span_a = [ImageSpan {
        start: 5,
        len: 16,
        digest: [0xAA; 32],
    }];
    let span_b = [ImageSpan {
        start: 5,
        len: 16,
        digest: [0xBB; 32],
    }];
    let resident = tokens(30, 1);
    let follow_up = tokens(35, 1);
    let slots = [
        SlotInfo {
            id: 0,
            n_ctx: 256,
            prompt_tokens: &resident,
            image_spans: &span_a,
            latest_checkpoint_tokens: &resident,
            latest_checkpoint_image_spans: &span_a,
            checkpoint_lengths: &[30],
            ..SlotInfo::default()
        },
        SlotInfo {
            id: 1,
            n_ctx: 256,
            prompt_tokens: &resident,
            image_spans: &span_b,
            latest_checkpoint_tokens: &resident,
            latest_checkpoint_image_spans: &span_b,
            checkpoint_lengths: &[30],
            ..SlotInfo::default()
        },
    ];
    assert_eq!(
        select_unpinned_whole_prefix(
            &slots,
            &follow_up,
            &span_b,
            Some(16),
            HEADROOM,
            &no_classes(),
            0,
        ),
        Some(1),
        "must pick slot 1 holding matching Image B instead of slot 0 holding Image A"
    );
}
