//! Unit tests for the [`SeqCheckpointRing`]: spacing compaction, task and oldest-entry
//! preservation, eviction, strict prompt lookup, and truncation.

use super::SeqCheckpointRing;

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn tokens(count: usize) -> Vec<u32> {
    (0..count).map(|i| i as u32).collect()
}

fn insert_at(ring: &mut SeqCheckpointRing<()>, n: usize, task_id: u64, min_step: usize) {
    ring.insert(n, &tokens(n), task_id, min_step, ());
}

#[test]
fn insert_ignores_disabled_empty_or_mismatched_boundaries() {
    let mut disabled = SeqCheckpointRing::<()>::new(0);
    insert_at(&mut disabled, 8, 1, 0);
    assert!(disabled.is_empty());

    let mut ring = SeqCheckpointRing::<()>::new(4);
    ring.insert(0, &[], 1, 0, ());
    assert!(ring.is_empty(), "a zero-token boundary never captures");
    ring.insert(4, &tokens(3), 1, 0, ());
    assert!(
        ring.is_empty(),
        "a token slice shorter than its count never captures"
    );
}

#[test]
fn ring_evicts_oldest_at_capacity_and_keeps_ascending_order() -> TestResult {
    let mut ring = SeqCheckpointRing::<()>::new(3);
    for n in [8usize, 4, 16] {
        insert_at(&mut ring, n, 1, 0);
    }
    assert_eq!(ring.lengths(), &[4, 8, 16]);
    insert_at(&mut ring, 12, 1, 0);
    // 4 is evicted (oldest), 12 lands between 8 and 16.
    assert_eq!(ring.lengths(), &[8, 12, 16]);
    assert_eq!(
        ring.best_for_prompt(&tokens(13)).map(|e| e.token_count()),
        Some(12),
        "the newest strict prefix wins"
    );
    Ok(())
}

#[test]
fn same_task_entries_survive_spacing_compaction_but_strangers_compact() -> TestResult {
    // Same-task entries closer than `min_step` are all kept.
    let mut ring = SeqCheckpointRing::<()>::new(8);
    for n in [8usize, 12, 16, 20] {
        insert_at(&mut ring, n, 7, 8);
    }
    assert_eq!(ring.lengths(), &[8, 12, 16, 20]);

    // A different task's checkpoint compacts the crowded strangers below it to `min_step`
    // spacing: walking newest to oldest with `next` starting at the incoming count, 12 keeps
    // (12 + 8 <= 100), 10 drops (crowded under 12), 8 keeps (oldest).
    let mut ring = SeqCheckpointRing::<()>::new(8);
    for n in [8usize, 10, 12] {
        insert_at(&mut ring, n, 1, 8);
    }
    insert_at(&mut ring, 100, 2, 8);
    assert_eq!(ring.lengths(), &[8, 12, 100]);
    Ok(())
}

#[test]
fn oldest_entry_is_never_compacted_away() -> TestResult {
    let mut ring = SeqCheckpointRing::<()>::new(8);
    for n in [20usize, 22, 24] {
        insert_at(&mut ring, n, 1, 8);
    }
    insert_at(&mut ring, 100, 2, 8);
    // 22 is crowded (22 + 8 > 24 and not at least `min_step` below the kept 24) and drops;
    // 20 would drop too by spacing alone but survives as the oldest entry.
    assert_eq!(ring.lengths(), &[20, 24, 100]);
    Ok(())
}

#[test]
fn lookup_reuses_earlier_checkpoint_when_prompt_equals_the_newest() -> TestResult {
    let mut ring = SeqCheckpointRing::<()>::new(4);
    for n in [4usize, 10] {
        insert_at(&mut ring, n, 1, 0);
    }
    // A prompt equal to the newest checkpoint's tokens cannot reuse all of its tokens: at
    // least one prompt token must remain to evaluate. The earlier checkpoint is reused.
    let prompt = tokens(10);
    assert_eq!(
        ring.best_for_prompt(&prompt).map(|e| e.token_count()),
        Some(4)
    );
    // A prompt one token past it reuses the newest.
    assert_eq!(
        ring.best_for_prompt(&tokens(11)).map(|e| e.token_count()),
        Some(10)
    );
    // A prompt that only shares a shorter prefix falls back below it.
    let mut diverged = tokens(10);
    diverged[3] = 99;
    assert_eq!(
        ring.best_for_prompt(&diverged).map(|e| e.token_count()),
        None
    );
    Ok(())
}

#[test]
fn truncate_to_keeps_n_past_for_a_second_branch() -> TestResult {
    let mut ring = SeqCheckpointRing::<()>::new(4);
    for n in [4usize, 10, 20] {
        insert_at(&mut ring, n, 1, 0);
    }
    ring.truncate_to(10);
    assert_eq!(ring.lengths(), &[4, 10]);
    // The checkpoint at exactly `n_past` still matches a prompt continuing from it.
    let mut branch = tokens(10);
    branch.push(77);
    assert_eq!(
        ring.best_for_prompt(&branch).map(|e| e.token_count()),
        Some(10)
    );
    ring.truncate_to(3);
    assert!(ring.is_empty());
    ring.clear();
    assert!(ring.is_empty() && ring.newest_tokens().is_empty());
    Ok(())
}

#[test]
fn should_capture_intermediate_honors_min_step_and_first_capture() -> TestResult {
    let mut ring = SeqCheckpointRing::<()>::new(4);
    assert!(
        !ring.should_capture_intermediate(0, 8),
        "no tokens, no capture"
    );
    assert!(
        ring.should_capture_intermediate(32, 8),
        "first capture always"
    );
    insert_at(&mut ring, 32, 1, 8);
    assert!(!ring.should_capture_intermediate(33, 8));
    assert!(ring.should_capture_intermediate(40, 8));
    let disabled = SeqCheckpointRing::<()>::new(0);
    assert!(!disabled.should_capture_intermediate(64, 8));
    Ok(())
}
