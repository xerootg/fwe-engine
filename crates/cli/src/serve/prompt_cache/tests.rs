//! `PromptCache` unit tests: byte accounting, prefix coherence, eviction, and the
//! find-better selection rule the slot's admission path depends on.

use super::*;

fn entry(tokens: &[u32], state_words: usize) -> PromptCacheEntry<usize> {
    PromptCacheEntry::new(
        tokens,
        &[],
        vec![0_u8; state_words * 4].into_boxed_slice(),
        SeqCheckpointRing::new(0),
    )
}

fn cache(limit: PromptCacheLimit) -> PromptCache<usize> {
    PromptCache::new(limit)
}

/// Parks through the cache's save with nowhere to spill evictions to (no disk tier).
fn park(c: &mut PromptCache<usize>, entry: PromptCacheEntry<usize>) -> bool {
    c.save(entry, &mut |_| {})
}

#[test]
fn save_refuses_disabled_empty_and_redundant_entries() {
    let mut c = cache(PromptCacheLimit::Disabled);
    assert!(!c.is_enabled());
    assert!(!park(&mut c, entry(&[1, 2], 4)));

    let mut c = cache(PromptCacheLimit::Unlimited);
    assert!(
        !park(&mut c, entry(&[], 4)),
        "an empty conversation never parks"
    );
    assert!(park(&mut c, entry(&[1, 2, 3], 4)));
    assert!(
        !park(&mut c, entry(&[1, 2], 4)),
        "a parked entry already starting with these tokens skips the save"
    );
    assert!(
        park(&mut c, entry(&[1, 2, 4], 4)),
        "a diverging sibling parks"
    );
    assert_eq!(c.len(), 2);
}

#[test]
fn save_replaces_parked_prefixes_it_extends() {
    let mut c = cache(PromptCacheLimit::Unlimited);
    assert!(park(&mut c, entry(&[1, 2], 4)));
    assert!(park(&mut c, entry(&[1, 2, 3, 4], 4)));
    assert_eq!(c.len(), 1, "the shorter parked prefix is erased");
    assert_eq!(c.total_bytes(), 4 * 4 + 4 * 4);
}

#[test]
fn bounded_cache_skips_an_oversized_entry_without_evicting() {
    let Some(cap) = NonZeroUsize::new(100) else {
        return;
    };
    let mut c = cache(PromptCacheLimit::Bounded(cap));
    assert!(park(&mut c, entry(&[1], 10))); // 40 + 4 = 44 bytes
    assert_eq!(c.len(), 1);
    assert!(
        !park(&mut c, entry(&[2], 100)),
        "an entry larger than the cap is skipped, not evicted into"
    );
    assert_eq!(c.len(), 1, "existing entries survive the oversized skip");
}

#[test]
fn bounded_cache_evicts_oldest_first_until_the_entry_fits() {
    let Some(cap) = NonZeroUsize::new(100) else {
        return;
    };
    let mut c = cache(PromptCacheLimit::Bounded(cap));
    assert!(park(&mut c, entry(&[1], 5))); // 24 bytes
    assert!(park(&mut c, entry(&[2], 5))); // 24 bytes; total 48
    assert!(park(&mut c, entry(&[3], 14))); // 60 bytes; 48 + 60 > 100 -> evict oldest
    assert_eq!(c.len(), 2);
    assert_eq!(
        match c.entries.front() {
            Some(front) => front.tokens(),
            None => return,
        },
        &[2]
    );
    assert!(park(&mut c, entry(&[4], 10))); // 44 bytes; 84 + 44 > 100 -> evict both
    assert_eq!(
        match c.entries.front() {
            Some(front) => front.tokens(),
            None => return,
        },
        &[4],
        "eviction is oldest-first"
    );
}

#[test]
fn evicted_entries_are_handed_to_the_spill_hook_oldest_first() {
    let Some(cap) = NonZeroUsize::new(100) else {
        return;
    };
    let mut c = cache(PromptCacheLimit::Bounded(cap));
    assert!(park(&mut c, entry(&[1], 5)));
    assert!(park(&mut c, entry(&[2], 5)));
    let mut spilled: Vec<Vec<u32>> = Vec::new();
    assert!(c.save(entry(&[3], 14), &mut |evicted| {
        spilled.push(evicted.tokens().to_vec());
    }));
    assert_eq!(
        spilled,
        vec![vec![1]],
        "the oldest entry spilled first, once, to make room"
    );
    assert_eq!(c.len(), 2);
}

#[test]
fn take_removes_the_entry_and_its_bytes() {
    let mut c = cache(PromptCacheLimit::Unlimited);
    assert!(park(&mut c, entry(&[1, 2], 6)));
    let before = c.total_bytes();
    let Some(taken) = c.take(0) else {
        return;
    };
    assert_eq!(taken.tokens(), &[1, 2]);
    assert!(c.entries.is_empty());
    assert_eq!(c.total_bytes(), before.saturating_sub(taken.entry_bytes));
    assert!(c.take(0).is_none(), "a stale index takes nothing");
}

#[test]
fn find_better_requires_a_quarter_of_the_entry_kept() {
    let mut c = cache(PromptCacheLimit::Unlimited);
    // A 100-token entry with checkpoints at 24 and 25 tokens: a diverging prompt matching the
    // 24-token checkpoint keeps 0.24 -> rejected; the 25-token checkpoint keeps 0.25 -> kept.
    let long: Vec<u32> = (0..100).collect();
    let mut ring = SeqCheckpointRing::new(4);
    ring.insert(24, &long[..24], &[], 1, 0, 0);
    ring.insert(25, &long[..25], &[], 1, 0, 0);
    park(
        &mut c,
        PromptCacheEntry::new(&long, &[], vec![0; 4].into_boxed_slice(), ring),
    );
    let prompt: Vec<u32> = long[..24]
        .iter()
        .copied()
        .chain(std::iter::once(999_u32))
        .collect();
    assert_eq!(
        c.find_better_and_best(&prompt, &[], 4096, 0, -1.0).0,
        None,
        "0.24 f_keep is below the guard"
    );
    let prompt: Vec<u32> = long[..25]
        .iter()
        .copied()
        .chain(std::iter::once(999_u32))
        .collect();
    assert_eq!(
        c.find_better_and_best(&prompt, &[], 4096, 0, -1.0).0,
        Some(0)
    );
}

#[test]
fn find_better_skips_entries_larger_than_the_slot_context() {
    let mut c = cache(PromptCacheLimit::Unlimited);
    let long: Vec<u32> = (0..100).collect();
    assert!(park(&mut c, entry(&long, 1)));
    let prompt: Vec<u32> = long
        .iter()
        .copied()
        .chain((100..101).collect::<Vec<u32>>())
        .collect();
    assert_eq!(
        c.find_better_and_best(&prompt, &[], 64, 0, -1.0).0,
        None,
        "a parked entry the slot could never hold is skipped"
    );
}

#[test]
fn find_better_needs_a_strict_prefix_match() {
    let mut c = cache(PromptCacheLimit::Unlimited);
    assert!(park(&mut c, entry(&[1, 2, 3], 1)));
    assert_eq!(
        c.find_better_and_best(&[9, 9, 9, 9], &[], 4096, 0, -1.0).0,
        None
    );
    // A prompt equal to the entry reuses nothing (one token must remain to evaluate).
    assert_eq!(
        c.find_better_and_best(&[1, 2, 3], &[], 4096, 0, -1.0).0,
        None
    );
    assert_eq!(
        c.find_better_and_best(&[1, 2, 3, 9], &[], 4096, 0, -1.0).0,
        Some(0)
    );
}

#[test]
fn find_better_loses_to_a_stronger_slot_state() {
    let mut c = cache(PromptCacheLimit::Unlimited);
    assert!(park(&mut c, entry(&[1, 2, 3, 4], 1)));
    // The slot already reuses 4 tokens whole: the parked 4-token entry is no upgrade.
    assert_eq!(
        c.find_better_and_best(&[1, 2, 3, 4, 9], &[], 4096, 4, 1.0)
            .0,
        None
    );

    // A 10-token parked entry with a 6-token checkpoint offers MORE reusable tokens (`6 > 4`)
    // and passes the quarter-kept floor (`0.6 >= 0.25`), yet its `f_keep` (`0.6`) is below the
    // slot's whole-prefix `f_keep` (`1.0`), so `find_better` must NOT displace the slot.
    let mut partial_cache = cache(PromptCacheLimit::Unlimited);
    let ten: [u32; 10] = [1, 2, 3, 4, 5, 6, 90, 91, 92, 93];
    let mut ring = SeqCheckpointRing::new(4);
    ring.insert(6, &ten[..6], &[], 1, 0, 0);
    assert!(park(
        &mut partial_cache,
        PromptCacheEntry::new(&ten, &[], vec![0; 4].into_boxed_slice(), ring,)
    ));
    assert_eq!(
        partial_cache
            .find_better_and_best(&[1, 2, 3, 4, 5, 6, 9], &[], 4096, 4, 1.0)
            .0,
        None,
        "an entry with lower f_keep (0.6 < 1.0) must not beat the slot even with more reusable tokens"
    );

    // A longer whole-prefix parked entry (`f_keep == 1.0 >= 1.0` and `6 > 4`) does upgrade.
    assert!(park(&mut c, entry(&[1, 2, 3, 4, 5, 6], 1)));
    assert_eq!(
        c.find_better_and_best(&[1, 2, 3, 4, 5, 6, 9], &[], 4096, 4, 1.0)
            .0,
        Some(0)
    );
}

#[test]
fn find_better_scans_oldest_first_and_keeps_older_entry_on_ties() {
    let mut c = cache(PromptCacheLimit::Unlimited);
    assert!(park(&mut c, entry(&[7, 8, 9], 1)));
    assert!(park(&mut c, entry(&[1, 2, 3], 1)));
    // Non-matching older entry at index 0 is skipped so matching entry at index 1 wins.
    assert_eq!(
        c.find_better_and_best(&[1, 2, 3, 9], &[], 4096, 0, -1.0).0,
        Some(1)
    );

    // When two diverging entries tie on both `reusable` (`3`) and `f_keep` (`0.75`), strict
    // `reusable > best_reusable` keeps the first (older) entry at index 0.
    let mut tie_cache = cache(PromptCacheLimit::Unlimited);
    for tail in [70_u32, 80_u32] {
        let mut ring = SeqCheckpointRing::new(4);
        ring.insert(3, &[1, 2, 3], &[], 1, 0, 0);
        assert!(park(
            &mut tie_cache,
            PromptCacheEntry::new(&[1, 2, 3, tail], &[], vec![0; 4].into_boxed_slice(), ring,)
        ));
    }
    assert_eq!(tie_cache.len(), 2);
    assert_eq!(
        tie_cache
            .find_better_and_best(&[1, 2, 3, 9], &[], 4096, 0, -1.0)
            .0,
        Some(0)
    );
}

#[test]
fn a_one_entry_cap_swaps_two_conversations_cleanly() {
    // 1-slot server shape: taking the winner before saving the outgoing conversation means
    // the outgoing state fits the cap the winner just freed.
    let Some(cap) = NonZeroUsize::new(entry(&[1, 2], 8).entry_bytes) else {
        return;
    };
    let mut c = cache(PromptCacheLimit::Bounded(cap));
    let conversation_a = entry(&[1, 2], 8);
    assert!(
        park(&mut c, entry(&[5, 6], 8)),
        "conversation B parks first"
    );
    // Slot holds A; B's turn displaces it: take B's entry, then save A.
    let Some(taken) = c.take(0) else {
        return;
    };
    assert!(park(&mut c, conversation_a), "A parks in the freed budget");
    assert_eq!(c.len(), 1);
    assert_eq!(
        match c.entries.front() {
            Some(front) => front.tokens(),
            None => return,
        },
        &[1, 2]
    );
    let _ = taken;
}

#[test]
fn checkpoints_ride_along_and_match_partial_prompts() {
    let mut ring = SeqCheckpointRing::new(4);
    ring.insert(2, &[1, 2], &[], 1, 0, 0);
    let mut c = cache(PromptCacheLimit::Unlimited);
    park(
        &mut c,
        PromptCacheEntry::new(&[1, 2, 3, 4], &[], vec![0; 8].into_boxed_slice(), ring),
    );
    // The whole entry matches only up to token 3 (one must remain); the checkpoint at 2
    // matches the diverging prompt instead.
    let prompt = [1_u32, 2, 9];
    assert_eq!(
        c.find_better_and_best(&prompt, &[], 4096, 0, -1.0).0,
        Some(0)
    );
}

#[test]
fn can_fit_and_slot_prefix_score_enforce_exact_boundaries() {
    let e = entry(&[1, 2], 8); // 32 + 8 = 40 bytes
    let Some(exact_cap) = NonZeroUsize::new(e.entry_bytes) else {
        return;
    };
    let Some(one_below) = NonZeroUsize::new(e.entry_bytes - 1) else {
        return;
    };
    assert!(!cache(PromptCacheLimit::Disabled).can_fit(e.entry_bytes));
    assert!(cache(PromptCacheLimit::Unlimited).can_fit(usize::MAX));
    assert!(
        cache(PromptCacheLimit::Bounded(exact_cap)).can_fit(e.entry_bytes),
        "exact cap fits"
    );
    assert!(
        !cache(PromptCacheLimit::Bounded(one_below)).can_fit(e.entry_bytes),
        "one byte above cap does not fit"
    );

    assert_eq!(
        slot_prefix_score(false, &[1, 2, 3], &[], Some(2), &[1, 2, 3, 4], &[]),
        (0, -1.0)
    );
    assert_eq!(
        slot_prefix_score(true, &[], &[], None, &[1, 2], &[]),
        (0, -1.0)
    );
    assert_eq!(
        slot_prefix_score(true, &[1, 2, 3], &[], Some(2), &[1, 2, 3, 4], &[]),
        (3, 1.0)
    );
    // Equal-length prompt cannot reuse the whole resident state; falls back to checkpoint or 0.
    assert_eq!(
        slot_prefix_score(true, &[1, 2, 3, 4], &[], Some(2), &[1, 2, 3, 4], &[]),
        (2, 0.5)
    );
    assert_eq!(
        slot_prefix_score(true, &[1, 2, 3, 4], &[], None, &[1, 2, 3, 4], &[]),
        (0, 0.0)
    );

    // Mismatched image spans cap resident reuse at the pre-image checkpoint (or 0 without one)
    // even when raw token IDs match across the whole resident sequence.
    let img_tokens = [1, 2, 154_854, 154_854, 154_854, 154_854, 7, 8];
    let img_prompt = [1, 2, 154_854, 154_854, 154_854, 154_854, 7, 8, 9];
    let span_a = [crate::serve::vision::ImageSpan {
        start: 2,
        len: 4,
        digest: [0x11; 32],
    }];
    let span_b = [crate::serve::vision::ImageSpan {
        start: 2,
        len: 4,
        digest: [0x22; 32],
    }];
    assert_eq!(
        slot_prefix_score(true, &img_tokens, &span_a, Some(2), &img_prompt, &span_a),
        (8, 1.0)
    );
    assert_eq!(
        slot_prefix_score(true, &img_tokens, &span_a, Some(2), &img_prompt, &span_b),
        (2, 0.25)
    );
    assert_eq!(
        slot_prefix_score(true, &img_tokens, &span_a, None, &img_prompt, &span_b),
        (0, 0.0)
    );
}

#[test]
fn claim_best_two_tier_competes_disk_against_the_ram_winner()
-> Result<(), Box<dyn std::error::Error>> {
    use crate::serve::prompt_cache_disk::{
        DiskCacheConfig, DiskCacheSettings, DiskSpillPayload, PromptCacheDisk,
    };

    let dir = tempfile::tempdir()?;
    let disk = PromptCacheDisk::open(DiskCacheConfig {
        settings: DiskCacheSettings {
            dir: dir.path().to_path_buf(),
            limit_bytes: 0,
            min_free_pct: 0.0,
            queue_max: 0,
            stream_min_bytes: 0,
        },
        key: "two-tier-key".to_owned(),
    })?
    .ok_or("locked")?;

    // 1. RAM holds a 6-token match (`f_keep = 1.0`), Disk holds a 4-token match (`f_keep = 1.0`),
    //    slot score is `(0, -1.0)`: Disk must compete against RAM's `(6, 1.0)` winner (NOT the
    //    slot's `(0, -1.0)`), so RAM wins and Disk's 4-token entry stays untouched on disk.
    let mut ram = cache(PromptCacheLimit::Unlimited);
    assert!(park(&mut ram, entry(&[1, 2, 3, 4, 5, 6], 4)));
    disk.spill(DiskSpillPayload {
        tokens: Box::from([1_u32, 2, 3, 4]),
        image_spans: Box::from([]),
        state_bytes: Box::from([0xAA_u8; 16]),
        checkpoints: Box::from([]),
    });
    disk.drain();

    let choice = claim_best_two_tier(
        &mut ram,
        Some(&disk),
        PromptKey::new(&[1, 2, 3, 4, 5, 6, 7], &[]),
        4096,
        4,
        0,
        -1.0,
    )
    .ok_or("expected RAM winner")?;
    assert!(
        matches!(choice, TwoTierChoice::Ram(_)),
        "stronger RAM entry must beat weaker disk entry"
    );
    assert_eq!(choice.tokens(), &[1, 2, 3, 4, 5, 6]);
    assert_eq!(ram.len(), 0, "winning RAM entry taken");
    assert_eq!(
        disk.len(),
        1,
        "losing disk entry must stay cached untouched"
    );

    // 2. Conversely, when Disk holds an 8-token match and RAM holds a 5-token match, Disk
    //    wins and leaves RAM's 5-token entry cached.
    assert!(park(&mut ram, entry(&[1, 2, 3, 4, 5], 4)));
    disk.spill(DiskSpillPayload {
        tokens: Box::from([1_u32, 2, 3, 4, 5, 6, 7, 8]),
        image_spans: Box::from([]),
        state_bytes: Box::from([0xBB_u8; 16]),
        checkpoints: Box::from([]),
    });
    disk.drain();
    assert_eq!(
        disk.len(),
        1,
        "longer disk entry erased its shorter 4-token prefix on publish"
    );

    let disk_choice = claim_best_two_tier(
        &mut ram,
        Some(&disk),
        PromptKey::new(&[1, 2, 3, 4, 5, 6, 7, 8, 9], &[]),
        4096,
        4,
        0,
        -1.0,
    )
    .ok_or("expected disk winner")?;
    assert!(
        matches!(disk_choice, TwoTierChoice::Disk(_)),
        "stronger disk entry must beat weaker RAM entry"
    );
    assert_eq!(disk_choice.tokens(), &[1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(ram.len(), 1, "RAM runner-up stays cached when disk wins");
    assert_eq!(disk.len(), 0, "winning disk entry claimed");
    Ok(())
}

#[test]
fn prompt_cache_isolates_distinct_same_token_image_spans() {
    let span_a = [ImageSpan {
        start: 2,
        len: 4,
        digest: [0xAA; 32],
    }];
    let span_b = [ImageSpan {
        start: 2,
        len: 4,
        digest: [0xBB; 32],
    }];
    let tokens = [1_u32, 2, 99, 99, 99, 99, 7, 8];
    let mut ring_a = SeqCheckpointRing::new(4);
    ring_a.insert(2, &tokens[..2], &span_a, 1, 0, 0);
    let mut c = cache(PromptCacheLimit::Unlimited);
    assert!(park(
        &mut c,
        PromptCacheEntry::new(&tokens, &span_a, vec![0; 16].into_boxed_slice(), ring_a)
    ));
    // Parking same tokens with Image B must NOT be rejected as already covered, and must NOT
    // erase Image A!
    assert!(park(
        &mut c,
        PromptCacheEntry::new(
            &tokens,
            &span_b,
            vec![1; 16].into_boxed_slice(),
            SeqCheckpointRing::new(0),
        )
    ));
    assert_eq!(c.len(), 2);
    // Prompt continuing Image B picks entry 1 (Image B), NOT entry 0 (Image A).
    let prompt = [1_u32, 2, 99, 99, 99, 99, 7, 8, 9];
    assert_eq!(
        c.find_better_and_best(&prompt, &span_b, 4096, 0, -1.0).0,
        Some(1)
    );
    assert_eq!(
        c.find_better_and_best(&prompt, &span_a, 4096, 0, -1.0).0,
        Some(0)
    );
}
