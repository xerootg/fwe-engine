//! The bank replayed over a synthetic routing trace makes the fork's decisions, slot for slot.
//!
//! `data/synthetic.trace` comes from `tools/bank-ref/make_synthetic_trace.py`; `bank-replay.gold`
//! from `tools/bank-ref/make_golds.sh`, which replays the trace through the fork's own planner
//! (`moe_cache_lru`, cut from the pinned fork). Equal digests mean every hit count and every
//! fill's expert and slot agree.

use std::num::NonZeroU32;

use fwe_core::expert_bank::{
    BankError, BankGeometry, BankGroupLayout, EvictionPolicy, ExpertBank, Routing, RoutingKind,
};
use fwe_formats::routing_trace::{
    Consumer, ReplayError, TraceDamage, TraceLimits, TraceReader, replay, replay_as,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

const TRACE: &[u8] = include_bytes!("data/synthetic.trace");
const GOLD: &str = include_str!("data/bank-replay.gold");
const LIMITS: TraceLimits = TraceLimits {
    n_layer: 6,
    n_expert: 16,
    max_ids: 20_000,
};

fn geometry(bank_mib: u64) -> Result<BankGeometry, BankError> {
    let layouts = vec![
        BankGroupLayout::new(vec![0, 1, 2, 3], 65_536, 65_536)?,
        BankGroupLayout::new(vec![4], 131_072, 131_072)?,
        BankGroupLayout::new(vec![5], 196_608, 196_608)?,
    ];
    BankGeometry::plan(bank_mib << 20, 4096, Routing::new(6, 16, 4)?, layouts)
}

fn slots(g: &BankGeometry) -> Vec<u32> {
    g.groups().iter().map(|g| g.n_slots()).collect()
}

fn policy(s: &str) -> Result<EvictionPolicy, Box<dyn std::error::Error>> {
    Ok(match s.split_once(':') {
        Some(("lfu", h)) => EvictionPolicy::Lfu {
            half_life: h.parse::<NonZeroU32>()?,
        },
        Some(("lru", c)) => EvictionPolicy::Lru {
            second_chance: c.parse()?,
        },
        _ => return Err(format!("bad policy {s}").into()),
    })
}

#[test]
fn a_trace_the_recorded_kinds_refuse_replays_for_a_consumer_that_applies_its_plan_first()
-> TestResult {
    // The banks the fork's own planner refuses (`fails` in the gold). A consumer that applies
    // its plan before it plans again protects nothing, so its plans are never refused: every
    // record of the trace replays to the end.
    let mut refused_banks = 0;
    for line in GOLD.lines().filter(|l| !l.starts_with('#')) {
        let f: Vec<&str> = line.split_whitespace().collect();
        if f[2] != "fails" {
            continue;
        }
        refused_banks += 1;
        let (policy, mib) = (policy(f[0])?, f[1].parse::<u64>()?);
        let geometry = geometry(mib)?;
        let records = TraceReader::new(TRACE, LIMITS).count();
        let mut bank = ExpertBank::new(&geometry, policy);
        let mut reader = TraceReader::new(TRACE, LIMITS);
        // The premise, asserted here and not taken from the gold table: the recorded kinds
        // do refuse this bank.
        assert!(
            replay(
                &mut TraceReader::new(TRACE, LIMITS),
                &mut ExpertBank::new(&geometry, policy)
            )
            .is_err()
        );
        let report = replay_as(&mut reader, &mut bank, Consumer::Synchronous)?;
        assert_eq!(report.records.iter().sum::<u64>(), records as u64);
        assert!(report.decode_fills > 0);
        assert!(bank.evicted() > 0);
    }
    assert!(refused_banks > 0);
    Ok(())
}

#[test]
fn replay_matches_the_fork_planner() -> TestResult {
    let mut cases = 0;
    for line in GOLD.lines().filter(|l| !l.starts_with('#')) {
        let f: Vec<&str> = line.split_whitespace().collect();
        let (policy, mib) = (policy(f[0])?, f[1].parse::<u64>()?);
        let geometry = geometry(mib)?;
        let mut bank = ExpertBank::new(&geometry, policy);
        let mut reader = TraceReader::new(TRACE, LIMITS);
        let result = replay(&mut reader, &mut bank);
        if f[2] == "fails" {
            assert_eq!(slots(&geometry), [34, 7, 7]);
            let (record, layer) = (f[3].parse()?, f[4].parse()?);
            assert_eq!(
                result.err(),
                Some(ReplayError {
                    record,
                    source: BankError::NoEvictableSlot { layer }
                })
            );
        } else {
            assert_eq!(slots(&geometry), [41, 9, 9]);
            let r = result?;
            let got = format!(
                "{} {} {} {} {} {:016x}",
                r.decode_selected,
                r.decode_hits,
                r.decode_fills,
                r.prompt_selected,
                r.prompt_hits,
                r.digest
            );
            assert_eq!(got, f[2..].join(" "), "{line}");
            assert_eq!(r.records, [1304, 188, 12, 8]);
            // The cut header is skipped; the cut payload's count happens to swallow the next
            // record's header as two plausible ids and is read as one record, the ambiguity the
            // reader documents (the fork's harness reads the same).
            assert_eq!(
                reader.damage(),
                TraceDamage {
                    gaps: 1,
                    gap_bytes: 8,
                    trailing_bytes: 8
                }
            );
        }
        cases += 1;
    }
    assert_eq!(cases, 4);
    Ok(())
}

fn record(layer: i32, kind: i32, ids: &[i32]) -> Vec<u8> {
    let n = i32::try_from(ids.len()).unwrap_or(i32::MAX);
    [layer, n, kind]
        .iter()
        .chain(ids)
        .flat_map(|v| v.to_le_bytes())
        .collect()
}

fn read_all(data: &[u8]) -> (Vec<(u32, RoutingKind, Vec<u32>)>, TraceDamage) {
    let mut reader = TraceReader::new(data, LIMITS);
    let records = reader
        .by_ref()
        .map(|r| (r.layer, r.kind, r.ids().collect()))
        .collect();
    (records, reader.damage())
}

#[test]
fn a_whole_trace_reads_back_record_for_record() {
    let mut data = record(3, 0, &[1, 2, 3, 4]);
    data.extend(record(5, 1, &[0; 8]));
    data.extend(record(0, 2, &[15, 15]));
    data.extend(record(1, 3, &[7]));
    data.extend(record(2, 3, &[]));
    let (records, damage) = read_all(&data);
    assert_eq!(
        records,
        [
            (3, RoutingKind::Decode, vec![1, 2, 3, 4]),
            (5, RoutingKind::DecodeColumns, vec![0; 8]),
            (0, RoutingKind::PromptBank, vec![15, 15]),
            (1, RoutingKind::PromptStaged, vec![7]),
            (2, RoutingKind::PromptStaged, vec![]),
        ]
    );
    assert_eq!(
        damage,
        TraceDamage {
            gaps: 0,
            gap_bytes: 0,
            trailing_bytes: 0
        }
    );
}

#[test]
fn a_record_cut_by_a_restart_is_skipped_and_the_next_one_read() {
    // A payload cut short: its count says two ids but only one follows, then the next record's header follows at once.
    // The next header's fields would pass as ids, but what follows them is no header, so the
    // torn record is rejected and the reader resynchronises on the next whole record.
    let mut data = record(2, 0, &[1, 2, 3, 4]);
    data.extend(&record(2, 0, &[9, 9])[..12 + 4]);
    data.extend(record(4, 0, &[5, 6, 7, 8]));
    data.extend(&[0, 0, 0]);
    let (records, damage) = read_all(&data);
    assert_eq!(
        records,
        [
            (2, RoutingKind::Decode, vec![1, 2, 3, 4]),
            (4, RoutingKind::Decode, vec![5, 6, 7, 8]),
        ]
    );
    assert_eq!(
        damage,
        TraceDamage {
            gaps: 1,
            gap_bytes: 16,
            trailing_bytes: 3
        }
    );
}

#[test]
fn ids_and_headers_out_of_range_are_not_records() {
    for bad in [
        record(6, 0, &[1]),  // layer beyond n_layer
        record(0, 4, &[1]),  // unknown kind
        record(0, 0, &[16]), // expert beyond n_expert
        record(0, 0, &[-1]), // negative id
        record(-1, 0, &[1]), // negative layer
        record(0, 0, &[]),   // no ids
    ] {
        let (records, damage) = read_all(&bad);
        assert!(records.is_empty());
        assert_eq!(damage.gaps, 1);
    }
}

#[test]
fn replay_handles_all_uncached_and_mixed_uncached_groups() -> TestResult {
    let lru = EvictionPolicy::Lru { second_chance: 0 };

    // Reference full-cached totals from `geometry(6)` (`[41, 9, 9]` slots).
    let cached_geom = geometry(6)?;
    let mut cached_bank = ExpertBank::new(&cached_geom, lru);
    let mut cached_reader = TraceReader::new(TRACE, LIMITS);
    let cached_report = replay(&mut cached_reader, &mut cached_bank)?;

    // Zero-budget bank: all three groups get 0 slots, zero hits, zero fills, and identical
    // distinct `decode_selected` / `prompt_selected` totals across every record.
    let zero_geom = geometry(0)?;
    assert_eq!(slots(&zero_geom), [0, 0, 0]);
    let mut zero_bank = ExpertBank::new(&zero_geom, lru);
    let mut zero_reader = TraceReader::new(TRACE, LIMITS);
    let zero_report = replay(&mut zero_reader, &mut zero_bank)?;
    assert_eq!(zero_report.records, cached_report.records);
    assert_eq!(zero_report.decode_selected, cached_report.decode_selected);
    assert_eq!(zero_report.prompt_selected, cached_report.prompt_selected);
    assert_eq!(zero_report.decode_hits, 0);
    assert_eq!(zero_report.decode_fills, 0);
    assert_eq!(zero_report.prompt_hits, 0);

    // Mixed 3 MiB budget with `n_used = 8`: group 0 caches 20 slots (`>= 16`, holding full-layer
    // `DecodeColumns` records), while groups 1 and 2 would fit only 4 slots (`< 8`) -> `[20, 0, 0]`.
    let mixed_layouts = vec![
        BankGroupLayout::new(vec![0, 1, 2, 3], 65_536, 65_536)?,
        BankGroupLayout::new(vec![4], 131_072, 131_072)?,
        BankGroupLayout::new(vec![5], 196_608, 196_608)?,
    ];
    let mixed_geom = BankGeometry::plan(3 << 20, 4096, Routing::new(6, 16, 8)?, mixed_layouts)?;
    assert_eq!(slots(&mixed_geom), [20, 0, 0]);
    let mut mixed_bank = ExpertBank::new(&mixed_geom, lru);
    let mut mixed_reader = TraceReader::new(TRACE, LIMITS);
    let mixed_report = replay(&mut mixed_reader, &mut mixed_bank)?;
    assert_eq!(mixed_report.records, cached_report.records);
    assert_eq!(mixed_report.decode_selected, cached_report.decode_selected);
    assert_eq!(mixed_report.prompt_selected, cached_report.prompt_selected);
    assert!(mixed_report.decode_hits > 0 && mixed_report.decode_hits < cached_report.decode_hits);
    assert!(mixed_report.decode_fills > 0);
    Ok(())
}
