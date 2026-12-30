//! A read error is an error, never a stale slot. A truncated file, a record past the end of a
//! file that shrank, a directory where the store should be, and a read that fails behind the
//! record source: each comes back as an error, leaves its expert not resident and its slot
//! free, and a later fill of the same lookup lands the right bytes.

mod common;

use std::io::ErrorKind;
use std::num::{NonZeroU32, NonZeroUsize};
use std::path::Path;
use std::sync::{Mutex, PoisonError};

use common::{
    LayerSpec, PackedStore, RECORD_4K_ROWS, RECORD_8K_ROWS, TestResult, bank, modes, pack,
    record_equals_file,
};
use fwe_core::expert_bank::{EvictionPolicy, Routing, RoutingKind};
use fwe_expert_store::aligned::{AlignedBytes, page_size};
use fwe_expert_store::bank::{Filled, Lookup, Miss, StoreBank};
use fwe_expert_store::error::Error;
use fwe_expert_store::file::{IoMode, RecordSource, StoreFile};
use fwe_expert_store::region::MemoryLock;
use fwe_formats::expert_store::{ExpertStore, STORE_ALIGN, StoreError};

/// Two layers of thirteen experts: records of 4096 and of 8192 bytes.
fn small(dir: &Path) -> Result<PackedStore, Box<dyn std::error::Error>> {
    pack(
        dir,
        &[
            LayerSpec {
                layer: 0,
                rows: RECORD_4K_ROWS,
            },
            LayerSpec {
                layer: 1,
                rows: RECORD_8K_ROWS,
            },
        ],
        13,
    )
}

/// The store file, refusing the reads of some records after writing half a record into the
/// slot, as a read that fails on the way can.
struct Refusing<'a> {
    file: &'a StoreFile,
    refuse: Mutex<Vec<(u32, u32)>>,
}

impl RecordSource for Refusing<'_> {
    fn read_record(&self, layer: u32, expert: u32, dst: &mut [u8]) -> Result<(), Error> {
        let refused = self
            .refuse
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .contains(&(layer, expert));
        if refused {
            let half = dst.len() / 2;
            dst[..half].fill(0xEE);
            return Err(Error::Io(std::io::Error::other("an injected read failure")));
        }
        self.file.read_record(layer, expert, dst)
    }
}

#[test]
fn a_truncated_store_is_refused_when_opened() -> TestResult {
    let dir = tempfile::tempdir()?;
    let store = small(dir.path())?;
    let whole = std::fs::read(&store.path)?;
    let page = usize::try_from(STORE_ALIGN)?;
    let short = dir.path().join("short.k3xs");
    std::fs::write(&short, &whole[..whole.len() - page])?;
    for mode in modes(&store.path)? {
        let refused = StoreFile::open(&short, mode);
        assert!(
            matches!(&refused, Err(Error::Store(StoreError::BadHeader(_)))),
            "{mode:?}: {refused:?}"
        );
    }
    Ok(())
}

#[test]
fn a_directory_where_the_store_should_be_is_an_error() -> TestResult {
    let dir = tempfile::tempdir()?;
    let as_directory = dir.path().join("store.k3xs");
    std::fs::create_dir(&as_directory)?;
    for mode in [IoMode::Buffered, IoMode::Direct] {
        let refused = StoreFile::open(&as_directory, mode);
        match &refused {
            Err(Error::Io(err)) => assert_eq!(err.kind(), ErrorKind::IsADirectory, "{mode:?}"),
            other => {
                return Err(format!("{mode:?}: a directory opened as a store: {other:?}").into());
            }
        }
    }
    Ok(())
}

#[test]
fn a_record_past_the_end_of_the_file_is_an_error_and_never_lands() -> TestResult {
    let dir = tempfile::tempdir()?;
    let store = small(dir.path())?;
    let layout = &store.layout;
    let reference = ExpertStore::open(&store.path)?;
    let whole = std::fs::read(&store.path)?;
    let last = store.n_expert - 1;
    let record = usize::try_from(layout.record(1, last)?.bytes())?;
    let page = page_size()?;
    let mut scratch = Vec::new();

    for mode in modes(&store.path)? {
        let file = StoreFile::open(&store.path, mode)?;
        let mut store_bank = bank(
            layout,
            layout.total_bytes() * 2,
            4,
            EvictionPolicy::Lru { second_chance: 0 },
        )?;
        let mut lookup = Lookup::with_capacity(store.n_expert);

        // The file loses its last record after the store was opened and validated.
        let len = std::fs::metadata(&store.path)?.len();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&store.path)?
            .set_len(len - u64::try_from(record)?)?;

        // Straight from the file: a short read, never a partial record.
        let mut got = AlignedBytes::zeroed(record, page.bytes())?;
        got.fill(0xA5);
        let refused = file.read_record(1, last, &mut got);
        match &refused {
            Err(Error::ShortRead { expected, got }) => {
                assert_eq!((*expected, *got), (record, 0), "{mode:?}");
            }
            Err(Error::Io(_)) => {}
            other => {
                return Err(format!("{mode:?}: a record past the end read back: {other:?}").into());
            }
        }
        // An expert the store never held is refused before anything is read.
        assert!(matches!(
            file.read_record(1, store.n_expert, &mut got),
            Err(Error::Store(StoreError::BadRequest {
                layer: 1,
                expert: 13
            }))
        ));

        // Through the bank: the fill fails, the expert is not resident and its slot is free.
        store_bank.lookup(&mut lookup, 1, RoutingKind::Decode, &[last])?;
        let [miss] = lookup.misses() else {
            return Err("the last expert is a miss in a cold bank".into());
        };
        miss.slot.ok_or("a decode miss lands in a slot")?;
        let refused = store_bank.fill(&file, &lookup);
        match &refused {
            Err(Error::Read {
                layer: 1,
                expert,
                source,
            }) => {
                assert_eq!(*expert, last);
                assert!(
                    matches!(source.as_ref(), Error::ShortRead { .. } | Error::Io(_)),
                    "{mode:?}: {source}"
                );
            }
            other => {
                return Err(format!(
                    "{mode:?}: the fill past the end did not fail as a read: {other:?}"
                )
                .into());
            }
        }
        assert_eq!(
            store_bank.record(1, last)?,
            None,
            "{mode:?}: the record must not be resident"
        );
        assert_eq!(
            store_bank.expert_bank().assigned_slot(1, last)?,
            None,
            "{mode:?}: the failed read must leave its slot free"
        );

        // The file is whole again: the expert is a miss again, and now it lands.
        std::fs::write(&store.path, &whole)?;
        store_bank.lookup(&mut lookup, 1, RoutingKind::Decode, &[last])?;
        assert!(
            lookup.resident().is_empty(),
            "{mode:?}: a record whose read failed is not a hit"
        );
        let again = miss_slot(&lookup, last)?;
        assert_eq!(
            lookup.misses(),
            &[Miss {
                expert: last,
                slot: Some(again),
                offset: layout.record(1, last)?.offset(),
            }]
        );
        store_bank.fill(&file, &lookup)?;
        assert!(
            record_equals_file(&store_bank, &reference, 1, last, &mut scratch)?,
            "{mode:?}: the refilled slot holds other bytes"
        );
    }
    Ok(())
}

/// The slot a lookup's single miss lands in.
fn miss_slot(lookup: &Lookup, expert: u32) -> Result<u32, Box<dyn std::error::Error>> {
    lookup
        .misses()
        .iter()
        .find(|miss| miss.expert == expert)
        .and_then(|miss| miss.slot)
        .ok_or_else(|| format!("expert {expert} is not a slotted miss").into())
}

#[test]
fn an_injected_read_failure_leaves_the_slot_unfilled_and_a_later_fill_lands_the_record()
-> TestResult {
    let dir = tempfile::tempdir()?;
    let store = small(dir.path())?;
    let layout = &store.layout;
    let reference = ExpertStore::open(&store.path)?;
    let mut scratch = Vec::new();
    let ids = [1, 5, 9, 3];

    for mode in modes(&store.path)? {
        let file = StoreFile::open(&store.path, mode)?;
        let refusing = Refusing {
            file: &file,
            refuse: Mutex::new(vec![(0, 5), (0, 9)]),
        };
        let mut store_bank = bank(
            layout,
            layout.total_bytes() * 2,
            4,
            EvictionPolicy::Lfu {
                half_life: NonZeroU32::MIN.saturating_add(63),
            },
        )?;
        let mut lookup = Lookup::with_capacity(store.n_expert);
        store_bank.lookup(&mut lookup, 0, RoutingKind::Decode, &ids)?;
        let slots: Vec<(u32, u32)> = lookup
            .misses()
            .iter()
            .filter_map(|miss| miss.slot.map(|slot| (miss.expert, slot)))
            .collect();
        assert_eq!(slots.len(), 4);

        let refused = store_bank
            .fill(&refusing, &lookup)
            .err()
            .ok_or("a fill with refused reads succeeded")?;
        match &refused {
            Error::Read {
                layer: 0,
                expert: 5,
                source,
            } => assert!(
                matches!(source.as_ref(), Error::Io(err) if err.kind() == ErrorKind::Other),
                "{mode:?}: {source}"
            ),
            other => return Err(format!("{mode:?}: {other:?}").into()),
        }
        // The lowest refused read is the one named: experts rise with the reads, 5 before 9.
        // The two refused records are not resident and their slots are free; the two others
        // landed the file's bytes.
        for (expert, landed) in [(1u32, true), (5, false), (9, false), (3, true)] {
            assert_eq!(
                store_bank.record(0, expert)?.is_some(),
                landed,
                "{mode:?}: expert {expert}"
            );
            assert_eq!(
                store_bank.expert_bank().assigned_slot(0, expert)?.is_some(),
                landed,
                "{mode:?}: expert {expert}"
            );
            if landed {
                assert!(record_equals_file(
                    &store_bank,
                    &reference,
                    0,
                    expert,
                    &mut scratch
                )?);
            }
        }

        // The next lookup says the same: two hits, the refused two misses again.
        store_bank.lookup(&mut lookup, 0, RoutingKind::Decode, &ids)?;
        let hits: Vec<u32> = lookup
            .resident()
            .iter()
            .map(|resident| resident.expert)
            .collect();
        assert_eq!(hits.len(), 2);
        assert_eq!(lookup.misses().len(), 2);
        for miss in lookup.misses() {
            assert!(miss.slot.is_some());
        }
        // From a source that reads, the two land with the right bytes.
        store_bank.fill(&file, &lookup)?;
        for &(expert, _) in &slots {
            assert!(record_equals_file(
                &store_bank,
                &reference,
                0,
                expert,
                &mut scratch
            )?);
        }
    }
    Ok(())
}

/// The slot a lookup gave an expert.
fn slot_of(selected: &[(u32, u32)], expert: u32) -> Result<u32, Box<dyn std::error::Error>> {
    selected
        .iter()
        .find(|(found, _)| *found == expert)
        .map(|&(_, slot)| slot)
        .ok_or_else(|| format!("expert {expert} is not selected").into())
}

#[test]
fn a_fill_reads_only_what_has_not_landed_and_a_lookup_outlived_by_a_failed_read_is_stale()
-> TestResult {
    let dir = tempfile::tempdir()?;
    let store = small(dir.path())?;
    let layout = &store.layout;
    let reference = ExpertStore::open(&store.path)?;
    let mut scratch = Vec::new();
    let ids = [1, 5, 9, 3];

    for mode in modes(&store.path)? {
        let file = StoreFile::open(&store.path, mode)?;
        let refusing = Refusing {
            file: &file,
            refuse: Mutex::new(Vec::new()),
        };
        let mut store_bank = bank(
            layout,
            layout.total_bytes() * 2,
            4,
            EvictionPolicy::Lru { second_chance: 0 },
        )?;
        let mut first = Lookup::with_capacity(store.n_expert);
        let mut second = Lookup::with_capacity(store.n_expert);
        store_bank.lookup(&mut first, 0, RoutingKind::Decode, &ids)?;
        let planned: Vec<(u32, u32)> = first
            .misses()
            .iter()
            .filter_map(|miss| miss.slot.map(|slot| (miss.expert, slot)))
            .collect();
        assert_eq!(planned.len(), 4);

        // Another lookup of one of the experts before the first is filled: its record lands
        // through that one, in the slot the first lookup named.
        store_bank.lookup(&mut second, 0, RoutingKind::Decode, &[9])?;
        let [again] = second.misses() else {
            return Err("expert 9 is a miss until its record lands".into());
        };
        assert_eq!(again.slot, Some(slot_of(&planned, 9)?));
        store_bank.fill(&file, &second)?;
        assert!(record_equals_file(
            &store_bank,
            &reference,
            0,
            9,
            &mut scratch
        )?);

        // The first lookup reads the three that have not landed, and expert 9 not again: a
        // second read into a landed slot could leave it half-written and still resident. Its
        // read is refused, and nothing fails.
        *refusing
            .refuse
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = vec![(0, 9)];
        let filled = store_bank.fill(&refusing, &first)?;
        assert_eq!(
            filled,
            Filled {
                read: 3,
                skipped: 1
            },
            "{mode:?}: the landed record is skipped, the three others read"
        );
        for &(expert, _) in &planned {
            assert!(record_equals_file(
                &store_bank,
                &reference,
                0,
                expert,
                &mut scratch
            )?);
        }

        // A read that fails voids its assignment, so the lookup that planned it is stale: its
        // slot is nobody's now. A fresh lookup plans again, and the record lands.
        let mut third = Lookup::with_capacity(store.n_expert);
        store_bank.lookup(&mut third, 1, RoutingKind::Decode, &[2, 4])?;
        let planned: Vec<(u32, u32)> = third
            .misses()
            .iter()
            .filter_map(|miss| miss.slot.map(|slot| (miss.expert, slot)))
            .collect();
        assert_eq!(planned.len(), 2);
        *refusing
            .refuse
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = vec![(1, 4)];
        let refused = store_bank
            .fill(&refusing, &third)
            .err()
            .ok_or("a fill with a refused read succeeded")?;
        assert!(
            matches!(
                &refused,
                Error::Read {
                    layer: 1,
                    expert: 4,
                    ..
                }
            ),
            "{mode:?}: {refused}"
        );
        let four = slot_of(&planned, 4)?;
        assert_eq!(store_bank.expert_bank().assigned_slot(1, 4)?, None);
        let refused = store_bank
            .fill(&refusing, &third)
            .err()
            .ok_or("a lookup outlived by a failed read was filled")?;
        assert!(
            matches!(
                &refused,
                Error::StaleLookup {
                    layer: 1,
                    expert: 4,
                    slot
                } if *slot == four
            ),
            "{mode:?}: {refused}"
        );
        store_bank.lookup(&mut third, 1, RoutingKind::Decode, &[2, 4])?;
        let misses: Vec<u32> = third.misses().iter().map(|miss| miss.expert).collect();
        assert_eq!(misses, [4]);
        refusing
            .refuse
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
        let filled = store_bank.fill(&refusing, &third)?;
        assert_eq!(
            filled,
            Filled {
                read: 1,
                skipped: 0
            },
            "{mode:?}: the miss is read, the hit is not"
        );
        for expert in [2u32, 4] {
            assert!(record_equals_file(
                &store_bank,
                &reference,
                1,
                expert,
                &mut scratch
            )?);
        }
    }
    Ok(())
}

#[test]
fn a_slot_the_bank_gives_away_is_nobody_s_until_its_new_record_lands_and_the_old_lookup_is_refused()
-> TestResult {
    let dir = tempfile::tempdir()?;
    let store = small(dir.path())?;
    let reference = ExpertStore::open(&store.path)?;
    let page = u64::try_from(page_size()?.bytes())?;
    let stride = page.max(8192);
    // Fourteen strides of budget: the first layer's group, a third of the bytes, gets four
    // strides' worth, which is three slots (one stays free past the end).
    let mut store_bank = StoreBank::open(
        &store.layout,
        Routing::new(2, store.n_expert, 2)?,
        stride * 14,
        stride,
        EvictionPolicy::Lru { second_chance: 0 },
        MemoryLock::Unlocked,
        NonZeroUsize::MIN,
    )?;
    // A third of the budget, split by bytes: four strides' worth, so three slots.
    assert_eq!(store_bank.geometry().groups()[0].n_slots(), 3);
    let file = StoreFile::open(&store.path, IoMode::Buffered)?;
    let mut scratch = Vec::new();

    let mut first = Lookup::with_capacity(store.n_expert);
    store_bank.lookup(&mut first, 0, RoutingKind::Decode, &[0, 1, 2])?;
    let held: Vec<(u32, u32)> = first
        .misses()
        .iter()
        .filter_map(|miss| miss.slot.map(|slot| (miss.expert, slot)))
        .collect();
    assert_eq!(held.len(), 3);
    store_bank.fill(&file, &first)?;
    for &(expert, _) in &held {
        assert!(record_equals_file(
            &store_bank,
            &reference,
            0,
            expert,
            &mut scratch
        )?);
    }

    // A second lookup plans three other experts into the same slots: the experts that held
    // them are gone, and the new ones are not resident until their records land.
    let mut second = Lookup::with_capacity(store.n_expert);
    store_bank.lookup(&mut second, 0, RoutingKind::Decode, &[3, 4, 5])?;
    assert!(second.resident().is_empty());
    let taken: Vec<(u32, u32)> = second
        .misses()
        .iter()
        .filter_map(|miss| miss.slot.map(|slot| (miss.expert, slot)))
        .collect();
    assert_eq!(taken.len(), 3);
    for &(expert, _) in &held {
        assert_eq!(
            store_bank.expert_bank().resident_slot(0, expert)?,
            None,
            "expert {expert} was evicted"
        );
        assert_eq!(
            store_bank.expert_bank().assigned_slot(0, expert)?,
            None,
            "expert {expert} holds no slot"
        );
        assert_eq!(
            store_bank.record(0, expert)?,
            None,
            "an evicted record is nobody's"
        );
    }
    for &(expert, slot) in &taken {
        assert_eq!(
            store_bank.expert_bank().assigned_slot(0, expert)?,
            Some(slot)
        );
        assert_eq!(
            store_bank.record(0, expert)?,
            None,
            "a planned record is not resident before its read"
        );
    }
    assert_eq!(
        taken.iter().map(|(_, slot)| *slot).collect::<Vec<_>>(),
        held.iter().map(|(_, slot)| *slot).collect::<Vec<_>>(),
        "the given-away slots are the ones taken"
    );

    // The first lookup is stale: filling it is refused before anything is read.
    let refused = store_bank
        .fill(&file, &first)
        .err()
        .ok_or("a stale lookup was filled")?;
    assert!(
        matches!(
            &refused,
            Error::StaleLookup {
                layer: 0,
                expert: 0,
                slot
            } if *slot == held[0].1
        ),
        "{refused}"
    );
    for &(expert, _) in &held {
        assert_eq!(store_bank.record(0, expert)?, None);
    }
    // A planned slot is not a hit until its read lands.
    let mut one = Lookup::with_capacity(store.n_expert);
    store_bank.lookup(&mut one, 0, RoutingKind::Decode, &[3])?;
    assert!(one.resident().is_empty());
    assert_eq!(one.misses().len(), 1);

    // The second lookup is current: its three records land, in the same slots.
    store_bank.fill(&file, &second)?;
    for &(expert, _) in &taken {
        assert!(record_equals_file(
            &store_bank,
            &reference,
            0,
            expert,
            &mut scratch
        )?);
    }
    Ok(())
}
