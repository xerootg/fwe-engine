//! A read error is an error, never a stale slot. A truncated file, a record past the end of a
//! file that shrank, a directory where the store should be, and a read that fails behind the
//! record source: each comes back as an error, leaves its slot unfilled, and a later fill of
//! the same slot lands the right bytes.

mod common;

use std::io::ErrorKind;
use std::num::{NonZeroU32, NonZeroUsize};
use std::path::Path;
use std::sync::{Mutex, PoisonError};

use common::{
    LayerSpec, PackedStore, RECORD_4K_ROWS, RECORD_8K_ROWS, TestResult, bank, modes, pack,
    slot_equals_file,
};
use fwe_core::expert_bank::{EvictionPolicy, Routing, RoutingKind};
use fwe_expert_store::aligned::{AlignedBytes, page_size};
use fwe_expert_store::bank::{Lookup, Miss, StoreBank};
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

/// The slot a lookup gave an expert.
fn slot_of(selected: &[(u32, u32)], expert: u32) -> Result<u32, Box<dyn std::error::Error>> {
    selected
        .iter()
        .find(|(found, _)| *found == expert)
        .map(|&(_, slot)| slot)
        .ok_or_else(|| format!("expert {expert} is not selected").into())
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

        // Through the bank: the fill fails and the slot stays unfilled.
        store_bank.lookup(&mut lookup, 1, RoutingKind::Decode, &[last])?;
        let [miss] = lookup.misses() else {
            return Err("the last expert is a miss in a cold bank".into());
        };
        let slot = miss.slot.ok_or("a decode miss lands in a slot")?;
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
            store_bank.record(1, slot)?,
            None,
            "{mode:?}: the slot must stay unfilled"
        );

        // The file is whole again: the same slot is the same miss, and now it lands.
        std::fs::write(&store.path, &whole)?;
        store_bank.lookup(&mut lookup, 1, RoutingKind::Decode, &[last])?;
        assert!(
            lookup.resident().is_empty(),
            "{mode:?}: a record whose read failed is not a hit"
        );
        assert_eq!(
            lookup.misses(),
            &[Miss {
                expert: last,
                slot: Some(slot),
                offset: layout.record(1, last)?.offset(),
            }]
        );
        store_bank.fill(&file, &lookup)?;
        assert!(
            slot_equals_file(&store_bank, &reference, 1, last, slot, &mut scratch)?,
            "{mode:?}: the refilled slot holds other bytes"
        );
    }
    Ok(())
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
        // The two refused records' slots are unfilled; the two others landed the file's bytes.
        for (expert, landed) in [(1, true), (5, false), (9, false), (3, true)] {
            let slot = slot_of(&slots, expert)?;
            assert_eq!(
                store_bank.record(0, slot)?.is_some(),
                landed,
                "{mode:?}: expert {expert}, slot {slot}"
            );
            if landed {
                assert!(slot_equals_file(
                    &store_bank,
                    &reference,
                    0,
                    expert,
                    slot,
                    &mut scratch
                )?);
            }
        }

        // The next lookup says the same: two hits, the refused two misses again, in the same
        // slots.
        store_bank.lookup(&mut lookup, 0, RoutingKind::Decode, &ids)?;
        assert_eq!(lookup.resident().len(), 2);
        assert_eq!(lookup.misses().len(), 2);
        for miss in lookup.misses() {
            assert_eq!(miss.slot, Some(slot_of(&slots, miss.expert)?));
        }
        // From a source that reads, the same slots fill with the right bytes.
        store_bank.fill(&file, &lookup)?;
        for &(expert, slot) in &slots {
            assert!(slot_equals_file(
                &store_bank,
                &reference,
                0,
                expert,
                slot,
                &mut scratch
            )?);
        }
    }
    Ok(())
}

#[test]
fn a_slot_the_bank_gives_away_stops_being_filled_and_the_old_lookup_is_refused() -> TestResult {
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
    for &(expert, slot) in &held {
        assert!(slot_equals_file(
            &store_bank,
            &reference,
            0,
            expert,
            slot,
            &mut scratch
        )?);
    }

    // A second lookup plans three other experts into the same slots: the experts that held
    // them are gone, so from here on nothing is filled in them.
    let mut second = Lookup::with_capacity(store.n_expert);
    store_bank.lookup(&mut second, 0, RoutingKind::Decode, &[3, 4, 5])?;
    assert_eq!(second.misses().len(), 3);
    for &(expert, slot) in &held {
        assert_eq!(
            store_bank.expert_bank().resident_slot(0, expert)?,
            None,
            "expert {expert} was evicted"
        );
        assert_eq!(
            store_bank.record(0, slot)?,
            None,
            "a slot given away is nobody's"
        );
    }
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
    for &(_, slot) in &held {
        assert_eq!(store_bank.record(0, slot)?, None);
    }
    // A planned slot is not a hit until its read lands.
    let mut one = Lookup::with_capacity(store.n_expert);
    store_bank.lookup(&mut one, 0, RoutingKind::Decode, &[3])?;
    assert!(one.resident().is_empty());
    assert_eq!(one.misses().len(), 1);

    // The second lookup is current: its three records land, in the same slots.
    let taken: Vec<(u32, u32)> = second
        .misses()
        .iter()
        .filter_map(|miss| miss.slot.map(|slot| (miss.expert, slot)))
        .collect();
    assert_eq!(
        taken.iter().map(|(_, slot)| *slot).collect::<Vec<_>>(),
        held.iter().map(|(_, slot)| *slot).collect::<Vec<_>>()
    );
    store_bank.fill(&file, &second)?;
    for &(expert, slot) in &taken {
        assert!(slot_equals_file(
            &store_bank,
            &reference,
            0,
            expert,
            slot,
            &mut scratch
        )?);
    }
    Ok(())
}

#[test]
fn a_fill_tried_again_never_leaves_a_half_written_record_filled() -> TestResult {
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
            refuse: Mutex::new(vec![(0, 9)]),
        };
        let mut store_bank = bank(
            layout,
            layout.total_bytes() * 2,
            4,
            EvictionPolicy::Lru { second_chance: 0 },
        )?;
        let mut lookup = Lookup::with_capacity(store.n_expert);
        store_bank.lookup(&mut lookup, 0, RoutingKind::Decode, &ids)?;
        let slots: Vec<(u32, u32)> = lookup
            .misses()
            .iter()
            .filter_map(|miss| miss.slot.map(|slot| (miss.expert, slot)))
            .collect();
        let refused = store_bank
            .fill(&refusing, &lookup)
            .err()
            .ok_or("a fill with a refused read succeeded")?;
        assert!(
            matches!(
                &refused,
                Error::Read {
                    layer: 0,
                    expert: 9,
                    ..
                }
            ),
            "{mode:?}: {refused}"
        );

        // Tried again over the same lookup: the refused record reads now, and a record that had
        // landed is refused halfway through being read a second time.
        *refusing
            .refuse
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = vec![(0, 3)];
        let refused = store_bank
            .fill(&refusing, &lookup)
            .err()
            .ok_or("the second fill succeeded")?;
        assert!(
            matches!(
                &refused,
                Error::Read {
                    layer: 0,
                    expert: 3,
                    ..
                }
            ),
            "{mode:?}: {refused}"
        );
        // The half-written record does not count as filled; the other three hold the file's
        // bytes, the one refused before included.
        assert_eq!(
            store_bank.record(0, slot_of(&slots, 3)?)?,
            None,
            "{mode:?}: a half-written record counts as filled"
        );
        for expert in [1u32, 5, 9] {
            assert!(slot_equals_file(
                &store_bank,
                &reference,
                0,
                expert,
                slot_of(&slots, expert)?,
                &mut scratch
            )?);
        }

        // A third fill lands all four.
        refusing
            .refuse
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
        store_bank.fill(&refusing, &lookup)?;
        for &(expert, slot) in &slots {
            assert!(slot_equals_file(
                &store_bank,
                &reference,
                0,
                expert,
                slot,
                &mut scratch
            )?);
        }
    }
    Ok(())
}
