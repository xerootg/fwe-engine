//! Landed bytes equal file bytes. Every record of a packed store, read through the store file
//! into a page-aligned buffer and read through a bank into its slot, equals what
//! `ExpertStore::read_record` returns: through the page cache, and with direct I/O where the
//! system serves it. Records that straddle a 64 KiB boundary and the last record of a file
//! read back the same way, and a bank without slots serves every lookup outside the bank.

mod common;

use common::{
    LayerSpec, RECORD_4K_ROWS, RECORD_8K_ROWS, TestResult, bank, modes, pack, record_equals_file,
};
use fwe_core::expert_bank::{BankGeometry, EvictionPolicy, Routing, RoutingKind};
use fwe_expert_store::aligned::{AlignedBytes, page_size};
use fwe_expert_store::bank::{Filled, Lookup, Miss, StoreBank, groups_of};
use fwe_expert_store::error::Error;
use fwe_expert_store::file::{IoMode, StoreFile};
use fwe_expert_store::region::MemoryLock;
use fwe_formats::expert_store::{
    ExpertStore, StoreError, StoreLayer, StoreLayout, write_store_file,
};
use fwe_formats::gguf::ShardedGgufFile;
use fwe_formats::model_bundle::MODEL_BUNDLE_ALIGNMENT;

/// Reads every record of the store at `path` back two ways, in every mode the system serves,
/// and compares each with `reference`: straight from the file into a page-aligned buffer, and
/// through a bank that holds the whole store, into slots. Returns how many records came back.
fn read_back_everything(
    path: &std::path::Path,
    layout: &StoreLayout,
    reference: &ExpertStore,
) -> Result<usize, Box<dyn std::error::Error>> {
    let page = page_size()?;
    let n_expert = layout.n_expert();
    let ids: Vec<u32> = (0..n_expert).collect();
    let mut scratch = Vec::new();
    let mut records = 0usize;
    for mode in modes(path)? {
        let file = StoreFile::open(path, mode)?;
        assert_eq!(file.layout(), layout);
        assert_eq!(file.mode(), mode);

        // Straight from the file.
        for layer in layout.layers() {
            let record = usize::try_from(layer.record_size())?;
            let mut got = AlignedBytes::zeroed(record, page.bytes())?;
            scratch.resize(record, 0);
            for expert in 0..n_expert {
                got.fill(0xA5);
                scratch.fill(0x5A);
                file.read_record(layer.layer(), expert, &mut got)?;
                reference.read_record(layer.layer(), expert, &mut scratch)?;
                assert!(
                    got[..] == scratch[..],
                    "{mode:?}: layer {} expert {expert} reads back different",
                    layer.layer()
                );
                records += 1;
            }
        }

        // Through a bank that holds every record of the store.
        let mut store_bank = bank(
            layout,
            layout.total_bytes() * 2,
            8,
            EvictionPolicy::Lru { second_chance: 0 },
        )?;
        let mut lookup = Lookup::with_capacity(n_expert);
        for layer in layout.layers() {
            store_bank.lookup(&mut lookup, layer.layer(), RoutingKind::Decode, &ids)?;
            assert!(
                lookup.resident().is_empty(),
                "{mode:?}: nothing is resident in a cold bank"
            );
            let planned: Vec<(u32, u32)> = lookup
                .misses()
                .iter()
                .filter_map(|miss| miss.slot.map(|slot| (miss.expert, slot)))
                .collect();
            assert_eq!(planned.len(), n_expert as usize);
            // Planned, not read: none of them is resident.
            for &(expert, _) in &planned {
                assert!(
                    store_bank.record(layer.layer(), expert)?.is_none(),
                    "{mode:?}: layer {} expert {expert} is resident before its read",
                    layer.layer()
                );
            }
            let filled = store_bank.fill(&file, &lookup)?;
            assert_eq!(
                filled,
                Filled {
                    read: n_expert as usize,
                    skipped: 0
                },
                "{mode:?}"
            );
            for &(expert, _) in &planned {
                assert!(
                    record_equals_file(
                        &store_bank,
                        reference,
                        layer.layer(),
                        expert,
                        &mut scratch
                    )?,
                    "{mode:?}: layer {} expert {expert} landed different",
                    layer.layer()
                );
            }
            // Looked up again, every record is a hit in the slot it landed in.
            store_bank.lookup(&mut lookup, layer.layer(), RoutingKind::Decode, &ids)?;
            let hits: Vec<(u32, u32)> = lookup
                .resident()
                .iter()
                .map(|resident| (resident.expert, resident.slot))
                .collect();
            assert_eq!(
                hits, planned,
                "{mode:?}: a landed record is a hit in the slot it landed in"
            );
            assert!(lookup.misses().is_empty());
            let filled = store_bank.fill(&file, &lookup)?;
            assert_eq!(
                filled,
                Filled {
                    read: 0,
                    skipped: 0
                },
                "{mode:?}: a lookup of hits reads nothing"
            );
        }
    }
    Ok(records)
}

#[test]
fn every_record_of_a_store_packed_from_the_tiny_gguf_reads_back_equal() -> TestResult {
    use fwe_glm5_fixture::shape::{N_DENSE_LEAD, N_EXPERT, N_LAYER};
    let dir = tempfile::tempdir()?;
    let gguf_path = dir.path().join("tiny.gguf");
    std::fs::write(&gguf_path, fwe_glm5_fixture::tiny_glm5_gguf()?)?;
    let gguf = ShardedGgufFile::open(&gguf_path)?;
    let layout = StoreLayout::plan(&gguf)?;
    let path = dir.path().join("tiny.k3xs");
    write_store_file(&gguf, &layout, &path)?;
    drop(gguf);
    let reference = ExpertStore::open(&path)?;

    assert_eq!(layout.n_expert(), u32::try_from(N_EXPERT)?);
    assert_eq!(layout.layers()[0].layer(), u32::try_from(N_DENSE_LEAD)?);
    let sparse = u32::try_from(N_LAYER - N_DENSE_LEAD)?;
    assert!(layout.layers().len() >= sparse as usize);

    let records = read_back_everything(&path, &layout, &reference)?;
    assert_eq!(
        records,
        layout.layers().len() * layout.n_expert() as usize * modes(&path)?.len()
    );

    // The layers whose experts share a record layout share one bank group, and each group's
    // record size is its layers'.
    let top = layout
        .layers()
        .last()
        .map(StoreLayer::layer)
        .ok_or("a store without layers")?
        .checked_add(1)
        .ok_or("a layer count overflow")?;
    let geometry = BankGeometry::plan(
        layout.total_bytes() * 2,
        u64::try_from(page_size()?.bytes())?,
        Routing::new(top, layout.n_expert(), 8)?,
        groups_of(&layout)?,
    )?;
    let mut sizes: Vec<u64> = layout.layers().iter().map(|l| l.record_size()).collect();
    sizes.sort_unstable();
    sizes.dedup();
    assert_eq!(geometry.groups().len(), sizes.len());
    for group in geometry.groups() {
        for &layer in group.layers() {
            assert_eq!(
                group.record_bytes(),
                layout
                    .layer(layer)
                    .map(|l| l.record_size())
                    .ok_or("a layer of the store")?
            );
        }
    }
    let mut grouped: Vec<u32> = geometry
        .groups()
        .iter()
        .flat_map(|g| g.layers().iter().copied())
        .collect();
    let mut stored: Vec<u32> = layout.layers().iter().map(|l| l.layer()).collect();
    grouped.sort_unstable();
    stored.sort_unstable();
    assert_eq!(grouped, stored);
    Ok(())
}

#[test]
fn records_across_a_64_kib_boundary_and_the_last_one_read_back_equal() -> TestResult {
    let dir = tempfile::tempdir()?;
    // Thirteen 4 KiB records end 4 KiB short of the 64 KiB boundary after the store's head, so
    // the first 8 KiB record of layer 1 straddles it; the last record of all ends exactly where
    // the file ends.
    let store = pack(
        dir.path(),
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
    )?;
    let layout = &store.layout;
    let block = usize::try_from(MODEL_BUNDLE_ALIGNMENT)?;
    let second = layout.layer(1).ok_or("layer 1")?;
    let start = usize::try_from(second.base_offset())?;
    assert_eq!(start, 61_440);
    assert_eq!(start / block, 0);
    assert_eq!(
        (start + 8191) / block,
        1,
        "the record straddles a 64 KiB block"
    );
    assert_eq!(second.record_size(), 8192);
    let last = layout.record(1, 12)?;
    assert_eq!(last.offset() + last.bytes(), layout.total_bytes());
    assert_eq!(layout.total_bytes(), std::fs::metadata(&store.path)?.len());
    assert!(matches!(
        layout.record(1, 13),
        Err(StoreError::BadRequest {
            layer: 1,
            expert: 13
        })
    ));

    let reference = ExpertStore::open(&store.path)?;
    let records = read_back_everything(&store.path, layout, &reference)?;
    assert_eq!(records, 26 * modes(&store.path)?.len());
    Ok(())
}

#[test]
fn a_direct_read_needs_a_destination_that_starts_on_a_page() -> TestResult {
    let dir = tempfile::tempdir()?;
    let store = pack(
        dir.path(),
        &[LayerSpec {
            layer: 0,
            rows: RECORD_8K_ROWS,
        }],
        13,
    )?;
    let layout = &store.layout;
    let reference = ExpertStore::open(&store.path)?;
    let record = usize::try_from(layout.record(0, 4)?.bytes())?;
    for mode in modes(&store.path)? {
        let file = StoreFile::open(&store.path, mode)?;
        // One byte into an ordinary buffer: no page boundary.
        let mut around = vec![0xA5u8; record + 2];
        let read = file.read_record(0, 4, &mut around[1..1 + record]);
        match mode {
            IoMode::Direct => {
                assert!(
                    matches!(read, Err(Error::UnalignedDestination { .. })),
                    "{read:?}"
                );
                assert_eq!(around, vec![0xA5u8; record + 2], "nothing was written");
            }
            IoMode::Buffered => {
                read?;
                let mut want = vec![0u8; record];
                reference.read_record(0, 4, &mut want)?;
                assert_eq!(&around[1..1 + record], &want[..]);
            }
        }
        // A destination one byte short of the record is refused before anything is read.
        assert!(matches!(
            file.read_record(0, 4, &mut around[..record - 1]),
            Err(Error::Store(StoreError::BadRequest {
                layer: 0,
                expert: 4
            }))
        ));
        // A destination one byte longer than the record is refused the same way.
        assert!(matches!(
            file.read_record(0, 4, &mut around[..record + 1]),
            Err(Error::Store(StoreError::BadRequest {
                layer: 0,
                expert: 4
            }))
        ));
    }
    Ok(())
}

#[test]
fn a_bank_without_slots_serves_every_lookup_outside_the_bank() -> TestResult {
    let dir = tempfile::tempdir()?;
    let store = pack(
        dir.path(),
        &[
            LayerSpec {
                layer: 0,
                rows: RECORD_4K_ROWS,
            },
            LayerSpec {
                layer: 1,
                rows: 100,
            },
            LayerSpec {
                layer: 2,
                rows: 100,
            },
        ],
        13,
    )?;
    let layout = &store.layout;
    // On 2 MiB slots the one small layer's share of a 64 MiB budget fits fewer slots than the
    // 8 experts a token selects, so its group is uncached and takes no bytes; the two large
    // layers' share fits all 26 of their experts.
    let mut store_bank = StoreBank::open(
        layout,
        Routing::new(3, 13, 8)?,
        64 << 20,
        2 << 20,
        EvictionPolicy::Lfu {
            half_life: std::num::NonZeroU32::MIN.saturating_add(63),
        },
        MemoryLock::Unlocked,
        std::num::NonZeroUsize::MIN,
    )?;
    assert_eq!(
        store_bank
            .geometry()
            .groups()
            .iter()
            .map(|g| g.n_slots())
            .collect::<Vec<_>>(),
        [0, 26]
    );
    let region = store_bank.region().layout();
    assert_eq!(region.groups()[0].n_slots(), 0);
    assert_eq!(
        region.groups()[1].offset(),
        0,
        "the empty group shifts nothing"
    );
    assert_eq!(region.bytes(), 27 << 21);

    let reference = ExpertStore::open(&store.path)?;
    let file = StoreFile::open(&store.path, IoMode::Buffered)?;
    let mut lookup = Lookup::with_capacity(13);
    let mut scratch = Vec::new();

    // The uncached layer: every distinct expert is a miss outside the bank, at its record's
    // offset.
    store_bank.lookup(&mut lookup, 0, RoutingKind::Decode, &[1, 5, 5, 12, 1])?;
    assert!(lookup.resident().is_empty());
    let outside: Vec<Miss> = lookup.misses().to_vec();
    assert_eq!(
        outside.iter().map(|miss| miss.expert).collect::<Vec<_>>(),
        [1, 5, 12]
    );
    for miss in &outside {
        assert_eq!(miss.slot, None);
        assert_eq!(miss.offset, layout.record(0, miss.expert)?.offset());
    }
    // Nothing to read into: the fill reads nothing and fails nothing.
    store_bank.fill(&file, &lookup)?;
    assert_eq!(store_bank.record(0, 1)?, None);
    assert_eq!(store_bank.expert_bank().assigned_slot(0, 1)?, None);

    // A cached layer lands in its slots as usual.
    store_bank.lookup(&mut lookup, 2, RoutingKind::Decode, &[7, 0])?;
    let planned: Vec<u32> = lookup
        .misses()
        .iter()
        .filter(|miss| miss.slot.is_some())
        .map(|miss| miss.expert)
        .collect();
    assert_eq!(planned.len(), 2);
    store_bank.fill(&file, &lookup)?;
    for expert in planned {
        assert!(record_equals_file(
            &store_bank,
            &reference,
            2,
            expert,
            &mut scratch
        )?);
    }
    // A layer the store does not have is the core bank's refusal.
    assert!(matches!(
        store_bank.lookup(&mut lookup, 3, RoutingKind::Decode, &[0]),
        Err(Error::Bank(_))
    ));
    Ok(())
}

#[test]
fn releasing_the_pages_of_a_range_never_fails_and_a_range_past_any_file_is_refused() -> TestResult {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("pages.bin");
    std::fs::write(&path, [7_u8; 8192])?;
    let file = std::fs::File::open(&path)?;
    fwe_expert_store::file::release_pages(&file, 4096, 4096)?;
    fwe_expert_store::file::release_pages(&file, 0, 0)?;
    assert!(matches!(
        fwe_expert_store::file::release_pages(&file, u64::MAX, 1),
        Err(fwe_expert_store::Error::SizeOverflow)
    ));
    Ok(())
}

// --- cache snapshots ---

use common::PackedStore;
use fwe_core::expert_bank::BankSnapshot;
use fwe_expert_store::bank::RestoredSnapshot;
use fwe_expert_store::file::RecordSource;
use fwe_expert_store::rng::SyntheticRoutings;
use fwe_formats::expert_store::{read_snapshot_file, write_snapshot_file};
use fwe_formats::gguf::GgmlType;
use fwe_formats::gguf_writer::{GgufKv, GgufTensorData, write_gguf_file};

/// A bank holding every record of `store`, cold, in buffered mode.
fn full_bank(
    store: &PackedStore,
    n_used: u32,
    n_layer: u32,
    policy: EvictionPolicy,
) -> Result<StoreBank, Box<dyn std::error::Error>> {
    StoreBank::open(
        &store.layout,
        Routing::new(n_layer, store.n_expert, n_used)?,
        store.layout.total_bytes() * 2,
        u64::try_from(page_size()?.bytes())?,
        policy,
        MemoryLock::Unlocked,
        std::num::NonZeroUsize::MIN,
    )
    .map_err(Into::into)
}

/// Makes every record of the store resident: looks every layer's experts up and fills them.
fn populate(store_bank: &mut StoreBank, file: &StoreFile, store: &PackedStore) -> TestResult {
    let mut lookup = Lookup::with_capacity(store.n_expert);
    let ids: Vec<u32> = (0..store.n_expert).collect();
    for layer in store.layout.layers() {
        store_bank.lookup(&mut lookup, layer.layer(), RoutingKind::Decode, &ids)?;
        store_bank.fill(file, &lookup)?;
    }
    Ok(())
}

#[test]
fn a_snapshot_round_trips_a_store_through_a_file_and_back() -> TestResult {
    let dir = tempfile::tempdir()?;
    let store = pack(
        dir.path(),
        &[
            LayerSpec {
                layer: 0,
                rows: RECORD_4K_ROWS,
            },
            LayerSpec {
                layer: 1,
                rows: RECORD_4K_ROWS,
            },
        ],
        13,
    )?;
    let reference = ExpertStore::open(&store.path)?;
    let file = StoreFile::open(&store.path, IoMode::Buffered)?;
    let policy = EvictionPolicy::Lru { second_chance: 0 };

    let mut full = full_bank(&store, 8, 2, policy)?;
    populate(&mut full, &file, &store)?;
    assert_eq!(full.resident_records(), 26);
    let snapshot = full.capture_snapshot()?;
    let path = dir.path().join("bank.k3sn");
    write_snapshot_file(&path, &snapshot)?;
    let saved = read_snapshot_file(&path)?;
    assert_eq!(saved, snapshot);

    // A fresh bank takes the snapshot's state, reads every planned record from the store and
    // lands it; every resident record is the file's bytes.
    let mut warm = full_bank(&store, 8, 2, policy)?;
    let restored = warm.restore_snapshot(&file, &saved)?;
    assert_eq!(
        restored,
        RestoredSnapshot {
            records: 26,
            bytes: 26 * store.layout.layers()[0].record_size(),
            changed_groups: Vec::new(),
        }
    );
    assert_eq!(warm.resident_records(), 26);
    let mut scratch = Vec::new();
    for layer in store.layout.layers() {
        for expert in 0..store.n_expert {
            assert!(
                record_equals_file(&warm, &reference, layer.layer(), expert, &mut scratch)?,
                "layer {} expert {expert} landed different",
                layer.layer()
            );
        }
    }
    // The capture of the warm bank says the same as the one that seeded it.
    assert_eq!(warm.capture_snapshot()?, snapshot);
    Ok(())
}

#[test]
fn a_saved_group_with_another_layer_count_restores_what_still_fits() -> TestResult {
    let dir = tempfile::tempdir()?;
    let store = pack(
        dir.path(),
        &[
            LayerSpec {
                layer: 0,
                rows: RECORD_4K_ROWS,
            },
            LayerSpec {
                layer: 1,
                rows: RECORD_4K_ROWS,
            },
        ],
        13,
    )?;
    let reference = ExpertStore::open(&store.path)?;
    let file = StoreFile::open(&store.path, IoMode::Buffered)?;
    let policy = EvictionPolicy::Lru { second_chance: 0 };

    let mut full = full_bank(&store, 8, 2, policy)?;
    populate(&mut full, &file, &store)?;
    let snapshot = full.capture_snapshot()?;

    // The saved group header names one layer fewer, and one entry names layer 5, which no
    // live group holds. The restore says the group changed, drops the stranger, and lands
    // the kept layers' records byte-exact.
    let mut strangers = snapshot.groups()[0].entries().to_vec();
    strangers.push(fwe_core::expert_bank::SnapshotEntry::new(5 * 13, 1));
    let saved = BankSnapshot::new(
        snapshot.store_bytes(),
        snapshot.n_expert(),
        snapshot.n_layer(),
        vec![fwe_core::expert_bank::GroupSnapshot::new(
            1, 4096, strangers,
        )],
    );
    let mut warm = full_bank(&store, 8, 2, policy)?;
    let restored = warm.restore_snapshot(&file, &saved)?;
    assert_eq!(
        restored.records, 26,
        "the stranger is dropped, the rest land"
    );
    assert_eq!(
        restored.changed_groups,
        vec![fwe_core::expert_bank::ChangedGroupLayers {
            group: 0,
            saved_layers: 1,
            live_layers: 2,
        }]
    );
    let mut scratch = Vec::new();
    for layer in store.layout.layers() {
        for expert in 0..store.n_expert {
            assert!(
                record_equals_file(&warm, &reference, layer.layer(), expert, &mut scratch)?,
                "layer {} expert {expert} landed different",
                layer.layer()
            );
        }
    }
    // The stranger's key named layer 5, which no live group holds: it landed nowhere.
    assert_eq!(warm.expert_bank().resident_records(), 26);
    Ok(())
}

/// A record source that reads through to `inner` until the named record, which fails.
struct FailsOnce<'a> {
    inner: &'a StoreFile,
    layer: u32,
    expert: u32,
}

impl RecordSource for FailsOnce<'_> {
    fn read_record(&self, layer: u32, expert: u32, dst: &mut [u8]) -> Result<(), Error> {
        if layer == self.layer && expert == self.expert {
            return Err(Error::Io(std::io::Error::other("an injected read failure")));
        }
        self.inner.read_record(layer, expert, dst)
    }
}

#[test]
fn a_restore_whose_read_fails_leaves_the_bank_cold() -> TestResult {
    let dir = tempfile::tempdir()?;
    let store = pack(
        dir.path(),
        &[LayerSpec {
            layer: 0,
            rows: RECORD_4K_ROWS,
        }],
        13,
    )?;
    let file = StoreFile::open(&store.path, IoMode::Buffered)?;
    let policy = EvictionPolicy::Lru { second_chance: 0 };

    let mut full = full_bank(&store, 8, 1, policy)?;
    populate(&mut full, &file, &store)?;
    let raw_snapshot = full.capture_snapshot()?;
    let used_entries: Vec<fwe_core::expert_bank::SnapshotEntry> = raw_snapshot.groups()[0]
        .entries()
        .iter()
        .map(|entry| fwe_core::expert_bank::SnapshotEntry::new(entry.key(), 7))
        .collect();
    let snapshot = BankSnapshot::new(
        raw_snapshot.store_bytes(),
        raw_snapshot.n_expert(),
        raw_snapshot.n_layer(),
        vec![fwe_core::expert_bank::GroupSnapshot::new(
            raw_snapshot.groups()[0].n_layers(),
            raw_snapshot.groups()[0].record_bytes(),
            used_entries,
        )],
    );

    let mut warm = full_bank(&store, 8, 1, policy)?;
    let failing = FailsOnce {
        inner: &file,
        layer: 0,
        expert: 4,
    };
    assert!(warm.restore_snapshot(&failing, &snapshot).is_err());
    // Zero assigned or resident slots survive: the bank starts cold, counters and uses at zero.
    assert_eq!(warm.resident_records(), 0);
    assert_eq!(warm.evictions(), 0);
    assert_eq!(warm.capture_snapshot()?.total_entries(), 0);
    for expert in 0..store.n_expert {
        assert_eq!(warm.expert_bank().assigned_slot(0, expert)?, None);
    }
    // Filling every slot of the bank after the failed restore causes zero false evictions from
    // leftover `key_of` slots and carries zero leftover `uses` counts from the aborted snapshot.
    populate(&mut warm, &file, &store)?;
    assert_eq!(warm.resident_records(), 13);
    assert_eq!(
        warm.evictions(),
        0,
        "reset_cold cleared every planned slot assignment"
    );
    let cold_capture = warm.capture_snapshot()?;
    assert_eq!(cold_capture.total_entries(), 13);
    assert!(
        cold_capture.groups()[0]
            .entries()
            .iter()
            .all(|entry| entry.uses() == 0),
        "reset_cold cleared every use count from the aborted restore"
    );

    // And a fresh restore after a failure lands everything with the snapshot's use counts intact.
    let mut warm_again = full_bank(&store, 8, 1, policy)?;
    assert!(warm_again.restore_snapshot(&failing, &snapshot).is_err());
    let restored = warm_again.restore_snapshot(&file, &snapshot)?;
    assert_eq!(restored.records, 13);
    assert_eq!(warm_again.resident_records(), 13);
    assert!(
        warm_again.capture_snapshot()?.groups()[0]
            .entries()
            .iter()
            .all(|entry| entry.uses() == 7)
    );
    Ok(())
}

#[test]
fn a_restored_bank_hits_like_the_uninterrupted_one_and_beats_a_cold_one() -> TestResult {
    let dir = tempfile::tempdir()?;
    let store = pack(
        dir.path(),
        &[
            LayerSpec {
                layer: 0,
                rows: RECORD_4K_ROWS,
            },
            LayerSpec {
                layer: 1,
                rows: RECORD_4K_ROWS,
            },
        ],
        64,
    )?;
    let file = StoreFile::open(&store.path, IoMode::Buffered)?;
    let policy = EvictionPolicy::Lru { second_chance: 0 };
    let n_used = 1;
    // Two groups of 16 slots over 64 experts a layer: a quarter of each layer's records, and
    // room for the whole hot quarter of the routing stream's working set.
    let stride = u64::try_from(page_size()?.bytes())?;
    let open = || -> Result<StoreBank, Box<dyn std::error::Error>> {
        Ok(StoreBank::open(
            &store.layout,
            Routing::new(2, store.n_expert, n_used)?,
            stride * 17 * 2,
            stride,
            policy,
            MemoryLock::Unlocked,
            std::num::NonZeroUsize::MIN,
        )?)
    };
    let mut quarter = open()?;
    // Both layers share one record layout, so one group of 2 * 64 keys holds all the slots:
    // 33 of 128 keys, a quarter of the records.
    assert_eq!(
        quarter
            .geometry()
            .groups()
            .iter()
            .map(|group| group.n_slots())
            .collect::<Vec<_>>(),
        [33],
        "the bank holds a quarter of the records"
    );

    const WARMUP: u64 = 600;
    const CONTINUATION: u64 = 400;
    /// Drives `steps` routings of a fresh stream seeded `seed` through `bank`, counting
    /// selections and hits.
    fn drive(
        bank: &mut StoreBank,
        seed: u64,
        steps: u64,
        lookup: &mut Lookup,
        file: &StoreFile,
    ) -> Result<(u64, u64), Box<dyn std::error::Error>> {
        let mut routings = SyntheticRoutings::new(seed, &[0, 1], 64, 1)?;
        let mut ids = Vec::with_capacity(1);
        let (mut selected, mut hits) = (0_u64, 0_u64);
        for _ in 0..steps {
            ids.clear();
            let layer = routings.next(&mut ids);
            bank.lookup(lookup, layer, RoutingKind::Decode, &ids)?;
            selected += u64::try_from(lookup.selected())?;
            hits += u64::try_from(lookup.resident().len())?;
            bank.fill(file, lookup)?;
        }
        Ok((selected, hits))
    }

    let mut lookup = Lookup::with_capacity(64);
    drive(&mut quarter, 7, WARMUP, &mut lookup, &file)?;
    let snapshot = quarter.capture_snapshot()?;

    // The uninterrupted continuation.
    let (selected_a, hits_a) = drive(&mut quarter, 99, CONTINUATION, &mut lookup, &file)?;

    // A restarted bank restored from the midpoint snapshot: the same continuation. The
    // restore preserves recency exactly, so it hits exactly what the uninterrupted bank did.
    let mut warm = open()?;
    warm.restore_snapshot(&file, &snapshot)?;
    let (selected_b, hits_b) = drive(&mut warm, 99, CONTINUATION, &mut lookup, &file)?;

    // A cold bank at the midpoint: the same continuation, spent filling first.
    let mut cold = open()?;
    let (selected_c, hits_c) = drive(&mut cold, 99, CONTINUATION, &mut lookup, &file)?;

    let rate = |hits: u64, selected: u64| hits as f64 / selected as f64;
    let (a, b, c) = (
        rate(hits_a, selected_a),
        rate(hits_b, selected_b),
        rate(hits_c, selected_c),
    );
    assert!(
        (b - a).abs() <= 0.01,
        "restored {b} against uninterrupted {a}"
    );
    assert!(b > c + 0.02, "restored {b} must beat the cold start {c}");
    Ok(())
}

#[test]
fn layers_whose_byte_sums_coincide_but_types_differ_never_share_a_group() -> TestResult {
    let dir = tempfile::tempdir()?;
    // Layer 0: gate 4 Q8_0 rows, up 2 F16 rows, down 2 F16 rows.
    // Layer 1: gate 2 F16 rows, up 4 Q8_0 rows, down 2 F16 rows (same payload sum as Layer 0,
    //          swapped gate/up matrix sizes).
    // Layer 2: gate 4 Q8_0 rows, up 2 BF16 rows, down 2 BF16 rows (identical per-matrix byte
    //          sizes and 4096-byte record size to Layer 0, differing only in ggml type).
    let mut names = Vec::new();
    let mut dims = Vec::new();
    let mut payloads = Vec::new();
    let mut types = Vec::new();
    let plans: [(u32, [(GgmlType, u64); 3]); 3] = [
        (
            0,
            [(GgmlType::Q8_0, 4), (GgmlType::F16, 2), (GgmlType::F16, 2)],
        ),
        (
            1,
            [(GgmlType::F16, 2), (GgmlType::Q8_0, 4), (GgmlType::F16, 2)],
        ),
        (
            2,
            [
                (GgmlType::Q8_0, 4),
                (GgmlType::Bf16, 2),
                (GgmlType::Bf16, 2),
            ],
        ),
    ];
    for (layer, parts) in plans {
        for (matrix, (ggml_type, rows)) in ["gate", "up", "down"].iter().zip(parts) {
            let shape = [256_u64, rows, 13];
            let len = usize::try_from(ggml_type.tensor_byte_len(&shape)?)?;
            let mut payload = vec![0_u8; len];
            for (i, byte) in payload.iter_mut().enumerate() {
                *byte = u8::try_from((i + usize::try_from(layer)?) % 251)?;
            }
            names.push(format!("blk.{layer}.ffn_{matrix}_exps.weight"));
            dims.push(shape);
            payloads.push(payload);
            types.push(ggml_type);
        }
    }
    let tensors: Vec<GgufTensorData<'_>> = names
        .iter()
        .zip(&dims)
        .zip(&payloads)
        .zip(&types)
        .map(|(((name, dims), payload), ggml_type)| GgufTensorData {
            name: name.as_str(),
            dims,
            ggml_type: *ggml_type,
            payload,
        })
        .collect();
    let gguf_path = dir.path().join("mixed.gguf");
    write_gguf_file(
        &gguf_path,
        &[GgufKv::Str("general.architecture", "experts")],
        &tensors,
    )?;
    let gguf = ShardedGgufFile::open(&gguf_path)?;
    let layout = StoreLayout::plan(&gguf)?;
    assert_eq!(
        layout.layers()[0]
            .part(fwe_formats::expert_store::ExpertMatrix::Up)
            .map(|p| p.bytes()),
        layout.layers()[2]
            .part(fwe_formats::expert_store::ExpertMatrix::Up)
            .map(|p| p.bytes()),
        "layers 0 and 2 have identical per-part byte sizes"
    );
    let groups = groups_of(&layout)?;
    assert_eq!(groups.len(), 3, "one group per per-matrix type and layout");
    for (group, layer) in groups.iter().zip(layout.layers()) {
        assert_eq!(group.layers(), &[layer.layer()]);
    }
    Ok(())
}
