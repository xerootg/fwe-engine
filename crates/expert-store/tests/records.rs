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
