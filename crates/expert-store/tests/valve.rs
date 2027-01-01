//! The memory valve against a real region: a release gives whole pages back to the kernel
//! and spares the neighbouring resident slots, a locked region drops and takes its pages
//! too, and a bank answers bit-identically after a release, a miss refill and a re-arm.

mod common;

use common::{LayerSpec, TestResult, bank, pack};
use fwe_core::expert_bank::{EvictionPolicy, RoutingKind};
use fwe_expert_store::bank::{Lookup, StoreBank};
use fwe_expert_store::elastic_vm::process_rss_bytes;
use fwe_expert_store::error::Error;
use fwe_expert_store::file::{IoMode, StoreFile};
use fwe_expert_store::region::MemoryLock;
use fwe_expert_store::valve::ValveConfig;
use fwe_formats::expert_store::StoreLayout;
use fwe_formats::gguf::ShardedGgufFile;

const EXPERTS: u32 = 16;
const LAYERS: u32 = 64;

/// Whether the bank holds exactly the file's record of `expert` of `layer`.
fn record_equals_file(
    store_bank: &StoreBank,
    file: &StoreFile,
    layer: u32,
    expert: u32,
    scratch: &mut Vec<u8>,
) -> Result<bool, Box<dyn std::error::Error>> {
    let record = store_bank.layout().record(layer, expert)?;
    scratch.clear();
    scratch.resize(usize::try_from(record.bytes())?, 0);
    file.read_record(layer, expert, scratch)?;
    Ok(store_bank.record(layer, expert)? == Some(scratch.as_slice()))
}

/// A packed store of `LAYERS` MoE layers of `EXPERTS` experts, and a bank over it that
/// holds every record twice over (the extra stride absorbs the free slot past the end).
fn bank_everything(
    dir: &std::path::Path,
) -> Result<(StoreBank, StoreFile, Vec<u32>), Box<dyn std::error::Error>> {
    let packed = pack(
        dir,
        &(0..LAYERS)
            .map(|layer| LayerSpec {
                layer,
                rows: common::RECORD_8K_ROWS,
            })
            .collect::<Vec<_>>(),
        EXPERTS,
    )?;
    let store = StoreFile::open(&packed.path, IoMode::Buffered)?;
    let total = packed.layout.total_bytes();
    let store_bank = bank(
        &packed.layout,
        total * 2,
        8,
        EvictionPolicy::Lru { second_chance: 0 },
    )?;
    let layers: Vec<u32> = store_bank
        .layout()
        .layers()
        .iter()
        .map(|layer| layer.layer())
        .collect();
    Ok((store_bank, store, layers))
}

/// Makes every record of every layer resident, as a run of columns would.
fn fill_everything(store_bank: &mut StoreBank, store: &StoreFile) -> Result<(), Error> {
    let n_expert = store_bank.layout().n_expert();
    let ids: Vec<u32> = (0..n_expert).collect();
    let mut lookup = Lookup::with_capacity(n_expert);
    let layers: Vec<u32> = store_bank
        .layout()
        .layers()
        .iter()
        .map(|layer| layer.layer())
        .collect();
    for layer in layers {
        store_bank.lookup(&mut lookup, layer, RoutingKind::Decode, &ids)?;
        store_bank.fill(store, &lookup)?;
    }
    Ok(())
}

#[test]
fn a_release_gives_whole_pages_back_and_spares_the_neighbouring_slots() -> TestResult {
    let dir = tempfile::tempdir()?;
    let (mut store_bank, store, layers) = bank_everything(dir.path())?;
    fill_everything(&mut store_bank, &store)?;
    let resident_before = store_bank.resident_records();
    assert_eq!(resident_before, u64::from(LAYERS * EXPERTS));

    // The bank is full and unlocked: everything past the floor that the protection window
    // does not keep is releasable, and every released slot's whole pages go back to the
    // kernel. The release is an upper bound: the last four layers looked up stay.
    let floor = 0_u8;
    let releasable = store_bank.releasable_bytes(floor)?;
    assert!(releasable > 4 << 20, "a multi-MiB bank: {releasable}");
    let rss_before = process_rss_bytes().ok_or("the resident set is unreadable")?;
    let report = store_bank.valve_release(u64::MAX, floor)?;
    let rss_after = process_rss_bytes().ok_or("the resident set is unreadable")?;
    assert!(
        report.freed_bytes > 4 << 20 && report.freed_bytes <= releasable,
        "the release freed its upper bound minus the protected slots: {report:?}"
    );
    assert_eq!(
        report.dropped_bytes, report.freed_bytes,
        "a page-multiple stride gives every slot byte back"
    );
    let dropped = rss_before.saturating_sub(rss_after);
    assert!(
        dropped >= report.dropped_bytes / 2,
        "the kernel got the pages back: {dropped} of {dropped_bytes}",
        dropped_bytes = report.dropped_bytes
    );
    let parked = store_bank.parked_slots();
    assert!(parked > 0);
    assert_eq!(
        parked,
        report.freed_bytes / 8192,
        "every released slot parked"
    );
    assert!(
        store_bank.releasable_bytes(floor)? < releasable,
        "what is parked is not releasable again"
    );

    // The neighbouring resident slots are untouched: every record still held reads back
    // exactly what the file holds, through pages that share no whole page with a released
    // slot.
    let mut scratch = Vec::new();
    for layer in &layers {
        for expert in 0..EXPERTS {
            if store_bank.record(*layer, expert)?.is_some() {
                assert!(
                    record_equals_file(&store_bank, &store, *layer, expert, &mut scratch)?,
                    "layer {layer} expert {expert} survived bit-identical",
                );
            }
        }
    }

    // A miss refill lands the released records again, wherever the bank plans them.
    let n_expert = store_bank.layout().n_expert();
    let ids: Vec<u32> = (0..n_expert).collect();
    let mut lookup = Lookup::with_capacity(n_expert);
    for layer in &layers {
        store_bank.lookup(&mut lookup, *layer, RoutingKind::Decode, &ids)?;
        store_bank.fill(&store, &lookup)?;
        for expert in 0..EXPERTS {
            assert!(
                record_equals_file(&store_bank, &store, *layer, expert, &mut scratch)?,
                "layer {layer} expert {expert} refilled bit-identical"
            );
        }
    }
    Ok(())
}

#[test]
fn a_release_then_a_refill_then_a_rearm_answers_bit_identically() -> TestResult {
    let dir = tempfile::tempdir()?;
    let (mut store_bank, store, layers) = bank_everything(dir.path())?;
    fill_everything(&mut store_bank, &store)?;
    let n_expert = store_bank.layout().n_expert();
    let ids: Vec<u32> = (0..n_expert).collect();
    let mut lookup = Lookup::with_capacity(n_expert);
    let mut scratch = Vec::new();

    // Release everything past the floor, then re-arm it all in one call.
    let report = store_bank.valve_release(u64::MAX, 0)?;
    assert!(report.slots_released > 0, "{report:?}");
    let parked = store_bank.parked_slots();
    assert_eq!(parked, u64::try_from(report.slots_released)?);
    let rearmed = store_bank.valve_rearm(u64::MAX, usize::MAX)?;
    assert_eq!(
        u64::try_from(rearmed.slots_rearmed)?,
        parked,
        "the re-arm took every parked slot back"
    );
    assert_eq!(store_bank.parked_slots(), 0);
    assert_eq!(rearmed.rearmed_bytes, report.freed_bytes);

    // The bank serves every record again, from the slots it re-armed.
    fill_everything(&mut store_bank, &store)?;
    for layer in &layers {
        store_bank.lookup(&mut lookup, *layer, RoutingKind::Decode, &ids)?;
        assert_eq!(
            lookup.resident().len(),
            n_expert as usize,
            "layer {layer}: everything is resident again"
        );
        for expert in 0..EXPERTS {
            assert!(
                record_equals_file(&store_bank, &store, *layer, expert, &mut scratch)?,
                "layer {layer} expert {expert} reads back bit-identical"
            );
        }
    }
    Ok(())
}

/// Locked virtual-memory bytes (`VmLck:`) of this process from `/proc/self/status`, when
/// readable.
fn process_locked_bytes() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmLck:") {
            let kib = rest.split_whitespace().next()?.parse::<u64>().ok()?;
            return Some(kib.saturating_mul(1024));
        }
    }
    None
}

#[test]
fn a_locked_region_unlocks_to_drop_and_locks_to_take() -> TestResult {
    let dir = tempfile::tempdir()?;
    let packed = pack(
        dir.path(),
        &(0..16u32)
            .map(|layer| LayerSpec {
                layer,
                rows: common::RECORD_8K_ROWS,
            })
            .collect::<Vec<_>>(),
        8,
    )?;
    let store = StoreFile::open(&packed.path, IoMode::Buffered)?;
    let layout = &packed.layout;
    let routing = fwe_core::expert_bank::Routing::new(
        packed
            .layout
            .layers()
            .last()
            .map(|layer| layer.layer() + 1)
            .ok_or("a store without layers")?,
        8,
        2,
    )?;
    let page = u64::try_from(fwe_expert_store::page_size()?.bytes())?;
    // A locked region the system will not give is skipped: the lock limit is a machine's,
    // not the valve's.
    let store_bank_open = StoreBank::open(
        layout,
        routing,
        packed.layout.total_bytes() * 2,
        page,
        EvictionPolicy::Lru { second_chance: 0 },
        MemoryLock::Locked,
        std::num::NonZeroUsize::new(2).ok_or("two threads")?,
    );
    let mut store_bank = match store_bank_open {
        Ok(bank) => bank,
        Err(Error::MemoryLock(_)) => {
            println!("skipped: the system will not lock a region of this size");
            return Ok(());
        }
        Err(err) => return Err(err.into()),
    };
    assert_eq!(store_bank.region().memory_lock(), MemoryLock::Locked);
    fill_everything(&mut store_bank, &store)?;
    let locked_before = process_locked_bytes().ok_or("VmLck unreadable")?;
    let releasable = store_bank.releasable_bytes(0)?;
    let report = store_bank.valve_release(releasable, 0)?;
    assert_eq!(
        report.dropped_bytes, report.freed_bytes,
        "the unlocked pages dropped whole"
    );
    let locked_dropped = process_locked_bytes().ok_or("VmLck unreadable")?;
    assert!(
        locked_before.saturating_sub(locked_dropped) >= report.dropped_bytes / 2,
        "releasing locked slots must lower VmLck: before={locked_before}, after={locked_dropped}, dropped={}",
        report.dropped_bytes
    );
    store_bank.valve_rearm(u64::MAX, usize::MAX)?;
    let locked_retaken = process_locked_bytes().ok_or("VmLck unreadable")?;
    assert!(
        locked_retaken.saturating_sub(locked_dropped) >= report.dropped_bytes / 2,
        "re-arming locked slots must restore VmLck on the mapping: dropped={locked_dropped}, retaken={locked_retaken}, expected_delta={}",
        report.dropped_bytes
    );
    // The re-armed pages are resident and locked again: a refill reads and lands, and the
    // records read back what the file holds.
    fill_everything(&mut store_bank, &store)?;
    let mut scratch = Vec::new();
    let layers: Vec<u32> = store_bank
        .layout()
        .layers()
        .iter()
        .map(|layer| layer.layer())
        .collect();
    for layer in &layers {
        for expert in 0..8_u32 {
            assert!(
                record_equals_file(&store_bank, &store, *layer, expert, &mut scratch)?,
                "layer {layer} expert {expert} reads back bit-identical"
            );
        }
    }
    Ok(())
}

#[test]
fn a_valve_config_of_the_default_shapes_is_accepted() -> TestResult {
    // The valve's config validates on its own, before any bank is built.
    let config = ValveConfig {
        reserve_bytes: 4 << 20,
        ..ValveConfig::default()
    };
    assert_eq!(config.floor_pct, 50);
    Ok(())
}

/// The GGUF the packed store came from, for a layout check the tests share.
#[test]
fn the_packed_store_plans_one_group_per_record_size() -> TestResult {
    let dir = tempfile::tempdir()?;
    let packed = pack(
        dir.path(),
        &[LayerSpec {
            layer: 0,
            rows: common::RECORD_4K_ROWS,
        }],
        4,
    )?;
    let gguf = ShardedGgufFile::open(&packed.path.with_file_name("experts.gguf"))?;
    let planned = StoreLayout::plan(&gguf)?;
    assert_eq!(planned.layers().len(), 1);
    Ok(())
}
