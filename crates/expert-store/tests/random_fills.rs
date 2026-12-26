//! Ten thousand random fills over a store of a few thousand records, with random bank sizes
//! and routings and injected read failures: every fill is compared with the file, and the same
//! seed gives the same final bank contents.

mod common;

use std::num::{NonZeroU32, NonZeroUsize};
use std::sync::atomic::{AtomicU64, Ordering};

use common::{LayerSpec, PackedStore, RECORD_8K_ROWS, TestResult, pack};
use fwe_core::expert_bank::{EvictionPolicy, Routing, RoutingKind};
use fwe_expert_store::aligned::page_size;
use fwe_expert_store::bank::{Lookup, StoreBank};
use fwe_expert_store::error::Error;
use fwe_expert_store::file::{IoMode, RecordSource, StoreFile};
use fwe_expert_store::region::MemoryLock;
use fwe_expert_store::rng::SplitMix64;
use fwe_formats::expert_store::ExpertStore;

const LAYERS: u32 = 24;
const EXPERTS: u32 = 192;
const ROWS: u32 = RECORD_8K_ROWS;
const BANKS: u32 = 8;
const FILLS: u64 = 10_000;
/// The most one bank's region takes.
const BANK_ROOM: u64 = 64 << 20;
/// Fills between two checks of every resident record of a bank.
const CHECK_EVERY: u64 = 625;
const FNV_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// The store file, refusing about one read in twenty-nine (by layer, expert and step) after
/// writing a hundred bytes into the slot, as a read that fails on the way can.
struct Flaky<'a> {
    file: &'a StoreFile,
    step: AtomicU64,
}

impl RecordSource for Flaky<'_> {
    fn read_record(&self, layer: u32, expert: u32, dst: &mut [u8]) -> Result<(), Error> {
        let mix = (u64::from(layer) * 31
            + u64::from(expert) * 7
            + self.step.load(Ordering::Relaxed) * 13)
            % 29;
        if mix == 0 {
            dst[..100].fill(0xEE);
            return Err(Error::Io(std::io::Error::other("an injected read failure")));
        }
        self.file.read_record(layer, expert, dst)
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
struct Outcome {
    /// FNV-1a over each bank's resident records at the end, in layer and expert order.
    contents: Vec<u64>,
    /// Fills whose reads all landed.
    landed: u64,
    /// Fills with a refused read.
    failed: u64,
    /// Lookups the bank refused.
    refused: u64,
}

/// Every record the bank holds is exactly the file's record of its expert.
fn check_resident_records(
    store_bank: &StoreBank,
    reference: &ExpertStore,
    scratch: &mut [u8],
) -> TestResult {
    for layer in 0..LAYERS {
        for expert in 0..EXPERTS {
            if let Some(bytes) = store_bank.record(layer, expert)? {
                reference.read_record(layer, expert, scratch)?;
                if bytes != scratch {
                    return Err(format!(
                        "layer {layer} expert {expert}: the bank holds other bytes"
                    )
                    .into());
                }
            }
        }
    }
    Ok(())
}

/// FNV-1a over what the bank holds resident, in layer and expert order.
fn contents(store_bank: &StoreBank) -> Result<u64, Box<dyn std::error::Error>> {
    let mut digest = FNV_BASIS;
    for layer in 0..LAYERS {
        for expert in 0..EXPERTS {
            match store_bank.record(layer, expert)? {
                None => digest = digest.wrapping_mul(FNV_PRIME),
                Some(bytes) => {
                    digest = (digest ^ u64::from(u8::MAX)).wrapping_mul(FNV_PRIME);
                    for word in bytes.as_chunks::<8>().0 {
                        let word = u64::from_le_bytes(*word);
                        digest = (digest ^ word).wrapping_mul(FNV_PRIME);
                    }
                }
            }
        }
    }
    Ok(digest)
}

/// Drives `FILLS` lookups and fills through random banks from one seed.
fn drive(
    store: &PackedStore,
    reference: &ExpertStore,
    seed: u64,
) -> Result<Outcome, Box<dyn std::error::Error>> {
    let page = u64::try_from(page_size()?.bytes())?;
    let record = usize::try_from(store.layout.layers()[0].record_size())?;
    let file = StoreFile::open(&store.path, IoMode::Buffered)?;
    let flaky = Flaky {
        file: &file,
        step: AtomicU64::new(0),
    };
    let mut rng = SplitMix64::new(seed);
    let mut outcome = Outcome::default();
    let quota = FILLS / u64::from(BANKS);
    let mut ids = Vec::new();
    let mut lookup = Lookup::with_capacity(EXPERTS);
    let mut scratch = vec![0u8; record];

    for index in 0..BANKS {
        // A random bank: a log-uniform count of slots, a stride of one, two or four pages, a
        // policy, a width and a thread count.
        let stride = (page << rng.below(3)).max(8192);
        let room = (BANK_ROOM / stride).min(4095);
        let log = rng.below(13);
        let wanted = if log == 0 {
            u64::from(rng.below(2))
        } else {
            (1 << log) - 1 + u64::from(rng.below(1 << log))
        };
        let policy = match rng.below(4) {
            0 | 1 => EvictionPolicy::Lfu {
                half_life: NonZeroU32::new(1 + rng.below(4096)).ok_or("a half life")?,
            },
            2 => EvictionPolicy::Lru {
                second_chance: u8::try_from(rng.below(6))?,
            },
            _ => EvictionPolicy::Lru { second_chance: 0 },
        };
        let n_used = 1 + rng.below(12);
        let threads =
            NonZeroUsize::new(usize::try_from(1 + rng.below(3))?).ok_or("a thread count")?;
        let mut store_bank = StoreBank::open(
            &store.layout,
            Routing::new(LAYERS, EXPERTS, n_used)?,
            (wanted.min(room) + 1) * stride,
            stride,
            policy,
            MemoryLock::Unlocked,
            threads,
        )?;

        let mut done = 0u64;
        while done < quota {
            let layer = rng.below(LAYERS);
            let kind = match rng.below(10) {
                0..=5 => RoutingKind::Decode,
                6..=7 => RoutingKind::DecodeColumns,
                8 => RoutingKind::PromptBank,
                _ => RoutingKind::PromptStaged,
            };
            let n = match kind {
                RoutingKind::Decode | RoutingKind::Applied => n_used,
                RoutingKind::DecodeColumns => n_used * (1 + rng.below(4)),
                RoutingKind::PromptBank => n_used * (1 + rng.below(6)),
                RoutingKind::PromptStaged => rng.below(2 * n_used),
            };
            ids.clear();
            ids.extend((0..n).map(|_| rng.below(EXPERTS)));
            if let Err(err) = store_bank.lookup(&mut lookup, layer, kind, &ids) {
                // Only the bank's refusals: more distinct experts than the group has slots, or
                // nothing evictable.
                assert!(matches!(err, Error::Bank(_)), "{err}");
                outcome.refused += 1;
                continue;
            }
            if !matches!(kind, RoutingKind::Decode | RoutingKind::DecodeColumns) {
                continue;
            }
            done += 1;
            flaky
                .step
                .store(u64::from(index) * quota + done, Ordering::Relaxed);

            let whole = match store_bank.fill(&flaky, &lookup) {
                Ok(filled) => {
                    outcome.landed += 1;
                    // What the fill says it read and skipped is the lookup's slotted misses.
                    let slotted = lookup
                        .misses()
                        .iter()
                        .filter(|miss| miss.slot.is_some())
                        .count();
                    assert_eq!(
                        filled.read + filled.skipped,
                        slotted,
                        "seed {seed}, bank {index}, fill {done}: the fill's count"
                    );
                    assert_eq!(
                        filled.skipped, 0,
                        "seed {seed}, bank {index}, fill {done}: nothing landed since this lookup"
                    );
                    true
                }
                Err(Error::Read { expert, .. }) => {
                    outcome.failed += 1;
                    // The refused read's assignment is voided: nothing is resident, no slot is
                    // held.
                    assert_eq!(
                        store_bank.expert_bank().assigned_slot(layer, expert)?,
                        None,
                        "seed {seed}, bank {index}, fill {done}: a failed read kept its assignment"
                    );
                    assert_eq!(
                        store_bank.record(layer, expert)?,
                        None,
                        "seed {seed}, bank {index}, fill {done}: a failed read left a record resident"
                    );
                    false
                }
                Err(err) => return Err(err.into()),
            };

            // Every selected expert that has a slot: a resident one holds the file's bytes, and
            // after a fill that landed whole all of them are resident.
            let mut selected: Vec<u32> = lookup.resident().iter().map(|r| r.expert).collect();
            selected.extend(
                lookup
                    .misses()
                    .iter()
                    .filter(|miss| miss.slot.is_some())
                    .map(|miss| miss.expert),
            );
            for expert in selected {
                reference.read_record(layer, expert, &mut scratch)?;
                match store_bank.record(layer, expert)? {
                    Some(bytes) if bytes != scratch => {
                        return Err(format!(
                            "seed {seed}, bank {index}, fill {done}: layer {layer} expert {expert} holds other bytes"
                        )
                        .into());
                    }
                    None if whole => {
                        return Err(format!(
                            "seed {seed}, bank {index}, fill {done}: layer {layer} expert {expert} did not land"
                        )
                        .into());
                    }
                    _ => {}
                }
            }
            if done.is_multiple_of(CHECK_EVERY) {
                check_resident_records(&store_bank, reference, &mut scratch)?;
            }
        }
        check_resident_records(&store_bank, reference, &mut scratch)?;
        outcome.contents.push(contents(&store_bank)?);
    }
    Ok(outcome)
}

#[test]
fn ten_thousand_random_fills_land_file_bytes_and_the_same_seed_gives_the_same_bank() -> TestResult {
    let dir = tempfile::tempdir()?;
    let layers: Vec<LayerSpec> = (0..LAYERS)
        .map(|layer| LayerSpec { layer, rows: ROWS })
        .collect();
    let store = pack(dir.path(), &layers, EXPERTS)?;
    assert_eq!(
        store.layout.layers().len() * store.n_expert as usize,
        4608,
        "a store of a few thousand records"
    );
    let reference = ExpertStore::open(&store.path)?;

    let seed = 0x5eed;
    let first = drive(&store, &reference, seed)?;
    let again = drive(&store, &reference, seed)?;
    assert_eq!(first, again, "the same seed must give the same banks");
    assert_eq!(first.landed + first.failed, FILLS);
    assert!(first.failed > 0, "the injected read failures never fired");
    assert_eq!(first.contents.len(), BANKS as usize);

    let other = drive(&store, &reference, seed + 1)?;
    assert_ne!(first.contents, other.contents);

    let combined = first.contents.iter().fold(FNV_BASIS, |digest, &bank| {
        (digest ^ bank).wrapping_mul(FNV_PRIME)
    });
    eprintln!(
        "seed {seed:#x}: {} fills, {} landed, {} failed, {} refused; the {} banks' resident records at the end digest to {combined:016x}",
        first.landed + first.failed,
        first.landed,
        first.failed,
        first.refused,
        first.contents.len()
    );
    Ok(())
}
