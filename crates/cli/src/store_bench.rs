//! `fwe bench-store`: reads a store through a bank and reports, as one JSON line, how many
//! records and gigabytes a second landed, the hit rate, and the p50 and p99 of one record
//! read's latency. The field names are in `crates/expert-store/README.md`.

use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use fwe_core::expert_bank::{EvictionPolicy, Routing, RoutingKind};
use fwe_expert_store::aligned::page_size;
use fwe_expert_store::bank::{Lookup, StoreBank};
use fwe_expert_store::error::Error;
use fwe_expert_store::file::{IoMode, RecordSource, StoreFile};
use fwe_expert_store::region::MemoryLock;
use fwe_expert_store::rng::SyntheticRoutings;
use fwe_formats::expert_store::{StoreLayer, read_snapshot_file, write_snapshot_file};
use serde_json::json;

use crate::bank_bench::parse_policy;

/// The most record reads a run times: each keeps one timestamp, 8 bytes, so the log is at
/// most 32 MiB.
const MAX_TIMED_READS: u64 = 1 << 22;
/// Lookups a run drives unless told otherwise.
const DEFAULT_STEPS: u64 = 2048;
/// The policy a run uses unless told otherwise.
const DEFAULT_POLICY: &str = "lfu:262144";

/// The usage, ending in the bound on timed reads, which is [`MAX_TIMED_READS`].
fn usage() -> String {
    format!(
        "usage: fwe bench-store <store.k3xs> --bank-mib N --threads T [--steps N] [--seed N] \
         [--policy lfu:HALF_LIFE|lru:SECOND_CHANCE] [--slot-align BYTES] [--n-used N] [--n-layer N] [--direct] \
         [--snapshot <bank.k3sn>] \
         (--steps times --n-used at most {MAX_TIMED_READS} timed reads)"
    )
}

struct Args {
    store: String,
    bank_mib: u64,
    threads: NonZeroUsize,
    steps: u64,
    seed: u64,
    policy: EvictionPolicy,
    policy_text: String,
    slot_align: Option<u64>,
    n_used: u32,
    n_layer: Option<u32>,
    direct: bool,
    /// The record reads the run times: `steps` lookups of `n_used` experts, at most
    /// [`MAX_TIMED_READS`].
    timed: u64,
    /// The bank snapshot the run restores warm from before it times anything, and writes
    /// back when the timed loop is done (`--snapshot <bank.k3sn>`).
    snapshot: Option<String>,
}

/// The record reads a run times, one timestamp each: at most [`MAX_TIMED_READS`]. A product
/// that overflows is over the bound too.
fn timed_reads(steps: u64, n_used: u32) -> Result<u64, String> {
    steps
        .checked_mul(u64::from(n_used))
        .filter(|&reads| reads <= MAX_TIMED_READS)
        .ok_or_else(|| {
            format!(
                "{steps} steps of {n_used} experts time more than {MAX_TIMED_READS} reads\n{}",
                usage()
            )
        })
}

fn parse_args(args: &[String]) -> Result<Args, String> {
    let mut store = None;
    let mut bank_mib = None;
    let mut threads = None;
    let mut steps = DEFAULT_STEPS;
    let mut seed = 1;
    let mut policy = parse_policy(DEFAULT_POLICY)?;
    let mut policy_text = DEFAULT_POLICY.to_owned();
    let mut slot_align = None;
    let mut n_used = 8;
    let mut n_layer = None;
    let mut direct = false;
    let mut snapshot = None;
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        if arg == "--direct" {
            direct = true;
            continue;
        }
        if !arg.starts_with("--") {
            if store.replace(arg.clone()).is_some() {
                return Err(usage());
            }
            continue;
        }
        let value = it
            .next()
            .ok_or_else(|| format!("{arg} needs a value\n{}", usage()))?;
        let num = |v: &str| {
            v.parse::<u64>()
                .map_err(|_| format!("{arg} takes a number, not `{v}`"))
        };
        let num32 = |v: &str| {
            v.parse::<u32>()
                .map_err(|_| format!("{arg} takes a number, not `{v}`"))
        };
        match arg.as_str() {
            "--bank-mib" => bank_mib = Some(num(value)?),
            "--threads" => {
                let count =
                    usize::try_from(num(value)?).map_err(|_| format!("{arg} is too large"))?;
                threads = Some(
                    NonZeroUsize::new(count)
                        .ok_or_else(|| format!("{arg} takes a count of at least 1"))?,
                );
            }
            "--steps" => steps = num(value)?,
            "--seed" => seed = num(value)?,
            "--policy" => {
                policy = parse_policy(value)?;
                policy_text = value.to_owned();
            }
            "--slot-align" => slot_align = Some(num(value)?),
            "--n-used" => n_used = num32(value)?,
            "--n-layer" => n_layer = Some(num32(value)?),
            "--snapshot" => snapshot = Some(value.to_owned()),
            _ => return Err(format!("unknown option {arg}\n{}", usage())),
        }
    }
    let timed = timed_reads(steps, n_used)?;
    match (store, bank_mib, threads) {
        (Some(store), Some(bank_mib), Some(threads)) => Ok(Args {
            store,
            bank_mib,
            threads,
            steps,
            seed,
            policy,
            policy_text,
            slot_align,
            n_used,
            n_layer,
            direct,
            timed,
            snapshot,
        }),
        _ => Err(usage()),
    }
}

/// The store file, timing every record read into a fixed log of nanoseconds.
struct TimedReads<'a> {
    file: &'a StoreFile,
    nanos: Box<[AtomicU64]>,
    next: AtomicUsize,
}

impl RecordSource for TimedReads<'_> {
    fn read_record(&self, layer: u32, expert: u32, dst: &mut [u8]) -> Result<(), Error> {
        let started = Instant::now();
        let result = self.file.read_record(layer, expert, dst);
        let nanos = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let at = self.next.fetch_add(1, Ordering::Relaxed);
        if let Some(sample) = self.nanos.get(at) {
            sample.store(nanos, Ordering::Relaxed);
        }
        result
    }
}

/// The `p`-th percentile (0 to 100) of `sorted` nanoseconds, by nearest rank, in microseconds.
#[allow(clippy::cast_precision_loss)]
fn percentile(sorted: &[u64], p: u64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let rank = (u128::from(p) * u128::try_from(sorted.len()).unwrap_or(u128::MAX)).div_ceil(100);
    let at = usize::try_from(rank - 1).unwrap_or(0);
    sorted[at] as f64 / 1000.0
}

/// One JSON line. `seconds` is the wall time of the lookups and their fills; a read's latency
/// is measured around the read itself, on the thread that performs it.
#[allow(clippy::cast_precision_loss)]
pub(crate) fn cmd_bench_store(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let a = parse_args(args)?;
    let io_mode = if a.direct {
        IoMode::Direct
    } else {
        IoMode::Buffered
    };
    let file = StoreFile::open(Path::new(&a.store), io_mode)?;
    let layout = file.layout();
    let layers: Vec<u32> = layout.layers().iter().map(StoreLayer::layer).collect();
    let n_layer = match a.n_layer {
        Some(n) => n,
        None => layers
            .iter()
            .copied()
            .max()
            .ok_or("the store has no layers")?
            .checked_add(1)
            .ok_or("a layer count overflow")?,
    };
    let slot_align = match a.slot_align {
        Some(n) => n,
        None => u64::try_from(page_size()?.bytes())?,
    };
    let budget = a
        .bank_mib
        .checked_mul(1 << 20)
        .ok_or("--bank-mib too large")?;
    let n_expert = layout.n_expert();
    let mut store_bank = StoreBank::open(
        layout,
        Routing::new(n_layer, n_expert, a.n_used)?,
        budget,
        slot_align,
        a.policy,
        MemoryLock::Unlocked,
        a.threads,
    )?;
    let slots: Vec<u32> = store_bank
        .geometry()
        .groups()
        .iter()
        .map(|group| group.n_slots())
        .collect();
    let mut routings = SyntheticRoutings::new(a.seed, &layers, n_expert, a.n_used)?;
    let timed = TimedReads {
        file: &file,
        nanos: (0..a.timed).map(|_| AtomicU64::new(0)).collect(),
        next: AtomicUsize::new(0),
    };

    // A snapshot that exists is the bank's starting state; the timed loop then measures how
    // much a warm bank still reads. A missing one starts cold, and the timed loop's end
    // writes it.
    let mut snapshot_restored: Option<u64> = None;
    if let Some(snapshot) = &a.snapshot {
        let path = Path::new(snapshot);
        match std::fs::metadata(path) {
            Ok(_) => {
                let saved = read_snapshot_file(path)?;
                let restored = store_bank.restore_snapshot(&file, &saved)?;
                snapshot_restored = Some(u64::try_from(restored.records)?);
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(err.into()),
        }
    }

    let mut lookup = Lookup::with_capacity(n_expert);
    let mut ids = Vec::with_capacity(usize::try_from(a.n_used)?);
    let (mut selected, mut hits, mut records, mut bytes) = (0u64, 0u64, 0u64, 0u64);
    let started = Instant::now();
    for _ in 0..a.steps {
        ids.clear();
        let layer = routings.next(&mut ids);
        store_bank.lookup(&mut lookup, layer, RoutingKind::Decode, &ids)?;
        selected += u64::try_from(lookup.selected())?;
        hits += u64::try_from(lookup.resident().len())?;
        let record = layout
            .layer(layer)
            .map(StoreLayer::record_size)
            .ok_or("a layer of the store")?;
        let filled = store_bank.fill(&timed, &lookup)?;
        records += u64::try_from(filled.read)?;
        bytes += u64::try_from(filled.read)?
            .checked_mul(record)
            .ok_or("a byte count overflow")?;
    }
    let seconds = started.elapsed().as_secs_f64();
    if let Some(snapshot) = &a.snapshot {
        let saved = store_bank.capture_snapshot()?;
        write_snapshot_file(Path::new(snapshot), &saved)?;
    }

    let taken = timed.next.load(Ordering::Relaxed).min(timed.nanos.len());
    let mut samples: Vec<u64> = timed
        .nanos
        .iter()
        .take(taken)
        .map(|sample| sample.load(Ordering::Relaxed))
        .collect();
    samples.sort_unstable();
    if u64::try_from(samples.len())? != records {
        return Err(format!(
            "{} record reads landed but {} were timed",
            records,
            samples.len()
        )
        .into());
    }

    let mut report = json!({
            "io": if a.direct { "direct" } else { "buffered" },
            "bank_mib": a.bank_mib,
            "slot_align": slot_align,
            "policy": a.policy_text,
            "threads": a.threads.get(),
            "steps": a.steps,
            "seed": a.seed,
            "layers": layers.len(),
            "experts": n_expert,
            "n_used": a.n_used,
            "slots": slots,
            "selected": selected,
            "hits": hits,
            "hit_rate": if selected > 0 { hits as f64 / selected as f64 } else { 0.0 },
            "records_read": records,
            "bytes_read": bytes,
            "seconds": seconds,
            "records_per_second": records as f64 / seconds,
            "gigabytes_per_second": bytes as f64 / 1e9 / seconds,
            "p50_read_us": percentile(&samples, 50),
            "p99_read_us": percentile(&samples, 99),
    });
    if let Some(restored) = snapshot_restored {
        report["snapshot_restored"] = json!(restored);
    }
    println!("{}", serde_json::to_string(&report)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args<const N: usize>(values: [&str; N]) -> Vec<String> {
        values.iter().map(|value| (*value).to_owned()).collect()
    }

    #[test]
    fn arguments_parse_and_the_usage_is_enforced() -> Result<(), String> {
        let a = parse_args(&args(["store.k3xs", "--bank-mib", "64", "--threads", "3"]))?;
        assert_eq!(a.bank_mib, 64);
        assert_eq!(a.threads.get(), 3);
        assert_eq!(a.steps, DEFAULT_STEPS);
        assert_eq!(a.seed, 1);
        assert_eq!(a.n_used, 8);
        assert_eq!(a.policy, parse_policy(DEFAULT_POLICY)?);
        assert_eq!(a.policy_text, DEFAULT_POLICY);
        assert!(a.slot_align.is_none() && a.n_layer.is_none() && !a.direct);
        assert_eq!(a.timed, DEFAULT_STEPS * 8);

        // The timing log is bounded: `--steps` times `--n-used` at most MAX_TIMED_READS. The
        // refusal names the bound, and so does the usage it ends with.
        let parse = |steps: &str, n_used: &str| {
            parse_args(&args([
                "s",
                "--bank-mib",
                "1",
                "--threads",
                "1",
                "--steps",
                steps,
                "--n-used",
                n_used,
            ]))
        };
        let at_limit = (MAX_TIMED_READS / 8).to_string();
        assert_eq!(parse(&at_limit, "8")?.timed, MAX_TIMED_READS);
        let over_limit = (MAX_TIMED_READS / 8 + 1).to_string();
        let wraps_to_zero = (1_u64 << 61).to_string();
        let most = u64::MAX.to_string();
        for (steps, n_used) in [(&over_limit, "8"), (&wraps_to_zero, "8"), (&most, "8")] {
            assert_eq!(
                parse(steps, n_used).err(),
                Some(format!(
                    "{steps} steps of {n_used} experts time more than {MAX_TIMED_READS} reads\n{}",
                    usage()
                )),
                "{steps} steps of {n_used}"
            );
        }
        for (steps, n_used, timed) in [("0", "8", 0), ("1", "1", 1), ("1", "8", 8)] {
            assert_eq!(
                parse(steps, n_used)?.timed,
                timed,
                "{steps} steps of {n_used}"
            );
        }

        let direct = parse_args(&args([
            "s",
            "--bank-mib",
            "1",
            "--threads",
            "1",
            "--direct",
            "--steps",
            "10",
            "--seed",
            "2",
            "--slot-align",
            "65536",
            "--n-used",
            "4",
            "--n-layer",
            "46",
            "--policy",
            "lru:3",
        ]))?;
        assert!(direct.direct);
        assert_eq!((direct.steps, direct.seed), (10, 2));
        assert_eq!(
            (direct.slot_align, direct.n_used, direct.n_layer),
            (Some(65536), 4, Some(46))
        );
        assert_eq!(direct.policy, EvictionPolicy::Lru { second_chance: 3 });

        for bad in [
            args([]),
            args(["s", "--bank-mib", "1"]),
            args(["s", "--threads", "2"]),
            args(["s", "--bank-mib", "1", "--threads", "0"]),
            args(["s", "--bank-mib", "1", "--threads", "2", "--seed", "x"]),
            args(["s", "--bank-mib", "1", "--threads", "2", "--threads"]),
            args(["s", "--bank-mib", "1", "--threads", "2", "--other", "1"]),
            args(["s", "t", "--bank-mib", "1", "--threads", "2"]),
        ] {
            assert!(parse_args(&bad).is_err(), "{bad:?}");
        }
        Ok(())
    }

    #[test]
    fn the_snapshot_flag_parses_and_lands_in_the_args() -> Result<(), String> {
        let a = parse_args(&args([
            "store.k3xs",
            "--bank-mib",
            "64",
            "--threads",
            "2",
            "--snapshot",
            "bank.k3sn",
        ]))?;
        assert_eq!(a.snapshot.as_deref(), Some("bank.k3sn"));
        let bare = parse_args(&args(["store.k3xs", "--bank-mib", "64", "--threads", "2"]))?;
        assert_eq!(bare.snapshot, None);
        // A missing value is refused like every other flag's.
        let missing = parse_args(&args([
            "store.k3xs",
            "--bank-mib",
            "64",
            "--threads",
            "2",
            "--snapshot",
        ]));
        assert!(missing.is_err());
        Ok(())
    }

    #[test]
    fn percentiles_take_the_nearest_rank() {
        assert_eq!(percentile(&[], 50), 0.0);
        // Ten, twenty, thirty and forty microseconds, in nanoseconds.
        let sorted = [10_000u64, 20_000, 30_000, 40_000];
        assert_eq!(percentile(&sorted, 50), 20.0);
        assert_eq!(percentile(&sorted, 99), 40.0);
        assert_eq!(percentile(&sorted, 100), 40.0);
    }
}
