//! `fwe bench-bank`: replays a routing trace through an expert bank and reports its hit rate.

use std::num::NonZeroU32;
use std::path::Path;

use fwe_core::expert_bank::{BankGeometry, BankGroupLayout, EvictionPolicy, ExpertBank, Routing};
use fwe_formats::expert_store::STORE_ALIGN;
use fwe_formats::io::read_bounded;
use fwe_formats::routing_trace::{Consumer, TraceLimits, TraceReader, replay_as};

const USAGE: &str =
    "usage: fwe bench-bank <trace> --bank-mib N --policy lfu:HALF_LIFE|lru:SECOND_CHANCE \
--group LAYERS:PAYLOAD_BYTES [--group ...] [--slot-align BYTES (default: the page size)] [--n-expert N] [--n-used N] \
[--n-layer N] [--max-ids N (default 1048576)] [--consumer recorded|synchronous]
  LAYERS is a comma list of layers and ranges (3-10,13-43); PAYLOAD_BYTES is one expert's \
tensor bytes (its store record is that rounded up to 4096)";

/// Largest trace read whole.
const MAX_TRACE_BYTES: u64 = 16 << 30;

struct Args {
    trace: String,
    bank_mib: u64,
    policy: EvictionPolicy,
    groups: Vec<BankGroupLayout>,
    slot_align: u64,
    n_expert: u32,
    n_used: u32,
    n_layer: u32,
    max_ids: u32,
    consumer: Consumer,
}

fn parse_layers(s: &str) -> Result<Vec<u32>, String> {
    let mut out = Vec::new();
    for part in s.split(',') {
        let bad = || format!("bad layer list `{s}`");
        match part.split_once('-') {
            Some((a, b)) => {
                let (a, b): (u32, u32) =
                    (a.parse().map_err(|_| bad())?, b.parse().map_err(|_| bad())?);
                if a > b {
                    return Err(bad());
                }
                out.extend(a..=b);
            }
            None => out.push(part.parse().map_err(|_| bad())?),
        }
    }
    Ok(out)
}

pub(crate) fn parse_policy(s: &str) -> Result<EvictionPolicy, String> {
    let bad =
        || format!("bad policy `{s}`: lfu:HALF_LIFE (at least 1) or lru:SECOND_CHANCE (0 to 255)");
    match s.split_once(':') {
        Some(("lfu", h)) => Ok(EvictionPolicy::Lfu {
            half_life: h.parse::<NonZeroU32>().map_err(|_| bad())?,
        }),
        Some(("lru", c)) => Ok(EvictionPolicy::Lru {
            second_chance: c.parse().map_err(|_| bad())?,
        }),
        _ => Err(bad()),
    }
}

/// `--consumer`: the recorded kinds, or a consumer that applies its plan before it plans again.
fn parse_consumer(s: &str) -> Result<Consumer, String> {
    match s {
        "recorded" => Ok(Consumer::Recorded),
        "synchronous" => Ok(Consumer::Synchronous),
        other => Err(format!(
            "--consumer takes recorded or synchronous, not `{other}`"
        )),
    }
}

fn parse_args(args: &[String]) -> Result<Args, String> {
    // A slot starts on a page, whatever the kernel's page size is.
    let page = u64::try_from(
        fwe_expert_store::page_size()
            .map_err(|err| format!("could not read the OS page size: {err}"))?
            .bytes(),
    )
    .map_err(|_| "the OS page size does not fit")?;
    let mut trace = None;
    let mut bank_mib = None;
    let mut policy = None;
    let mut groups = Vec::new();
    let mut slot_align = page;
    let mut n_expert = 288;
    let mut n_used = 8;
    let mut n_layer = 46;
    let mut max_ids = 1 << 20;
    let mut consumer = Consumer::Recorded;
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        if !arg.starts_with("--") {
            if trace.replace(arg.clone()).is_some() {
                return Err(USAGE.into());
            }
            continue;
        }
        let value = it
            .next()
            .ok_or_else(|| format!("{arg} needs a value\n{USAGE}"))?;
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
            "--policy" => policy = Some(parse_policy(value)?),
            "--group" => {
                let (layers, payload) = value
                    .split_once(':')
                    .ok_or_else(|| format!("--group takes LAYERS:PAYLOAD_BYTES, not `{value}`"))?;
                let payload = num(payload)?;
                let record = payload
                    .checked_next_multiple_of(STORE_ALIGN)
                    .ok_or("--group payload too large")?;
                groups.push(
                    BankGroupLayout::new(parse_layers(layers)?, payload, record)
                        .map_err(|e| e.to_string())?,
                );
            }
            "--slot-align" => slot_align = num(value)?,
            "--n-expert" => n_expert = num32(value)?,
            "--n-used" => n_used = num32(value)?,
            "--n-layer" => n_layer = num32(value)?,
            "--max-ids" => max_ids = num32(value)?,
            "--consumer" => consumer = parse_consumer(value)?,
            _ => return Err(format!("unknown option {arg}\n{USAGE}")),
        }
    }
    match (trace, bank_mib, policy, groups.is_empty()) {
        (Some(trace), Some(bank_mib), Some(policy), false) => Ok(Args {
            trace,
            bank_mib,
            policy,
            groups,
            slot_align,
            n_expert,
            n_used,
            n_layer,
            max_ids,
            consumer,
        }),
        _ => Err(USAGE.into()),
    }
}

pub(crate) fn cmd_bench_bank(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let a = parse_args(args)?;
    let budget = a
        .bank_mib
        .checked_mul(1 << 20)
        .ok_or("--bank-mib too large")?;
    let routing = Routing::new(a.n_layer, a.n_expert, a.n_used)?;
    let geometry = BankGeometry::plan(budget, a.slot_align, routing, a.groups)?;
    for g in geometry.groups() {
        println!(
            "group of {} layers (first {}): record {} B, slot stride {} B, budget {} B, {} slots",
            g.layers().len(),
            g.layers()[0],
            g.record_bytes(),
            g.slot_stride(),
            g.budget_bytes(),
            g.n_slots()
        );
    }
    let data = read_bounded(Path::new(&a.trace), MAX_TRACE_BYTES)?;
    let limits = TraceLimits {
        n_layer: a.n_layer,
        n_expert: a.n_expert,
        max_ids: a.max_ids,
    };
    let mut reader = TraceReader::new(&data, limits);
    let mut bank = ExpertBank::new(&geometry, a.policy);
    let started = std::time::Instant::now();
    let report = replay_as(&mut reader, &mut bank, a.consumer)?;
    let damage = reader.damage();
    let [decode, columns, prompt_bank, prompt_staged] = report.records;
    println!(
        "records: {decode} decode, {columns} decode columns, {prompt_bank} prompt bank, {prompt_staged} prompt staged"
    );
    println!(
        "torn records skipped: {} ({} bytes), trailing bytes {}",
        damage.gaps, damage.gap_bytes, damage.trailing_bytes
    );
    println!(
        "consumer: {}",
        match a.consumer {
            Consumer::Recorded => "recorded",
            Consumer::Synchronous => "synchronous",
        }
    );
    println!(
        "decode: {} selected, {} hits, {} fills, hit rate {:.3} %",
        report.decode_selected,
        report.decode_hits,
        report.decode_fills,
        100.0 * report.decode_hit_rate()
    );
    println!(
        "prompt: {} selected, {} resident",
        report.prompt_selected, report.prompt_hits
    );
    println!("evicted: {}", bank.evicted());
    println!(
        "replay digest {:016x} ({:.1} s)",
        report.digest,
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_lists_take_ranges_and_singles() {
        assert_eq!(parse_layers("3-5,8,10-10"), Ok(vec![3, 4, 5, 8, 10]));
        assert!(parse_layers("5-3").is_err());
        assert!(parse_layers("3,,4").is_err());
    }

    #[test]
    fn policies_parse_with_their_knob() {
        assert_eq!(
            parse_policy("lru:3"),
            Ok(EvictionPolicy::Lru { second_chance: 3 })
        );
        assert!(matches!(
            parse_policy("lfu:262144"),
            Ok(EvictionPolicy::Lfu { half_life }) if half_life.get() == 262_144
        ));
        for bad in ["lfu:0", "lru:256", "lfu", "mru:1"] {
            assert!(parse_policy(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn consumers_parse_by_their_name() -> Result<(), String> {
        let args = |consumer: &str| -> Result<Consumer, String> {
            let args = [
                "t",
                "--bank-mib",
                "1",
                "--policy",
                "lru:0",
                "--group",
                "0-1:5000",
                "--consumer",
                consumer,
            ]
            .map(str::to_owned);
            Ok(parse_args(&args)?.consumer)
        };
        assert_eq!(args("recorded")?, Consumer::Recorded);
        assert_eq!(args("synchronous")?, Consumer::Synchronous);
        let bare = [
            "t",
            "--bank-mib",
            "1",
            "--policy",
            "lru:0",
            "--group",
            "0-1:5000",
        ]
        .map(str::to_owned);
        assert_eq!(parse_args(&bare)?.consumer, Consumer::Recorded);
        let refused = parse_args(
            &[
                "t",
                "--bank-mib",
                "1",
                "--policy",
                "lru:0",
                "--group",
                "0-1:5000",
                "--consumer",
                "sync",
            ]
            .map(str::to_owned),
        );
        assert!(
            refused
                .err()
                .is_some_and(|why| why.contains("recorded or synchronous"))
        );
        Ok(())
    }

    #[test]
    fn a_group_record_is_its_payload_rounded_to_the_store_alignment() -> Result<(), String> {
        let args: Vec<String> = [
            "t",
            "--bank-mib",
            "1",
            "--policy",
            "lru:0",
            "--group",
            "0-1:5000",
        ]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
        let a = parse_args(&args)?;
        let routing = Routing::new(2, 288, 8).map_err(|e| e.to_string())?;
        let g = BankGeometry::plan(1 << 20, 4096, routing, a.groups).map_err(|e| e.to_string())?;
        assert_eq!(g.groups()[0].record_bytes(), 8192);
        Ok(())
    }
}
