//! `fwe verify-hip`: initialize the HIP backend on real hardware and report the device profile
//! with its initialization-time probe results.
//!
//! The backend refuses to initialize on any out-of-contract device (lane width, shared memory,
//! arithmetic probes), so reaching the printout means the device matches the declared
//! `IeeeLane32` order. With `--expect-profile`, the reported profile is compared field by field
//! against a recorded JSON fixture and any difference is an error, never a warning.

use std::path::Path;

use fwe_backend_hip::HipBackend;
use fwe_backend_hip::device_probe::DeviceProbeResults;
use fwe_core::backend::DeviceTarget;

const USAGE: &str = "usage: fwe verify-hip [--expect-profile <fixture.json>]";

/// Byte cap for a recorded profile fixture; a fixture is a few dozen lines.
const PROFILE_FIXTURE_MAX_BYTES: u64 = 16 * 1024;

/// The device facts `verify-hip` reports and a fixture can pin.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReportedProfile {
    pub target_id: String,
    pub lane_width: u32,
    pub unified_memory: bool,
    pub shared_bytes_per_block: usize,
    pub memory_topology: String,
    pub multiprocessor_count: u32,
    pub l2_cache_bytes: usize,
    pub probes: Option<DeviceProbeResults>,
}

fn reported_profile(backend: &HipBackend) -> ReportedProfile {
    let profile = backend.profile();
    ReportedProfile {
        target_id: profile.target().id().to_owned(),
        lane_width: profile.target().lane_width(),
        unified_memory: profile.target().unified_memory(),
        shared_bytes_per_block: profile.target().shared_bytes(),
        memory_topology: format!("{:?}", profile.capabilities().memory_topology()),
        multiprocessor_count: backend.multiprocessor_count(),
        l2_cache_bytes: backend.l2_cache_bytes(),
        probes: backend.device_probe().copied(),
    }
}

fn parse_probe_word(value: &serde_json::Value) -> Option<u32> {
    match value {
        serde_json::Value::Number(n) => n.as_u64().and_then(|v| u32::try_from(v).ok()),
        serde_json::Value::String(s) => s
            .strip_prefix("0x")
            .and_then(|hex| u32::from_str_radix(hex, 16).ok()),
        _ => None,
    }
}

fn check_field(diffs: &mut Vec<String>, fixture: &serde_json::Value, key: &str, actual: &str) {
    match fixture.get(key).and_then(serde_json::Value::as_str) {
        Some(expected) if expected == actual => {}
        Some(expected) => diffs.push(format!("{key}: fixture {expected}, device {actual}")),
        None => diffs.push(format!("{key}: missing from fixture")),
    }
}

fn check_number(diffs: &mut Vec<String>, fixture: &serde_json::Value, key: &str, actual: u64) {
    match fixture.get(key).and_then(serde_json::Value::as_u64) {
        Some(expected) if expected == actual => {}
        Some(expected) => diffs.push(format!("{key}: fixture {expected}, device {actual}")),
        None => diffs.push(format!("{key}: missing from fixture")),
    }
}

/// Compares a recorded fixture against the live device report. Every difference is listed; any
/// difference is a failure.
pub fn compare_profile(fixture_text: &str, actual: &ReportedProfile) -> Result<(), String> {
    let fixture: serde_json::Value = serde_json::from_str(fixture_text)
        .map_err(|err| format!("profile fixture is not valid JSON: {err}"))?;
    let mut diffs = Vec::new();
    check_field(&mut diffs, &fixture, "target_id", &actual.target_id);
    check_number(
        &mut diffs,
        &fixture,
        "lane_width",
        u64::from(actual.lane_width),
    );
    check_number(
        &mut diffs,
        &fixture,
        "shared_bytes_per_block",
        actual.shared_bytes_per_block as u64,
    );
    check_field(
        &mut diffs,
        &fixture,
        "memory_topology",
        &actual.memory_topology,
    );
    check_number(
        &mut diffs,
        &fixture,
        "multiprocessor_count",
        u64::from(actual.multiprocessor_count),
    );
    check_number(
        &mut diffs,
        &fixture,
        "l2_cache_bytes",
        actual.l2_cache_bytes as u64,
    );
    let unified = if actual.unified_memory {
        "true"
    } else {
        "false"
    };
    check_field(&mut diffs, &fixture, "unified_memory", unified);

    let probes = match (&fixture.get("probes"), &actual.probes) {
        (Some(serde_json::Value::Object(expected)), Some(got)) => Some((expected, got)),
        (None | Some(serde_json::Value::Null), Some(_)) => {
            diffs.push("probes: missing from fixture".to_owned());
            None
        }
        (None | Some(serde_json::Value::Null), None) => None,
        (Some(_), None) => {
            diffs.push("probes: fixture records probes but the device reported none".to_owned());
            None
        }
        (Some(_), Some(_)) => {
            diffs.push("probes: fixture entry is not a JSON object".to_owned());
            None
        }
    };
    if let Some((expected, got)) = probes {
        let pairs = [
            ("raw_mad_unfused", got.raw_mad_unfused),
            ("guarded_mad", got.guarded_mad),
            ("explicit_fma", got.explicit_fma),
            ("subnormal_half", got.subnormal_half),
            ("subnormal_min", got.subnormal_min),
            ("subnormal_sum", got.subnormal_sum),
            ("sudot4_edge", got.sudot4_edge),
            ("wave_lanes", got.wave_lanes),
        ];
        for (key, value) in pairs {
            match expected.get(key).map(parse_probe_word) {
                Some(Some(expected)) if expected == value => {}
                Some(Some(expected)) => diffs.push(format!(
                    "probes.{key}: fixture {expected:#010x}, device {value:#010x}"
                )),
                _ => diffs.push(format!("probes.{key}: missing or malformed in fixture")),
            }
        }
    }
    if diffs.is_empty() {
        Ok(())
    } else {
        Err(diffs.join("\n"))
    }
}

fn parse_args(args: &[String]) -> Result<Option<String>, Box<dyn std::error::Error>> {
    let mut expect = None;
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--expect-profile" => {
                let path = iter.next().ok_or(USAGE)?;
                expect = Some(path.clone());
            }
            other => return Err(format!("unknown argument `{other}`\n{USAGE}").into()),
        }
    }
    Ok(expect)
}

/// Initializes the HIP backend (which runs the device probes) and prints the profile.
pub fn cmd_verify_hip(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let expect = parse_args(args)?;
    let backend = HipBackend::initialize()?;
    let actual = reported_profile(&backend);
    let probes = actual
        .probes
        .ok_or("backend initialized without device probe results")?;
    let probe_lines = format!(
        "probes: raw_mad_unfused={:08x} guarded_mad={:08x} explicit_fma={:08x} \
             subnormal_half={:08x} subnormal_min={:08x} subnormal_sum={:08x} \
             sudot4_edge={} wave_lanes={}",
        probes.raw_mad_unfused,
        probes.guarded_mad,
        probes.explicit_fma,
        probes.subnormal_half,
        probes.subnormal_min,
        probes.subnormal_sum,
        probes.sudot4_edge,
        probes.wave_lanes,
    );
    println!(
        "device: {} lane_width={} unified_memory={} topology={} \
         shared_per_block={} multiprocessors={} l2={} bytes pool_capacity={} bytes",
        actual.target_id,
        actual.lane_width,
        actual.unified_memory,
        actual.memory_topology,
        actual.shared_bytes_per_block,
        actual.multiprocessor_count,
        actual.l2_cache_bytes,
        backend.memory_plan().pool_capacity_bytes(),
    );
    println!("{probe_lines}");
    if let Some(path) = expect {
        let fixture_bytes =
            fwe_formats::io::read_bounded(Path::new(&path), PROFILE_FIXTURE_MAX_BYTES)?;
        let fixture_text = String::from_utf8(fixture_bytes)
            .map_err(|_| format!("profile fixture {path} is not valid UTF-8"))?;
        compare_profile(&fixture_text, &actual)?;
        println!("profile matches fixture {path}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const CORRECT_FIXTURE: &str = include_str!("../fixtures/hip_device_profile_gfx1151.json");
    const WRONG_FIXTURE: &str = include_str!("../fixtures/hip_device_profile_gfx1151_wrong.json");

    fn fabricated() -> ReportedProfile {
        ReportedProfile {
            target_id: "gfx1151".to_owned(),
            lane_width: 32,
            unified_memory: true,
            shared_bytes_per_block: 65536,
            memory_topology: "UnifiedWithCarveOut".to_owned(),
            multiprocessor_count: 20,
            l2_cache_bytes: 2097152,
            probes: Some(DeviceProbeResults {
                raw_mad_unfused: 0x0000_0000,
                guarded_mad: 0x0000_0000,
                explicit_fma: 0x2880_0000,
                subnormal_half: 0x0040_0000,
                subnormal_min: 0x0000_0001,
                subnormal_sum: 0x0000_0002,
                sudot4_edge: 28273,
                wave_lanes: 32,
            }),
        }
    }

    #[test]
    fn correct_fixture_matches_the_fabricated_device_report() {
        assert!(compare_profile(CORRECT_FIXTURE, &fabricated()).is_ok());
    }

    #[test]
    fn wrong_fixture_fails_naming_every_difference() -> Result<(), Box<dyn std::error::Error>> {
        let Some(err) = compare_profile(WRONG_FIXTURE, &fabricated()).err() else {
            return Err("a wrong fixture was unexpectedly accepted".into());
        };
        assert!(err.contains("lane_width"), "{err}");
        assert!(err.contains("explicit_fma"), "{err}");
        assert!(err.contains("multiprocessor_count"), "{err}");
        Ok(())
    }

    #[test]
    fn malformed_fixture_is_rejected_as_json() {
        assert!(compare_profile("not json", &fabricated()).is_err());
    }

    #[test]
    fn parses_expect_profile_argument() -> Result<(), Box<dyn std::error::Error>> {
        assert!(parse_args(&[])?.is_none());
        assert_eq!(
            parse_args(&["--expect-profile".to_owned(), "p.json".to_owned()])?.as_deref(),
            Some("p.json")
        );
        assert!(parse_args(&["--fast".to_owned()]).is_err());
        assert!(parse_args(&["--expect-profile".to_owned()]).is_err());
        Ok(())
    }
}
