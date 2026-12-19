//! `fwe verify-nvrtc`: compile every embedded CUDA kernel unit with the host's `libnvrtc`.
//!
//! Needs no GPU and no driver, only NVRTC, so it runs in CI and inside images to prove the
//! shipped `.cu` sources compile for each architecture the deployment targets.

use fwe_backend_cuda::nvrtc::{
    ComputeArch, KERNEL_UNITS, NvrtcOptions, compile_to_ptx, nvrtc_version, supported_archs,
};

const USAGE: &str = "usage: fwe verify-nvrtc --arch <XY[,XY...]>   (for example --arch 86,90,121)";

/// Architectures to compile for, parsed from `--arch`.
fn parse_args(args: &[String]) -> Result<Vec<ComputeArch>, Box<dyn std::error::Error>> {
    let mut archs = None;
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--arch" => {
                let list = iter.next().ok_or(USAGE)?;
                let parsed = list
                    .split(',')
                    .map(ComputeArch::parse)
                    .collect::<Result<Vec<_>, _>>()?;
                archs = Some(parsed);
            }
            other => return Err(format!("unknown argument `{other}`\n{USAGE}").into()),
        }
    }
    let archs = archs.ok_or(USAGE)?;
    if archs.is_empty() {
        return Err(USAGE.into());
    }
    Ok(archs)
}

/// Compiles every kernel unit for every requested architecture, with the engine's settings and
/// with fast math.
pub fn cmd_verify_nvrtc(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let archs = parse_args(args)?;
    let (major, minor) = nvrtc_version()?;
    let supported = supported_archs()?
        .iter()
        .map(|arch| arch.number().to_string())
        .collect::<Vec<_>>()
        .join(",");
    println!("NVRTC {major}.{minor}, supported architectures: {supported}");

    let mut failures = 0usize;
    for arch in archs {
        let engine = NvrtcOptions::engine(arch);
        for options in [engine, engine.with_fast_math()] {
            let mode = if options.fast_math() {
                "fast-math"
            } else {
                "engine"
            };
            for unit in KERNEL_UNITS {
                match compile_to_ptx(&unit, &options) {
                    Ok(ptx) => {
                        let target = if ptx.arch() == arch {
                            arch.to_string()
                        } else {
                            format!("{arch} -> {} (clamped)", ptx.arch())
                        };
                        println!(
                            "ok    {:<18} {target:<34} {mode:<9} {} bytes PTX",
                            unit.name(),
                            ptx.as_bytes().len()
                        );
                    }
                    Err(err) => {
                        failures += 1;
                        println!("FAIL  {:<18} {arch:<34} {mode:<9} {err}", unit.name());
                    }
                }
            }
        }
    }
    if failures > 0 {
        return Err(format!("{failures} kernel compile(s) failed").into());
    }
    println!("all kernel units compiled");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn parses_comma_separated_arch_list() -> Result<(), Box<dyn std::error::Error>> {
        let archs = parse_args(&args(&["--arch", "86,90,121"]))?;
        let numbers: Vec<u32> = archs.iter().map(|a| a.number()).collect();
        assert_eq!(numbers, [86, 90, 121]);
        Ok(())
    }

    #[test]
    fn rejects_missing_or_malformed_arch() {
        assert!(parse_args(&[]).is_err());
        assert!(parse_args(&args(&["--arch"])).is_err());
        assert!(parse_args(&args(&["--arch", "86,,90"])).is_err());
        assert!(parse_args(&args(&["--arch", "sm_90"])).is_err());
        assert!(parse_args(&args(&["--fast"])).is_err());
    }
}
