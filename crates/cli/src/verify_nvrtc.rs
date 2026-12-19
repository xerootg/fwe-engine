//! `fwe verify-nvrtc`: compile every embedded CUDA kernel unit with the host's `libnvrtc`.
//!
//! Needs no GPU and no driver, only NVRTC, so it runs in CI and inside images to prove the
//! shipped `.cu` sources compile for each architecture the deployment targets.

use core::ffi::CStr;

use fwe_backend_cuda::nvrtc::{
    ComputeArch, CudaKernelBundle, CudaTarget, NvrtcCompiler, nvrtc_version,
};
use fwe_core::backend::{
    CompileOptions, CompiledModule, DeviceCodeCompiler, DeviceTarget, KernelBundle,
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

/// Checks whether a compiled PTX text declares `extern "C" __global__` entry point `sym`.
fn ptx_declares_entry(ptx: &str, sym: &CStr) -> bool {
    let Ok(name) = sym.to_str() else {
        return false;
    };
    ptx.lines().any(|line| {
        let trimmed = line.trim_start();
        let after_entry = trimmed
            .strip_prefix(".visible .entry ")
            .or_else(|| trimmed.strip_prefix(".entry "));
        after_entry.is_some_and(|rest| {
            rest.strip_prefix(name).is_some_and(|tail| {
                tail.starts_with('(') || tail.starts_with(' ') || tail.is_empty()
            })
        })
    })
}

/// Verifies that every entry point advertised by `entry_points` is present in `compiled_units`.
fn verify_declared_entry_points(
    entry_points: &[&CStr],
    compiled_units: &[CompiledModule],
) -> Result<(), String> {
    let ptx_texts: Vec<std::borrow::Cow<'_, str>> = compiled_units
        .iter()
        .map(|m| String::from_utf8_lossy(m.as_bytes()))
        .collect();
    for &sym in entry_points {
        if !ptx_texts.iter().any(|ptx| ptx_declares_entry(ptx, sym)) {
            return Err(format!(
                "declared kernel entry point `{}` missing from compiled PTX units",
                sym.to_string_lossy()
            ));
        }
    }
    Ok(())
}

/// Compiles every kernel unit in [`CudaKernelBundle`] for every requested architecture through
/// [`NvrtcCompiler`], with the engine's settings and with fast math, and verifies every advertised
/// entry point exists in the emitted PTX.
pub fn cmd_verify_nvrtc(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let archs = parse_args(args)?;
    let (major, minor) = nvrtc_version()?;
    let bundle = CudaKernelBundle;
    let compiler = NvrtcCompiler;
    let supported = compiler.targets()?.join(",");
    println!("NVRTC {major}.{minor}, supported architectures: {supported}");

    let mut failures = 0usize;
    for arch in archs {
        let target = CudaTarget::from_arch(arch);
        let engine = CompileOptions::engine().with_prelude(bundle.prelude(&target));
        for options in [engine.clone(), engine.with_fast_math()] {
            let mode = if options.fast_math() {
                "fast-math"
            } else {
                "engine"
            };
            let mut compiled_units = Vec::with_capacity(bundle.units().len());
            let mut mode_failed = false;
            for unit in bundle.units() {
                match compiler.compile(unit, target.id(), &options) {
                    Ok(compiled) => {
                        let target_label = if compiled.target() == target.id() {
                            target.id().to_owned()
                        } else {
                            format!("{} -> {} (clamped)", target.id(), compiled.target())
                        };
                        println!(
                            "ok    {:<18} {target_label:<34} {mode:<9} {} bytes PTX",
                            unit.name(),
                            compiled.as_bytes().len()
                        );
                        compiled_units.push(compiled);
                    }
                    Err(err) => {
                        failures += 1;
                        mode_failed = true;
                        println!(
                            "FAIL  {:<18} {:<34} {mode:<9} {err}",
                            unit.name(),
                            target.id()
                        );
                    }
                }
            }
            if !mode_failed
                && let Err(missing) =
                    verify_declared_entry_points(bundle.entry_points(), &compiled_units)
            {
                failures += 1;
                println!(
                    "FAIL  {:<18} {:<34} {mode:<9} {missing}",
                    "<entries>",
                    target.id()
                );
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

    #[test]
    fn entry_point_check_matches_ptx_entries_and_rejects_missing_symbols()
    -> Result<(), Box<dyn std::error::Error>> {
        let m1 = CompiledModule::new(
            "a.cu",
            "compute_86",
            b".version 8.0\n.visible .entry fwe_alpha(\n\t.param .u64 p\n)\n{\n\tret;\n}\n"
                .to_vec(),
        )?;
        let m2 = CompiledModule::new(
            "b.cu",
            "compute_86",
            b".entry fwe_beta (.param .u32 n) { ret; }\n".to_vec(),
        )?;
        assert!(
            verify_declared_entry_points(&[c"fwe_alpha", c"fwe_beta"], &[m1.clone(), m2.clone()])
                .is_ok()
        );
        // Prefix of an existing symbol must not falsely match.
        assert!(verify_declared_entry_points(&[c"fwe_alph"], &[m1, m2]).is_err());
        Ok(())
    }
}
