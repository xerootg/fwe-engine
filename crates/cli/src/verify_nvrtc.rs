//! `fwe verify-nvrtc`: compile every embedded CUDA kernel unit with the host's `libnvrtc`.
//!
//! Needs no GPU and no driver, only NVRTC, so it runs in CI and inside images to prove the
//! shipped `.cu` sources compile for each architecture the deployment targets.

use fwe_backend_cuda::nvrtc::{
    ComputeArch, CudaKernelBundle, CudaTarget, NvrtcCompiler, nvrtc_version, supported_archs,
};
use fwe_core::backend::{CompileOptions, DeviceCodeCompiler, DeviceTarget, KernelBundle};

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

/// Compiles every kernel unit in [`CudaKernelBundle`] for every requested architecture through
/// [`NvrtcCompiler`], with the engine's settings and with fast math.
pub fn cmd_verify_nvrtc(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let archs = parse_args(args)?;
    let (major, minor) = nvrtc_version()?;
    let supported = supported_archs()?
        .iter()
        .map(|arch| arch.number().to_string())
        .collect::<Vec<_>>()
        .join(",");
    println!("NVRTC {major}.{minor}, supported architectures: {supported}");

    let bundle = CudaKernelBundle;
    let compiler = NvrtcCompiler;
    let _targets = compiler.targets()?;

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
                    }
                    Err(err) => {
                        failures += 1;
                        println!(
                            "FAIL  {:<18} {:<34} {mode:<9} {err}",
                            unit.name(),
                            target.id()
                        );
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
