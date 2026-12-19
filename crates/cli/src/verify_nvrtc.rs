//! `fwe verify-nvrtc`: compile every embedded CUDA kernel unit with the host's `libnvrtc`.
//!
//! Needs no GPU and no driver, only NVRTC, so it runs in CI and inside images to prove the
//! shipped `.cu` sources compile for each architecture the deployment targets.

use core::ffi::CStr;

use fwe_backend_cuda::nvrtc::{
    ComputeArch, CudaKernelBundle, CudaTarget, NvrtcCompiler, nvrtc_version,
};
use fwe_core::backend::{
    CompileOptions, CompiledModule, DeviceCodeCompiler, DeviceTarget, KernelBundle, KernelUnit,
};

const USAGE: &str = "usage: fwe verify-nvrtc --arch <XY[,XY...]>   (for example --arch 86,90,121)";

const WARP_REDUCE_PROBE_UNIT_NAME: &str = "warp_reduce_probe.cu";
const WARP_REDUCE_PROBE_ENTRY: &CStr = c"fwe_warp_reduce_contraction_probe";
const WARP_REDUCE_PROBE_SOURCE: &str = r#"
extern "C" __global__ void fwe_warp_reduce_contraction_probe(
    const float* a,
    const float* b,
    float* out
) {
    const unsigned int tid = threadIdx.x;
    const float raw_prod = a[tid] * b[tid];
    out[0] = fwe_warp_reduce_sum_xor_f32(raw_prod);
}
"#;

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

/// Verifies that `ptx` compiled from [`WARP_REDUCE_PROBE_SOURCE`] lowers all five butterfly
/// stages of `fwe_warp_reduce_sum_xor_f32` to explicit round-to-nearest `add.rn` instructions
/// (`add.rn.f32` in engine mode, `add.rn.ftz.f32` under `--use_fast_math`) with zero `fma.*`
/// contractions, even when its argument is an unguarded `a[tid] * b[tid]`.
fn verify_uncontracted_warp_reduce_ptx(ptx: &str, fast_math: bool) -> Result<(), String> {
    if !ptx_declares_entry(ptx, WARP_REDUCE_PROBE_ENTRY) {
        return Err(format!(
            "contraction probe entry `{}` missing from compiled PTX",
            WARP_REDUCE_PROBE_ENTRY.to_string_lossy()
        ));
    }

    let expected_add = if fast_math {
        "add.rn.ftz.f32"
    } else {
        "add.rn.f32"
    };
    let mut add_rn = 0usize;
    let mut bfly_shfl = 0usize;
    for raw_line in ptx.lines() {
        let without_comment = raw_line.split("//").next().unwrap_or("").trim();
        if without_comment.is_empty() {
            continue;
        }
        let mut tokens = without_comment.split_whitespace().peekable();
        if tokens.peek().is_some_and(|t| t.ends_with(':')) {
            let _ = tokens.next();
        }
        if tokens.peek().is_some_and(|t| t.starts_with('@')) {
            let _ = tokens.next();
        }
        let Some(opcode) = tokens.next() else {
            continue;
        };
        if opcode.starts_with('.') || opcode.starts_with('{') || opcode.starts_with('}') {
            continue;
        }
        if opcode.starts_with("fma.") {
            return Err(format!(
                "warp butterfly reduce contracted into `{opcode}` in `{without_comment}`"
            ));
        }
        if opcode.starts_with("add.") && opcode.ends_with(".f32") {
            if opcode != expected_add {
                return Err(format!(
                    "warp butterfly reduce emitted `{opcode}` (expected `{expected_add}`) in `{without_comment}`"
                ));
            }
            add_rn += 1;
        }
        if opcode.starts_with("shfl.sync.bfly.") {
            bfly_shfl += 1;
        }
    }

    if bfly_shfl != 5 {
        return Err(format!(
            "expected 5 `shfl.sync.bfly.*` instructions in warp reduce probe, found {bfly_shfl}"
        ));
    }
    if add_rn != 5 {
        return Err(format!(
            "expected 5 `{expected_add}` instructions in warp reduce probe, found {add_rn}"
        ));
    }
    Ok(())
}

/// Compiles every kernel unit in [`CudaKernelBundle`] for every requested architecture through
/// [`NvrtcCompiler`], with the engine's settings and with fast math, verifies every advertised
/// entry point exists in the emitted PTX, and confirms `fwe_warp_reduce_sum_xor_f32` does not
/// contract into `fma`.
pub fn cmd_verify_nvrtc(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let archs = parse_args(args)?;
    let (major, minor) = nvrtc_version()?;
    let bundle = CudaKernelBundle;
    let probe_unit = KernelUnit::new(WARP_REDUCE_PROBE_UNIT_NAME, WARP_REDUCE_PROBE_SOURCE)?;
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
            match compiler.compile(&probe_unit, target.id(), &options) {
                Ok(compiled) => {
                    let ptx = String::from_utf8_lossy(compiled.as_bytes());
                    let target_label = if compiled.target() == target.id() {
                        target.id().to_owned()
                    } else {
                        format!("{} -> {} (clamped)", target.id(), compiled.target())
                    };
                    match verify_uncontracted_warp_reduce_ptx(&ptx, options.fast_math()) {
                        Ok(()) => {
                            let add_op = if options.fast_math() {
                                "add.rn.ftz.f32"
                            } else {
                                "add.rn.f32"
                            };
                            println!(
                                "ok    {:<18} {target_label:<34} {mode:<9} 5 {add_op}, 0 fma",
                                probe_unit.name()
                            );
                        }
                        Err(reason) => {
                            failures += 1;
                            println!(
                                "FAIL  {:<18} {target_label:<34} {mode:<9} {reason}",
                                probe_unit.name()
                            );
                        }
                    }
                }
                Err(err) => {
                    failures += 1;
                    println!(
                        "FAIL  {:<18} {:<34} {mode:<9} {err}",
                        probe_unit.name(),
                        target.id()
                    );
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

    #[test]
    fn warp_reduce_ptx_verifier_accepts_unfused_add_rn_and_rejects_fma_contraction() {
        let valid_ptx = "\
.version 8.5
.target sm_90
.visible .entry fwe_warp_reduce_contraction_probe(
\t.param .u64 p_a,
\t.param .u64 p_b,
\t.param .u64 p_out
)
{
\tmul.f32 \t%f3, %f1, %f2;
\tshfl.sync.bfly.b32 \t%r1, %r0, 16, 31, -1;
\tadd.rn.f32 \t%f4, %f3, %f10;
\tshfl.sync.bfly.b32 \t%r2, %r1, 8, 31, -1;
\tadd.rn.f32 \t%f5, %f4, %f11;
\tshfl.sync.bfly.b32 \t%r3, %r2, 4, 31, -1;
\tadd.rn.f32 \t%f6, %f5, %f12;
\tshfl.sync.bfly.b32 \t%r4, %r3, 2, 31, -1;
\tadd.rn.f32 \t%f7, %f6, %f13;
\tshfl.sync.bfly.b32 \t%r5, %r4, 1, 31, -1;
\tadd.rn.f32 \t%f8, %f7, %f14;
\tret;
}
";
        assert_eq!(
            verify_uncontracted_warp_reduce_ptx(valid_ptx, false),
            Ok(())
        );

        // Stage-1 contraction into `fma.rn.f32` (what NVRTC `--fmad=true` emits for raw `val +=`)
        // must be rejected.
        let contracted_ptx = valid_ptx
            .replacen("mul.f32 \t%f3, %f1, %f2;\n", "", 1)
            .replacen(
                "add.rn.f32 \t%f4, %f3, %f10;",
                "fma.rn.f32 \t%f4, %f1, %f2, %f10;",
                1,
            );
        let contracted_res = verify_uncontracted_warp_reduce_ptx(&contracted_ptx, false);
        assert!(
            matches!(&contracted_res, Err(err) if err.contains("fma.rn.f32")),
            "expected fma.rn.f32 rejection, got: {contracted_res:?}"
        );

        // Flush-to-zero `add.rn.ftz.f32` is rejected in engine mode (`fast_math == false`) and
        // accepted (still round-to-nearest, zero `fma`) in fast-math mode (`fast_math == true`).
        let ftz_ptx = valid_ptx.replace("add.rn.f32", "add.rn.ftz.f32");
        let ftz_engine_res = verify_uncontracted_warp_reduce_ptx(&ftz_ptx, false);
        assert!(
            matches!(&ftz_engine_res, Err(err) if err.contains("add.rn.ftz.f32")),
            "expected add.rn.ftz.f32 rejection in engine mode, got: {ftz_engine_res:?}"
        );
        assert_eq!(verify_uncontracted_warp_reduce_ptx(&ftz_ptx, true), Ok(()));
        // Unrounded `add.ftz.f32` is rejected in both modes.
        let unrounded_ptx = valid_ptx.replace("add.rn.f32", "add.ftz.f32");
        assert!(verify_uncontracted_warp_reduce_ptx(&unrounded_ptx, true).is_err());
    }
}
