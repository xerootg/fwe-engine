//! `fwe verify-nvrtc`: compile every embedded CUDA kernel unit with the host's `libnvrtc`.
//!
//! Needs no GPU and no driver, only NVRTC, so it runs in CI and inside images to prove the
//! shipped `.cu` sources compile for each architecture the deployment targets.

use core::ffi::CStr;

use fwe_backend_cuda::nvrtc::{
    ComputeArch, CudaKernelBundle, CudaTarget, NvrtcCompiler, nvrtc_version,
};
use fwe_backend_cuda::ptx_abi::{
    CudaParamKind, is_ptx_ident_char, parse_ptx_kernels, skip_ptx_entry_tuning_directives,
    split_ptx_statement, strip_ptx_comments,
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

/// Verifies that every entry point advertised by `entry_points` is present in `compiled_units`
/// and parses cleanly through [`parse_ptx_kernels`].
fn verify_declared_entry_points(
    entry_points: &[&CStr],
    compiled_units: &[CompiledModule],
) -> Result<(), String> {
    let mut exported = std::collections::HashSet::new();
    let ptx_texts: Vec<std::borrow::Cow<'_, str>> = compiled_units
        .iter()
        .map(|m| String::from_utf8_lossy(m.as_bytes()))
        .collect();
    for module in compiled_units {
        let parsed = parse_ptx_kernels(module.as_bytes()).map_err(|err| {
            format!(
                "failed parsing PTX `.entry` ABI metadata for `{}`: {err}",
                module.unit_name()
            )
        })?;
        exported.extend(parsed.into_keys());
    }
    for &sym in entry_points {
        let name = sym
            .to_str()
            .map_err(|_| "non-UTF-8 kernel entry point name".to_owned())?;
        if !exported.contains(name) || !ptx_texts.iter().any(|ptx| ptx_declares_entry(ptx, sym)) {
            return Err(format!(
                "declared kernel entry point `{name}` missing from compiled PTX units"
            ));
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WarpReduceStageEvent {
    ShflBfly(u32),
    AddRn,
}

/// Extracts the `{ ... }` body of `.entry <entry_name>` from comment-stripped PTX text.
fn extract_ptx_entry_body<'a>(clean_ptx: &'a str, entry_name: &str) -> Result<&'a str, String> {
    let bytes = clean_ptx.as_bytes();
    let mut pos = 0usize;
    let mut brace_depth = 0usize;
    while pos < bytes.len() {
        match bytes[pos] {
            b'{' => {
                brace_depth += 1;
                pos += 1;
                continue;
            }
            b'}' => {
                brace_depth = brace_depth.saturating_sub(1);
                pos += 1;
                continue;
            }
            _ => {}
        }
        if brace_depth == 0 && bytes[pos..].starts_with(b".entry") {
            let prev_ok = pos == 0 || !is_ptx_ident_char(bytes[pos - 1]);
            let after_kw = pos + b".entry".len();
            if prev_ok && after_kw < bytes.len() && bytes[after_kw].is_ascii_whitespace() {
                let rest = clean_ptx[after_kw..].trim_start();
                if let Some(after_name) = rest.strip_prefix(entry_name)
                    && (after_name.is_empty()
                        || after_name.starts_with('(')
                        || after_name.starts_with('{')
                        || after_name.as_bytes()[0].is_ascii_whitespace())
                {
                    let mut idx = clean_ptx.len() - after_name.len();
                    if idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
                        while idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
                            idx += 1;
                        }
                    }
                    if idx < bytes.len() && bytes[idx] == b'(' {
                        let mut pdepth = 1usize;
                        idx += 1;
                        while idx < bytes.len() && pdepth > 0 {
                            if bytes[idx] == b'(' {
                                pdepth += 1;
                            } else if bytes[idx] == b')' {
                                pdepth -= 1;
                            }
                            idx += 1;
                        }
                    }
                    idx = skip_ptx_entry_tuning_directives(clean_ptx, idx);
                    if idx < bytes.len() && bytes[idx] == b'{' {
                        let body_start = idx + 1;
                        let mut bdepth = 1usize;
                        idx += 1;
                        while idx < bytes.len() && bdepth > 0 {
                            if bytes[idx] == b'{' {
                                bdepth += 1;
                            } else if bytes[idx] == b'}' {
                                bdepth -= 1;
                            }
                            idx += 1;
                        }
                        if bdepth == 0 {
                            return Ok(&clean_ptx[body_start..idx - 1]);
                        }
                    }
                }
            }
        }
        pos += 1;
    }
    Err(format!(
        "contraction probe entry `{entry_name}` body missing from compiled PTX"
    ))
}

fn parse_u32_literal(tok: &str) -> Option<u32> {
    let t = tok.trim().trim_end_matches('U').trim_end_matches('u');
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u32::from_str_radix(hex, 16).ok()
    } else {
        t.parse::<u32>().ok()
    }
}

fn first_top_level_operand(text: &str) -> &str {
    let mut depth = 0usize;
    for (i, &b) in text.as_bytes().iter().enumerate() {
        match b {
            b'{' | b'[' | b'(' => depth += 1,
            b'}' | b']' | b')' => depth = depth.saturating_sub(1),
            b',' if depth == 0 => return text[..i].trim(),
            _ => {}
        }
    }
    text.trim()
}

fn invalidate_dst_registers<'a>(
    dst_op: &'a str,
    const_u32: &mut std::collections::HashMap<&'a str, u32>,
) {
    let bytes = dst_op.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let start = i;
            i += 1;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'$')
            {
                i += 1;
            }
            if i > start + 1 {
                const_u32.remove(&dst_op[start..i]);
            }
        } else {
            i += 1;
        }
    }
}

/// Verifies that `ptx` compiled from [`WARP_REDUCE_PROBE_SOURCE`] scopes to the
/// `fwe_warp_reduce_contraction_probe` `.entry` body and lowers all five butterfly stages of
/// `fwe_warp_reduce_sum_xor_f32` in exact interleaved order `[16, 8, 4, 2, 1]` paired one-for-one
/// with explicit round-to-nearest `add.rn` instructions (`add.rn.f32` in engine mode,
/// `add.rn.ftz.f32` under `--use_fast_math`) and zero `fma.*` contractions.
fn verify_uncontracted_warp_reduce_ptx(ptx: &str, fast_math: bool) -> Result<(), String> {
    let entry_name = WARP_REDUCE_PROBE_ENTRY
        .to_str()
        .map_err(|_| "invalid probe entry symbol".to_owned())?;
    if !ptx_declares_entry(ptx, WARP_REDUCE_PROBE_ENTRY) {
        return Err(format!(
            "contraction probe entry `{entry_name}` missing from compiled PTX"
        ));
    }
    let clean = strip_ptx_comments(ptx).map_err(|e| e.to_string())?;
    let body = extract_ptx_entry_body(&clean, entry_name)?;

    let expected_add = if fast_math {
        "add.rn.ftz.f32"
    } else {
        "add.rn.f32"
    };
    let mut const_u32: std::collections::HashMap<&str, u32> = std::collections::HashMap::new();
    let mut events: Vec<WarpReduceStageEvent> = Vec::with_capacity(10);

    for raw_stmt in body.split(';') {
        let Some((opcode, rest)) = split_ptx_statement(raw_stmt) else {
            continue;
        };
        let stmt_display = raw_stmt.trim();

        if matches!(opcode, "mov.u32" | "mov.b32" | "mov.s32") {
            let dst_op = first_top_level_operand(rest);
            let after_dst = rest
                .get(dst_op.len()..)
                .and_then(|tail| tail.trim_start().strip_prefix(','))
                .map(str::trim);
            if !dst_op.contains('{')
                && !dst_op.contains('|')
                && let Some(src) = after_dst
                && !src.contains(',')
            {
                if let Some(val) = parse_u32_literal(src) {
                    const_u32.insert(dst_op, val);
                } else if let Some(&aliased) = const_u32.get(src) {
                    const_u32.insert(dst_op, aliased);
                } else {
                    invalidate_dst_registers(dst_op, &mut const_u32);
                }
            } else {
                invalidate_dst_registers(dst_op, &mut const_u32);
            }
            continue;
        }

        if opcode.starts_with("fma.") {
            return Err(format!(
                "warp butterfly reduce contracted into `{opcode}` in `{stmt_display}`"
            ));
        }
        if opcode.starts_with("add.") && opcode.ends_with(".f32") {
            if opcode != expected_add {
                return Err(format!(
                    "warp butterfly reduce emitted `{opcode}` (expected `{expected_add}`) in `{stmt_display}`"
                ));
            }
            events.push(WarpReduceStageEvent::AddRn);
            continue;
        }
        if opcode.starts_with("shfl.sync.bfly.") {
            let operands: Vec<&str> = rest.split(',').map(str::trim).collect();
            let Some(&mask_op) = operands.get(2) else {
                return Err(format!("malformed `{opcode}` operands in `{stmt_display}`"));
            };
            let mask = parse_u32_literal(mask_op)
                .or_else(|| const_u32.get(mask_op).copied())
                .ok_or_else(|| {
                    format!(
                        "unable to resolve constant butterfly lane mask `{mask_op}` in `{stmt_display}`"
                    )
                })?;
            // Destination register(s) of `shfl` no longer hold a prior `mov` constant.
            if let Some(&dst_op) = operands.first() {
                for reg in dst_op.split('|').map(str::trim) {
                    const_u32.remove(reg);
                }
            }
            events.push(WarpReduceStageEvent::ShflBfly(mask));
            continue;
        }

        // Any other register-writing instruction (including `{ %r10, %r11 }` vector unpacking)
        // invalidates tracked constants in all destination registers.
        if !matches!(opcode, "ret" | "exit" | "trap" | "brkpt")
            && !opcode.starts_with("st.")
            && !opcode.starts_with("bra")
            && !opcode.starts_with("bar")
            && !opcode.starts_with("membar")
            && !opcode.starts_with("fence")
        {
            invalidate_dst_registers(first_top_level_operand(rest), &mut const_u32);
        }
    }

    const EXPECTED_STAGE_SEQUENCE: [WarpReduceStageEvent; 10] = [
        WarpReduceStageEvent::ShflBfly(16),
        WarpReduceStageEvent::AddRn,
        WarpReduceStageEvent::ShflBfly(8),
        WarpReduceStageEvent::AddRn,
        WarpReduceStageEvent::ShflBfly(4),
        WarpReduceStageEvent::AddRn,
        WarpReduceStageEvent::ShflBfly(2),
        WarpReduceStageEvent::AddRn,
        WarpReduceStageEvent::ShflBfly(1),
        WarpReduceStageEvent::AddRn,
    ];
    if events != EXPECTED_STAGE_SEQUENCE {
        return Err(format!(
            "expected interleaved butterfly sequence `[16, +, 8, +, 4, +, 2, +, 1, +]`, got {events:?}"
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
                    let abi_check = parse_ptx_kernels(compiled.as_bytes())
                        .map_err(|e| e.to_string())
                        .and_then(|map| {
                            let expected = [
                                CudaParamKind::Pointer { writable: false },
                                CudaParamKind::Pointer { writable: false },
                                CudaParamKind::Pointer { writable: true },
                            ];
                            match map.get("fwe_warp_reduce_contraction_probe") {
                                Some(kinds) if kinds.as_slice() == expected => Ok(()),
                                other => Err(format!(
                                    "unexpected probe PTX parameter classification: {other:?}"
                                )),
                            }
                        });
                    match verify_uncontracted_warp_reduce_ptx(&ptx, options.fast_math())
                        .and(abi_check)
                    {
                        Ok(()) => {
                            let add_op = if options.fast_math() {
                                "add.rn.ftz.f32"
                            } else {
                                "add.rn.f32"
                            };
                            println!(
                                "ok    {:<18} {target_label:<34} {mode:<9} 5 {add_op} [16,8,4,2,1], 0 fma",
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
            b".version 8.0\n.entry fwe_beta (.param .u32 n) { ret; }\n".to_vec(),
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
    fn warp_reduce_ptx_verifier_enforces_entry_scope_stage_order_add_rn_and_zero_fma() {
        let valid_ptx = "\
.version 8.5
.target sm_90

.func (.reg .f32 %ret) unrelated_helper(.reg .f32 %a, .reg .f32 %b, .reg .f32 %c)
{
\tfma.rn.f32 \t%ret, %a, %b, %c;
\tret;
}

.visible .entry fwe_warp_reduce_contraction_probe(
\t.param .u64 p_a,
\t.param .u64 p_b,
\t.param .u64 p_out
)
{
\tmul.f32 \t%f3, %f1, %f2;
\tmov.u32 \t%r10, 16;
\tshfl.sync.bfly.b32 \t%r1|%p1, %r0, %r10, 31, -1;
\tadd.rn.f32 \t%f4, %f3, %f10;
\tmov.u32 \t%r11, 8;
\tshfl.sync.bfly.b32 \t%r2|%p2, %r1, %r11, 31, -1;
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
        // `.func unrelated_helper` containing `fma.rn.f32` outside `.entry` does not cause a
        // false positive, and both register-loaded (`16, 8`) and immediate (`4, 2, 1`) masks pass.
        assert_eq!(
            verify_uncontracted_warp_reduce_ptx(valid_ptx, false),
            Ok(())
        );

        // Stage-1 contraction into `fma.rn.f32` inside `.entry` must be rejected.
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

        // Unqualified `add.f32` (what NVRTC emits for raw `val += ...`, allowing `ptxas` to fuse
        // into SASS `FFMA`) must be rejected.
        let unguarded_add_ptx = valid_ptx.replacen("add.rn.f32", "add.f32", 1);
        let unguarded_res = verify_uncontracted_warp_reduce_ptx(&unguarded_add_ptx, false);
        assert!(
            matches!(&unguarded_res, Err(err) if err.contains("add.f32")),
            "expected add.f32 rejection, got: {unguarded_res:?}"
        );

        // Misordered (`16, 8, 4, 1, 2`) and duplicate (`16, 16, 4, 2, 1`) butterfly lane masks
        // must be rejected.
        let swapped_ptx = valid_ptx
            .replacen(
                "shfl.sync.bfly.b32 \t%r4, %r3, 2,",
                "shfl.sync.bfly.b32 \t%r4, %r3, 1,",
                1,
            )
            .replacen(
                "shfl.sync.bfly.b32 \t%r5, %r4, 1,",
                "shfl.sync.bfly.b32 \t%r5, %r4, 2,",
                1,
            );
        assert!(verify_uncontracted_warp_reduce_ptx(&swapped_ptx, false).is_err());

        let dup_mask_ptx = valid_ptx.replacen("mov.u32 \t%r11, 8;", "mov.u32 \t%r11, 16;", 1);
        assert!(verify_uncontracted_warp_reduce_ptx(&dup_mask_ptx, false).is_err());

        // Non-interleaved `shfl` before `add.rn.f32` must be rejected.
        let non_interleaved = valid_ptx.replacen(
            "add.rn.f32 \t%f4, %f3, %f10;\n\tmov.u32 \t%r11, 8;\n\tshfl.sync.bfly.b32 \t%r2|%p2, %r1, %r11, 31, -1;",
            "mov.u32 \t%r11, 8;\n\tshfl.sync.bfly.b32 \t%r2|%p2, %r1, %r11, 31, -1;\n\tadd.rn.f32 \t%f4, %f3, %f10;",
            1,
        );
        assert!(verify_uncontracted_warp_reduce_ptx(&non_interleaved, false).is_err());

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

        // Multi-byte UTF-8 in `.file` / top-level directives, `foo.entry` identifier prefixes, and
        // `{ %r10, %r11 }` vector-destination constant clobbers must be handled safely without panic.
        let utf8_and_prefix_ptx = format!(
            ".file 1 \"/tmp//\u{03bb}_dir/*x*/probe.cu\"\n// \u{03bb}\n.global .u32 foo.entry;\n{valid_ptx}"
        );
        assert_eq!(
            verify_uncontracted_warp_reduce_ptx(&utf8_and_prefix_ptx, false),
            Ok(())
        );
        let vec_clobber_ptx = valid_ptx.replacen(
            "mov.u32 \t%r11, 8;",
            "mov.u32 \t%r11, 8;\n\tmov.b64 \t{%r10, %r11}, %rd0;",
            1,
        );
        assert!(verify_uncontracted_warp_reduce_ptx(&vec_clobber_ptx, false).is_err());

        // Entry-level `.pragma "nounroll";` tuning clauses before `{` and tight statement labels or
        // predicates (`$L1:add.rn.f32`, `$L2 : @! %p0 fma.rn.f32`) must be parsed cleanly.
        let pragma_and_tight_label_ptx = valid_ptx
            .replacen(")\n{", ")\n.maxntid 32, 1, 1\n.pragma \"nounroll\";\n{", 1)
            .replacen("add.rn.f32 \t%f4", "$L_s0:add.rn.f32 \t%f4", 1);
        assert_eq!(
            verify_uncontracted_warp_reduce_ptx(&pragma_and_tight_label_ptx, false),
            Ok(())
        );
        let tight_fma_ptx = pragma_and_tight_label_ptx.replacen(
            "$L_s0:add.rn.f32 \t%f4, %f3, %f10;",
            "$L_s0 : @! %p0 {fma.rn.f32 \t%f4, %f1, %f2, %f10;}",
            1,
        );
        assert!(verify_uncontracted_warp_reduce_ptx(&tight_fma_ptx, false).is_err());

        // Token-delimited `.loc` / `.file` debug directives without `;` (single-line, same-line,
        // and multi-line wrapped) must not hide `add.rn.f32` or `fma.*`.
        let loc_valid_ptx = valid_ptx.replacen(
            "add.rn.f32 \t%f4, %f3, %f10;",
            ".loc 1 42 7,\n\tfunction_name $L__info_string0+4,\n\tinlined_at 1 10 3 add.rn.f32 \t%f4, %f3, %f10;",
            1,
        );
        assert_eq!(
            verify_uncontracted_warp_reduce_ptx(&loc_valid_ptx, false),
            Ok(())
        );
        let loc_fma_ptx = valid_ptx
            .replacen("mul.f32 \t%f3, %f1, %f2;\n", "", 1)
            .replacen(
                "add.rn.f32 \t%f4, %f3, %f10;",
                ".loc 1 42 7 fma.rn.f32 \t%f4, %f1, %f2, %f10;",
                1,
            );
        assert!(verify_uncontracted_warp_reduce_ptx(&loc_fma_ptx, false).is_err());
    }
}
