//! `fwe verify-hip-rtc`: compile every shared GPU kernel unit with `libhiprtc.so.7` for RDNA wave32.
//!
//! Needs no GPU and no kernel driver, only the ROCm `hipRTC` userspace (`amdrocm-runtime10.2`), so
//! it runs in CI to prove every shipped `.cu` unit compiles under `HIP_PRELUDE` and `HipOptions`
//! (`-ffp-contract=off`, IEEE denormals preserved, `-mno-cumode`) for `gfx1151`, exports all
//! declared entry points in AMDHSA ELF metadata, and surfaces `BackendError::DeviceCodeCompile`
//! with a non-empty diagnostic log on a rejected program.

use core::ffi::CStr;

use fwe_backend_hip::arena_stream_read_kernel_unit;
use fwe_backend_hip::code_object::{HipParamKind, HipParamSpec, parse_code_object_kernels};
use fwe_backend_hip::device_probe::{DEVICE_PROBE_ENTRY_POINTS, DEVICE_PROBE_UNIT};
use fwe_backend_hip::hiprtc::{
    GfxArch, HipKernelBundle, HipTarget, HiprtcCompiler, KernelUnit, hiprtc_version,
};
use fwe_core::backend::{
    BackendError, CompileOptions, CompiledModule, DeviceCodeCompiler, DeviceTarget, KernelBundle,
};

const USAGE: &str =
    "usage: fwe verify-hip-rtc --arch <gfxXXXX[,gfxXXXX...]>   (for example --arch gfx1151)";

fn parse_args(args: &[String]) -> Result<Vec<GfxArch>, Box<dyn std::error::Error>> {
    let mut archs = None;
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--arch" => {
                let list = iter.next().ok_or(USAGE)?;
                let parsed = list
                    .split(',')
                    .map(GfxArch::parse)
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

fn expected_readonly_weight_param_indices(kernel_name: &str) -> &'static [usize] {
    if kernel_name.starts_with("fwe_glm_multi_gemv_") {
        &[0, 3, 6, 9, 12, 15]
    } else if kernel_name.starts_with("fwe_glm_moe_gemv_gate_up_")
        || kernel_name.starts_with("fwe_glm_moe_gate_up_swiglu_q8_1_")
    {
        &[0, 1]
    } else if kernel_name.starts_with("fwe_glm_gemv_")
        || kernel_name == "fwe_glm_gemm_f32_scaled_tiled"
        || kernel_name.starts_with("fwe_glm_moe_gemv_")
        || kernel_name.starts_with("fwe_glm_moe_down_accum_")
        || kernel_name.starts_with("fwe_glm_head_gemv_")
        || kernel_name.starts_with("fwe_glm_int8_tile_")
        || kernel_name.starts_with("fwe_glm_head_int8_tile_")
        || kernel_name.starts_with("fwe_glm_moe_int8_tile_")
    {
        &[0]
    } else {
        &[]
    }
}

fn verify_declared_entry_points(
    entry_points: &[&CStr],
    compiled_units: &[CompiledModule],
) -> Result<(), String> {
    let mut exported = std::collections::HashMap::new();
    for module in compiled_units {
        let kernels = parse_code_object_kernels(module.as_bytes()).map_err(|err| {
            format!(
                "failed parsing AMDHSA ELF metadata for `{}`: {err}",
                module.unit_name()
            )
        })?;
        exported.extend(kernels);
    }
    for &sym in entry_points {
        let name = sym
            .to_str()
            .map_err(|_| "non-UTF-8 kernel entry point name".to_owned())?;
        let Some(specs) = exported.get(name) else {
            return Err(format!(
                "declared kernel entry point `{name}` missing from compiled HIP ELF code objects"
            ));
        };
        // Zero-copy GGUF `register_shards` and `ExpertBank` `register_host` produce read-only
        // `DevicePtr`s, which `HipBackend::launch` refuses to pass to any parameter whose AMDHSA
        // `.actual_access` metadata is not `"read_only"`. Enforce that invariant statically here
        // so `ptrtoint` escapes cannot regress read-only weight ABI metadata in CI.
        for &idx in expected_readonly_weight_param_indices(name) {
            match specs.get(idx).map(|s| s.kind()) {
                Some(HipParamKind::GlobalBuffer { writable: false }) => {}
                other => {
                    return Err(format!(
                        "kernel `{name}` weight parameter #{idx} must export read-only AMDHSA `.actual_access`, got {other:?}"
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Compiles one standalone unit, parses its AMDHSA ELF metadata, runs `check` over the exported
/// kernel specs, and prints the ok line with `note`; returns the failure message otherwise.
fn compile_and_check_unit(
    unit: &KernelUnit,
    compiler: &HiprtcCompiler,
    target_id: &str,
    options: &CompileOptions,
    note: &str,
    check: impl FnOnce(&std::collections::HashMap<String, Vec<HipParamSpec>>) -> Result<(), String>,
) -> Result<(), String> {
    let compiled = compiler
        .compile(unit, target_id, options)
        .map_err(|err| err.to_string())?;
    let specs = parse_code_object_kernels(compiled.as_bytes())
        .map_err(|err| format!("ELF metadata parse failed: {err}"))?;
    check(&specs)?;
    println!(
        "ok    {:<18} {:<16} engine    {} bytes ELF{note}",
        unit.name(),
        compiled.target(),
        compiled.as_bytes().len()
    );
    Ok(())
}

/// Compiles every kernel unit in [`HipKernelBundle`] for every requested `gfx*` target through
/// [`HiprtcCompiler`], verifies AMDHSA ELF metadata for all declared entry points, and confirms
/// that a malformed unit produces [`BackendError::DeviceCodeCompile`] with a diagnostic log.
pub fn cmd_verify_hip_rtc(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let archs = parse_args(args)?;
    let (major, minor) = hiprtc_version()?;
    let bundle = HipKernelBundle;
    let compiler = HiprtcCompiler::new().without_disk_cache();
    let supported = compiler.targets()?.join(",");
    println!("hipRTC {major}.{minor}, supported wave32 targets: {supported}");

    let mut failures = 0usize;
    for arch in archs {
        let hip_opts = compiler.options_for(arch.clone());
        println!("profile {}: {}", arch, hip_opts);

        let target = HipTarget::from_arch(arch);
        let options = CompileOptions::engine().with_prelude(bundle.prelude(&target));
        let mut compiled_units = Vec::with_capacity(bundle.units().len());
        let mut target_failed = false;

        for unit in bundle.units() {
            match compiler.compile(unit, target.id(), &options) {
                Ok(compiled) => {
                    println!(
                        "ok    {:<18} {:<16} engine    {} bytes ELF",
                        unit.name(),
                        compiled.target(),
                        compiled.as_bytes().len()
                    );
                    compiled_units.push(compiled);
                }
                Err(err) => {
                    failures += 1;
                    target_failed = true;
                    println!(
                        "FAIL  {:<18} {:<16} engine    {err}",
                        unit.name(),
                        target.id()
                    );
                }
            }
        }

        if !target_failed
            && let Err(missing) =
                verify_declared_entry_points(bundle.entry_points(), &compiled_units)
        {
            failures += 1;
            println!(
                "FAIL  {:<18} {:<16} engine    {missing}",
                "<entries>",
                target.id()
            );
        }

        // Compile the coarse-grained weight-arena streaming-read unit and verify its AMDHSA ELF
        // metadata marks `src` read-only (`writable: false`) and `block_xor_out` writable.
        let arena_unit = arena_stream_read_kernel_unit()?;
        if let Err(msg) = compile_and_check_unit(
            &arena_unit,
            &compiler,
            target.id(),
            &options,
            " (read-only ABI verified)",
            |specs| match specs.get("fwe_hip_arena_stream_read_u64x2") {
                Some(specs)
                    if specs.len() == 3
                        && specs[0].kind() == HipParamKind::GlobalBuffer { writable: false }
                        && specs[1].kind() == HipParamKind::GlobalBuffer { writable: true }
                        && specs[2].kind() == HipParamKind::ByValue =>
                {
                    Ok(())
                }
                other => Err(format!("unexpected stream-read kernarg ABI: {other:?}")),
            },
        ) {
            failures += 1;
            println!(
                "FAIL  {:<18} {:<16} engine    {msg}",
                arena_unit.name(),
                target.id()
            );
        }

        // Compile the device probe unit and verify both probe entries export the probe kernarg
        // ABI; the probes themselves run at backend initialization on hardware.
        if let Err(msg) = compile_and_check_unit(
            &DEVICE_PROBE_UNIT,
            &compiler,
            target.id(),
            &options,
            " (probe kernarg ABI verified)",
            |specs| {
                for entry in DEVICE_PROBE_ENTRY_POINTS {
                    let name = entry
                        .to_str()
                        .map_err(|_| "non-UTF-8 probe entry name".to_owned())?;
                    match specs.get(name) {
                        Some(specs)
                            if specs.len() == 2
                                && specs[0].kind()
                                    == HipParamKind::GlobalBuffer { writable: false }
                                && specs[1].kind()
                                    == HipParamKind::GlobalBuffer { writable: true } => {}
                        other => {
                            return Err(format!(
                                "unexpected probe kernarg ABI for `{name}`: {other:?}"
                            ));
                        }
                    }
                }
                Ok(())
            },
        ) {
            failures += 1;
            println!(
                "FAIL  {:<18} {:<16} engine    {msg}",
                DEVICE_PROBE_UNIT.name(),
                target.id()
            );
        }

        // Verify that a syntax error returns `BackendError::DeviceCodeCompile` with a non-empty log.
        let invalid_unit = KernelUnit::new(
            "diagnostic_probe.cu",
            "extern \"C\" __global__ void fwe_invalid_probe(float* out) { out[0] = missing_ident; }",
        )?;
        match compiler.compile(&invalid_unit, target.id(), &options) {
            Err(BackendError::DeviceCodeCompile { unit, log, .. })
                if unit == "diagnostic_probe.cu" && !log.trim().is_empty() =>
            {
                println!(
                    "ok    {:<18} {:<16} diag-log  {} bytes compiler log",
                    invalid_unit.name(),
                    target.id(),
                    log.len()
                );
            }
            Ok(_) => {
                failures += 1;
                println!(
                    "FAIL  {:<18} {:<16} diag-log  malformed probe unexpectedly compiled",
                    invalid_unit.name(),
                    target.id()
                );
            }
            Err(other) => {
                failures += 1;
                println!(
                    "FAIL  {:<18} {:<16} diag-log  expected DeviceCodeCompile with non-empty log, got: {other}",
                    invalid_unit.name(),
                    target.id()
                );
            }
        }
    }

    if failures > 0 {
        return Err(format!("{failures} HIP kernel compile check(s) failed").into());
    }
    println!("all HIP kernel units compiled");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn parses_comma_separated_gfx_arch_list() -> Result<(), Box<dyn std::error::Error>> {
        let archs = parse_args(&args(&["--arch", "gfx1151,gfx1201"]))?;
        let ids: Vec<&str> = archs.iter().map(GfxArch::as_str).collect();
        assert_eq!(ids, ["gfx1151", "gfx1201"]);
        Ok(())
    }

    #[test]
    fn rejects_missing_malformed_or_wave64_arch() {
        assert!(parse_args(&[]).is_err());
        assert!(parse_args(&args(&["--arch"])).is_err());
        assert!(parse_args(&args(&["--arch", "gfx1151,,gfx1201"])).is_err());
        assert!(parse_args(&args(&["--arch", "gfx90a"])).is_err());
        assert!(parse_args(&args(&["--arch", "sm_90"])).is_err());
        assert!(parse_args(&args(&["--fast"])).is_err());
    }

    #[test]
    fn hip_profile_composes_with_device_inventory_and_placement_planner()
    -> Result<(), Box<dyn std::error::Error>> {
        use fwe_backend_hip::HipDeviceProfile;
        use fwe_core::backend::{DeviceCapabilities, MemoryTopology};
        use fwe_core::config::ModelConfig;
        use fwe_core::ggml_quant::QuantType;
        use fwe_core::tensor::{DeviceKind, WeightFormat};
        use fwe_runtime::planner::{DeviceInventory, PlacementPlanner, PlacementPolicy, PlanError};

        let model = ModelConfig::qwen3_8_27b()?;
        let cpu = DeviceCapabilities::new(
            DeviceKind::Cpu,
            "Host DDR5 CPU",
            MemoryTopology::UnifiedFlat,
            64 * 1024 * 1024 * 1024,
            70.0,
            25 * 1024 * 1024,
            vec![WeightFormat::CpuTiledIq4Xs],
            QuantType::ALL.to_vec(),
        )?;
        assert_eq!(
            DeviceInventory::new(cpu.clone(), Some(cpu.clone()), None).err(),
            Some(PlanError::ExpectedGpuDevice {
                actual: DeviceKind::Cpu
            })
        );
        let hip_caps = HipDeviceProfile::unified_rdna35_192gb()?
            .capabilities()
            .clone();
        let inventory = DeviceInventory::new(cpu, Some(hip_caps), None)?;
        let plan = PlacementPlanner::plan(&model, &inventory, PlacementPolicy::RoleSplit)?;
        assert_eq!(plan.output_head_device(), DeviceKind::Hip);
        Ok(())
    }
}
