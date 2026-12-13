//! Host CLI binary for `fwe-engine`: spec inspection, GGUF packing, planning, and exactness checks.

use std::env;
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use fwe_backend_cpu::{CpuBackend, DEFAULT_CPU_THREADS};
use fwe_backend_cuda::CudaDeviceProfile;
use fwe_backend_fpga::{FpgaBackend, FpgaBoardProfile};
use fwe_core::backend::{RowSliceBackend, RowSliceJob};
use fwe_core::config::ModelConfig;
use fwe_core::quant::{IQ4_XS_BLOCK_BYTES, Iq4XsBlock, Q8KBlock, QK_K};
use fwe_core::tensor::{ColumnBatch, MatrixShape, RowRange, TensorRole, WeightFormat};
use fwe_formats::gguf::{GgmlType, GgufFile};
use fwe_formats::packer::{PackDirective, pack_iq4_xs_bundle};
use fwe_runtime::arena::DecodeArena;
use fwe_runtime::planner::{DeviceInventory, FfnSplitPlan, PlacementPlanner, PlacementPolicy};
use fwe_runtime::scheduler::SplitMatMulScheduler;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let Some(cmd) = args.first().map(String::as_str) else {
        print_usage();
        return Ok(());
    };

    match cmd {
        "inspect-spec" => {
            if args.len() > 1 {
                return Err("usage: fwe inspect-spec".into());
            }
            cmd_inspect_spec()
        }
        "inspect-gguf" => cmd_inspect_gguf(&args[1..]),
        "plan" => cmd_plan(&args[1..]),
        "pack" => cmd_pack(&args[1..]),
        "bench-cpu" => cmd_bench_cpu(&args[1..]),
        "verify-split" => {
            if args.len() > 1 {
                return Err("usage: fwe verify-split".into());
            }
            cmd_verify_split()
        }
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        other => Err(format!("unknown subcommand `{other}` (try `fwe --help`)").into()),
    }
}

fn print_usage() {
    println!("fwe — Rust-first heterogeneous inference engine for Qwen3.8-27B");
    println!();
    println!("Commands:");
    println!("  inspect-spec                       Print canonical Qwen3.8-27B topology");
    println!("  inspect-gguf <path.gguf>           Parse GGUF v3 metadata and tensor breakdown");
    println!(
        "  plan [--u200] [--cptc]             Compute role-split placement across CPU/GPU/FPGA"
    );
    println!(
        "  pack <in.gguf> <out-dir> [--u200]  Pack IQ4_XS FFN slices into hardware-native bundle"
    );
    println!(
        "  bench-cpu [--threads N] [--k 1..8] [--iters N]  Benchmark AVX2 K-column FFN matmul"
    );
    println!(
        "  verify-split                       Verify bit-exact K=3 CPU+FPGA split vs CPU-only"
    );
}

fn cmd_inspect_spec() -> Result<(), Box<dyn std::error::Error>> {
    let cfg = ModelConfig::qwen3_8_27b()?;
    print_model_config("Qwen3.8-27B (qwen3_5_text)", &cfg);
    Ok(())
}

fn cmd_inspect_gguf(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    if args.len() != 1 {
        return Err("usage: fwe inspect-gguf <path.gguf>".into());
    }
    let gguf = GgufFile::open(Path::new(&args[0]))?;
    let cfg = gguf.extract_qwen35_config()?;
    let model_name = gguf
        .metadata()
        .get("general.name")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("Qwen3.8 GGUF");
    print_model_config(model_name, &cfg);

    let total_tensors = gguf.tensors().len();
    let iq4xs_tensors = gguf
        .tensors()
        .iter()
        .filter(|t| t.ggml_type() == GgmlType::Iq4Xs)
        .count();
    let total_payload_mib: f64 = gguf
        .tensors()
        .iter()
        .map(|t| t.byte_len() as f64)
        .sum::<f64>()
        / (1024.0 * 1024.0);
    println!(
        "GGUF v3: {} tensors ({} IQ4_XS), data_offset={}, payload={:.1} MiB",
        total_tensors,
        iq4xs_tensors,
        gguf.data_offset(),
        total_payload_mib
    );
    Ok(())
}

fn cmd_pack(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    if args.len() < 2 {
        return Err("usage: fwe pack <in.gguf> <out-dir> [--u200]".into());
    }
    let gguf_path = Path::new(&args[0]);
    let out_dir = Path::new(&args[1]);
    let mut use_u200 = false;
    for flag in &args[2..] {
        match flag.as_str() {
            "--u200" => use_u200 = true,
            other => {
                return Err(format!(
                    "unknown flag `{other}` (usage: fwe pack <in.gguf> <out-dir> [--u200])"
                )
                .into());
            }
        }
    }

    let mut gguf = GgufFile::open(gguf_path)?;
    let cfg = gguf.extract_qwen35_config()?;
    let model_id = gguf
        .metadata()
        .get("general.name")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("Qwen3.8-27B")
        .to_owned();

    let cpu_caps = CpuBackend::host_ddr5_capabilities()?;
    let gpu = CudaDeviceProfile::discrete_ampere_6gb()?;
    let fpga = if use_u200 {
        FpgaBoardProfile::alveo_u200(false)?
    } else {
        FpgaBoardProfile::kintex_ku5p(false)?
    };
    let inv = DeviceInventory::new(
        cpu_caps,
        Some(gpu.capabilities().clone()),
        Some(fpga.capabilities().clone()),
    )?;
    let plan = PlacementPlanner::plan(&cfg, &inv, PlacementPolicy::RoleSplit)?;

    let hidden = cfg.hidden_size() as u64;
    let intermediate = cfg.intermediate_size() as u64;
    let mut directives = Vec::new();
    for layer in plan.layers() {
        let idx = layer.index.get();
        if let Some(split) = layer.ffn_gate_up_split {
            push_ffn_directives(
                &gguf,
                &mut directives,
                layer.index,
                format!("blk.{idx}.ffn_gate.weight"),
                format!("blk.{idx}.ffn_gate"),
                TensorRole::FfnGate,
                (hidden, intermediate),
                split,
            )?;
            push_ffn_directives(
                &gguf,
                &mut directives,
                layer.index,
                format!("blk.{idx}.ffn_up.weight"),
                format!("blk.{idx}.ffn_up"),
                TensorRole::FfnUp,
                (hidden, intermediate),
                split,
            )?;
        }
        if let Some(split) = layer.ffn_down_split {
            push_ffn_directives(
                &gguf,
                &mut directives,
                layer.index,
                format!("blk.{idx}.ffn_down.weight"),
                format!("blk.{idx}.ffn_down"),
                TensorRole::FfnDown,
                (intermediate, hidden),
                split,
            )?;
        }
    }

    let manifest = pack_iq4_xs_bundle(&mut gguf, model_id, cfg, &directives, out_dir)?;
    let total_mib: f64 = manifest
        .slices()
        .iter()
        .map(|s| s.byte_len() as f64)
        .sum::<f64>()
        / (1024.0 * 1024.0);
    println!(
        "Packed {} hardware-native slices ({:.1} MiB) into {}",
        manifest.slices().len(),
        total_mib,
        out_dir.display()
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn push_ffn_directives(
    gguf: &GgufFile,
    directives: &mut Vec<PackDirective>,
    layer: fwe_core::config::LayerIndex,
    gguf_name: String,
    slice_prefix: String,
    role: TensorRole,
    expected_dims: (u64, u64),
    split: FfnSplitPlan,
) -> Result<(), Box<dyn std::error::Error>> {
    let info = gguf
        .tensor(&gguf_name)
        .ok_or_else(|| format!("planned FFN tensor `{gguf_name}` missing from GGUF"))?;
    if info.ggml_type() != GgmlType::Iq4Xs {
        return Err(format!(
            "planned FFN tensor `{gguf_name}` has type {:?}; IQ4_XS bundle packer requires Iq4Xs",
            info.ggml_type()
        )
        .into());
    }
    if info.dims() != [expected_dims.0, expected_dims.1] {
        return Err(format!(
            "planned FFN tensor `{gguf_name}` dims {:?} do not match model config [{}, {}]",
            info.dims(),
            expected_dims.0,
            expected_dims.1
        )
        .into());
    }
    if let (Some(fpga_rows), Some(fpga_fmt)) = (split.fpga_rows, split.fpga_format) {
        directives.push(PackDirective {
            gguf_tensor_name: gguf_name.clone(),
            slice_name: format!("{slice_prefix}.fpga"),
            layer: Some(layer),
            role,
            rows: fpga_rows,
            target_format: fpga_fmt,
        });
    }
    directives.push(PackDirective {
        gguf_tensor_name: gguf_name,
        slice_name: format!("{slice_prefix}.cpu"),
        layer: Some(layer),
        role,
        rows: split.cpu_rows,
        target_format: WeightFormat::CpuTiledIq4Xs,
    });
    Ok(())
}

fn print_model_config(label: &str, cfg: &ModelConfig) {
    println!("Model: {label}");
    println!(
        "Layers: {} total ({} linear attention / GDN, {} full attention / GQA)",
        cfg.num_layers(),
        cfg.linear_attention_layer_count(),
        cfg.full_attention_layer_count()
    );
    println!(
        "Hidden: {}, FFN intermediate: {}, Vocab: {}",
        cfg.hidden_size(),
        cfg.intermediate_size(),
        cfg.vocab_size()
    );
    println!(
        "Full attention: {} Q heads, {} KV heads, head_dim={}, rotary_dim={}, rope_theta={}",
        cfg.attention().num_attention_heads(),
        cfg.attention().num_key_value_heads(),
        cfg.attention().head_dim(),
        cfg.rope().rotary_dim(),
        cfg.rope().theta()
    );
    println!(
        "Linear attention: {} K heads x {}, {} V heads x {}, conv_k={}, state/layer={} MiB",
        cfg.linear_attention().num_key_heads(),
        cfg.linear_attention().key_head_dim(),
        cfg.linear_attention().num_value_heads(),
        cfg.linear_attention().value_head_dim(),
        cfg.linear_attention().conv_kernel_dim(),
        cfg.linear_attention().recurrent_state_bytes() / (1024 * 1024)
    );
    println!(
        "MTP draft layers: {}, dedicated_embeddings={}",
        cfg.mtp().num_hidden_layers(),
        cfg.mtp().dedicated_embeddings()
    );
}

fn cmd_plan(flags: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let mut use_u200 = false;
    let mut use_cptc = false;
    for flag in flags {
        match flag.as_str() {
            "--u200" => use_u200 = true,
            "--cptc" => use_cptc = true,
            other => {
                return Err(
                    format!("unknown flag `{other}` (usage: fwe plan [--u200] [--cptc])").into(),
                );
            }
        }
    }

    let cfg = ModelConfig::qwen3_8_27b()?;
    let cpu_caps = CpuBackend::host_ddr5_capabilities()?;
    let gpu = CudaDeviceProfile::discrete_ampere_6gb()?;
    let fpga = if use_u200 {
        FpgaBoardProfile::alveo_u200(use_cptc)?
    } else {
        FpgaBoardProfile::kintex_ku5p(use_cptc)?
    };

    let inv = DeviceInventory::new(
        cpu_caps,
        Some(gpu.capabilities().clone()),
        Some(fpga.capabilities().clone()),
    )?;
    let plan = PlacementPlanner::plan(&cfg, &inv, PlacementPolicy::RoleSplit)?;

    let fpga_layers = plan
        .layers()
        .iter()
        .filter(|l| l.ffn_gate_up_split.and_then(|s| s.fpga_rows).is_some())
        .count();

    println!("Policy: {:?}", plan.policy());
    println!("CPU: {}", inv.cpu().name());
    if let Some(g) = inv.gpu() {
        println!("GPU: {}", g.name());
    }
    if let Some(f) = inv.fpga() {
        println!("FPGA: {}", f.name());
    }
    println!("Output head: {:?}", plan.output_head_device());
    println!(
        "FPGA row share target: {:.1}%, active FFN layers: {}/{}, DDR4 weight budget used: {:.1} MiB",
        plan.fpga_row_share() * 100.0,
        fpga_layers,
        plan.layers().len(),
        (plan.fpga_weight_bytes() as f64) / (1024.0 * 1024.0)
    );
    Ok(())
}

fn cmd_bench_cpu(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let mut threads = DEFAULT_CPU_THREADS;
    let mut k_val: usize = 3;
    let mut iters: usize = 20;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--threads" => {
                let Some(v) = args.get(i + 1) else {
                    return Err("missing value for `--threads`".into());
                };
                threads = v.parse::<usize>()?;
                if threads == 0 {
                    return Err("`--threads` must be >= 1".into());
                }
                i += 2;
            }
            "--k" => {
                let Some(v) = args.get(i + 1) else {
                    return Err("missing value for `--k`".into());
                };
                k_val = v.parse::<usize>()?;
                i += 2;
            }
            "--iters" => {
                let Some(v) = args.get(i + 1) else {
                    return Err("missing value for `--iters`".into());
                };
                iters = v.parse::<usize>()?;
                if iters == 0 {
                    return Err("`--iters` must be >= 1".into());
                }
                i += 2;
            }
            other => {
                return Err(format!(
                    "unknown flag `{other}` (usage: fwe bench-cpu [--threads N] [--k 1..8] [--iters N])"
                )
                .into());
            }
        }
    }

    let cfg = ModelConfig::qwen3_8_27b()?;
    let shape = MatrixShape::new(cfg.intermediate_size(), cfg.hidden_size())?;
    let rows = RowRange::new(0, shape.rows(), shape.rows())?;
    let cols = ColumnBatch::new(k_val)?;
    let sb = shape.super_blocks_per_row();

    let block = Iq4XsBlock::from_parts(0x3800, 0x5a5a, [0x12, 0x34, 0x56, 0x78], [0x5a; 128]);
    let weights = vec![block; shape.rows() * sb];
    let mut raw_act = [0.0_f32; QK_K];
    for (idx, v) in raw_act.iter_mut().enumerate() {
        *v = ((idx as f32) - 128.0) * 0.01;
    }
    let act_block = Q8KBlock::quantize(&raw_act)?;
    let acts = vec![act_block; cols.get() * sb];

    let mut cpu = CpuBackend::host_ddr5_profile_with_threads(shape.rows(), threads)?;
    let job = RowSliceJob {
        shape,
        rows,
        columns: cols,
        weight_blocks: &weights,
        activation_blocks: &acts,
    };
    let mut out = vec![0.0_f32; cols.get() * shape.rows()];

    // Warmup
    let p = cpu.submit_row_slice(&job)?;
    cpu.finish_row_slice(p, &mut out)?;

    let start = Instant::now();
    for _ in 0..iters {
        let pending = cpu.submit_row_slice(&job)?;
        cpu.finish_row_slice(pending, &mut out)?;
    }
    let elapsed_s = start.elapsed().as_secs_f64();
    let weight_bytes = (weights.len() * IQ4_XS_BLOCK_BYTES) as f64;
    let ms_per_iter = (elapsed_s / iters as f64) * 1000.0;
    let gbps = if elapsed_s > 0.0 {
        (weight_bytes * iters as f64) / (elapsed_s * 1e9)
    } else {
        0.0
    };

    println!(
        "bench-cpu: {}x{} IQ4_XS (K={}, threads={}, avx2={}): {:.2} ms/matmul, {:.2} GB/s weight read, out[0]={:.4}",
        shape.rows(),
        shape.cols(),
        cols.get(),
        cpu.num_threads(),
        cpu.avx2_enabled(),
        ms_per_iter,
        gbps,
        out[0]
    );
    Ok(())
}

fn cmd_verify_split() -> Result<(), Box<dyn std::error::Error>> {
    verify_k3_split_bit_exact()?;
    println!(
        "verify-split PASS: K=3 CPU+FPGA split matches CPU-only bit-for-bit (0 differing bits)"
    );
    Ok(())
}

fn verify_k3_split_bit_exact() -> Result<(), Box<dyn std::error::Error>> {
    let model = ModelConfig::qwen3_8_27b()?;
    let mut arena = DecodeArena::new_boxed(&model);

    let shape = MatrixShape::new(128, 512)?;
    let fpga_rows = RowRange::new(0, 32, 128)?;
    let cpu_rows = RowRange::new(32, 128, 128)?;
    let all_rows = RowRange::new(0, 128, 128)?;
    let cols = ColumnBatch::new(3)?;

    let sb = shape.super_blocks_per_row();
    let mut all_weights = Vec::with_capacity(shape.rows() * sb);
    for r in 0..shape.rows() {
        for b in 0..sb {
            let mut qs = [0u8; 128];
            for (i, byte) in qs.iter_mut().enumerate() {
                let lo = ((r * 7 + b * 11 + i * 3) & 0x0f) as u8;
                let hi = ((r * 13 + b * 5 + i * 9 + 1) & 0x0f) as u8;
                *byte = lo | (hi << 4);
            }
            all_weights.push(Iq4XsBlock::from_parts(
                0x3800,
                0x5a5a,
                [0x12, 0x34, 0x56, 0x78],
                qs,
            ));
        }
    }

    let mut activations = Vec::with_capacity(cols.get() * sb);
    for c in 0..cols.get() {
        for b in 0..sb {
            let mut raw = [0.0_f32; QK_K];
            for (i, v) in raw.iter_mut().enumerate() {
                *v = (((i + c * 29 + b * 17) as f32) - 120.0) * 0.015;
            }
            activations.push(Q8KBlock::quantize(&raw)?);
        }
    }

    let mut cpu_ref = CpuBackend::host_ddr5_profile(shape.rows())?;
    let ref_job = RowSliceJob {
        shape,
        rows: all_rows,
        columns: cols,
        weight_blocks: &all_weights,
        activation_blocks: &activations,
    };
    let ref_pending = cpu_ref.submit_row_slice(&ref_job)?;
    let mut ref_out = vec![0.0_f32; cols.get() * shape.rows()];
    cpu_ref.finish_row_slice(ref_pending, &mut ref_out)?;

    let mut cpu_split = CpuBackend::host_ddr5_profile(shape.rows())?;
    let mut fpga_split =
        FpgaBackend::new_simulated(FpgaBoardProfile::kintex_ku5p(false)?, shape.rows());
    let fpga_weights = &all_weights[..fpga_rows.len() * sb];
    let cpu_weights = &all_weights[fpga_rows.len() * sb..];
    let mut split_out = vec![0.0_f32; cols.get() * shape.rows()];

    SplitMatMulScheduler::execute_split(
        &mut cpu_split,
        &mut fpga_split,
        &mut arena,
        shape,
        fpga_rows,
        cpu_rows,
        cols,
        fpga_weights,
        cpu_weights,
        &activations,
        &mut split_out,
    )?;

    for (idx, (&expected, &actual)) in ref_out.iter().zip(split_out.iter()).enumerate() {
        if expected.to_bits() != actual.to_bits() {
            return Err(format!(
                "bit mismatch at output index {idx}: expected 0x{:08x}, got 0x{:08x}",
                expected.to_bits(),
                actual.to_bits()
            )
            .into());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_k3_heterogeneous_execution_is_bit_identical() -> Result<(), Box<dyn std::error::Error>>
    {
        verify_k3_split_bit_exact()
    }
}
