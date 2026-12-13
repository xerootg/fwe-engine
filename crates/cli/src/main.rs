//! Host CLI binary for `fwe-engine`: spec inspection, placement planning, and exactness checks.

use std::env;
use std::process::ExitCode;

use fwe_backend_cpu::CpuBackend;
use fwe_backend_cuda::CudaDeviceProfile;
use fwe_backend_fpga::{FpgaBackend, FpgaBoardProfile};
use fwe_core::backend::{RowSliceBackend, RowSliceJob};
use fwe_core::config::ModelConfig;
use fwe_core::quant::{Iq4XsBlock, Q8KBlock, QK_K};
use fwe_core::tensor::{ColumnBatch, MatrixShape, RowRange};
use fwe_runtime::arena::DecodeArena;
use fwe_runtime::planner::{DeviceInventory, PlacementPlanner, PlacementPolicy};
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
        "inspect-spec" => cmd_inspect_spec(),
        "plan" => cmd_plan(&args[1..]),
        "verify-split" => cmd_verify_split(),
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
    println!("  inspect-spec                 Print canonical Qwen3.8-27B topology");
    println!("  plan [--u200] [--cptc]       Compute role-split placement across CPU/GPU/FPGA");
    println!("  verify-split                 Verify bit-exact K=3 CPU+FPGA split against CPU-only");
}

fn cmd_inspect_spec() -> Result<(), Box<dyn std::error::Error>> {
    let cfg = ModelConfig::qwen3_8_27b()?;
    println!("Model: Qwen3.8-27B (qwen3_5_text)");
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
    Ok(())
}

fn cmd_plan(flags: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let use_u200 = flags.iter().any(|f| f == "--u200");
    let use_cptc = flags.iter().any(|f| f == "--cptc");

    let cfg = ModelConfig::qwen3_8_27b()?;
    let cpu = CpuBackend::host_ddr5_profile(cfg.intermediate_size())?;
    let gpu = CudaDeviceProfile::discrete_ampere_6gb()?;
    let fpga = if use_u200 {
        FpgaBoardProfile::alveo_u200(use_cptc)?
    } else {
        FpgaBoardProfile::kintex_ku5p(use_cptc)?
    };

    let inv = DeviceInventory::new(
        cpu.capabilities().clone(),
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
