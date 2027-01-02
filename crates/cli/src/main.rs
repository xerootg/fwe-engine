//! Host CLI binary for `fwe-engine`: spec inspection, GGUF packing, planning, and exactness checks.

mod bank_bench;
mod bench_support;
mod call_trace;
mod chat;
mod chat_glm;
mod engine;
mod expert_store_cmd;
mod fpga_call_bench;
mod fpga_moe_bench;
mod fpga_queue_bench;
mod gdn_bench;
mod gguf_model;
mod glm5_expert_store;
mod glm5_gpu_model;
mod glm5_model;
mod hc_bench;
mod json_schema;
mod probe_node;
mod q8k_bench;
mod qwen3next_model;
mod qwen4_fpga;
mod qwen4_model;
mod serve;
mod store_bench;
mod tool_grammar;
mod verify_hip;
mod verify_hip_rtc;
mod verify_nvrtc;

use std::env;
use std::io::{self, Write};
use std::num::{NonZeroU32, NonZeroU64};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use fwe_backend_cpu::{CpuBackend, CpuVisionOps, CpuVisionScratch, DEFAULT_CPU_THREADS};
use fwe_backend_cuda::{CudaBackend, CudaDeviceProfile};
use fwe_backend_fpga::{FpgaBackend, FpgaBoardProfile};
use fwe_core::attention::{AttentionColumn, KvPrecision, gqa_decode_step};
use fwe_core::backend::{RowSliceBackend, RowSliceJob};
use fwe_core::config::{AttentionSpec, LinearAttentionSpec, ModelConfig, Qwen3NextConfig};
use fwe_core::gdn::{GdnDecayConvention, GdnHeadMapping, GdnLayerState};
use fwe_core::ggml_quant::{QuantType, dot_row_k_columns};
use fwe_core::glm5::{
    GLM5_BEGIN_OF_IMAGE_TOKEN_ID, GLM5_END_OF_IMAGE_TOKEN_ID, GLM5_IMAGE_TOKEN_ID, Glm5Config,
    HC_STREAMS,
};
use fwe_core::glm5_vision::preprocess_glm5_image;
use fwe_core::glm5_vision_tower::{
    Glm5VisionScratch, VisionAttnPrecision, encode_glm5_preprocessed_image,
};
use fwe_core::quant::{IQ4_XS_BLOCK_BYTES, Iq4XsBlock, Q8KBlock, QK_K};
use fwe_core::qwen4::Qwen4Config;
use fwe_core::splitmix64::SplitMix64;
use fwe_core::tensor::{
    ColumnBatch, MAX_DECODE_COLUMNS, MatrixShape, RowRange, TensorRole, WeightFormat,
};
use fwe_formats::gguf::{GgmlType, GgufFile, Glm5MmprojSpec, ShardedGgufFile};
use fwe_formats::image_io::decode_image_file;
use fwe_formats::io::read_bounded;
use fwe_formats::mmproj::LoadedGlm5Mmproj;
use fwe_formats::model_bundle::pack_qwen35_model_bundle;
use fwe_formats::packer::{PackDirective, pack_iq4_xs_bundle};
use fwe_formats::tokenizer::BpeTokenizer;
use fwe_runtime::arena::DecodeArena;
use fwe_runtime::cache::LayerKvBuffer;
use fwe_runtime::glm5_model::ImageEmbeddingCursor;
#[cfg(test)]
use fwe_runtime::model::Qwen35Runner;
use fwe_runtime::model::argmax_token;
use fwe_runtime::planner::{DeviceInventory, FfnSplitPlan, PlacementPlanner, PlacementPolicy};
use fwe_runtime::scheduler::SplitMatMulScheduler;
use fwe_runtime::speculate::draft_ngram_from_history;
use fwe_runtime::stage_digest::{FORK_FNV_BASIS, fork_fnv1a64_f32, fork_fnv1a64_update_f32};

use crate::engine::{EngineLoadOptions, ModelLoaderRegistry, load_engine};
use crate::gguf_model::FpgaSplitConfig;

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
        "tokenize" => cmd_tokenize(&args[1..]),
        "plan" => cmd_plan(&args[1..]),
        "pack" => cmd_pack(&args[1..]),
        "pack-model" => cmd_pack_model(&args[1..]),
        "pack-experts" => expert_store_cmd::cmd_pack_experts(&args[1..]),
        "pack-fpga-experts" => expert_store_cmd::cmd_pack_fpga_experts(&args[1..]),
        "inspect-store" => expert_store_cmd::cmd_inspect_store(&args[1..]),
        "verify-store" => expert_store_cmd::cmd_verify_store(&args[1..]),
        "verify-fpga-store" => expert_store_cmd::cmd_verify_fpga_store(&args[1..]),
        "bench-bank" => bank_bench::cmd_bench_bank(&args[1..]),
        "bench-store" => store_bench::cmd_bench_store(&args[1..]),
        "bench-cpu" => cmd_bench_cpu(&args[1..]),
        "bench-cuda" => cmd_bench_cuda(&args[1..]),
        "bench-gdn-mixer" => gdn_bench::cmd_bench_gdn_mixer(&args[1..]),
        "bench-hc-mix" => hc_bench::cmd_bench_hc_mix(&args[1..]),
        "generate" => cmd_generate(&args[1..]),
        "serve" => serve::cmd_serve(&args[1..]),
        "verify-cuda" => {
            if args.len() > 1 {
                return Err("usage: fwe verify-cuda".into());
            }
            cmd_verify_cuda()
        }
        "verify-cuda-state" => {
            if args.len() > 1 {
                return Err("usage: fwe verify-cuda-state".into());
            }
            cmd_verify_cuda_state()
        }
        "verify-nvrtc" => verify_nvrtc::cmd_verify_nvrtc(&args[1..]),
        "verify-hip-rtc" => verify_hip_rtc::cmd_verify_hip_rtc(&args[1..]),
        "verify-hip" => verify_hip::cmd_verify_hip(&args[1..]),
        "verify-glm-decode" => glm5_gpu_model::cmd_verify_glm_decode(&args[1..]),
        "probe-node" => probe_node::cmd_probe_node(&args[1..]),
        "verify-fpga" => cmd_verify_fpga(&args[1..]),
        "bench-fpga-calls" => fpga_call_bench::cmd_bench_fpga_calls(&args[1..]),
        "bench-fpga-queue" => fpga_queue_bench::cmd_bench_fpga_queue(&args[1..]),
        "bench-fpga-moe" => fpga_moe_bench::cmd_bench_fpga_moe(&args[1..]),
        "bench-q8k" => q8k_bench::cmd_bench_q8k(&args[1..]),
        "bench-qsa" => cmd_bench_qsa(&args[1..]),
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
        "  tokenize <path.gguf> (--prompt <text> | --file <path>) [--no-parse-special] [--ids]"
    );
    println!("  pack-experts <in.gguf> <out.k3xs>  Pack every routed expert into a K3XS v1 store");
    println!(
        "  pack-fpga-experts <in.gguf> <out.fbxs>  Pack IQ4_XS routed experts into an FBXS 4-row FPGA burst store"
    );
    println!("  inspect-store <store.k3xs|fbxs>    Validate and print an expert store's index");
    println!(
        "  verify-store <store.k3xs> <in.gguf> [--per-layer N]  Check a K3XS store against its GGUF"
    );
    println!(
        "  verify-fpga-store <store.fbxs> <in.gguf> [--per-layer N]  Check an FBXS burst store against its GGUF"
    );
    println!(
        "  bench-bank <trace> --bank-mib N --policy P --group L:B ...  Replay a routing trace through an expert bank"
    );
    println!(
        "  bench-store <store.k3xs> --bank-mib N --threads T [...]      Read a store through a bank (one JSON line)"
    );
    println!(
        "  plan [--u200] [--cptc]             Compute role-split placement across CPU/GPU/FPGA"
    );
    println!(
        "  pack <in.gguf> <out-dir> [--u200] [--cptc]  Pack FFN slices into hardware-native bundle"
    );
    println!(
        "  pack-model <in.gguf> <out-dir> [--cptc-ffn] [--threads N]  Pack full runnable model bundle"
    );
    println!(
        "  bench-cpu [--threads N] [--k 1..32] [--iters N]  Benchmark AVX2 K-column FFN matmul"
    );
    println!(
        "  bench-cuda                         Benchmark all CUDA GEMV kernels and launch overhead"
    );
    println!(
        "  bench-gdn-mixer [--ks 1,8,16,32] [--iters N] [--warmup N]  Benchmark the fused CUDA GDN mixer on Qwen4-35B-A3B shapes"
    );
    println!(
        "  bench-hc-mix [--ks 1,8,16,32] [--iters N] [--warmup N] [--events] [--merged]  Benchmark the fused CUDA HC mix on Qwen4-35B-A3B shapes"
    );
    println!("  generate <path.gguf|bundle-dir> {GENERATE_ARGS}");
    println!(
        "  serve <path.gguf|bundle-dir> [--host 0.0.0.0] [--port 8090] [--alias qwen3.8-27b] [--threads N] [--max-seq-len N | --ctx-per-slot N0,N1,...] [--kv f32|f16|q8_0] [--gpu-vram-mib N] [--fpga-dev /dev/xdma0] [--fpga-share 0.08] [--fpga-cpu N] [--fpga-max-k N] [--no-fpga-prefill] [--use-mtp] [--no-cuda-qsa] [--spec-ngram N] [--spec-draft-max N] [--ctx-checkpoints N] [--checkpoint-min-step N] [(-cram | --cache-ram) MIB] [--cache-disk DIR [--cache-disk-mib MIB] [--cache-disk-min-free-pct PCT] [--cache-disk-queue N] [--cache-disk-stream-mib MIB]] [--parallel N] [--api-key-env VAR] [--static-dir DIR] [--default-max-tokens N]"
    );
    println!(
        "  --fpga-share: Qwen3.8, share of each dense FFN matrix's rows (default 0.08); Qwen4, share of each routed expert's gate and up rows (default 0.06)"
    );
    println!(
        "  verify-cuda                        Verify all 10 CUDA warp kernels against fwe-core"
    );
    println!(
        "  verify-cuda-state                  Verify GPU-resident KV (F32/F16/Q8_0) + GDN state & rollback"
    );
    println!(
        "  verify-nvrtc --arch 86,90,121      Compile every CUDA kernel unit with NVRTC (no GPU needed)\n\
           verify-hip-rtc --arch gfx1151      Compile every HIP kernel unit with hipRTC (no GPU needed)\n\
           verify-hip [--expect-profile FILE] Initialize the HIP device, run its arithmetic probes, print the profile\n\
           verify-glm-decode <path.gguf> [--gpu-backend auto|cuda|hip] [--glm-prefill-order int8-tile|lane32|both] [--expert-store]  Verify GLM-5.3-Flash GPU decode bit-exact against IeeeLane32/IeeeInt8Tile oracle\n\
           probe-node [--sysfs-root DIR] [--bench-mib N | --no-bench]  Emit one-line JSON node capability probe"
    );
    println!(
        "  verify-fpga [--dev /dev/xdma0] [--rows N] [--cols N]  Verify bit-exact FPGA XDMA hardware"
    );
    println!(
        "  verify-split                       Verify bit-exact K=3 CPU+FPGA split vs CPU-only"
    );
    println!(
        "  bench-fpga-calls [--dev /dev/xdma0] [--threads N] [--fpga-cpu N] [--shares 0.05,0.11] [--k 1,2] [--iters N] [--warmup N] [--probe on|off] [--out-dir DIR]  Per-stage latency of FFN calls: CPU, CPU+FPGA split, FPGA alone"
    );
    println!(
        "  bench-fpga-queue [--dev /dev/xdma0 | --sim] [--fpga-cpu N] [--iters N] [--warmup N]  Qwen4 expert-shaped batches: one call per job against one descriptor-queue batch"
    );
    println!(
        "  bench-fpga-moe [--dev /dev/xdma0 | --sim] [--threads N] [--fpga-cpu N] [--shares 0.06,0.11,0.18] [--k 1,2,4] [--unique N] [--iters N] [--warmup N]  One Qwen4 routed-expert layer: CPU-only against the CPU+FPGA gate/up split, bit-checked"
    );
    println!(
        "  bench-q8k [--threads N] [--widths 5120,17408] [--k 1,2] [--iters N] [--warmup N]  Q8_K activation quantize time, calling thread vs worker pool"
    );
    println!(
        "  bench-qsa [--n-pos N] [--iters N]  Qwen4 QSA decode attention step vs serial reference kernel: bit-exactness and timing, one Q8_0 KV layer"
    );
    println!(
        "  bench-qsa --sweep                  Same equality check over many context lengths, 1 to 4 columns, dense / Indexer / random selections"
    );
}

fn cmd_inspect_spec() -> Result<(), Box<dyn std::error::Error>> {
    let cfg = ModelConfig::qwen3_8_27b()?;
    print_model_config("Qwen3.8-27B (qwen3_5_text)", &cfg);
    println!();
    let q4 = Qwen4Config::qwen4_35b_a3b()?;
    print_qwen4_config("Qwen4-35B-A3B (qwen4_moe_text)", &q4);
    println!();
    let glm5 = Glm5Config::glm5_3_flash()?;
    print_glm5_config("GLM-5.3-Flash (glm5_next)", &glm5);
    println!();
    let q3n = Qwen3NextConfig::qwen3_next_80b_a3b()?;
    print_qwen3next_config("Qwen3-Next-80B-A3B (qwen3next)", &q3n);
    Ok(())
}

pub(crate) fn print_qwen3next_config(title: &str, cfg: &Qwen3NextConfig) {
    let t = cfg.trunk();
    println!("=== {title} ===");
    println!(
        "layers: {} ({} GDN linear, {} GQA full), hidden={}, vocab={}, max_ctx={}, eos={}",
        t.num_layers(),
        t.linear_attention_layer_count(),
        t.full_attention_layer_count(),
        t.hidden_size(),
        t.vocab_size(),
        t.max_position_embeddings(),
        t.eos_token_id(),
    );
    println!(
        "GDN: k_heads={}x{}d, v_heads={}x{}d, conv_k={}; GQA: q_heads={} kv_heads={} head_dim={} rotary={}",
        t.linear_attention().num_key_heads(),
        t.linear_attention().key_head_dim(),
        t.linear_attention().num_value_heads(),
        t.linear_attention().value_head_dim(),
        t.linear_attention().conv_kernel_dim(),
        t.attention().num_attention_heads(),
        t.attention().num_key_value_heads(),
        t.attention().head_dim(),
        t.rope().rotary_dim(),
    );
    println!(
        "MoE: {} experts (top-{} active, ffn={}), gated shared_ffn={}",
        cfg.num_experts(),
        cfg.num_experts_per_tok(),
        cfg.moe_intermediate_size(),
        cfg.shared_expert_intermediate_size(),
    );
}

pub(crate) fn print_glm5_config(title: &str, cfg: &Glm5Config) {
    println!("=== {title} ===");
    println!(
        "layers: {} ({} KDA linear, {} DSA latent, {} leading dense) + {} NextN, hidden={}, hc={}x, vocab={}, max_ctx={}, cache={:?}",
        cfg.spec().layers(),
        cfg.kda_layer_count(),
        cfg.dsa_layer_count(),
        cfg.spec().dense_lead(),
        cfg.spec().nextn_layers(),
        cfg.hidden(),
        HC_STREAMS,
        cfg.vocab_size(),
        cfg.context_length(),
        cfg.cache_precision(),
    );
    println!(
        "KDA: heads={}x{}d; MLA: heads={} q_rank={} latent={} k={}d v={}d; indexer: {}h/{}d pool={} top_k={}",
        cfg.kda().heads(),
        cfg.kda().head_dim(),
        cfg.mla().heads(),
        cfg.mla().q_rank(),
        cfg.mla().latent(),
        cfg.mla().key_dim(),
        cfg.mla().value_dim(),
        cfg.indexer().heads(),
        cfg.indexer().head_dim(),
        cfg.indexer().pool(),
        cfg.indexer().top_k(),
    );
    println!(
        "FFN: dense={}, MoE={} experts (top-{} active, scale={}, ffn={}), shared_ffn={}, eos={:?}, bos={:?}",
        cfg.dense_ffn(),
        cfg.num_experts(),
        cfg.experts_per_tok(),
        cfg.routed_scale(),
        cfg.expert_ffn(),
        cfg.shared_ffn(),
        cfg.eos_token_ids(),
        cfg.bos_token_id(),
    );
}

pub(crate) fn print_glm5v_mmproj(title: &str, spec: &Glm5MmprojSpec) {
    let cfg = spec.vision_config();
    println!("=== {title} (glm5v mmproj) ===");
    println!(
        "vision: {} blocks, hidden={}, heads={}x{}d, ffn={}, patch={}px, merge={}x, proj={}, merger_ffn={}",
        cfg.block_count(),
        cfg.embedding_length(),
        cfg.head_count(),
        cfg.head_dim(),
        cfg.feed_forward_length(),
        cfg.patch_size(),
        cfg.spatial_merge_size(),
        cfg.projection_dim(),
        cfg.merger_ffn_length(),
    );
    println!(
        "budget: min_px={} ({} tokens) .. max_px={} ({} tokens), align={}px, clamp={}, eps={}, rope_theta={}",
        cfg.image_min_pixels(),
        cfg.image_min_pixels() / cfg.align_factor().pow(2),
        cfg.image_max_pixels(),
        cfg.image_max_pixels() / cfg.align_factor().pow(2),
        cfg.align_factor(),
        cfg.swiglu_clamp(),
        cfg.layer_norm_eps(),
        cfg.rope_theta(),
    );
    println!(
        "tensors: {} blocks x 14, patch_embd {:?} x2 + bias {:?}, post_ln {:?}, patch_merger {:?}, fc {:?}, merger gate/up {:?}/down {:?}, merger gate stored as {:?} (each matrix BF16 or F32)",
        spec.blocks().len(),
        spec.patch_embd().dims(),
        spec.patch_embd_bias().dims(),
        spec.post_ln().dims(),
        spec.patch_merger().dims(),
        spec.fc().dims(),
        spec.gate().dims(),
        spec.down().dims(),
        spec.gate().ggml_type(),
    );
}

pub(crate) fn print_qwen4_config(title: &str, cfg: &Qwen4Config) {
    println!("=== {title} ===");
    println!(
        "layers: {} ({} GDN linear, {} QSA sparse), hidden={}, hc={}x (dim={}, lowrank={}), vocab={}, max_ctx={}",
        cfg.num_layers(),
        cfg.linear_attention_layer_count(),
        cfg.full_attention_layer_count(),
        cfg.hidden_size(),
        cfg.hyper_connection().count(),
        cfg.hc_dim(),
        cfg.hyper_connection().low_rank(),
        cfg.vocab_size(),
        cfg.max_position_embeddings(),
    );
    println!(
        "QSA: q_heads={}, kv_heads={}, head_dim={}, indexer={}h/{}d compress={}x budget={}",
        cfg.attention().num_attention_heads(),
        cfg.attention().num_key_value_heads(),
        cfg.attention().head_dim(),
        cfg.indexer().num_heads(),
        cfg.indexer().head_dim(),
        cfg.indexer().compress_ratio(),
        cfg.indexer().budget(),
    );
    println!(
        "MoE: {} experts (top-{} active, ffn={}), shared_ffn={}, MTP layers={}",
        cfg.moe().num_experts(),
        cfg.moe().experts_per_tok(),
        cfg.moe().expert_intermediate_size(),
        cfg.moe().shared_expert_intermediate_size(),
        cfg.mtp().num_hidden_layers(),
    );
    if let Some(ple) = cfg.ple() {
        println!(
            "PLE/Engram: layer={}, ngram={}, heads={}x{}d, conv_k={} (state={}), min_rows={}",
            ple.layer_index(),
            ple.ngram_size(),
            ple.num_heads(),
            ple.head_dim(),
            ple.conv_kernel(),
            ple.conv_state_len(),
            ple.min_table_rows(),
        );
    }
}

fn cmd_inspect_gguf(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    if args.len() != 1 {
        return Err("usage: fwe inspect-gguf <path.gguf>".into());
    }
    let gguf = ShardedGgufFile::open(Path::new(&args[0]))?;
    let model_name = gguf
        .metadata()
        .get("general.name")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("GGUF Checkpoint");
    ModelLoaderRegistry::builtin()?.inspect_gguf(model_name, &gguf)?;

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
        "GGUF v3 ({} shard(s)): {} tensors ({} IQ4_XS), payload={:.1} MiB",
        gguf.shard_count(),
        total_tensors,
        iq4xs_tensors,
        total_payload_mib
    );
    Ok(())
}

/// Hard cap on input corpus file size for `fwe tokenize --file` (64 MiB).
const MAX_TOKENIZE_INPUT_BYTES: u64 = 64 * 1024 * 1024;

fn cmd_tokenize(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    const USAGE: &str = "usage: fwe tokenize <path.gguf> (--prompt <text> | --file <path>) [--no-parse-special] [--ids]";
    let Some(gguf_arg) = args.first() else {
        return Err(USAGE.into());
    };
    let mut prompt_text: Option<String> = None;
    let mut file_path: Option<&Path> = None;
    let mut parse_special = true;
    let mut ids_only = false;
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--prompt" => {
                i += 1;
                prompt_text = Some(args.get(i).ok_or("--prompt requires a value")?.clone());
                i += 1;
            }
            "--file" => {
                i += 1;
                let p = args.get(i).ok_or("--file requires a value")?;
                file_path = Some(Path::new(p));
                i += 1;
            }
            "--no-parse-special" => {
                parse_special = false;
                i += 1;
            }
            "--ids" => {
                ids_only = true;
                i += 1;
            }
            other => return Err(format!("unknown flag `{other}` ({USAGE})").into()),
        }
    }
    let input = match (prompt_text, file_path) {
        (Some(_), Some(_)) => return Err("specify either --prompt or --file, not both".into()),
        (None, None) => return Err(USAGE.into()),
        (Some(s), None) => s,
        (None, Some(path)) => {
            let bytes = read_bounded(path, MAX_TOKENIZE_INPUT_BYTES)?;
            String::from_utf8(bytes)?
        }
    };

    // Read vocabulary directly from the single file (or shard 0 header) without opening weight shards.
    let mut gguf = GgufFile::open(Path::new(gguf_arg))?;
    let tokenizer = BpeTokenizer::from_gguf(&mut gguf)?;
    let mut stdout = io::stdout().lock();
    write_tokenized_output(&tokenizer, &input, parse_special, ids_only, &mut stdout)?;
    Ok(())
}

fn write_tokenized_output(
    tokenizer: &BpeTokenizer,
    input: &str,
    parse_special: bool,
    ids_only: bool,
    out: &mut impl Write,
) -> Result<(), Box<dyn std::error::Error>> {
    let tokens = tokenizer.encode(input, parse_special);
    if ids_only {
        write!(out, "[")?;
        for (idx, &id) in tokens.iter().enumerate() {
            if idx > 0 {
                write!(out, ", ")?;
            }
            write!(out, "{id}")?;
        }
        writeln!(out, "]")?;
    } else {
        for &id in &tokens {
            let bytes = tokenizer.decode_token_bytes(id, false)?;
            writeln!(out, "{id:6} -> '{}'", String::from_utf8_lossy(&bytes))?;
        }
    }
    Ok(())
}

fn cmd_pack(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    if args.len() < 2 {
        return Err("usage: fwe pack <in.gguf> <out-dir> [--u200] [--cptc]".into());
    }
    let gguf_path = Path::new(&args[0]);
    let out_dir = Path::new(&args[1]);
    let mut use_u200 = false;
    let mut use_cptc = false;
    for flag in &args[2..] {
        match flag.as_str() {
            "--u200" => use_u200 = true,
            "--cptc" => use_cptc = true,
            other => {
                return Err(format!(
                    "unknown flag `{other}` (usage: fwe pack <in.gguf> <out-dir> [--u200] [--cptc])"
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

fn cmd_pack_model(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    if args.len() < 2 {
        return Err("usage: fwe pack-model <in.gguf> <out-dir> [--cptc-ffn] [--threads N]".into());
    }
    let gguf_path = Path::new(&args[0]);
    let out_dir = Path::new(&args[1]);
    let mut cptc_ffn = false;
    let mut threads = DEFAULT_CPU_THREADS;
    let mut i = 2usize;
    while i < args.len() {
        match args[i].as_str() {
            "--cptc-ffn" => {
                cptc_ffn = true;
                i += 1;
            }
            "--threads" => {
                i += 1;
                threads = args.get(i).ok_or("--threads requires a value")?.parse()?;
                if threads == 0 {
                    return Err("--threads must be >= 1".into());
                }
                i += 1;
            }
            other => {
                return Err(format!(
                    "unknown flag `{other}` (usage: fwe pack-model <in.gguf> <out-dir> [--cptc-ffn] [--threads N])"
                )
                .into());
            }
        }
    }

    let t0 = Instant::now();
    let mut gguf = GgufFile::open(gguf_path)?;
    let tokenizer = BpeTokenizer::from_gguf(&mut gguf)?;
    let model_id = gguf
        .metadata()
        .get("general.name")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("Qwen3.8-27B")
        .to_owned();
    let manifest =
        pack_qwen35_model_bundle(&mut gguf, &tokenizer, model_id, out_dir, cptc_ffn, threads)?;
    let total_gib: f64 = manifest
        .tensors()
        .iter()
        .map(|t| t.byte_len() as f64)
        .sum::<f64>()
        / (1024.0 * 1024.0 * 1024.0);
    println!(
        "Packed {} tensors ({:.2} GiB, cptc_ffn={}) into {} in {:.2}s",
        manifest.tensors().len(),
        total_gib,
        cptc_ffn,
        out_dir.display(),
        t0.elapsed().as_secs_f64()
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

pub(crate) fn print_model_config(label: &str, cfg: &ModelConfig) {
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
                    "unknown flag `{other}` (usage: fwe bench-cpu [--threads N] [--k 1..32] [--iters N])"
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
    let mut fpga_split = FpgaBackend::new_simulated(
        FpgaBoardProfile::kintex_ku5p(false)?,
        shape.rows(),
        fwe_backend_fpga::KCOLUMN_ENGINE_K_MAX,
    )?;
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

/// Call records `--call-trace` keeps (about 100 calls per decode step, so thousands of steps).
const CALL_TRACE_CAPACITY: usize = 1 << 18;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct GenerateReport {
    pub(crate) generated_ids: Vec<u32>,
    pub(crate) stage_digest_lines: Vec<String>,
    pub(crate) logits_chain: Option<u64>,
    pub(crate) logits_fnv: Vec<u64>,
    pub(crate) logits_fnv_chain: Option<u64>,
    /// Greedy tie counts recorded when `--logits-fnv` is enabled (`0` otherwise).
    pub(crate) argmax_ties: u64,
    pub(crate) router_ties: u64,
    pub(crate) indexer_cut_ties: u64,
    /// What the run did through the expert store's bank, or `None` when the routed experts are
    /// the GGUF's.
    pub(crate) expert_store: Option<crate::glm5_expert_store::ExpertStoreStats>,
}

fn logits_have_argmax_tie(logits: &[f32], best: u32) -> bool {
    let idx = best as usize;
    let Some(&max_val) = logits.get(idx) else {
        return false;
    };
    logits
        .get(idx + 1..)
        .is_some_and(|tail| tail.contains(&max_val))
}

struct LogitsFnvTracker {
    steps: Vec<u64>,
    chain: u64,
    argmax_ties: u64,
}

impl LogitsFnvTracker {
    fn new(enabled: bool, max_tokens: usize) -> Self {
        Self {
            steps: if enabled {
                Vec::with_capacity(max_tokens.saturating_add(1))
            } else {
                Vec::new()
            },
            chain: FORK_FNV_BASIS,
            argmax_ties: 0,
        }
    }

    fn record(&mut self, logits: &[f32], best: u32, check_tie: bool) {
        let step_fnv = fork_fnv1a64_f32(logits);
        let next_chain = fork_fnv1a64_update_f32(self.chain, logits);
        let tied = check_tie && logits_have_argmax_tie(logits, best);
        self.commit_precomputed(step_fnv, next_chain, tied);
    }

    fn commit_precomputed(&mut self, step_fnv: u64, next_chain: u64, tied: bool) {
        let step = self.steps.len();
        self.chain = next_chain;
        if tied {
            self.argmax_ties = self.argmax_ties.saturating_add(1);
        }
        self.steps.push(step_fnv);
        eprintln!("LOGITS_FNV {step} {step_fnv:016x} chain {next_chain:016x}");
    }
}

fn parse_prompt_token_ids(raw: &str) -> Result<Vec<u32>, String> {
    let mut ids = Vec::new();
    for piece in raw
        .split(|c: char| c == ',' || c.is_ascii_whitespace())
        .filter(|s| !s.is_empty())
    {
        let id = piece
            .parse::<u32>()
            .map_err(|_| format!("invalid token ID `{piece}` in `--prompt-ids`"))?;
        ids.push(id);
    }
    if ids.is_empty() {
        return Err("`--prompt-ids` must contain at least one token ID".to_owned());
    }
    Ok(ids)
}

/// Encodes `text` with `tokenizer`, ensuring trusted `<|image|>` markers in `parse_special: true`
/// text map to `image_token_id` even when a compact fixture tokenizer omits `<|image|>` from its
/// vocabulary. Untrusted `parse_special: false` text is never split on `<|image|>`.
pub(crate) fn encode_with_image_placeholder(
    tokenizer: &BpeTokenizer,
    text: &str,
    parse_special: bool,
    image_token_id: u32,
) -> Vec<u32> {
    const IMAGE_TAG: &str = concat!("<|", "image", "|>");
    if !parse_special || tokenizer.token_id(IMAGE_TAG).is_some() || !text.contains(IMAGE_TAG) {
        return tokenizer.encode(text, parse_special);
    }
    let mut out = Vec::new();
    let mut first = true;
    for part in text.split(IMAGE_TAG) {
        if !first {
            out.push(image_token_id);
        }
        first = false;
        if !part.is_empty() {
            out.extend(tokenizer.encode(part, true));
        }
    }
    out
}

/// Expands `<|image|>` placeholders in `prompt_tokens` for `fwe generate --image`.
fn expand_generate_image_placeholders(
    prompt_tokens: Vec<u32>,
    image_counts: &[usize],
    from_text_prompt: bool,
    boi_token_id: u32,
    image_token_id: u32,
    eoi_token_id: u32,
) -> Result<Vec<u32>, String> {
    if image_counts.is_empty() {
        return Ok(prompt_tokens);
    }
    let marker_count = prompt_tokens
        .iter()
        .filter(|&&tok| tok == image_token_id)
        .count();
    let total_image_tokens: usize = image_counts.iter().sum();
    if marker_count == image_counts.len() {
        let mut expanded = Vec::with_capacity(
            prompt_tokens
                .len()
                .saturating_sub(marker_count)
                .saturating_add(total_image_tokens),
        );
        let mut img_idx = 0usize;
        for tok in prompt_tokens {
            if tok == image_token_id {
                expanded.extend(std::iter::repeat_n(image_token_id, image_counts[img_idx]));
                img_idx += 1;
            } else {
                expanded.push(tok);
            }
        }
        Ok(expanded)
    } else if marker_count == 0 && from_text_prompt {
        let mut expanded = Vec::with_capacity(
            prompt_tokens
                .len()
                .saturating_add(total_image_tokens)
                .saturating_add(image_counts.len() * 2),
        );
        for &count in image_counts {
            expanded.push(boi_token_id);
            expanded.extend(std::iter::repeat_n(image_token_id, count));
            expanded.push(eoi_token_id);
        }
        expanded.extend(prompt_tokens);
        Ok(expanded)
    } else if !from_text_prompt && marker_count == total_image_tokens {
        Ok(prompt_tokens)
    } else {
        Err(format!(
            "prompt contains {marker_count} <|image|> placeholder(s), but {} image(s) ({total_image_tokens} total image tokens) were provided via --image",
            image_counts.len()
        ))
    }
}

pub(crate) fn cmd_generate(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    run_generate(args).map(|_| ())
}

/// The flags of `fwe generate` from the prompt alternatives onward: the one owner of that
/// text. `print_usage` prints it as the tail of the `generate` line (whose positional part
/// also advertises model bundles), and `generate_usage` prints it in the errors that refuse
/// the subcommand's arguments (where the checkpoint has not been opened yet).
const GENERATE_ARGS: &str = "(--prompt <text> | --prompt-ids <id,...>) [--mmproj <path.gguf>] [--image <path>]... [--image-min-tokens N] [--image-max-tokens N] [--max-tokens N] [--threads N] [--max-seq-len N] [--kv f32|f16|q8_0] [--gpu-vram-mib N] [--gpu-backend cpu|auto|cuda|hip] [--glm-prefill-order int8-tile|lane32] [--fpga-dev /dev/xdma0] [--fpga-bdf 0000:01:00.0] [--fpga-share 0.08] [--fpga-cpu N] [--fpga-max-k N] [--no-fpga-prefill] [--use-mtp] [--no-cuda-qsa] [--spec-draft-max N] [--spec-ngram N] [--ignore-eos] [--print-ids] [--logits-fnv] [--stage-digests] [--profile] [--call-trace calls.csv] [--mmap-release-after-use] [(--expert-store store.k3xs | --nvme-p2p 0000:02:00.0 [--nvme-p2p-model <substr>]) (--expert-bank-mib N | --expert-bank-records N) [--expert-bank-lru] [--expert-lfu-half-life N] [--expert-second-chance N] [--expert-snapshot <bank.k3sn> [--expert-snapshot-every SECS]] [--expert-reserve-mib N [--expert-valve-floor 0..=100] [--expert-valve-interval-ms MS] [--expert-valve-regrow-secs S]]]";

/// How `fwe generate` is called, for the errors that refuse its arguments.
fn generate_usage() -> String {
    format!(
        "usage: fwe generate <path.gguf> {GENERATE_ARGS}\n\
         note: --image expands explicit <|image|> markers in --prompt, or prepends image markers ahead of --prompt when none appear"
    )
}

pub(crate) fn run_generate(args: &[String]) -> Result<GenerateReport, Box<dyn std::error::Error>> {
    if args.is_empty() {
        return Err(generate_usage().into());
    }
    let gguf_path = Path::new(&args[0]);
    let mut prompt: Option<String> = None;
    let mut prompt_ids_raw: Option<String> = None;
    let mut mmproj_path: Option<PathBuf> = None;
    let mut image_paths: Vec<PathBuf> = Vec::new();
    let mut image_min_tokens: Option<u32> = None;
    let mut image_max_tokens: Option<u32> = None;
    let mut max_tokens: usize = 32;
    let mut threads: usize = DEFAULT_CPU_THREADS;
    let mut max_seq_len: usize = 2048;
    let mut kv_precision: Option<KvPrecision> = None;
    let mut gpu_vram_mib: u64 = 0;
    let mut gpu_backend: Option<glm5_gpu_model::GpuBackendChoice> = None;
    let mut glm_prefill_policy = fwe_runtime::glm5_ieee_ref::Glm5GpuPrefillPolicy::default();
    let mut fpga_dev: Option<String> = None;
    let mut fpga_bdf: Option<String> = None;
    let mut fpga_share: Option<f64> = None;
    let mut fpga_cpu: Option<usize> = None;
    let mut fpga_max_k: Option<usize> = None;
    let mut fpga_prefill = true;
    let mut use_mtp = false;
    let mut no_cuda_qsa = false;
    let mut spec_draft_max: Option<usize> = None;
    let mut spec_ngram: usize = 0;
    let mut ignore_eos = false;
    let mut print_ids = false;
    let mut logits_fnv = false;
    let mut stage_digests = false;
    let mut profile = false;
    let mut mmap_release_after_use = false;
    let mut expert_store: Option<String> = None;
    let mut expert_snapshot: Option<String> = None;
    let mut expert_store_snapshot: Option<String> = None;
    let mut expert_snapshot_every: Option<String> = None;
    let mut nvme_p2p: Option<String> = None;
    let mut nvme_p2p_model: Option<String> = None;
    let mut expert_bank_mib: Option<NonZeroU64> = None;
    let mut expert_bank_records: Option<NonZeroU32> = None;
    let mut expert_bank_lru = false;
    let mut valve_flags = crate::glm5_expert_store::ExpertValveCliFlags::default();
    let mut lfu_half_life: Option<u32> = None;
    let mut second_chance: Option<u8> = None;
    let mut call_trace: Option<String> = None;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--prompt" => {
                i += 1;
                prompt = Some(args.get(i).ok_or("--prompt requires a value")?.clone());
            }
            "--prompt-ids" => {
                i += 1;
                prompt_ids_raw = Some(args.get(i).ok_or("--prompt-ids requires a value")?.clone());
            }
            "--mmproj" => {
                i += 1;
                mmproj_path = Some(PathBuf::from(
                    args.get(i).ok_or("--mmproj requires a value")?,
                ));
            }
            "--image" => {
                i += 1;
                image_paths.push(PathBuf::from(
                    args.get(i).ok_or("--image requires a value")?,
                ));
            }
            "--image-min-tokens" => {
                i += 1;
                let raw = args.get(i).ok_or("--image-min-tokens requires a value")?;
                let val: u32 = raw
                    .parse()
                    .map_err(|_| format!("invalid --image-min-tokens `{raw}` (expected >= 1)"))?;
                if val == 0 {
                    return Err("--image-min-tokens must be >= 1".into());
                }
                image_min_tokens = Some(val);
            }
            "--image-max-tokens" => {
                i += 1;
                let raw = args.get(i).ok_or("--image-max-tokens requires a value")?;
                let val: u32 = raw
                    .parse()
                    .map_err(|_| format!("invalid --image-max-tokens `{raw}` (expected >= 1)"))?;
                if val == 0 {
                    return Err("--image-max-tokens must be >= 1".into());
                }
                image_max_tokens = Some(val);
            }
            "--max-tokens" => {
                i += 1;
                max_tokens = args
                    .get(i)
                    .ok_or("--max-tokens requires a value")?
                    .parse()?;
            }
            "--threads" => {
                i += 1;
                threads = args.get(i).ok_or("--threads requires a value")?.parse()?;
            }
            "--max-seq-len" => {
                i += 1;
                max_seq_len = args
                    .get(i)
                    .ok_or("--max-seq-len requires a value")?
                    .parse()?;
            }
            "--kv" => {
                i += 1;
                kv_precision = Some(match args.get(i).ok_or("--kv requires a value")?.as_str() {
                    "f32" => KvPrecision::F32,
                    "f16" => KvPrecision::F16,
                    "q8_0" => KvPrecision::Q8_0,
                    other => {
                        return Err(
                            format!("unknown --kv `{other}` (use f32, f16, or q8_0)").into()
                        );
                    }
                });
            }
            "--gpu-vram-mib" => {
                i += 1;
                gpu_vram_mib = args
                    .get(i)
                    .ok_or("--gpu-vram-mib requires a value")?
                    .parse()?;
            }
            "--gpu-backend" => {
                i += 1;
                let raw = args.get(i).ok_or("--gpu-backend requires a value")?;
                gpu_backend = Some(glm5_gpu_model::GpuBackendChoice::parse(raw)?);
            }
            "--glm-prefill-order" => {
                i += 1;
                let raw = args.get(i).ok_or("--glm-prefill-order requires a value")?;
                glm_prefill_policy = glm5_gpu_model::parse_glm_prefill_order(raw)?;
            }
            "--fpga-dev" => {
                i += 1;
                fpga_dev = Some(args.get(i).ok_or("--fpga-dev requires a value")?.clone());
            }
            "--fpga-bdf" => {
                i += 1;
                fpga_bdf = Some(args.get(i).ok_or("--fpga-bdf requires a value")?.clone());
            }
            "--fpga-share" => {
                i += 1;
                fpga_share = Some(
                    args.get(i)
                        .ok_or("--fpga-share requires a value")?
                        .parse()?,
                );
            }
            "--fpga-cpu" => {
                i += 1;
                fpga_cpu = Some(args.get(i).ok_or("--fpga-cpu requires a value")?.parse()?);
            }
            "--fpga-max-k" => {
                i += 1;
                fpga_max_k = Some(
                    args.get(i)
                        .ok_or("--fpga-max-k requires a value")?
                        .parse()?,
                );
            }
            "--no-fpga-prefill" => {
                fpga_prefill = false;
            }
            "--use-mtp" => {
                use_mtp = true;
            }
            "--no-cuda-qsa" => {
                no_cuda_qsa = true;
            }
            "--spec-draft-max" => {
                i += 1;
                spec_draft_max = Some(
                    args.get(i)
                        .ok_or("--spec-draft-max requires a value")?
                        .parse()?,
                );
            }
            "--spec-ngram" => {
                i += 1;
                spec_ngram = args
                    .get(i)
                    .ok_or("--spec-ngram requires a value")?
                    .parse()?;
            }
            "--ignore-eos" => {
                ignore_eos = true;
            }
            "--print-ids" => {
                print_ids = true;
            }
            "--logits-fnv" => {
                logits_fnv = true;
            }
            "--stage-digests" => {
                stage_digests = true;
            }
            "--profile" => {
                profile = true;
            }
            "--mmap-release-after-use" => {
                mmap_release_after_use = true;
            }
            "--expert-store" => {
                i += 1;
                expert_store = Some(
                    args.get(i)
                        .ok_or("--expert-store requires a value")?
                        .clone(),
                );
            }
            "--expert-snapshot" => {
                i += 1;
                expert_snapshot = Some(
                    args.get(i)
                        .ok_or("--expert-snapshot requires a value")?
                        .clone(),
                );
            }
            "--expert-store-snapshot" => {
                i += 1;
                expert_store_snapshot = Some(
                    args.get(i)
                        .ok_or("--expert-store-snapshot requires a value")?
                        .clone(),
                );
            }
            "--expert-snapshot-every" => {
                i += 1;
                expert_snapshot_every = Some(
                    args.get(i)
                        .ok_or("--expert-snapshot-every requires a value")?
                        .clone(),
                );
            }
            "--nvme-p2p" => {
                i += 1;
                nvme_p2p = Some(args.get(i).ok_or("--nvme-p2p requires a value")?.clone());
            }
            "--nvme-p2p-model" => {
                i += 1;
                nvme_p2p_model = Some(
                    args.get(i)
                        .ok_or("--nvme-p2p-model requires a value")?
                        .clone(),
                );
            }
            "--expert-bank-mib" => {
                i += 1;
                expert_bank_mib = Some(
                    args.get(i)
                        .ok_or("--expert-bank-mib requires a value")?
                        .parse()
                        .map_err(|_| {
                            "`--expert-bank-mib` takes a number of at least 1".to_owned()
                        })?,
                );
            }
            "--expert-bank-lru" => expert_bank_lru = true,
            "--expert-bank-records" => {
                i += 1;
                expert_bank_records = Some(
                    args.get(i)
                        .ok_or("--expert-bank-records requires a value")?
                        .parse()
                        .map_err(|_| {
                            "`--expert-bank-records` takes a number of at least 1".to_owned()
                        })?,
                );
            }
            "--expert-reserve-mib" | "--expert-store-reserve-mib" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or("--expert-reserve-mib requires a value")?
                    .clone();
                valve_flags.reserve_mib = Some(raw.parse().map_err(|_| {
                    format!("`--expert-reserve-mib` takes a number of MiB, not `{raw}`")
                })?);
            }
            "--expert-valve-floor" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or("--expert-valve-floor requires a value")?
                    .clone();
                valve_flags.floor = Some(raw.parse().map_err(|_| {
                    format!("`--expert-valve-floor` takes a floor of 0..=100, not `{raw}`")
                })?);
            }
            "--expert-valve-interval-ms" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or("--expert-valve-interval-ms requires a value")?
                    .clone();
                valve_flags.interval_ms = Some(raw.parse().map_err(|_| {
                    format!(
                        "`--expert-valve-interval-ms` takes a number of milliseconds, not `{raw}`"
                    )
                })?);
            }
            "--expert-valve-regrow-secs" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or("--expert-valve-regrow-secs requires a value")?
                    .clone();
                valve_flags.regrow_secs = Some(raw.parse().map_err(|_| {
                    format!("`--expert-valve-regrow-secs` takes a number of seconds, not `{raw}`")
                })?);
            }
            "--expert-lfu-half-life" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or("--expert-lfu-half-life requires a value")?
                    .clone();
                lfu_half_life = Some(raw.parse().map_err(|_| {
                    format!("`--expert-lfu-half-life` takes a half-life of at least 1, not `{raw}`")
                })?);
            }
            "--expert-second-chance" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or("--expert-second-chance requires a value")?
                    .clone();
                second_chance = Some(raw.parse().map_err(|_| {
                    format!("`--expert-second-chance` takes a reprieve of 0..=255, not `{raw}`")
                })?);
            }
            "--call-trace" => {
                i += 1;
                call_trace = Some(
                    args.get(i)
                        .ok_or("missing value for `--call-trace`")?
                        .clone(),
                );
                profile = true;
            }
            other => return Err(format!("unknown flag `{other}` for `fwe generate`").into()),
        }
        i += 1;
    }

    if threads == 0 {
        return Err("--threads must be >= 1".into());
    }
    if max_tokens == 0 {
        return Err("--max-tokens must be >= 1".into());
    }
    if !image_paths.is_empty() && mmproj_path.is_none() {
        return Err("--image requires --mmproj <path>".into());
    }
    if (image_min_tokens.is_some() || image_max_tokens.is_some()) && mmproj_path.is_none() {
        return Err("--image-min-tokens and --image-max-tokens require --mmproj <path>".into());
    }
    let use_speculative = use_mtp || spec_ngram > 0;
    if stage_digests && use_speculative {
        return Err(
            "`--stage-digests` requires non-speculative decode (omit `--use-mtp` and `--spec-ngram`)"
                .into(),
        );
    }
    if let Some(dm) = spec_draft_max {
        if !use_speculative {
            return Err("`--spec-draft-max` requires `--use-mtp` or `--spec-ngram <N>`".into());
        }
        if dm == 0 || dm >= MAX_DECODE_COLUMNS {
            return Err(
                format!("--spec-draft-max must be in 1..={}", MAX_DECODE_COLUMNS - 1).into(),
            );
        }
    }
    if fpga_bdf.is_some() && fpga_dev.is_none() {
        return Err("`--fpga-bdf` requires `--fpga-dev`".into());
    }
    let fpga_cfg =
        FpgaSplitConfig::from_cli_args(fpga_dev, fpga_share, fpga_cpu, fpga_max_k, fpga_prefill)?
            .map(|cfg| cfg.with_pci_bdf(fpga_bdf));
    if nvme_p2p_model.is_some() && nvme_p2p.is_none() {
        return Err("`--nvme-p2p-model` requires `--nvme-p2p <bdf>`".into());
    }
    if expert_store.is_some() && nvme_p2p.is_some() {
        return Err(
            "specify either `--expert-store <path>` or `--nvme-p2p <bdf>`, not both".into(),
        );
    }
    if expert_store.is_none()
        && nvme_p2p.is_none()
        && (expert_bank_mib.is_some() || expert_bank_records.is_some() || expert_bank_lru)
    {
        return Err(
            "`--expert-bank-mib` and `--expert-bank-records` size, and `--expert-bank-lru` chooses, the bank of `--expert-store`"
                .into(),
        );
    }
    let expert_snapshot_args = crate::glm5_expert_store::resolve_expert_snapshot_args(
        match (&expert_snapshot, &expert_store_snapshot) {
            (Some(one), Some(two)) if one == two => Some(one.as_str()),
            (Some(_), Some(_)) => {
                return Err(
                    "specify `--expert-snapshot` or its alias `--expert-store-snapshot`, not both"
                        .into(),
                );
            }
            (one, two) => one.as_deref().or(two.as_deref()),
        },
        expert_snapshot_every.as_deref(),
        expert_store.is_some(),
        |name| std::env::var(name).ok(),
    )?;
    let valve_config = crate::glm5_expert_store::resolve_expert_valve_args(
        valve_flags,
        expert_store.is_some(),
        |name| std::env::var(name).ok(),
    )
    .map_err(|why| format!("{why}\n{}", generate_usage()))?;
    let (half_life, second_chance) = crate::glm5_expert_store::resolve_expert_bank_policy_args(
        lfu_half_life,
        second_chance,
        expert_bank_lru,
        expert_store.is_some() || nvme_p2p.is_some(),
        |name| std::env::var(name).ok(),
    )?;
    // The size of the bank is never implied: an expert store comes with it or is refused here,
    // before any loader runs.
    let mut expert_store_options = match (&expert_store, &nvme_p2p) {
        (Some(path), None) => Some(
            crate::glm5_expert_store::ExpertStoreOptions::new(
                PathBuf::from(path),
                expert_bank_mib,
                expert_bank_records,
                expert_bank_lru,
            )
            .map_err(|why| format!("{why}\n{}", generate_usage()))?,
        ),
        (None, Some(bdf)) => Some(
            crate::glm5_expert_store::ExpertStoreOptions::new_nvme_p2p(
                bdf.clone(),
                nvme_p2p_model,
                expert_bank_mib,
                expert_bank_records,
                expert_bank_lru,
            )
            .map_err(|why| format!("{why}\n{}", generate_usage()))?,
        ),
        _ => None,
    };
    if let (Some(options), Some((path, every))) =
        (expert_store_options.as_mut(), expert_snapshot_args)
    {
        *options = options
            .clone()
            .with_snapshot(Some(path), every)
            .map_err(|why| format!("{why}\n{}", generate_usage()))?;
    }
    if let Some(options) = expert_store_options.as_mut() {
        *options = options
            .clone()
            .with_bank_policy(half_life, second_chance)
            .with_valve(valve_config, None);
    }
    if prompt.is_some() && prompt_ids_raw.is_some() {
        return Err("specify either `--prompt <text>` or `--prompt-ids <id,...>`, not both".into());
    }
    if prompt.is_none() && prompt_ids_raw.is_none() {
        return Err("missing required `--prompt <text>` or `--prompt-ids <id,...>`".into());
    }
    let parsed_prompt_ids = prompt_ids_raw
        .as_deref()
        .map(parse_prompt_token_ids)
        .transpose()?;
    let gpu_vram_bytes = gpu_vram_mib
        .checked_mul(1024 * 1024)
        .ok_or("--gpu-vram-mib overflow")?;
    let t_load = Instant::now();
    let crate::engine::LoadedEngine {
        tokenizer,
        mut engine,
        kv_precision: resolved_kv,
        compute_placement: _,
    } = load_engine(
        gguf_path,
        EngineLoadOptions {
            threads,
            max_seq_len,
            kv_precision,
            gpu_vram_bytes,
            gpu_backend,
            glm_prefill_policy,
            initial_slots: 1,
            fpga_cfg: fpga_cfg.as_ref(),
            use_speculative,
            accel_qsa: !no_cuda_qsa,
            mmap_release_after_use,
            expert_store: expert_store_options.as_ref(),
            allocator: None,
        },
    )?;
    let load_secs = t_load.elapsed().as_secs_f64();
    if call_trace.is_some() {
        engine.enable_call_trace(CALL_TRACE_CAPACITY)?;
    }

    let image_token_id = tokenizer
        .token_id(concat!("<|", "image", "|>"))
        .unwrap_or(GLM5_IMAGE_TOKEN_ID);
    let boi_token_id = tokenizer
        .token_id(concat!("<|", "begin_of_image", "|>"))
        .unwrap_or(GLM5_BEGIN_OF_IMAGE_TOKEN_ID);
    let eoi_token_id = tokenizer
        .token_id(concat!("<|", "end_of_image", "|>"))
        .unwrap_or(GLM5_END_OF_IMAGE_TOKEN_ID);

    let mut image_embeddings: Option<(Vec<f32>, usize)> = None;
    let mut image_token_counts: Vec<usize> = Vec::with_capacity(image_paths.len());
    if let Some(ref mmproj_file) = mmproj_path {
        let text_cfg = engine.glm5_text_config().ok_or_else(|| {
            format!(
                "--mmproj requires a `glm5-next` text model, got `{}`",
                engine.arch_label()
            )
        })?;
        let mmproj = LoadedGlm5Mmproj::open(mmproj_file)?;
        mmproj.require_text_compatibility(text_cfg)?;
        let active_vision_cfg = mmproj
            .vision_config()
            .with_token_budget(image_min_tokens, image_max_tokens)?;
        let hidden = text_cfg.hidden();
        if !image_paths.is_empty() {
            let mut cpu = CpuBackend::host_ddr5_profile_with_threads(hidden.max(1), threads)?;
            let mut cpu_scratch = CpuVisionScratch::new();
            let mut vision_scratch = Glm5VisionScratch::new();
            let tower_weights = mmproj.tower_weights();
            let mut rows = Vec::new();
            for img_path in &image_paths {
                let (rgb, _digest) = decode_image_file(img_path)
                    .map_err(|err| format!("--image `{}`: {err}", img_path.display()))?;
                let pre = preprocess_glm5_image(&rgb, &active_vision_cfg)?;
                let mut ops = CpuVisionOps::with_scratch(&mut cpu, &mut cpu_scratch);
                let emb = encode_glm5_preprocessed_image(
                    &tower_weights,
                    &pre,
                    VisionAttnPrecision::F16Kv,
                    &mut ops,
                    &mut vision_scratch,
                )?;
                let n_toks = pre.n_output_tokens() as usize;
                if emb.len() != n_toks.saturating_mul(hidden) {
                    return Err(format!(
                        "vision projector returned {} values for {n_toks} tokens of width {hidden}",
                        emb.len()
                    )
                    .into());
                }
                image_token_counts.push(n_toks);
                rows.extend_from_slice(&emb);
            }
            image_embeddings = Some((rows, hidden));
        }
    }

    let from_text_prompt = prompt.is_some();
    let raw_prompt_tokens = match (prompt, parsed_prompt_ids) {
        (Some(prompt_text), None) => {
            if image_embeddings.is_some() {
                encode_with_image_placeholder(&tokenizer, &prompt_text, true, image_token_id)
            } else {
                tokenizer.encode(&prompt_text, true)
            }
        }
        (None, Some(ids)) => {
            let vocab_size = engine.vocab_size();
            let allow_image_id = image_embeddings.is_some();
            for &tok in &ids {
                if (tok as usize) >= vocab_size && !(allow_image_id && tok == image_token_id) {
                    return Err(format!(
                        "prompt token ID {tok} out of vocabulary range 0..{vocab_size}"
                    )
                    .into());
                }
            }
            ids
        }
        _ => return Err("missing required `--prompt <text>` or `--prompt-ids <id,...>`".into()),
    };
    let prompt_tokens = expand_generate_image_placeholders(
        raw_prompt_tokens,
        &image_token_counts,
        from_text_prompt,
        boi_token_id,
        image_token_id,
        eoi_token_id,
    )?;
    if prompt_tokens.is_empty() {
        return Err("prompt encoded to zero tokens".into());
    }
    let total_needed = prompt_tokens
        .len()
        .checked_add(max_tokens)
        .ok_or("token count overflow")?;
    if total_needed > max_seq_len {
        return Err(format!(
            "prompt ({}) + max_tokens ({max_tokens}) exceeds --max-seq-len ({max_seq_len})",
            prompt_tokens.len()
        )
        .into());
    }

    if use_mtp && !engine.has_mtp() {
        return Err("`--use-mtp` requested, but GGUF model has no MTP draft layer".into());
    }
    let fallback_eos = engine.eos_token_id();
    let is_eos = |tok: u32| {
        if tokenizer.eos_token_ids().is_empty() {
            tok == fallback_eos
        } else {
            tokenizer.is_eos_token(tok)
        }
    };

    eprintln!(
        "{}",
        engine.format_load_summary(
            load_secs,
            resolved_kv,
            &format!("mtp={use_mtp}, prompt_tokens={}", prompt_tokens.len()),
        )
    );
    if print_ids {
        eprintln!("Prompt token IDs: {:?}", prompt_tokens);
    }

    // Batched prefill in up to `engine.max_prefill_columns()` chunks, skipping OutputHead on
    // intermediate chunks and projecting only the final prompt token on the last chunk.
    if profile {
        engine.set_profile_enabled(true);
    }
    if stage_digests {
        engine.set_stage_digests_enabled(true);
    }
    let arch = engine.arch_label();
    let prefill_chunk_cols = engine.max_prefill_columns().max(1);
    let mut stage_digest_lines: Vec<String> = Vec::new();
    let mut logits_chain: u64 = FORK_FNV_BASIS;
    let mut fnv_tracker = LogitsFnvTracker::new(logits_fnv, max_tokens);

    let t_prefill = Instant::now();
    let mut next_token: u32 = 0;
    let mut last_chunk_len: usize = 0;
    let mut chunk_start = 0usize;
    let mut image_cursor = match image_embeddings.as_ref() {
        Some((rows, hidden)) => Some(ImageEmbeddingCursor::new(rows, *hidden, image_token_id)?),
        None => None,
    };
    for (chunk_idx, chunk) in prompt_tokens.chunks(prefill_chunk_cols).enumerate() {
        let is_last = chunk_start + chunk.len() == prompt_tokens.len();
        if chunk_start > 0 && use_mtp && engine.mtp_position().unwrap_or(max_seq_len) < max_seq_len
        {
            let prev_pos = u32::try_from(chunk_start - 1)?;
            engine.sync_mtp_kv(chunk[0], last_chunk_len - 1, prev_pos)?;
        }
        let maybe_logits = match image_cursor.as_mut() {
            Some(cursor) => engine.forward_prefill_chunk_with_images(chunk, cursor, is_last)?,
            None => engine.forward_prefill_chunk(chunk, is_last)?,
        };
        if let Some(last_logits) = maybe_logits {
            if stage_digests {
                logits_chain = fork_fnv1a64_update_f32(logits_chain, last_logits);
            }
            next_token = argmax_token(last_logits)?;
            if logits_fnv {
                fnv_tracker.record(last_logits, next_token, true);
            }
        }
        if stage_digests {
            for &(stage, digest) in engine.stage_digests() {
                let line = format!(
                    "stage_digest arch={arch} pass=prefill.{chunk_idx} stage={stage} fnv1a64={digest:016x}"
                );
                eprintln!("{line}");
                stage_digest_lines.push(line);
            }
        }
        if use_mtp {
            for c in 0..chunk.len().saturating_sub(1) {
                if let Some(&next_p) = prompt_tokens.get(chunk_start + c + 1) {
                    let pos_u32 = u32::try_from(chunk_start + c)?;
                    engine.sync_mtp_kv(next_p, c, pos_u32)?;
                }
            }
        }
        last_chunk_len = chunk.len();
        chunk_start += chunk.len();
    }
    if let Some(cursor) = image_cursor.as_ref() {
        cursor.require_exhausted()?;
    }
    let prefill_secs = t_prefill.elapsed().as_secs_f64();
    if profile && let Some(line) = engine.format_prefill_profile(prompt_tokens.len(), prefill_secs)
    {
        eprintln!("{line}");
    }

    let mut generated: Vec<u32> = Vec::with_capacity(max_tokens);
    let mut pending_utf8: Vec<u8> = Vec::new();
    engine.set_profile_enabled(profile);
    engine.reset_profile();
    let t_decode = Instant::now();
    let mut stdout = io::stdout().lock();
    let mut mtp_drafted: usize = 0;
    let mut mtp_accepted: usize = 0;
    let mut ngram_drafted: usize = 0;
    let mut ngram_accepted: usize = 0;
    // Verify passes by accepted draft length (`accept_hist[a]` passes accepted `a` drafts).
    let mut accept_hist = [0usize; MAX_DECODE_COLUMNS];
    let mut history: Vec<u32> = Vec::with_capacity(prompt_tokens.len() + max_tokens);
    history.extend_from_slice(&prompt_tokens);
    let mut stopped_on_eos = false;

    let mut emit_token = |tok: u32,
                          generated: &mut Vec<u32>,
                          history: &mut Vec<u32>,
                          pending_utf8: &mut Vec<u8>,
                          stdout: &mut io::StdoutLock<'_>|
     -> Result<bool, Box<dyn std::error::Error>> {
        let step = generated.len();
        generated.push(tok);
        history.push(tok);
        if print_ids {
            eprintln!("gen[{step}] = {tok}");
        }
        if !ignore_eos && is_eos(tok) {
            stopped_on_eos = true;
            return Ok(true);
        }
        let piece = tokenizer.decode_token_bytes(tok, false)?;
        pending_utf8.extend_from_slice(&piece);
        flush_utf8_stream(pending_utf8, stdout, false)?;
        Ok(generated.len() >= max_tokens)
    };

    let mut pending_spec_stop_commit: Option<([u32; MAX_DECODE_COLUMNS], usize, usize, u32)> = None;
    if use_speculative {
        if !emit_token(
            next_token,
            &mut generated,
            &mut history,
            &mut pending_utf8,
            &mut stdout,
        )? {
            let mut cur_tok = next_token;
            let mut cur_h_col = last_chunk_len - 1;
            let mut cur_h_pos = u32::try_from(engine.trunk_position() - 1)?;
            let mut drafts = [0u32; MAX_DECODE_COLUMNS - 1];
            let mut verify_buf = [0u32; MAX_DECODE_COLUMNS];

            while generated.len() < max_tokens {
                let rem = max_tokens - generated.len();
                let trunk_pos = engine.trunk_position();
                let mtp_pos = engine.mtp_position().unwrap_or(0);
                let trunk_room = max_seq_len.saturating_sub(trunk_pos);
                let can_speculate = rem >= 2 && trunk_room >= 2;

                // 1. Draft up to `m` candidate tokens (n-gram lookup first, then MTP).
                let mut m = 0usize;
                let mut drafted_via_ngram = false;
                if can_speculate && spec_ngram > 0 {
                    let ng_cap = spec_draft_max
                        .unwrap_or(MAX_DECODE_COLUMNS - 1)
                        .min(rem - 1)
                        .min(trunk_room - 1)
                        .min(MAX_DECODE_COLUMNS - 1);
                    m = draft_ngram_from_history(&history, spec_ngram, &mut drafts[..ng_cap]);
                    if m > 0 {
                        drafted_via_ngram = true;
                        ngram_drafted += m;
                        if use_mtp && mtp_pos < max_seq_len {
                            engine.sync_mtp_kv(cur_tok, cur_h_col, cur_h_pos)?;
                        }
                    }
                }
                if m == 0 && can_speculate && use_mtp && mtp_pos < max_seq_len {
                    let mtp_cap = spec_draft_max
                        .unwrap_or(1)
                        .min(rem - 1)
                        .min(trunk_room - 1)
                        .min(MAX_DECODE_COLUMNS - 1);
                    let mtp_logits =
                        engine.forward_mtp_from_trunk(cur_tok, cur_h_col, cur_h_pos)?;
                    let mut prev_draft = argmax_token(mtp_logits)?;
                    drafts[0] = prev_draft;
                    m = 1;
                    mtp_drafted += 1;

                    if mtp_cap >= 2 && (ignore_eos || !is_eos(prev_draft)) {
                        let mtp_verified_pos = engine.mtp_position().unwrap_or(0);
                        for (step, slot) in drafts.iter_mut().enumerate().take(mtp_cap).skip(1) {
                            if engine.mtp_position().unwrap_or(max_seq_len) >= max_seq_len {
                                break;
                            }
                            let step_pos = cur_h_pos
                                .checked_add(u32::try_from(step)?)
                                .ok_or("MTP draft position overflow")?;
                            let next_logits =
                                engine.forward_mtp_from_hidden(prev_draft, step_pos)?;
                            let next_draft = argmax_token(next_logits)?;
                            *slot = next_draft;
                            m += 1;
                            mtp_drafted += 1;
                            prev_draft = next_draft;
                            if !ignore_eos && is_eos(prev_draft) {
                                break;
                            }
                        }
                        if m >= 2 {
                            engine.rollback_mtp_to(mtp_verified_pos)?;
                        }
                    }
                }

                if m == 0 {
                    if use_mtp && rem >= 2 && mtp_pos < max_seq_len {
                        engine.sync_mtp_kv(cur_tok, cur_h_col, cur_h_pos)?;
                    }
                    let logits = engine.forward_single_token(cur_tok)?;
                    let v1 = argmax_token(logits)?;
                    if logits_fnv {
                        fnv_tracker.record(logits, v1, true);
                    }
                    if emit_token(
                        v1,
                        &mut generated,
                        &mut history,
                        &mut pending_utf8,
                        &mut stdout,
                    )? {
                        break;
                    }
                    cur_tok = v1;
                    cur_h_col = 0;
                    cur_h_pos = u32::try_from(trunk_pos)?;
                    continue;
                }

                // 2. Verify `[cur_tok, drafts[0..m]]` in one K = m + 1 pass.
                verify_buf[0] = cur_tok;
                verify_buf[1..=m].copy_from_slice(&drafts[..m]);
                let pos_t0 = u32::try_from(trunk_pos)?;
                let mut batch_fnvs = [(0u64, false); MAX_DECODE_COLUMNS];
                let mut batch_chains = [0u64; MAX_DECODE_COLUMNS];
                let mut batch_count = 0usize;
                let (accepted, next_tok) = if logits_fnv {
                    let mut running = fnv_tracker.chain;
                    let mut obs = |col_logits: &[f32], chosen: u32| {
                        if batch_count < MAX_DECODE_COLUMNS {
                            let h = fork_fnv1a64_f32(col_logits);
                            running = fork_fnv1a64_update_f32(running, col_logits);
                            let tied = logits_have_argmax_tie(col_logits, chosen);
                            batch_fnvs[batch_count] = (h, tied);
                            batch_chains[batch_count] = running;
                            batch_count += 1;
                        }
                    };
                    engine.run_verify_batch_observing(&verify_buf[..=m], None, Some(&mut obs))?
                } else {
                    engine.run_verify_batch(&verify_buf[..=m], None)?
                };
                accept_hist[accepted.min(MAX_DECODE_COLUMNS - 1)] += 1;
                if drafted_via_ngram {
                    ngram_accepted += accepted;
                } else {
                    mtp_accepted += accepted;
                }

                // 3. Emit verified tokens first; defer final batch rollback/commit until decode
                //    timing, profiling, and call-trace records are frozen.
                let mut stop = false;
                let mut stop_draft_idx: Option<usize> = None;
                for (j, &dtok) in drafts[..accepted].iter().enumerate() {
                    if logits_fnv && j < batch_count {
                        let (step_fnv, tied) = batch_fnvs[j];
                        fnv_tracker.commit_precomputed(step_fnv, batch_chains[j], tied);
                    }
                    if emit_token(
                        dtok,
                        &mut generated,
                        &mut history,
                        &mut pending_utf8,
                        &mut stdout,
                    )? {
                        stop = true;
                        stop_draft_idx = Some(j);
                        break;
                    }
                }
                if !stop {
                    if logits_fnv && accepted < batch_count {
                        let (step_fnv, tied) = batch_fnvs[accepted];
                        fnv_tracker.commit_precomputed(step_fnv, batch_chains[accepted], tied);
                    }
                    if emit_token(
                        next_tok,
                        &mut generated,
                        &mut history,
                        &mut pending_utf8,
                        &mut stdout,
                    )? {
                        stop = true;
                    }
                }
                if stop {
                    pending_spec_stop_commit = Some((
                        verify_buf,
                        m + 1,
                        stop_draft_idx.unwrap_or(accepted),
                        pos_t0,
                    ));
                    break;
                }

                let (new_col, new_pos) = engine.commit_verify_outcome(
                    &verify_buf[..=m],
                    accepted,
                    pos_t0,
                    use_mtp,
                    max_seq_len,
                )?;
                cur_tok = next_tok;
                cur_h_col = new_col;
                cur_h_pos = new_pos;
            }
        }
    } else {
        let mut decode_idx = 0usize;
        loop {
            if emit_token(
                next_token,
                &mut generated,
                &mut history,
                &mut pending_utf8,
                &mut stdout,
            )? {
                break;
            }
            let logits = engine.forward_single_token(next_token)?;
            let next_sampled = argmax_token(logits)?;
            if logits_fnv {
                fnv_tracker.record(logits, next_sampled, true);
            }
            if stage_digests {
                logits_chain = fork_fnv1a64_update_f32(logits_chain, logits);
                for &(stage, digest) in engine.stage_digests() {
                    let line = format!(
                        "stage_digest arch={arch} pass=decode.{decode_idx} stage={stage} fnv1a64={digest:016x}"
                    );
                    eprintln!("{line}");
                    stage_digest_lines.push(line);
                }
            }
            next_token = next_sampled;
            decode_idx += 1;
        }
    }

    flush_utf8_stream(&mut pending_utf8, &mut stdout, true)?;
    writeln!(stdout)?;
    let decode_secs = t_decode.elapsed().as_secs_f64();
    let decode_steps = generated.len().saturating_sub(1);

    // Freeze profiling, stage-digest recording, accelerator summary, decode profile summary, and
    // call-trace records immediately after the decode loop so post-decode `--logits-fnv`
    // speculative cleanup and step-`max_tokens` observation never skew throughput,
    // `total_ms`/`other=`, MoE/FPGA counters, or call traces.
    if profile {
        engine.set_profile_enabled(false);
    }
    if stage_digests {
        engine.set_stage_digests_enabled(false);
    }
    let accel_line = engine.format_accel_summary();
    let decode_profile_block = if profile && decode_steps > 0 {
        engine.format_decode_profile(decode_steps, decode_secs)
    } else {
        None
    };
    let frozen_call_trace = if profile && decode_steps > 0 {
        if let (Some(path), Some(trace)) = (call_trace.as_deref(), engine.call_trace()) {
            trace.write_csv(Path::new(path))?;
            Some((
                call_trace::summarize(trace.records(), Some(decode_steps)),
                format!(
                    "call trace: {} records written to {path} ({} dropped past capacity)",
                    trace.records().len(),
                    trace.dropped()
                ),
            ))
        } else {
            None
        }
    } else {
        None
    };

    // Match the reference rig's `step = 0..=n_gen` digest chain and tie accounting
    // (`opdump.cpp:328-350`) when `--logits-fnv` is enabled without paying redundant replay work
    // on plain CLI invocations.
    let (router_ties, indexer_cut_ties) = if logits_fnv {
        if let Some((verify_buf, verify_len, committed_drafts, pos_t0)) = pending_spec_stop_commit {
            let _ = engine.commit_verify_outcome(
                &verify_buf[..verify_len],
                committed_drafts,
                pos_t0,
                false,
                max_seq_len,
            )?;
        }
        if !stopped_on_eos && let Some(&last_gen) = generated.last() {
            let final_logits = engine.forward_single_token(last_gen)?;
            let final_best = argmax_token(final_logits)?;
            fnv_tracker.record(final_logits, final_best, false);
        }
        let (rt, it) = engine.selection_ties();
        eprintln!(
            "LOGITS_FNV_SUMMARY steps={} chain={:016x} argmax_ties={} router_ties={rt} indexer_cut_ties={it}",
            fnv_tracker.steps.len(),
            fnv_tracker.chain,
            fnv_tracker.argmax_ties,
        );
        (rt, it)
    } else {
        (0, 0)
    };

    if stage_digests {
        let line =
            format!("stage_digest arch={arch} pass=chain stage=logits fnv1a64={logits_chain:016x}");
        eprintln!("{line}");
        stage_digest_lines.push(line);
    }

    if use_speculative {
        let mtp_rate = if mtp_drafted == 0 {
            0.0
        } else {
            (mtp_accepted as f64 / mtp_drafted as f64) * 100.0
        };
        let ng_rate = if ngram_drafted == 0 {
            0.0
        } else {
            (ngram_accepted as f64 / ngram_drafted as f64) * 100.0
        };
        let passes: usize = accept_hist.iter().sum();
        let mean_accepted = if passes == 0 {
            0.0
        } else {
            accept_hist
                .iter()
                .enumerate()
                .map(|(a, &n)| (a * n) as f64)
                .sum::<f64>()
                / passes as f64
        };
        let last_used = accept_hist.iter().rposition(|&n| n > 0).unwrap_or(0);
        let hist: Vec<String> = accept_hist[..=last_used]
            .iter()
            .enumerate()
            .map(|(a, n)| format!("{a}:{n}"))
            .collect();
        eprintln!(
            "Prefill: {} tokens in {:.2}s ({:.2} tok/s) | Decode: {} steps ({} generated) in {:.2}s ({:.2} tok/s) | MTP: {}/{} ({:.1}%) | N-gram: {}/{} ({:.1}%) | Accepted/pass: mean {:.2} over {} passes, hist [{}]",
            prompt_tokens.len(),
            prefill_secs,
            prompt_tokens.len() as f64 / prefill_secs.max(1e-9),
            decode_steps,
            generated.len(),
            decode_secs,
            if decode_steps == 0 {
                0.0
            } else {
                decode_steps as f64 / decode_secs.max(1e-9)
            },
            mtp_accepted,
            mtp_drafted,
            mtp_rate,
            ngram_accepted,
            ngram_drafted,
            ng_rate,
            mean_accepted,
            passes,
            hist.join(" "),
        );
    } else {
        eprintln!(
            "Prefill: {} tokens in {:.2}s ({:.2} tok/s) | Decode: {} steps ({} generated) in {:.2}s ({:.2} tok/s)",
            prompt_tokens.len(),
            prefill_secs,
            prompt_tokens.len() as f64 / prefill_secs.max(1e-9),
            decode_steps,
            generated.len(),
            decode_secs,
            if decode_steps == 0 {
                0.0
            } else {
                decode_steps as f64 / decode_secs.max(1e-9)
            },
        );
    }
    if let Some(accel_line) = accel_line {
        eprintln!("{accel_line}");
    }
    if let Some(profile_block) = decode_profile_block {
        eprintln!("{profile_block}");
    }
    if let Some((summary, written_line)) = frozen_call_trace {
        eprint!("{summary}");
        eprintln!("{written_line}");
    }
    if let Err(err) = engine.save_expert_store_snapshot("exit") {
        eprintln!("expert store: writing cache snapshot failed: {err}");
    }
    let expert_store = engine.expert_store_stats();
    if let Some(stats) = &expert_store {
        eprintln!("{}", stats.describe());
    }
    Ok(GenerateReport {
        expert_store,
        generated_ids: generated,
        stage_digest_lines,
        logits_chain: stage_digests.then_some(logits_chain),
        logits_fnv: fnv_tracker.steps,
        logits_fnv_chain: logits_fnv.then_some(fnv_tracker.chain),
        argmax_ties: fnv_tracker.argmax_ties,
        router_ties,
        indexer_cut_ties,
    })
}

/// Formats the Qwen3.8 FPGA summary line whenever at least one job completed or at least one
/// split call faulted onto the CPU (so an all-faulted run still reports its fault count).
pub(crate) fn format_qwen35_fpga_summary(
    st: fwe_backend_fpga::XdmaJobStats,
    job_columns: Option<usize>,
    tiled_calls: u64,
    faults: u64,
) -> Option<String> {
    if st.jobs == 0 && faults == 0 {
        return None;
    }
    let eng_ns = st.engine_time_ns();
    let weight_bytes = (st.beats_written as f64) * (fwe_backend_fpga::FPGA_AXI_BEAT_BYTES as f64);
    let eff_gbps = if eng_ns > 0.0 {
        weight_bytes / eng_ns
    } else {
        0.0
    };
    let cache_hits = st.jobs.saturating_sub(st.act_loads);
    let hit_pct = if st.jobs > 0 {
        (cache_hits as f64 / st.jobs as f64) * 100.0
    } else {
        0.0
    };
    Some(format!(
        "FPGA: {} jobs (K_MAX {}), {} results, {:.2} GB/s avg DDR4, activation cache hits {}/{} ({:.1}%), tiled calls {}, faults {}",
        st.jobs,
        job_columns.unwrap_or(1),
        st.rows_written,
        eff_gbps,
        cache_hits,
        st.jobs,
        hit_pct,
        tiled_calls,
        faults,
    ))
}

/// Flushes complete UTF-8 prefixes into `out`, replacing invalid sequences with U+FFFD and
/// retaining only an incomplete trailing multi-byte sequence until `finish`.
pub(crate) fn flush_utf8_to_string(pending: &mut Vec<u8>, out: &mut String, finish: bool) {
    loop {
        if pending.is_empty() {
            break;
        }
        match std::str::from_utf8(pending) {
            Ok(valid) => {
                out.push_str(valid);
                pending.clear();
                break;
            }
            Err(err) => {
                let valid_len = err.valid_up_to();
                if valid_len > 0
                    && let Ok(valid) = std::str::from_utf8(&pending[..valid_len])
                {
                    out.push_str(valid);
                }
                if let Some(bad_len) = err.error_len() {
                    out.push('\u{FFFD}');
                    pending.drain(..valid_len + bad_len);
                } else {
                    if valid_len > 0 {
                        pending.drain(..valid_len);
                    }
                    if finish && !pending.is_empty() {
                        out.push('\u{FFFD}');
                        pending.clear();
                    }
                    break;
                }
            }
        }
    }
}

/// Flushes complete UTF-8 prefixes and replaces invalid byte sequences with U+FFFD without
/// stalling on bad bytes, retaining only incomplete trailing multi-byte sequences until `finish`.
fn flush_utf8_stream<W: Write>(pending: &mut Vec<u8>, out: &mut W, finish: bool) -> io::Result<()> {
    let mut text = String::new();
    flush_utf8_to_string(pending, &mut text, finish);
    if !text.is_empty() {
        out.write_all(text.as_bytes())?;
        out.flush()?;
    }
    Ok(())
}

fn cmd_verify_cuda() -> Result<(), Box<dyn std::error::Error>> {
    // Non-multiple-of-4 `out_dim` exercises the `row >= out_dim` warp exit path alongside full tiles.
    let in_dim = 512usize;
    let out_dim = 127usize;
    let mut gpu = CudaBackend::initialize_with_limits(0, 4 * 1024 * 1024, in_dim, out_dim)?;
    let (free_b, total_b) = gpu.vram_mem_info()?;
    println!(
        "CUDA device: {} | VRAM: {:.1} MiB free / {:.1} MiB total",
        gpu.profile().capabilities().name(),
        free_b as f64 / (1024.0 * 1024.0),
        total_b as f64 / (1024.0 * 1024.0),
    );

    let qtypes = [
        QuantType::F32,
        QuantType::Q8_0,
        QuantType::Iq4Nl,
        QuantType::Iq4Xs,
        QuantType::Q2K,
        QuantType::Q4K,
        QuantType::Q5K,
        QuantType::Q6K,
        QuantType::Iq3Xxs,
        QuantType::Iq3S,
    ];
    let mut acts = vec![0.0_f32; MAX_DECODE_COLUMNS * in_dim];
    for c in 0..MAX_DECODE_COLUMNS {
        for i in 0..in_dim {
            acts[c * in_dim + i] = (((i + c * 29) as f32) * 0.037).sin() * 0.5;
        }
    }

    for qtype in qtypes {
        let row_bytes = qtype.row_bytes(in_dim)?;
        let mut raw = vec![0u8; out_dim * row_bytes];
        for r in 0..out_dim {
            let row = &mut raw[r * row_bytes..(r + 1) * row_bytes];
            for (idx, b) in row.iter_mut().enumerate() {
                *b = ((r * 19 + idx * 37 + 7) & 0xff) as u8;
            }
            // Cycle positive, negative, and smallest subnormal f16 scales across rows.
            let scale_f16: u16 = match r % 3 {
                0 => 0x2c00, // +0.0625
                1 => 0xac00, // -0.0625
                _ => 0x0001, // +2^-24 subnormal
            };
            match qtype {
                QuantType::F32 => {
                    for (i, chunk) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                        *chunk = ((((r + i) as f32) * 0.05).cos() * 0.25).to_le_bytes();
                    }
                }
                _ => {
                    for sb in row.chunks_exact_mut(qtype.block_bytes()) {
                        fwe_core::ggml_quant::write_block_scale_headers(
                            qtype, sb, scale_f16, 0x2800,
                        );
                    }
                }
            }
        }

        let handle = gpu.upload_matrix(qtype, &raw, in_dim, out_dim)?;
        for k in [1usize, 3usize, MAX_DECODE_COLUMNS] {
            let cols = ColumnBatch::new(k)?;
            let mut gpu_out = vec![0.0_f32; k * out_dim];
            gpu.execute_matrix_k_columns(handle, cols, &acts[..k * in_dim], &mut gpu_out)?;

            let mut max_abs_err = 0.0_f32;
            let mut max_norm_err = 0.0_f32;
            let mut ref_cols = [0.0_f32; MAX_DECODE_COLUMNS];
            let mut row_dense = vec![0.0_f32; in_dim];
            for r in 0..out_dim {
                let row_slice = &raw[r * row_bytes..(r + 1) * row_bytes];
                fwe_core::ggml_quant::dequantize_row(qtype, row_slice, &mut row_dense)?;
                dot_row_k_columns(
                    qtype,
                    row_slice,
                    in_dim,
                    k,
                    &acts[..k * in_dim],
                    &mut ref_cols,
                )?;
                for c in 0..k {
                    let l1: f32 = row_dense
                        .iter()
                        .zip(&acts[c * in_dim..(c + 1) * in_dim])
                        .map(|(&w, &a)| (w * a).abs())
                        .sum();
                    let err = (gpu_out[c * out_dim + r] - ref_cols[c]).abs();
                    let norm_err = err / l1.max(1.0);
                    if err > max_abs_err {
                        max_abs_err = err;
                    }
                    if norm_err > max_norm_err {
                        max_norm_err = norm_err;
                    }
                }
            }
            if max_norm_err > 1e-5 {
                return Err(format!(
                    "CUDA {qtype:?} K={k} max_l1_norm_err={max_norm_err:.3e} (abs={max_abs_err:.3e}) exceeded 1e-5"
                )
                .into());
            }
            println!(
                "  {qtype:?} K={k}: PASS (max_l1_err={max_norm_err:.3e}, max_abs_err={max_abs_err:.3e})"
            );
        }
    }
    println!(
        "All 10 CUDA warp-parallel kernels verified (VRAM used: {:.2} MiB).",
        gpu.vram_allocated_bytes() as f64 / (1024.0 * 1024.0)
    );
    Ok(())
}

/// Column counts timed per matrix: single-token decode, the common verify batch, and the
/// decode-column maximum.
const BENCH_CUDA_COLUMNS: [usize; 3] = [1, 2, MAX_DECODE_COLUMNS];

fn cmd_bench_cuda(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let iters = match args {
        [] => 40usize,
        [n] => n.parse::<usize>().ok().filter(|&n| n > 0).ok_or_else(|| {
            format!("usage: fwe bench-cuda [iterations]  (got {n:?}, want a positive integer)")
        })?,
        _ => return Err("usage: fwe bench-cuda [iterations]".into()),
    };
    let mut gpu = CudaBackend::initialize_with_limits(0, 1024 * 1024 * 1024, 17408, 262_144)?;
    println!(
        "bench-cuda on {} ({iters} iterations per K)",
        gpu.profile().capabilities().name()
    );
    // Qwen3.8-27B shapes, then the two Qwen4-35B-A3B matrices that decide the Q8_0 GEMV
    // question: a GDN `attn_qkv_gate` (Q8_0) against `output.weight` (Q6_K).
    let cases = [
        (
            "dense    F32     4096x4096",
            QuantType::F32,
            4096usize,
            4096usize,
        ),
        ("attn_qkv IQ4_XS 10240x5120", QuantType::Iq4Xs, 5120, 10240),
        ("ssm_out  IQ4_NL  5120x6144", QuantType::Iq4Nl, 6144, 5120),
        ("attn_qkv Q4_K   10240x5120", QuantType::Q4K, 5120, 10240),
        ("attn_qkv IQ3_S  10240x5120", QuantType::Iq3S, 5120, 10240),
        ("attn_qkv IQ3XXS 10240x5120", QuantType::Iq3Xxs, 5120, 10240),
        ("attn_q   Q2_K   12288x5120", QuantType::Q2K, 5120, 12288),
        ("attn_k   Q5_K    1024x5120", QuantType::Q5K, 5120, 1024),
        ("attn_out Q6_K    5120x6144", QuantType::Q6K, 6144, 5120),
        ("ssm_ab   Q8_0      48x5120", QuantType::Q8_0, 5120, 48),
        ("ffn_gate IQ4_XS 17408x5120", QuantType::Iq4Xs, 5120, 17408),
        ("q4 qkvgate Q8_0 12288x2048", QuantType::Q8_0, 2048, 12288),
        ("q4 output Q6_K 248320x2048", QuantType::Q6K, 2048, 248_320),
    ];
    for (label, qtype, in_dim, out_dim) in cases {
        let row_bytes = qtype.row_bytes(in_dim)?;
        let mut raw = vec![0x34u8; out_dim * row_bytes];
        // Populate pseudo-random nibbles/bytes (with valid f16 scales or finite f32s) to reflect real weight entropy.
        let mut rng = SplitMix64::new(0x9e37_79b9);
        if qtype == QuantType::F32 {
            for chunk in raw.as_chunks_mut::<4>().0.iter_mut() {
                let v = ((rng.next_u64() >> 48) as f32 / 32768.0 - 1.0) * 0.25;
                *chunk = v.to_le_bytes();
            }
        } else {
            for b in &mut raw {
                *b = (rng.next_u64() >> 56) as u8;
            }
            let scale_le = 0x2c00u16.to_le_bytes();
            for row in raw.chunks_exact_mut(row_bytes) {
                for sb in row.chunks_exact_mut(qtype.block_bytes()) {
                    match qtype {
                        QuantType::Q2K => {
                            sb[80..82].copy_from_slice(&scale_le);
                            sb[82..84].copy_from_slice(&scale_le);
                        }
                        QuantType::Q6K => sb[208..210].copy_from_slice(&scale_le),
                        QuantType::Q4K | QuantType::Q5K => {
                            sb[0..2].copy_from_slice(&scale_le);
                            sb[2..4].copy_from_slice(&scale_le);
                        }
                        _ => sb[0..2].copy_from_slice(&scale_le),
                    }
                }
            }
        }
        let handle = gpu.upload_matrix(qtype, &raw, in_dim, out_dim)?;
        let acts = vec![0.01_f32; MAX_DECODE_COLUMNS * in_dim];
        let mut out = vec![0.0_f32; MAX_DECODE_COLUMNS * out_dim];
        let bytes = (out_dim * row_bytes) as f64;
        let mut line = format!("  {label:28} ({:6.1} MB):", bytes / 1e6);
        for k in BENCH_CUDA_COLUMNS {
            let cols = ColumnBatch::new(k)?;
            let acts = &acts[..k * in_dim];
            let out = &mut out[..k * out_dim];
            // Warmup
            gpu.execute_matrix_k_columns(handle, cols, acts, out)?;
            let t0 = Instant::now();
            for _ in 0..iters {
                gpu.execute_matrix_k_columns(handle, cols, acts, out)?;
            }
            let secs = t0.elapsed().as_secs_f64();
            let gbps = if secs > 0.0 {
                bytes * iters as f64 / (secs * 1e9)
            } else {
                0.0
            };
            line.push_str(&format!(
                " | K={k} {:7.3} ms ({:5.1} GB/s)",
                secs * 1e3 / iters as f64,
                gbps
            ));
        }
        println!("{line}");
    }
    Ok(())
}

fn cmd_bench_qsa(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    const USAGE: &str = "usage: fwe bench-qsa [--n-pos N] [--iters N] | --sweep";
    let mut n_pos = 3424usize;
    let mut iters = 20usize;
    let mut sweep = false;
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        let value =
            |it: &mut std::slice::Iter<'_, String>| -> Result<usize, Box<dyn std::error::Error>> {
                it.next()
                    .and_then(|v| v.parse::<usize>().ok())
                    .filter(|&n| n > 0)
                    .ok_or_else(|| USAGE.into())
            };
        match arg.as_str() {
            "--n-pos" => n_pos = value(&mut it)?,
            "--iters" => iters = value(&mut it)?,
            "--sweep" => sweep = true,
            other => return Err(format!("unknown flag `{other}`\n{USAGE}").into()),
        }
    }
    // One Q8_0 KV layer plus staging: a few MiB at the default length, more for long contexts.
    let mut gpu = CudaBackend::initialize_with_limits(0, 512 * 1024 * 1024, 256, 256)?;
    if sweep {
        return report_qsa_sweep(&gpu.sweep_qsa_equality()?);
    }
    let report = gpu.bench_qsa_decode(n_pos, iters)?;
    println!(
        "bench-qsa on {}: {} positions in one Q8_0 KV layer, {} q heads x {} kv heads x head_dim {}, {} timed calls each",
        report.device,
        report.n_pos,
        fwe_backend_cuda::qsa_bench::Q4_QSA_Q_HEADS,
        fwe_backend_cuda::qsa_bench::Q4_QSA_KV_HEADS,
        fwe_backend_cuda::qsa_bench::Q4_QSA_HEAD_DIM,
        report.iters
    );
    let mut all_exact = true;
    for c in &report.cases {
        println!(
            "  {:6} x{} column(s) ({:4} positions): step {:.3} ms/call (append + attention, with transfers and sync) | reference kernel {:.3} ms/call | {}",
            c.label,
            c.n_cols,
            c.n_attend,
            c.step_ms,
            c.reference_ms,
            if c.bit_exact {
                "bit-exact".to_owned()
            } else {
                format!(
                    "DIFFERS: {} elements, max abs diff {:.3e}",
                    c.mismatches, c.max_abs_diff
                )
            }
        );
        all_exact &= c.bit_exact;
    }
    let head_dim = fwe_backend_cuda::qsa_bench::Q4_QSA_HEAD_DIM;
    let poison_ok = report.poison_rejected && report.poison_reference_nan == head_dim;
    println!(
        "  overflowing query: step {} the non-finite result; reference left {} of {} elements NaN (one head = {})",
        if report.poison_rejected {
            "rejected"
        } else {
            "did NOT reject"
        },
        report.poison_reference_nan,
        fwe_backend_cuda::qsa_bench::Q4_QSA_Q_HEADS * head_dim,
        head_dim
    );
    if all_exact && poison_ok {
        println!("bench-qsa: PASS (every case bit-exact against the reference kernel)");
        Ok(())
    } else {
        Err("bench-qsa: FAIL (see the cases above)".into())
    }
}

/// Prints every sweep case and fails unless all are bit-exact.
fn report_qsa_sweep(
    cases: &[fwe_backend_cuda::qsa_bench::QsaEqualityCase],
) -> Result<(), Box<dyn std::error::Error>> {
    let mut failures = 0usize;
    for c in cases {
        let attended: Vec<String> = c.n_attend.iter().map(ToString::to_string).collect();
        println!(
            "  seq_len {:5} {:7} x{} column(s) attending [{}]: {}",
            c.seq_len,
            c.kind.label(),
            c.n_cols,
            attended.join(", "),
            if c.bit_exact() {
                "bit-exact".to_owned()
            } else {
                failures += 1;
                format!(
                    "DIFFERS: {} elements, max abs diff {:.3e}",
                    c.mismatches, c.max_abs_diff
                )
            }
        );
    }
    if failures == 0 {
        println!(
            "bench-qsa --sweep: PASS ({} cases bit-exact against the reference kernel)",
            cases.len()
        );
        Ok(())
    } else {
        Err(format!(
            "bench-qsa --sweep: FAIL ({failures} of {} cases differ)",
            cases.len()
        )
        .into())
    }
}

fn cmd_verify_cuda_state() -> Result<(), Box<dyn std::error::Error>> {
    // Keep total VRAM footprint under 4 MiB so this runs live alongside resident workloads.
    let mut gpu = CudaBackend::initialize_with_limits(0, 4 * 1024 * 1024, 256, 256)?;
    let (free_b, total_b) = gpu.vram_mem_info()?;
    println!(
        "CUDA device: {} | VRAM: {:.1} MiB free / {:.1} MiB total",
        gpu.profile().capabilities().name(),
        free_b as f64 / (1024.0 * 1024.0),
        total_b as f64 / (1024.0 * 1024.0),
    );

    // 1. Verify GPU-resident KV cache + online Flash-Decoding GQA across F32, F16, Q8_0
    //    (both gated and ungated) at Qwen3.8 head geometry (head_dim=256, 6:1 GQA ratio),
    //    including O(1) rollback and reset.
    let q_heads = 6usize;
    let kv_heads = 1usize;
    let head_dim = 256usize;
    let max_seq_len = 24usize;
    let q_dim = q_heads * head_dim;
    let kv_dim = kv_heads * head_dim;

    for output_gate in [true, false] {
        let spec = AttentionSpec::new(q_heads, kv_heads, head_dim, output_gate)?;
        for prec in [KvPrecision::F32, KvPrecision::F16, KvPrecision::Q8_0] {
            let gpu_kv = gpu.alloc_kv_layer(spec, max_seq_len, prec)?;
            let mut host_kv = LayerKvBuffer::new(spec, max_seq_len, prec)?;
            let mut host_scores = vec![0.0_f32; max_seq_len];
            let mut host_out = vec![0.0_f32; q_dim];
            let mut gpu_out = vec![0.0_f32; q_dim];
            let mut max_err = 0.0_f32;

            let mut run_step = |step: usize,
                                gpu: &mut CudaBackend,
                                host_kv: &mut LayerKvBuffer,
                                max_err: &mut f32|
             -> Result<(), Box<dyn std::error::Error>> {
                let q: Vec<f32> = (0..q_dim)
                    .map(|i| (((step * 17 + i * 3) as f32) * 0.071).sin() * 0.6)
                    .collect();
                let gate_vec: Vec<f32> = (0..q_dim)
                    .map(|i| (((step * 11 + i * 5) as f32) * 0.043).cos() * 1.2)
                    .collect();
                let k: Vec<f32> = (0..kv_dim)
                    .map(|i| (((step * 23 + i * 7) as f32) * 0.053).cos() * 0.5)
                    .collect();
                let v: Vec<f32> = (0..kv_dim)
                    .map(|i| (((step * 31 + i * 13) as f32) * 0.061).sin() * 0.4)
                    .collect();
                let gate_ref = output_gate.then_some(gate_vec.as_slice());

                host_kv.append_token(&k, &v)?;
                let view = host_kv.as_view()?;
                gqa_decode_step(spec, &q, gate_ref, view, &mut host_scores, &mut host_out)?;
                gpu.kv_append_and_gqa_step(gpu_kv, &q, gate_ref, &k, &v, &mut gpu_out)?;

                for (&a, &b) in host_out.iter().zip(gpu_out.iter()) {
                    let e = (a - b).abs();
                    if e > *max_err {
                        *max_err = e;
                    }
                }
                Ok(())
            };

            for step in 0..16 {
                run_step(step, &mut gpu, &mut host_kv, &mut max_err)?;
            }
            // Exercise O(1) rollback to 8, then append 4 new tokens.
            host_kv.rollback_to(8)?;
            gpu.kv_layer_rollback_to(gpu_kv, 8)?;
            if gpu.kv_layer_seq_len(gpu_kv)? != 8 {
                return Err("CUDA KV seq_len mismatch after rollback".into());
            }
            for step in 100..104 {
                run_step(step, &mut gpu, &mut host_kv, &mut max_err)?;
            }
            // Exercise reset to 0, then append 4 fresh tokens.
            host_kv.reset();
            gpu.kv_layer_reset(gpu_kv)?;
            for step in 200..204 {
                run_step(step, &mut gpu, &mut host_kv, &mut max_err)?;
            }

            let tol = match prec {
                KvPrecision::F32 => 1e-5_f32,
                KvPrecision::F16 | KvPrecision::Q8_0 => 1e-4_f32,
            };
            if max_err > tol {
                return Err(format!(
                    "CUDA KV/GQA ({prec:?}, gated={output_gate}) max_abs_err={max_err:.3e} exceeded {tol:.1e}"
                )
                .into());
            }
            println!(
                "  KV+GQA {prec:?} (gated={output_gate}): PASS (max_abs_err={max_err:.3e}, 24 steps + rollback + reset)"
            );
        }
    }

    // 2. Verify GPU-resident Gated DeltaNet (Conv1d+SiLU + recurrent state + fused gated RMSNorm)
    //    at Qwen3.8 head geometry (dk=128, dv=128, 3:1 V:K head ratio, conv_k=4), plus
    //    device-to-device snapshot/restore and reset across both GGUF and raw conventions.
    let nk = 2usize;
    let dk = 128usize;
    let nv = 6usize;
    let dv = 128usize;
    let conv_k = 4usize;
    let gdn_spec = LinearAttentionSpec::new(conv_k, nk, dk, nv, dv)?;
    let conv_dim = 2 * nk * dk + nv * dv;
    let val_dim = nv * dv;
    let eps = 1e-6_f32;

    let conv_w: Vec<f32> = (0..conv_dim * conv_k)
        .map(|i| (((i as f32) * 0.037).sin()) * 0.25)
        .collect();
    let dt_bias: Vec<f32> = (0..nv).map(|i| -0.4 + 0.12 * (i as f32)).collect();
    let norm_w: Vec<f32> = (0..dv).map(|i| 0.8 + 0.01 * ((i % 17) as f32)).collect();

    for (decay_conv, head_map, gate_act) in [
        (
            GdnDecayConvention::NegExpA,
            GdnHeadMapping::Cyclic,
            fwe_core::ops::GdnOutputGateAct::Silu,
        ),
        (
            GdnDecayConvention::LogA,
            GdnHeadMapping::Grouped,
            fwe_core::ops::GdnOutputGateAct::Silu,
        ),
        (
            GdnDecayConvention::NegExpA,
            GdnHeadMapping::Grouped,
            fwe_core::ops::GdnOutputGateAct::Sigmoid,
        ),
    ] {
        let a_param: Vec<f32> = (0..nv)
            .map(|i| match decay_conv {
                GdnDecayConvention::NegExpA => -0.15 - 0.04 * (i as f32),
                GdnDecayConvention::LogA => -1.5 + 0.1 * (i as f32),
            })
            .collect();
        let gpu_gdn = gpu.alloc_gdn_layer(gdn_spec, &conv_w, &a_param, &dt_bias, &norm_w, true)?;
        let mut host_gdn = GdnLayerState::new_boxed(gdn_spec)?;
        let mut host_conv_out = vec![0.0_f32; conv_dim];
        let mut host_out = vec![0.0_f32; val_dim];
        let mut gpu_out = vec![0.0_f32; val_dim];
        let mut snap_conv = vec![0.0_f32; host_gdn.conv_window().len()];
        let mut snap_rec = vec![0.0_f32; host_gdn.recurrent_state().len()];
        let mut max_err = 0.0_f32;

        let mut run_gdn = |step: usize,
                           gpu: &mut CudaBackend,
                           host_gdn: &mut GdnLayerState,
                           max_err: &mut f32|
         -> Result<(), Box<dyn std::error::Error>> {
            let mixed: Vec<f32> = (0..conv_dim)
                .map(|i| (((step * 19 + i * 3) as f32) * 0.041).sin() * 0.35)
                .collect();
            let z: Vec<f32> = (0..val_dim)
                .map(|i| (((step * 13 + i * 7) as f32) * 0.029).cos() * 0.6)
                .collect();
            let a: Vec<f32> = (0..nv)
                .map(|i| (((step * 7 + i * 5) as f32) * 0.17).sin() * 0.5)
                .collect();
            let b: Vec<f32> = (0..nv)
                .map(|i| (((step * 11 + i * 9) as f32) * 0.13).cos() * 0.7)
                .collect();

            host_gdn.causal_conv1d_step_silu(&mixed, &conv_w, &mut host_conv_out)?;
            host_gdn.recurrent_step_with_gate_act(
                &host_conv_out,
                &z,
                &a,
                &b,
                &a_param,
                &dt_bias,
                decay_conv,
                head_map,
                gate_act,
                &norm_w,
                eps,
                &mut host_out,
            )?;
            gpu.gdn_conv_and_recurrent_step_with_gate(
                gpu_gdn,
                &mixed,
                &z,
                &a,
                &b,
                decay_conv,
                head_map,
                gate_act,
                eps,
                &mut gpu_out,
            )?;

            for (&h, &g) in host_out.iter().zip(gpu_out.iter()) {
                let e = (h - g).abs();
                if e > *max_err {
                    *max_err = e;
                }
            }
            Ok(())
        };

        for step in 0..4 {
            run_gdn(step, &mut gpu, &mut host_gdn, &mut max_err)?;
        }
        // Capture snapshot at step 4, advance 3 speculative steps, then restore and diverge.
        snap_conv.copy_from_slice(host_gdn.conv_window());
        snap_rec.copy_from_slice(host_gdn.recurrent_state());
        gpu.gdn_layer_capture_snapshot(gpu_gdn)?;
        for step in 4..7 {
            run_gdn(step, &mut gpu, &mut host_gdn, &mut max_err)?;
        }
        host_gdn.restore_state(&snap_conv, &snap_rec)?;
        gpu.gdn_layer_restore_snapshot(gpu_gdn)?;
        for step in 50..53 {
            run_gdn(step, &mut gpu, &mut host_gdn, &mut max_err)?;
        }
        // Reset and run 2 fresh steps.
        host_gdn.reset();
        gpu.gdn_layer_reset(gpu_gdn)?;
        for step in 90..92 {
            run_gdn(step, &mut gpu, &mut host_gdn, &mut max_err)?;
        }

        if max_err > 1e-5 {
            return Err(format!(
                "CUDA GDN ({decay_conv:?}, {head_map:?}, {gate_act:?}) max_abs_err={max_err:.3e} exceeded 1e-5"
            )
            .into());
        }
        println!(
            "  GDN ({decay_conv:?}, {head_map:?}, {gate_act:?}): PASS (max_abs_err={max_err:.3e}, 12 steps + D2D snapshot rollback + reset)"
        );
    }

    // 3. Verify fused Qwen4 GDN mixer (Merged [qkv|z] + MergedBetaFirst [beta|alpha] + Sigmoid)
    //    across K=1, K=3, and K=10 (> MAX_DECODE_COLUMNS=8, exercising multi-tile execution).
    {
        use fwe_backend_cuda::{
            CudaGdnBetaAlphaHandles, CudaGdnQkvHandles, CudaGeneralLinearMixerHandles,
        };
        use fwe_core::tensor::ColumnBatch;
        let h = 32usize;
        let nk_f = 1usize;
        let dk_f = 16usize;
        let nv_f = 2usize;
        let dv_f = 32usize;
        let ck_f = 4usize;
        let f_spec = LinearAttentionSpec::new(ck_f, nk_f, dk_f, nv_f, dv_f)?;
        let f_conv_dim = 2 * nk_f * dk_f + nv_f * dv_f;
        let f_val_dim = nv_f * dv_f;
        let qkvz_rows = f_conv_dim + f_val_dim;
        let ba_rows = nv_f * 2;
        let make_q8 = |rows: usize, cols: usize, seed: usize| -> (Vec<u8>, Vec<f32>) {
            let nblocks = cols / 32;
            let mut raw = vec![0u8; rows * nblocks * 34];
            let mut dense = vec![0.0_f32; rows * cols];
            for r in 0..rows {
                for b in 0..nblocks {
                    let off = (r * nblocks + b) * 34;
                    let d =
                        fwe_core::quant::f32_to_f16(0.015 + 0.002 * ((r + b + seed) % 7) as f32);
                    raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
                    let scale = fwe_core::quant::f16_to_f32(d);
                    for j in 0..32 {
                        let q = (((r * 13 + b * 7 + j * 5 + seed * 11) % 31) as i32 - 15) as i8;
                        raw[off + 2 + j] = q as u8;
                        dense[r * cols + b * 32 + j] = scale * (q as f32);
                    }
                }
            }
            (raw, dense)
        };
        let (qkvz_raw, qkvz_dense) = make_q8(qkvz_rows, h, 1);
        let (ba_raw, ba_dense) = make_q8(ba_rows, h, 2);
        let (out_raw, out_dense) = make_q8(h, f_val_dim, 3);
        let qkvz_h = gpu.upload_matrix(QuantType::Q8_0, &qkvz_raw, h, qkvz_rows)?;
        let ba_h = gpu.upload_matrix(QuantType::Q8_0, &ba_raw, h, ba_rows)?;
        let out_h = gpu.upload_matrix(QuantType::Q8_0, &out_raw, f_val_dim, h)?;

        let f_conv_w: Vec<f32> = (0..f_conv_dim * ck_f)
            .map(|i| (((i * 11 + 3) as f32) * 0.037).sin() * 0.25)
            .collect();
        let f_a: Vec<f32> = (0..nv_f).map(|i| -0.2 - 0.05 * (i as f32)).collect();
        let f_dt: Vec<f32> = (0..nv_f).map(|i| -0.3 + 0.1 * (i as f32)).collect();
        let f_nw: Vec<f32> = (0..dv_f).map(|i| 0.9 + 0.01 * (i as f32)).collect();
        let gpu_f = gpu.alloc_gdn_layer(f_spec, &f_conv_w, &f_a, &f_dt, &f_nw, true)?;
        let mut host_f = GdnLayerState::new_boxed(f_spec)?;
        let handles = CudaGeneralLinearMixerHandles {
            qkv_z: CudaGdnQkvHandles::Merged(qkvz_h),
            beta_alpha: CudaGdnBetaAlphaHandles::MergedBetaFirst(ba_h),
            out: out_h,
            gdn: gpu_f,
        };
        let mut max_err = 0.0_f32;
        let mut host_conv_out = vec![0.0_f32; f_conv_dim];
        for (batch_idx, k) in [1usize, 3, 10].into_iter().enumerate() {
            let x: Vec<f32> = (0..k * h)
                .map(|i| (((batch_idx * 97 + i * 7) as f32) * 0.031).sin() * 0.4)
                .collect();
            let mut gpu_out = vec![0.0_f32; k * h];
            gpu.execute_gdn_mixer_fused_with_gate(
                handles,
                ColumnBatch::new(k)?,
                &x,
                GdnDecayConvention::NegExpA,
                GdnHeadMapping::Grouped,
                fwe_core::ops::GdnOutputGateAct::Sigmoid,
                eps,
                None,
                &mut gpu_out,
            )?;

            let mut host_y = vec![0.0_f32; k * f_val_dim];
            for col in 0..k {
                let xc = &x[col * h..(col + 1) * h];
                let mut qkv = vec![0.0_f32; f_conv_dim];
                let mut z = vec![0.0_f32; f_val_dim];
                for r in 0..f_conv_dim {
                    qkv[r] = (0..h).map(|j| qkvz_dense[r * h + j] * xc[j]).sum();
                }
                for r in 0..f_val_dim {
                    z[r] = (0..h)
                        .map(|j| qkvz_dense[(f_conv_dim + r) * h + j] * xc[j])
                        .sum();
                }
                let mut b = vec![0.0_f32; nv_f];
                let mut a = vec![0.0_f32; nv_f];
                for r in 0..nv_f {
                    b[r] = (0..h).map(|j| ba_dense[r * h + j] * xc[j]).sum();
                    a[r] = (0..h).map(|j| ba_dense[(nv_f + r) * h + j] * xc[j]).sum();
                }
                host_f.causal_conv1d_step_silu(&qkv, &f_conv_w, &mut host_conv_out)?;
                host_f.recurrent_step_with_gate_act(
                    &host_conv_out,
                    &z,
                    &a,
                    &b,
                    &f_a,
                    &f_dt,
                    GdnDecayConvention::NegExpA,
                    GdnHeadMapping::Grouped,
                    fwe_core::ops::GdnOutputGateAct::Sigmoid,
                    &f_nw,
                    eps,
                    &mut host_y[col * f_val_dim..(col + 1) * f_val_dim],
                )?;
            }
            for col in 0..k {
                let yc = &host_y[col * f_val_dim..(col + 1) * f_val_dim];
                for r in 0..h {
                    let h_val: f32 = (0..f_val_dim)
                        .map(|j| out_dense[r * f_val_dim + j] * yc[j])
                        .sum();
                    let e = (h_val - gpu_out[col * h + r]).abs();
                    if e > max_err {
                        max_err = e;
                    }
                }
            }
        }
        if max_err > 1e-4 {
            return Err(format!(
                "CUDA fused Qwen4 GDN mixer (Merged+MergedBetaFirst+Sigmoid, K=1/3/10) max_abs_err={max_err:.3e} exceeded 1e-4"
            )
            .into());
        }
        println!(
            "  Fused Qwen4 GDN mixer (Merged+MergedBetaFirst+Sigmoid, K=1/3/10): PASS (max_abs_err={max_err:.3e})"
        );

        // 3b. Verify `snap_col = Some(0)` in fused Qwen4 GDN mixer + batched D2D restore:
        //     run K=2 capturing post-col-0 snapshot, restore via `gdn_layers_restore_snapshots_batch`,
        //     then advance with a diverging token and verify parity with host after col 0.
        {
            let x2: Vec<f32> = (0..2 * h)
                .map(|i| (((i * 19 + 5) as f32) * 0.029).sin() * 0.35)
                .collect();
            let mut gpu_out2 = vec![0.0_f32; 2 * h];
            gpu.execute_gdn_mixer_fused_with_gate(
                handles,
                ColumnBatch::new(2)?,
                &x2,
                GdnDecayConvention::NegExpA,
                GdnHeadMapping::Grouped,
                fwe_core::ops::GdnOutputGateAct::Sigmoid,
                eps,
                Some(0),
                &mut gpu_out2,
            )?;

            // Advance host by ONLY col 0 so host matches the GPU's post-col-0 snapshot.
            let x_col0 = &x2[..h];
            let mut qkv0 = vec![0.0_f32; f_conv_dim];
            let mut z0 = vec![0.0_f32; f_val_dim];
            for r in 0..f_conv_dim {
                qkv0[r] = (0..h).map(|j| qkvz_dense[r * h + j] * x_col0[j]).sum();
            }
            for r in 0..f_val_dim {
                z0[r] = (0..h)
                    .map(|j| qkvz_dense[(f_conv_dim + r) * h + j] * x_col0[j])
                    .sum();
            }
            let mut b0 = vec![0.0_f32; nv_f];
            let mut a0 = vec![0.0_f32; nv_f];
            for r in 0..nv_f {
                b0[r] = (0..h).map(|j| ba_dense[r * h + j] * x_col0[j]).sum();
                a0[r] = (0..h)
                    .map(|j| ba_dense[(nv_f + r) * h + j] * x_col0[j])
                    .sum();
            }
            host_f.causal_conv1d_step_silu(&qkv0, &f_conv_w, &mut host_conv_out)?;
            let mut dummy_y = vec![0.0_f32; f_val_dim];
            host_f.recurrent_step_with_gate_act(
                &host_conv_out,
                &z0,
                &a0,
                &b0,
                &f_a,
                &f_dt,
                GdnDecayConvention::NegExpA,
                GdnHeadMapping::Grouped,
                fwe_core::ops::GdnOutputGateAct::Sigmoid,
                &f_nw,
                eps,
                &mut dummy_y,
            )?;

            // Restore GPU GDN layer to post-col-0 snapshot via batched D2D restore, then diverge.
            gpu.gdn_layers_restore_snapshots_batch(&[gpu_f])?;
            let x_div: Vec<f32> = (0..h)
                .map(|i| (((i * 23 + 11) as f32) * 0.043).cos() * 0.45)
                .collect();
            let mut gpu_div_out = vec![0.0_f32; h];
            gpu.execute_gdn_mixer_fused_with_gate(
                handles,
                ColumnBatch::new(1)?,
                &x_div,
                GdnDecayConvention::NegExpA,
                GdnHeadMapping::Grouped,
                fwe_core::ops::GdnOutputGateAct::Sigmoid,
                eps,
                None,
                &mut gpu_div_out,
            )?;

            let mut qkv_d = vec![0.0_f32; f_conv_dim];
            let mut z_d = vec![0.0_f32; f_val_dim];
            for r in 0..f_conv_dim {
                qkv_d[r] = (0..h).map(|j| qkvz_dense[r * h + j] * x_div[j]).sum();
            }
            for r in 0..f_val_dim {
                z_d[r] = (0..h)
                    .map(|j| qkvz_dense[(f_conv_dim + r) * h + j] * x_div[j])
                    .sum();
            }
            let mut b_d = vec![0.0_f32; nv_f];
            let mut a_d = vec![0.0_f32; nv_f];
            for r in 0..nv_f {
                b_d[r] = (0..h).map(|j| ba_dense[r * h + j] * x_div[j]).sum();
                a_d[r] = (0..h)
                    .map(|j| ba_dense[(nv_f + r) * h + j] * x_div[j])
                    .sum();
            }
            host_f.causal_conv1d_step_silu(&qkv_d, &f_conv_w, &mut host_conv_out)?;
            let mut host_div_y = vec![0.0_f32; f_val_dim];
            host_f.recurrent_step_with_gate_act(
                &host_conv_out,
                &z_d,
                &a_d,
                &b_d,
                &f_a,
                &f_dt,
                GdnDecayConvention::NegExpA,
                GdnHeadMapping::Grouped,
                fwe_core::ops::GdnOutputGateAct::Sigmoid,
                &f_nw,
                eps,
                &mut host_div_y,
            )?;
            let mut div_err = 0.0_f32;
            for r in 0..h {
                let h_val: f32 = (0..f_val_dim)
                    .map(|j| out_dense[r * f_val_dim + j] * host_div_y[j])
                    .sum();
                let e = (h_val - gpu_div_out[r]).abs();
                if e > div_err {
                    div_err = e;
                }
            }
            if div_err > 1e-4 {
                return Err(format!(
                    "CUDA fused Qwen4 GDN snap_col=Some(0) + batched restore max_abs_err={div_err:.3e} exceeded 1e-4"
                )
                .into());
            }
            println!(
                "  Fused Qwen4 GDN snap_col=Some(0) + batched D2D restore: PASS (max_abs_err={div_err:.3e})"
            );
        }

        // 4. Verify dense and sparse QSA GQA (non-zero first selected position, F32/F16/Q8_0),
        //    single columns and a mixed dense/sparse K-column step, plus the GPU QSA Indexer
        //    pooled-block scorer for one and several queries against the host reference.
        {
            let sp_spec = AttentionSpec::new(4, 2, 64, true)?;
            let sp_q_dim = 4 * 64;
            let sp_kv_dim = 2 * 64;
            let sp_max_seq = 24usize;
            struct ColInputs {
                q: Vec<f32>,
                g: Vec<f32>,
                k: Vec<f32>,
                v: Vec<f32>,
            }
            let make_col = |pos: usize| -> ColInputs {
                let q: Vec<f32> = (0..sp_q_dim)
                    .map(|i| (((pos * 13 + i * 5) as f32) * 0.033).sin() * 0.5)
                    .collect();
                let g: Vec<f32> = (0..sp_q_dim)
                    .map(|i| (((pos * 7 + i * 3) as f32) * 0.027).cos() * 0.7)
                    .collect();
                let k_v: Vec<f32> = (0..sp_kv_dim)
                    .map(|i| (((pos * 11 + i * 7) as f32) * 0.041).sin() * 0.45)
                    .collect();
                let v_v: Vec<f32> = (0..sp_kv_dim)
                    .map(|i| (((pos * 17 + i * 2) as f32) * 0.023).cos() * 0.4)
                    .collect();
                ColInputs {
                    q,
                    g,
                    k: k_v,
                    v: v_v,
                }
            };
            for prec in [KvPrecision::F32, KvPrecision::F16, KvPrecision::Q8_0] {
                let gpu_kv = gpu.alloc_kv_layer_sparse(sp_spec, sp_max_seq, prec, 8)?;
                let mut host_kv = LayerKvBuffer::new(sp_spec, sp_max_seq, prec)?;
                let mut host_scores = vec![0.0_f32; 24];
                let mut host_out = vec![0.0_f32; sp_q_dim];
                let mut gpu_out = vec![0.0_f32; sp_q_dim];
                let mut max_sp_err = 0.0_f32;
                for pos in 0..16usize {
                    let ColInputs {
                        q,
                        g,
                        k: k_v,
                        v: v_v,
                    } = make_col(pos);
                    host_kv.append_token(&k_v, &v_v)?;
                    let (sel_usize, sel_u32): (Vec<usize>, Option<Vec<u32>>) = if pos < 7 {
                        ((0..=pos).collect(), None)
                    } else {
                        // Start at pos 2 (non-zero!) to verify `i == 0` softmax init.
                        let s = vec![2usize, 4, pos - 2, pos - 1, pos];
                        let su: Vec<u32> = s.iter().map(|&p| p as u32).collect();
                        (s, Some(su))
                    };
                    fwe_core::attention::sparse_gqa_decode_step(
                        sp_spec,
                        &q,
                        Some(&g),
                        host_kv.as_view()?,
                        &sel_usize,
                        &mut host_scores,
                        &mut host_out,
                    )?;
                    let column = AttentionColumn {
                        q_normed: &q,
                        gate: Some(&g),
                        k_normed: &k_v,
                        v: &v_v,
                        selected_positions: sel_u32.as_deref(),
                    };
                    gpu.kv_append_and_gqa_columns(gpu_kv, &[column], &mut gpu_out)?;
                    for (&a, &b) in host_out.iter().zip(gpu_out.iter()) {
                        max_sp_err = max_sp_err.max((a - b).abs());
                    }
                }
                // Three columns in one step: dense, sparse, dense; each sees the cache through
                // its own position.
                let cols: Vec<ColInputs> = (16..19).map(make_col).collect();
                let sel_mid: Vec<u32> = vec![0, 3, 9, 15, 17];
                let columns: Vec<AttentionColumn<'_>> = cols
                    .iter()
                    .enumerate()
                    .map(|(c, col)| AttentionColumn {
                        q_normed: &col.q,
                        gate: Some(&col.g),
                        k_normed: &col.k,
                        v: &col.v,
                        selected_positions: (c == 1).then_some(sel_mid.as_slice()),
                    })
                    .collect();
                let mut gpu_batch = vec![0.0_f32; 3 * sp_q_dim];
                gpu.kv_append_and_gqa_columns(gpu_kv, &columns, &mut gpu_batch)?;
                for col in &cols {
                    host_kv.append_token(&col.k, &col.v)?;
                }
                for (c, col) in cols.iter().enumerate() {
                    let sel_usize: Vec<usize> = if c == 1 {
                        sel_mid.iter().map(|&p| p as usize).collect()
                    } else {
                        (0..=16 + c).collect()
                    };
                    fwe_core::attention::sparse_gqa_decode_step(
                        sp_spec,
                        &col.q,
                        Some(&col.g),
                        host_kv.as_view()?,
                        &sel_usize,
                        &mut host_scores,
                        &mut host_out,
                    )?;
                    for (&a, &b) in host_out
                        .iter()
                        .zip(gpu_batch[c * sp_q_dim..(c + 1) * sp_q_dim].iter())
                    {
                        max_sp_err = max_sp_err.max((a - b).abs());
                    }
                }
                if gpu.kv_layer_seq_len(gpu_kv)? != 19 {
                    return Err("CUDA KV layer seq_len did not advance by the column count".into());
                }
                for bad_sel in [&[2u32, 2][..], &[5u32, 3][..]] {
                    let bad_col = AttentionColumn {
                        q_normed: &cols[0].q,
                        gate: Some(&cols[0].g),
                        k_normed: &cols[0].k,
                        v: &cols[0].v,
                        selected_positions: Some(bad_sel),
                    };
                    if gpu
                        .kv_append_and_gqa_columns(gpu_kv, &[bad_col], &mut gpu_out)
                        .is_ok()
                    {
                        return Err(
                            "CUDA sparse QSA GQA accepted non-increasing selected_positions".into(),
                        );
                    }
                    if gpu.kv_layer_seq_len(gpu_kv)? != 19 {
                        return Err(
                            "CUDA KV layer seq_len advanced on rejected selected_positions".into(),
                        );
                    }
                }
                if max_sp_err > 1e-5 {
                    return Err(format!(
                        "CUDA sparse QSA GQA {prec:?} max_abs_err={max_sp_err:.3e} exceeded 1e-5"
                    )
                    .into());
                }
                println!(
                    "  Dense + sparse QSA GQA {prec:?} (single and 3-column steps): PASS (max_abs_err={max_sp_err:.3e})"
                );
            }

            let idx_heads = 4usize;
            let idx_hd = 64usize;
            let max_blocks = 32usize;
            let gpu_idx = gpu.alloc_qsa_indexer_layer(max_blocks, idx_heads, idx_hd)?;
            let pooled_k: Vec<f32> = (0..max_blocks * idx_hd)
                .map(|i| (((i * 19 + 5) as f32) * 0.029).sin() * 0.6)
                .collect();
            // Two indexer queries scored in one call.
            let q_idx: Vec<f32> = (0..2 * idx_heads * idx_hd)
                .map(|i| (((i * 11 + 3) as f32) * 0.037).cos() * 0.5)
                .collect();
            let mut gpu_scores = vec![0.0_f32; 2 * max_blocks];
            // Score first 12 blocks, then 25 blocks (incremental sync), then truncate to 10 & rescore.
            for g_vis in [12usize, 25, 10] {
                if g_vis == 10 {
                    gpu.qsa_indexer_truncate(gpu_idx, 10)?;
                }
                gpu.qsa_indexer_score_columns(
                    gpu_idx,
                    &pooled_k,
                    g_vis,
                    2,
                    &q_idx,
                    &mut gpu_scores,
                )?;
                let scale = 1.0_f32 / (idx_hd as f32).sqrt();
                let mut max_idx_err = 0.0_f32;
                for c in 0..2 {
                    for g in 0..g_vis {
                        let kv = &pooled_k[g * idx_hd..(g + 1) * idx_hd];
                        let mut sum = 0.0_f32;
                        for ih in 0..idx_heads {
                            let qv = &q_idx
                                [(c * idx_heads + ih) * idx_hd..(c * idx_heads + ih + 1) * idx_hd];
                            let dot: f32 = qv.iter().zip(kv.iter()).map(|(&a, &b)| a * b).sum();
                            if dot > 0.0 {
                                sum += dot;
                            }
                        }
                        let expected = sum * scale;
                        max_idx_err = max_idx_err.max((expected - gpu_scores[c * g_vis + g]).abs());
                    }
                }
                if max_idx_err > 1e-5 {
                    return Err(format!(
                        "CUDA QSA indexer g_vis={g_vis} max_abs_err={max_idx_err:.3e} exceeded 1e-5"
                    )
                    .into());
                }
            }
            println!("  QSA Indexer GPU scorer (two queries, incremental sync + truncate): PASS");
        }

        // 5. Verify fused Qwen4 Shared Expert + fused Qwen4 HC Mix (Merged & Separate, K=1/3/10).
        {
            use fwe_backend_cuda::{CudaHcDownInjectHandles, CudaSharedExpertHandles};
            let h_sh = 32usize;
            let ff_sh = 32usize;
            let (gi_raw, gi_dense) = make_q8(1, h_sh, 10);
            let (g_raw, g_dense) = make_q8(ff_sh, h_sh, 11);
            let (u_raw, u_dense) = make_q8(ff_sh, h_sh, 12);
            let (d_raw, d_dense) = make_q8(h_sh, ff_sh, 13);
            let sh_handles = CudaSharedExpertHandles {
                gate_inp: gpu.upload_matrix(QuantType::Q8_0, &gi_raw, h_sh, 1)?,
                gate: gpu.upload_matrix(QuantType::Q8_0, &g_raw, h_sh, ff_sh)?,
                up: gpu.upload_matrix(QuantType::Q8_0, &u_raw, h_sh, ff_sh)?,
                down: gpu.upload_matrix(QuantType::Q8_0, &d_raw, ff_sh, h_sh)?,
            };
            let mut max_sh_err = 0.0_f32;
            for k in [1usize, 3, 10] {
                let x: Vec<f32> = (0..k * h_sh)
                    .map(|i| (((k * 41 + i * 7) as f32) * 0.031).sin() * 0.45)
                    .collect();
                let base_io: Vec<f32> = (0..k * h_sh).map(|i| 0.1 * ((i % 7) as f32)).collect();
                let mut gpu_io = base_io.clone();
                gpu.execute_qwen4_shared_expert_fused(
                    sh_handles,
                    ColumnBatch::new(k)?,
                    &x,
                    &mut gpu_io,
                )?;
                for c in 0..k {
                    let xc = &x[c * h_sh..(c + 1) * h_sh];
                    let gi_s: f32 = (0..h_sh).map(|j| gi_dense[j] * xc[j]).sum();
                    let sig = fwe_core::ops::sigmoid(gi_s);
                    let mut hid = vec![0.0_f32; ff_sh];
                    for r in 0..ff_sh {
                        let gv: f32 = (0..h_sh).map(|j| g_dense[r * h_sh + j] * xc[j]).sum();
                        let uv: f32 = (0..h_sh).map(|j| u_dense[r * h_sh + j] * xc[j]).sum();
                        hid[r] = fwe_core::ops::silu(gv) * uv;
                    }
                    for r in 0..h_sh {
                        let dv: f32 = (0..ff_sh).map(|j| d_dense[r * ff_sh + j] * hid[j]).sum();
                        let expected = base_io[c * h_sh + r] + sig * dv;
                        max_sh_err = max_sh_err.max((expected - gpu_io[c * h_sh + r]).abs());
                    }
                }
            }
            if max_sh_err > 1e-4 {
                return Err(format!(
                    "CUDA fused Qwen4 shared expert max_abs_err={max_sh_err:.3e} exceeded 1e-4"
                )
                .into());
            }
            println!("  Fused Qwen4 Shared Expert (K=1/3/10): PASS (max_abs_err={max_sh_err:.3e})");

            let hc_dim = 64usize;
            let lr = 32usize;
            let hc = 4usize;
            let hc_h = hc_dim / hc;
            let (di_raw, di_dense) = make_q8(lr + hc, hc_dim, 20);
            let (d_sep_raw, d_sep_dense) = make_q8(lr, hc_dim, 21);
            let (i_sep_raw, i_sep_dense) = make_q8(hc, hc_dim, 22);
            let (up_raw, up_dense) = make_q8(hc_dim, lr, 23);
            let di_m_h = gpu.upload_matrix(QuantType::Q8_0, &di_raw, hc_dim, lr + hc)?;
            let d_s_h = gpu.upload_matrix(QuantType::Q8_0, &d_sep_raw, hc_dim, lr)?;
            let i_s_h = gpu.upload_matrix(QuantType::Q8_0, &i_sep_raw, hc_dim, hc)?;
            let up_h = gpu.upload_matrix(QuantType::Q8_0, &up_raw, lr, hc_dim)?;
            let norm_w: Vec<f32> = (0..hc_dim)
                .map(|i| 1.0 + 0.05 * ((i as f32) * 0.13).sin())
                .collect();
            let hc_eps = 1e-6_f32;
            let mut max_hc_err = 0.0_f32;
            for convention in [
                fwe_core::ops::RmsNormConvention::Effective,
                fwe_core::ops::RmsNormConvention::ZeroCentered,
            ] {
                for merged in [true, false] {
                    let di_h = if merged {
                        CudaHcDownInjectHandles::Merged(di_m_h)
                    } else {
                        CudaHcDownInjectHandles::Separate {
                            down: d_s_h,
                            inject: i_s_h,
                        }
                    };
                    for k in [1usize, 3, 10] {
                        let x: Vec<f32> = (0..k * hc_dim)
                            .map(|i| (((k * 29 + i * 5) as f32) * 0.029).cos() * 0.5)
                            .collect();
                        let mut gpu_mixed = vec![0.0_f32; k * hc_h];
                        let mut gpu_alpha = vec![0.0_f32; k * hc];
                        gpu.execute_qwen4_hc_mix_fused(
                            di_h,
                            up_h,
                            hc,
                            ColumnBatch::new(k)?,
                            &x,
                            &norm_w,
                            hc_eps,
                            convention,
                            &mut gpu_mixed,
                            &mut gpu_alpha,
                        )?;
                        let inv_hc = 1.0_f32 / (hc as f32);
                        let mut normed_col = vec![0.0_f32; hc_dim];
                        for c in 0..k {
                            fwe_core::ops::grouped_rms_norm_with_convention(
                                &x[c * hc_dim..(c + 1) * hc_dim],
                                hc,
                                &norm_w,
                                convention,
                                hc_eps,
                                &mut normed_col,
                            )?;
                            let xc = normed_col.as_slice();
                            let mut down = vec![0.0_f32; lr];
                            for r in 0..lr {
                                let v: f32 = if merged {
                                    (0..hc_dim).map(|j| di_dense[r * hc_dim + j] * xc[j]).sum()
                                } else {
                                    (0..hc_dim)
                                        .map(|j| d_sep_dense[r * hc_dim + j] * xc[j])
                                        .sum()
                                };
                                down[r] = fwe_core::ops::silu(v * inv_hc);
                            }
                            let mut inj = vec![0.0_f32; hc];
                            for r in 0..hc {
                                inj[r] = if merged {
                                    (0..hc_dim)
                                        .map(|j| di_dense[(lr + r) * hc_dim + j] * xc[j])
                                        .sum()
                                } else {
                                    (0..hc_dim)
                                        .map(|j| i_sep_dense[r * hc_dim + j] * xc[j])
                                        .sum()
                                };
                            }
                            let mut up_ref = vec![0.0_f32; hc_dim];
                            for r in 0..hc_dim {
                                up_ref[r] = (0..lr).map(|j| up_dense[r * lr + j] * down[j]).sum();
                            }
                            let mut mixed_ref = vec![0.0_f32; hc_h];
                            let mut alpha_ref = vec![0.0_f32; hc];
                            fwe_core::qwen4::hc_apply_gates_and_mean(
                                xc,
                                &up_ref,
                                hc,
                                &mut mixed_ref,
                            )?;
                            fwe_core::qwen4::hc_compute_inject_alpha(&inj, hc, &mut alpha_ref)?;
                            for r in 0..hc_h {
                                max_hc_err =
                                    max_hc_err.max((mixed_ref[r] - gpu_mixed[c * hc_h + r]).abs());
                            }
                            for r in 0..hc {
                                max_hc_err =
                                    max_hc_err.max((alpha_ref[r] - gpu_alpha[c * hc + r]).abs());
                            }
                        }
                    }
                }
            }
            if max_hc_err > 1e-4 {
                return Err(format!(
                    "CUDA fused Qwen4 HC mix+gates+alpha max_abs_err={max_hc_err:.3e} exceeded 1e-4"
                )
                .into());
            }
            println!(
                "  Fused Qwen4 HC Mix+Gates+Alpha (Merged+Separate, Effective+ZeroCentered, K=1/3/10): PASS (max_abs_err={max_hc_err:.3e})"
            );
        }
    }

    println!(
        "All GPU-resident KV + GDN state kernels verified (VRAM used: {:.2} MiB).",
        gpu.vram_allocated_bytes() as f64 / (1024.0 * 1024.0)
    );
    Ok(())
}

fn cmd_verify_fpga(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let mut dev_prefix = "/dev/xdma0".to_owned();
    let mut rows: usize = 128;
    let mut cols: usize = 5120;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--dev" => {
                i += 1;
                dev_prefix = args.get(i).ok_or("missing value for `--dev`")?.clone();
            }
            "--rows" => {
                i += 1;
                rows = args.get(i).ok_or("missing value for `--rows`")?.parse()?;
            }
            "--cols" => {
                i += 1;
                cols = args.get(i).ok_or("missing value for `--cols`")?.parse()?;
            }
            other => {
                return Err(format!(
                    "unknown flag `{other}` (usage: fwe verify-fpga [--dev /dev/xdma0] [--rows N] [--cols N])"
                )
                .into());
            }
        }
        i += 1;
    }

    if rows < 8 || !rows.is_multiple_of(8) {
        return Err(
            "--rows must be a multiple of 8 (at least 8) so half-split rows stay 4-aligned".into(),
        );
    }
    let shape = MatrixShape::new(rows, cols)?;
    let sb = shape.super_blocks_per_row();

    let profile = FpgaBoardProfile::kintex_ku5p(false)?;
    let mut fpga = FpgaBackend::open_xdma(&dev_prefix, profile, rows)?;
    println!(
        "Opened FPGA `{}` via {} (poll_mode={:?}, weight_region={:.1} MiB)",
        fpga.profile().capabilities().name(),
        dev_prefix,
        fpga.poll_mode(),
        fpga.profile().weight_region_bytes() as f64 / (1024.0 * 1024.0)
    );

    const SCALE_CASES: [u16; 4] = [0x3800, 0xbc00, 0x0040, 0x3400];
    let mut all_weights = Vec::with_capacity(rows * sb);
    for r in 0..rows {
        let d_f16 = SCALE_CASES[r % SCALE_CASES.len()];
        for b in 0..sb {
            let mut qs = [0u8; 128];
            for (idx, byte) in qs.iter_mut().enumerate() {
                let lo = ((r * 7 + b * 11 + idx * 3) & 0x0f) as u8;
                let hi = ((r * 13 + b * 5 + idx * 9 + 1) & 0x0f) as u8;
                *byte = lo | (hi << 4);
            }
            all_weights.push(Iq4XsBlock::from_parts(
                d_f16,
                ((r * 257 + b * 19) & 0xffff) as u16,
                [
                    (r as u8).wrapping_mul(5),
                    (b as u8).wrapping_mul(11),
                    ((r + b) as u8).wrapping_mul(3),
                    ((r ^ b) as u8).wrapping_add(0x21),
                ],
                qs,
            ));
        }
    }

    const MAX_VERIFY_COLUMNS: usize = 8;
    let k3 = ColumnBatch::new(3)?;
    let mut acts = Vec::with_capacity(MAX_VERIFY_COLUMNS * sb);
    for c in 0..MAX_VERIFY_COLUMNS {
        for b in 0..sb {
            let mut raw = [0.0_f32; QK_K];
            for (idx, v) in raw.iter_mut().enumerate() {
                *v = (((idx + c * 29 + b * 17) as f32) - 120.0) * 0.015;
            }
            acts.push(Q8KBlock::quantize(&raw)?);
        }
    }
    let mut expected = vec![0.0_f32; MAX_VERIFY_COLUMNS * rows];
    for c in 0..MAX_VERIFY_COLUMNS {
        let a_col = &acts[c * sb..(c + 1) * sb];
        for r in 0..rows {
            let w_row = &all_weights[r * sb..(r + 1) * sb];
            expected[c * rows + r] = fwe_core::quant::vec_dot_iq4_xs_q8_k(w_row, a_col)?;
        }
    }
    let job_columns = fpga.job_columns();
    println!("  Engine K_MAX (columns per job): {job_columns}");

    let check = |k: usize, out: &[f32], what: &str| -> Result<(), String> {
        for c in 0..k {
            for r in 0..rows {
                let e = expected[c * rows + r];
                let a = out[c * rows + r];
                if e.to_bits() != a.to_bits() {
                    return Err(format!(
                        "FPGA {what} bit mismatch at col={c}, row={r}: expected 0x{:08x} ({e}), got 0x{:08x} ({a})",
                        e.to_bits(),
                        a.to_bits()
                    ));
                }
            }
        }
        Ok(())
    };

    // 1. Direct upload; K=1 cold then cached (activation region reuse), then every K from 2 up
    //    to 8 columns: up to K_MAX columns run as one job, wider batches as ceil(k / K_MAX) jobs.
    let full_slice = fpga.upload_iq4_xs_slice(&all_weights, sb, rows)?;
    let mut out = vec![0.0_f32; MAX_VERIFY_COLUMNS * rows];
    let st_cold = fpga.execute_uploaded_slice(
        full_slice,
        &acts[..sb],
        ColumnBatch::new(1)?,
        &mut out[..rows],
    )?;
    check(1, &out, "K=1 cold")?;
    if st_cold.act_loads != 1 || st_cold.jobs != 1 {
        return Err(format!(
            "expected 1 job with 1 activation load on cold K=1, got {} jobs, {} loads",
            st_cold.jobs, st_cold.act_loads
        )
        .into());
    }
    let st_cached = fpga.execute_uploaded_slice(
        full_slice,
        &acts[..sb],
        ColumnBatch::new(1)?,
        &mut out[..rows],
    )?;
    check(1, &out, "K=1 cached")?;
    if st_cached.act_loads != 0 {
        return Err(format!(
            "expected 0 activation loads on cached K=1, got {}",
            st_cached.act_loads
        )
        .into());
    }
    let eng_ns = st_cold.engine_time_ns();
    let eff_gbps = if eng_ns > 0.0 {
        (full_slice.byte_len() as f64) / eng_ns
    } else {
        0.0
    };
    println!(
        "    K=1 cold: {} cycles ({:.1} us, {:.2} GB/s), cached act_loads={}",
        st_cold.cycles,
        eng_ns / 1000.0,
        eff_gbps,
        st_cached.act_loads
    );
    for k in 2..=MAX_VERIFY_COLUMNS {
        let cols = ColumnBatch::new(k)?;
        out.fill(f32::NAN);
        let st =
            fpga.execute_uploaded_slice(full_slice, &acts[..k * sb], cols, &mut out[..k * rows])?;
        check(k, &out, &format!("K={k}"))?;
        let want_jobs = k.div_ceil(job_columns) as u64;
        if st.jobs != want_jobs || st.rows_written != (k * rows) as u64 {
            return Err(format!(
                "K={k}: expected {want_jobs} jobs writing {} results, got {} jobs, {} results",
                k * rows,
                st.jobs,
                st.rows_written
            )
            .into());
        }
        // Same columns again: the region is still resident only when the batch was one job.
        let st_again =
            fpga.execute_uploaded_slice(full_slice, &acts[..k * sb], cols, &mut out[..k * rows])?;
        check(k, &out, &format!("K={k} repeat"))?;
        // A multi-job batch leaves only its last chunk resident, so a repeat reloads every
        // chunk (the first differs from the last; the rest differ from their predecessor).
        let want_loads = if k <= job_columns { 0 } else { want_jobs };
        if st_again.act_loads != want_loads {
            return Err(format!(
                "K={k} repeat: expected {want_loads} activation loads over {want_jobs} job(s), got {}",
                st_again.act_loads
            )
            .into());
        }
        println!(
            "    K={k}: {} job(s), {} cycles ({:.1} us engine), repeat act_loads={}",
            st.jobs,
            st.cycles,
            st.engine_time_ns() / 1000.0,
            st_again.act_loads
        );
    }
    // A narrower batch after a wider one must reload (the resident region holds other columns).
    let st_back = fpga.execute_uploaded_slice(
        full_slice,
        &acts[..sb],
        ColumnBatch::new(1)?,
        &mut out[..rows],
    )?;
    check(1, &out, "K=1 after wider jobs")?;
    if st_back.act_loads != 1 {
        return Err(format!(
            "expected a reload for K=1 after wider jobs, got {} loads",
            st_back.act_loads
        )
        .into());
    }
    println!(
        "  Direct {rows}x{cols} IQ4_XS: PASS bit-exact (K=1 cold/cached, K=2..{MAX_VERIFY_COLUMNS} in jobs of up to {job_columns} columns)"
    );
    // 2. Live heterogeneous CPU + FPGA overlapped split via SplitMatMulScheduler.
    let fpga_n = rows / 2;
    let fpga_rows = RowRange::new(0, fpga_n, rows)?;
    let cpu_rows = RowRange::new(fpga_n, rows, rows)?;
    let fpga_w = &all_weights[..fpga_n * sb];
    let cpu_w = &all_weights[fpga_n * sb..];
    let split_slice = fpga.upload_iq4_xs_slice(fpga_w, sb, fpga_n)?;
    fpga.bind_uploaded_slice(split_slice)?;

    let mut cpu = CpuBackend::host_ddr5_profile(rows)?;
    let mut arena = DecodeArena::new_boxed(&ModelConfig::qwen3_8_27b()?);
    let mut split_out = vec![0.0_f32; k3.get() * rows];
    SplitMatMulScheduler::execute_split(
        &mut cpu,
        &mut fpga,
        &mut arena,
        shape,
        fpga_rows,
        cpu_rows,
        k3,
        fpga_w,
        cpu_w,
        &acts[..k3.get() * sb],
        &mut split_out,
    )?;
    for (idx, (&expected, &actual)) in expected[..k3.get() * rows]
        .iter()
        .zip(split_out.iter())
        .enumerate()
    {
        if expected.to_bits() != actual.to_bits() {
            return Err(format!(
                "Live CPU+FPGA split mismatch at idx={idx}: expected 0x{:08x}, got 0x{:08x}",
                expected.to_bits(),
                actual.to_bits()
            )
            .into());
        }
    }
    println!(
        "  Live CPU+FPGA SplitMatMulScheduler ({fpga_n} FPGA + {} CPU rows, K=3): PASS bit-exact",
        rows - fpga_n
    );

    // 3. Close `FpgaBackend`'s async XDMA worker before opening `UramBarEngine` (never open
    //    `/dev/xdma0_*` twice concurrently!), then verify `BAR4` Dual-Port UltraRAM and — when an
    //    `M9` `100G` QSFP28 remote peer card is linked — concurrent 2-card DDR4 + zero-MIG `100G`
    //    UltraRAM forwarding bit-exactness across all `MAX_VERIFY_COLUMNS` activation columns.
    drop(fpga);
    {
        let bdf = fwe_backend_fpga::resolve_xdma_pci_bdf(&dev_prefix)?;
        match fwe_backend_fpga::UramBarEngine::open(&dev_prefix, &bdf) {
            Err(
                fwe_backend_fpga::UramBarError::MissingUramCapability { .. }
                | fwe_backend_fpga::UramBarError::InvalidBar4Resource(_),
            ) => {
                println!(
                    "  BAR4 UltraRAM / 100G Pool: skipped (bitstream on {bdf} has no 2 MiB BAR4 UltraRAM)"
                );
            }
            Err(err) => return Err(err.into()),
            Ok(mut uram_eng) => {
                let rem_n = rows - fpga_n;
                let loc_ddr_slice = uram_eng
                    .try_upload_ddr4_slice(fpga_w, sb, fpga_n)?
                    .ok_or("local Card #0 DDR4 slice upload returned None")?;
                let mut loc_out = vec![0.0_f32; fpga_n];

                if uram_eng.has_remote_peer() {
                    let rem_ddr_slice = uram_eng
                        .try_upload_remote_ddr4_slice(cpu_w, sb, rem_n)?
                        .ok_or("remote 100G Card #1 DDR4 slice upload returned None")?;
                    let mut rem_out = vec![0.0_f32; rem_n];

                    for c in 0..MAX_VERIFY_COLUMNS {
                        let a_col = &acts[c * sb..(c + 1) * sb];
                        loc_out.fill(f32::NAN);
                        rem_out.fill(f32::NAN);
                        uram_eng.execute_dual_k1_slices(
                            &[loc_ddr_slice],
                            a_col,
                            &[rem_ddr_slice],
                            a_col,
                            sb,
                            false,
                            &mut loc_out,
                            &mut rem_out,
                        )?;
                        for r in 0..fpga_n {
                            let e = expected[c * rows + r];
                            let a = loc_out[r];
                            if e.to_bits() != a.to_bits() {
                                return Err(format!(
                                    "Dual-FPGA 100G Local DDR4 mismatch at col={c}, row={r}: expected 0x{:08x}, got 0x{:08x}",
                                    e.to_bits(),
                                    a.to_bits()
                                )
                                .into());
                            }
                        }
                        for r in 0..rem_n {
                            let e = expected[c * rows + fpga_n + r];
                            let a = rem_out[r];
                            if e.to_bits() != a.to_bits() {
                                return Err(format!(
                                    "Dual-FPGA 100G Remote DDR4 mismatch at col={c}, row={}: expected 0x{:08x}, got 0x{:08x}",
                                    fpga_n + r,
                                    e.to_bits(),
                                    a.to_bits()
                                )
                                .into());
                            }
                        }
                    }

                    // Also verify zero-MIG BAR4 UltraRAM -> 100G fiber -> Remote UltraRAM forward
                    // and concurrent UltraRAM execution when the slice fits in `URAM_STREAM_WEIGHT_BYTES`.
                    let uram_burst_len = fwe_backend_fpga::burst_weight_byte_len(sb, fpga_n)?;
                    if uram_burst_len <= fwe_backend_fpga::URAM_STREAM_WEIGHT_BYTES {
                        let mut burst_bytes = vec![0u8; uram_burst_len];
                        fwe_backend_fpga::repack_iq4_xs_burst_4row(
                            fpga_w,
                            sb,
                            fpga_n,
                            &mut burst_bytes,
                        )?;
                        uram_eng.write_bar4_fenced(0, &burst_bytes)?;
                        uram_eng.forward_bar4_uram_to_remote(uram_burst_len)?;
                        let loc_uram_slice =
                            fwe_backend_fpga::EngineWeightSlice::in_uram(0, fpga_n, sb)?;
                        let rem_uram_slice =
                            fwe_backend_fpga::EngineWeightSlice::in_remote_uram(0, fpga_n, sb)?;
                        let mut rem_uram_out = vec![0.0_f32; fpga_n];
                        for c in 0..MAX_VERIFY_COLUMNS {
                            let a_col = &acts[c * sb..(c + 1) * sb];
                            loc_out.fill(f32::NAN);
                            rem_uram_out.fill(f32::NAN);
                            uram_eng.execute_dual_k1_slices(
                                &[loc_uram_slice],
                                a_col,
                                &[rem_uram_slice],
                                a_col,
                                sb,
                                false,
                                &mut loc_out,
                                &mut rem_uram_out,
                            )?;
                            for r in 0..fpga_n {
                                let e = expected[c * rows + r];
                                if loc_out[r].to_bits() != e.to_bits()
                                    || rem_uram_out[r].to_bits() != e.to_bits()
                                {
                                    return Err(format!(
                                        "Dual-FPGA 100G UltraRAM forward mismatch at col={c}, row={r}: expected 0x{:08x}, loc=0x{:08x}, rem=0x{:08x}",
                                        e.to_bits(),
                                        loc_out[r].to_bits(),
                                        rem_uram_out[r].to_bits()
                                    )
                                    .into());
                                }
                            }
                        }
                    }

                    let st = uram_eng.stats();
                    let qsfp = uram_eng.qsfp_link_status();
                    println!(
                        "  Live BAR4 UltraRAM + 100G Dual-FPGA Pool (2 cards on {bdf}, wc={}, qsfp={qsfp:x?}, loc_batches={}, rem_batches={}, rem_retries={}): PASS bit-exact",
                        uram_eng.bar4_write_combining(),
                        st.batches,
                        st.remote_batches,
                        st.remote_retries,
                    );
                } else {
                    for c in 0..MAX_VERIFY_COLUMNS {
                        let a_col = &acts[c * sb..(c + 1) * sb];
                        loc_out.fill(f32::NAN);
                        uram_eng.execute_k1_slices(
                            &[loc_ddr_slice],
                            a_col,
                            sb,
                            false,
                            &mut loc_out,
                        )?;
                        for r in 0..fpga_n {
                            let e = expected[c * rows + r];
                            let a = loc_out[r];
                            if e.to_bits() != a.to_bits() {
                                return Err(format!(
                                    "BAR4 UltraRAM queue mismatch at col={c}, row={r}: expected 0x{:08x}, got 0x{:08x}",
                                    e.to_bits(),
                                    a.to_bits()
                                )
                                .into());
                            }
                        }
                    }
                    let st = uram_eng.stats();
                    println!(
                        "  Live BAR4 UltraRAM Queue (1 card on {bdf}, wc={}, batches={}): PASS bit-exact",
                        uram_eng.bar4_write_combining(),
                        st.batches,
                    );
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use fwe_core::config::{
        AttentionSpec, LayerIndex, LayerKind, LinearAttentionSpec, MtpSpec, RopeSpec,
    };
    use fwe_core::gdn::{GdnDecayConvention, GdnHeadMapping};
    use fwe_core::ops::RmsNormConvention;
    use fwe_runtime::model::{ModelError, ProjectionOp, Qwen35Weights};

    #[test]
    fn split_k3_heterogeneous_execution_is_bit_identical() -> Result<(), Box<dyn std::error::Error>>
    {
        verify_k3_split_bit_exact()
    }

    struct HybridIq4XsWeights {
        cfg: ModelConfig,
        cpu: CpuBackend,
        fpga: Option<FpgaBackend>,
        arena: Box<DecodeArena>,
        ffn_blocks: Vec<Iq4XsBlock>,
        unit_hidden: Vec<f32>,
        unit_head: Vec<f32>,
        unit_vhead: Vec<f32>,
        gdn_conv: Vec<f32>,
        gdn_a: Vec<f32>,
        gdn_dt: Vec<f32>,
    }

    impl HybridIq4XsWeights {
        fn new(
            cfg: ModelConfig,
            split_with_fpga: bool,
        ) -> Result<Self, Box<dyn std::error::Error>> {
            let hidden = cfg.hidden_size();
            let inter = cfg.intermediate_size();
            let sb = hidden / QK_K;
            let mut ffn_blocks = Vec::with_capacity(inter * sb);
            for r in 0..inter {
                for b in 0..sb {
                    let mut qs = [0u8; 128];
                    for (i, byte) in qs.iter_mut().enumerate() {
                        let lo = ((r * 7 + b * 11 + i * 3) & 0x0f) as u8;
                        let hi = ((r * 5 + b * 13 + i * 7 + 1) & 0x0f) as u8;
                        *byte = lo | (hi << 4);
                    }
                    ffn_blocks.push(Iq4XsBlock::from_parts(
                        0x2800,
                        0x55aa,
                        [0x12, 0x34, 0x56, 0x78],
                        qs,
                    ));
                }
            }
            let lin = cfg.linear_attention();
            let conv_dim = lin.num_key_heads() * lin.key_head_dim() * 2
                + lin.num_value_heads() * lin.value_head_dim();
            let mut gdn_conv = vec![0.0_f32; conv_dim * lin.conv_kernel_dim()];
            for ch in 0..conv_dim {
                gdn_conv[ch * lin.conv_kernel_dim() + (lin.conv_kernel_dim() - 1)] = 0.8;
            }
            let cpu = CpuBackend::host_ddr5_profile_with_threads(inter.max(hidden), 4)?;
            let fpga = if split_with_fpga {
                Some(FpgaBackend::new_simulated(
                    FpgaBoardProfile::kintex_ku5p(false)?,
                    inter.max(hidden),
                    fwe_backend_fpga::KCOLUMN_ENGINE_K_MAX,
                )?)
            } else {
                None
            };
            let arena = DecodeArena::new_boxed(&cfg);
            Ok(Self {
                unit_hidden: vec![1.0_f32; hidden],
                unit_head: vec![1.0_f32; cfg.attention().head_dim()],
                unit_vhead: vec![1.0_f32; lin.value_head_dim()],
                gdn_conv,
                gdn_a: vec![-0.4_f32; lin.num_value_heads()],
                gdn_dt: vec![0.05_f32; lin.num_value_heads()],
                cfg,
                cpu,
                fpga,
                arena,
                ffn_blocks,
            })
        }

        fn run_iq4xs_ffn(
            &mut self,
            columns: ColumnBatch,
            input: &[f32],
            output: &mut [f32],
        ) -> Result<(), ModelError> {
            let k = columns.get();
            let dim = self.cfg.hidden_size();
            let sb = dim / QK_K;
            let shape = MatrixShape::new(dim, dim).map_err(|_| ModelError::InternalInvariant)?;

            let q8_buf = &mut self.arena.activation_q8_mut()[..k * sb];
            for col in 0..k {
                for b in 0..sb {
                    let start = col * dim + b * QK_K;
                    q8_buf[col * sb + b] = Q8KBlock::quantize(&input[start..start + QK_K])
                        .map_err(|_| ModelError::WeightProvider("Q8_K quantization failed"))?;
                }
            }

            if let Some(fpga) = self.fpga.as_mut() {
                let fpga_rows =
                    RowRange::new(0, 64, dim).map_err(|_| ModelError::InternalInvariant)?;
                let cpu_rows =
                    RowRange::new(64, dim, dim).map_err(|_| ModelError::InternalInvariant)?;
                let fpga_w = &self.ffn_blocks[..fpga_rows.len() * sb];
                let cpu_w = &self.ffn_blocks[fpga_rows.len() * sb..];
                SplitMatMulScheduler::execute_split_from_arena(
                    &mut self.cpu,
                    fpga,
                    &mut self.arena,
                    shape,
                    fpga_rows,
                    cpu_rows,
                    columns,
                    fpga_w,
                    cpu_w,
                    output,
                )
                .map_err(|_| ModelError::WeightProvider("split FFN failed"))
            } else {
                let all_rows =
                    RowRange::new(0, dim, dim).map_err(|_| ModelError::InternalInvariant)?;
                let acts = &self.arena.activation_q8_mut()[..k * sb];
                let job = RowSliceJob {
                    shape,
                    rows: all_rows,
                    columns,
                    weight_blocks: &self.ffn_blocks,
                    activation_blocks: acts,
                };
                let pending = self
                    .cpu
                    .submit_row_slice(&job)
                    .map_err(|_| ModelError::WeightProvider("cpu submit failed"))?;
                self.cpu
                    .finish_row_slice(pending, output)
                    .map_err(|_| ModelError::WeightProvider("cpu finish failed"))
            }
        }
    }

    impl Qwen35Weights for HybridIq4XsWeights {
        fn has_accel_state(&self) -> bool {
            false
        }
        fn norm_convention(&self) -> RmsNormConvention {
            RmsNormConvention::Effective
        }
        fn gdn_decay_convention(&self) -> GdnDecayConvention {
            GdnDecayConvention::NegExpA
        }
        fn gdn_head_mapping(&self) -> GdnHeadMapping {
            GdnHeadMapping::Cyclic
        }
        fn embed_token(&mut self, token_id: u32, out: &mut [f32]) -> Result<(), ModelError> {
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = (((token_id as usize * 13 + i * 5) % 29) as f32 - 14.0) * 0.04;
            }
            Ok(())
        }
        fn project_linear(
            &mut self,
            op: ProjectionOp,
            columns: ColumnBatch,
            input: &[f32],
            output: &mut [f32],
        ) -> Result<(), ModelError> {
            match op {
                ProjectionOp::FfnGate(_) | ProjectionOp::FfnUp(_) | ProjectionOp::FfnDown(_) => {
                    self.run_iq4xs_ffn(columns, input, output)
                }
                _ => {
                    let k = columns.get();
                    let in_dim = input.len() / k;
                    let out_dim = output.len() / k;
                    for c in 0..k {
                        let x = &input[c * in_dim..(c + 1) * in_dim];
                        let y = &mut output[c * out_dim..(c + 1) * out_dim];
                        for (row, dst) in y.iter_mut().enumerate() {
                            let mut acc = 0.0_f32;
                            for (col, &xv) in x.iter().enumerate() {
                                let w = ((((row * 31 + col * 17) & 0x3f) as f32) - 32.0) * 0.001;
                                acc = w.mul_add(xv, acc);
                            }
                            *dst = acc;
                        }
                    }
                    Ok(())
                }
            }
        }
        fn attn_norm_weight(&self, _: LayerIndex) -> Result<&[f32], ModelError> {
            Ok(&self.unit_hidden)
        }
        fn post_attn_norm_weight(&self, _: LayerIndex) -> Result<&[f32], ModelError> {
            Ok(&self.unit_hidden)
        }
        fn q_norm_weight(&self, _: LayerIndex) -> Result<&[f32], ModelError> {
            Ok(&self.unit_head)
        }
        fn k_norm_weight(&self, _: LayerIndex) -> Result<&[f32], ModelError> {
            Ok(&self.unit_head)
        }
        fn gdn_conv_weight(&self, _: LayerIndex) -> Result<&[f32], ModelError> {
            Ok(&self.gdn_conv)
        }
        fn gdn_a_param(&self, _: LayerIndex) -> Result<&[f32], ModelError> {
            Ok(&self.gdn_a)
        }
        fn gdn_dt_bias(&self, _: LayerIndex) -> Result<&[f32], ModelError> {
            Ok(&self.gdn_dt)
        }
        fn gdn_norm_weight(&self, _: LayerIndex) -> Result<&[f32], ModelError> {
            Ok(&self.unit_vhead)
        }
        fn output_norm_weight(&self) -> Result<&[f32], ModelError> {
            Ok(&self.unit_hidden)
        }
        fn mtp_enorm_weight(&self) -> Result<&[f32], ModelError> {
            Ok(&self.unit_hidden)
        }
        fn mtp_hnorm_weight(&self) -> Result<&[f32], ModelError> {
            Ok(&self.unit_hidden)
        }
        fn mtp_attn_norm_weight(&self) -> Result<&[f32], ModelError> {
            Ok(&self.unit_hidden)
        }
        fn mtp_post_attn_norm_weight(&self) -> Result<&[f32], ModelError> {
            Ok(&self.unit_hidden)
        }
        fn mtp_q_norm_weight(&self) -> Result<&[f32], ModelError> {
            Ok(&self.unit_head)
        }
        fn mtp_k_norm_weight(&self) -> Result<&[f32], ModelError> {
            Ok(&self.unit_head)
        }
        fn mtp_shared_head_norm_weight(&self) -> Result<&[f32], ModelError> {
            Ok(&self.unit_hidden)
        }
    }

    #[test]
    fn hybrid_qwen35_forward_with_split_cpu_fpga_ffn_is_bit_identical_to_cpu_only()
    -> Result<(), Box<dyn std::error::Error>> {
        let attention = AttentionSpec::new(4, 2, 16, true)?;
        let linear = LinearAttentionSpec::new(4, 2, 8, 4, 8)?;
        let rope = RopeSpec::new(10_000.0, 8, 16, true, [2, 1, 1])?;
        let cfg = ModelConfig::new(
            256,
            256,
            32,
            128,
            1e-6,
            false,
            0,
            vec![
                LayerKind::LinearAttention,
                LayerKind::LinearAttention,
                LayerKind::LinearAttention,
                LayerKind::FullAttention,
            ],
            attention,
            linear,
            rope,
            MtpSpec::new(1, false),
        )?;

        let tokens = [1u32, 9, 21];
        let mut cpu_only_w = HybridIq4XsWeights::new(cfg.clone(), false)?;
        let mut split_w = HybridIq4XsWeights::new(cfg.clone(), true)?;

        let mut r_cpu = Qwen35Runner::new_boxed(cfg.clone(), 32, KvPrecision::F32)?;
        let mut r_split = Qwen35Runner::new_boxed(cfg, 32, KvPrecision::F32)?;

        let logits_cpu = r_cpu
            .forward_all_column_logits(&mut cpu_only_w, &tokens)?
            .to_vec();
        let logits_split = r_split
            .forward_all_column_logits(&mut split_w, &tokens)?
            .to_vec();

        assert_eq!(logits_cpu.len(), logits_split.len());
        for (i, (&a, &b)) in logits_cpu.iter().zip(logits_split.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "end-to-end CPU+FPGA logit mismatch at idx {i}: cpu={a} vs split={b}"
            );
        }
        let tok_cpu = argmax_token(&logits_cpu[2 * 32..3 * 32])?;
        let tok_split = argmax_token(&logits_split[2 * 32..3 * 32])?;
        assert_eq!(tok_cpu, tok_split);
        Ok(())
    }

    #[test]
    fn flush_utf8_stream_recovers_from_invalid_bytes_and_handles_split_multibyte()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut pending = Vec::new();
        let mut out = Vec::new();

        // Feed an invalid byte followed by valid ASCII and half of a 4-byte emoji (🌍 = F0 9F 8C 8D).
        pending.extend_from_slice(&[0xff, b'h', b'i', 0xf0, 0x9f]);
        flush_utf8_stream(&mut pending, &mut out, false)?;
        assert_eq!(std::str::from_utf8(&out)?, "\u{FFFD}hi");
        assert_eq!(pending, vec![0xf0, 0x9f]);

        // Feed remaining 2 bytes of the emoji.
        pending.extend_from_slice(&[0x8c, 0x8d]);
        flush_utf8_stream(&mut pending, &mut out, false)?;
        assert_eq!(std::str::from_utf8(&out)?, "\u{FFFD}hi🌍");
        assert!(pending.is_empty());

        // Trailing incomplete sequence at finish becomes U+FFFD.
        pending.extend_from_slice(&[0xe2, 0x82]);
        flush_utf8_stream(&mut pending, &mut out, true)?;
        assert_eq!(std::str::from_utf8(&out)?, "\u{FFFD}hi🌍\u{FFFD}");
        assert!(pending.is_empty());
        Ok(())
    }

    #[test]
    fn qwen35_fpga_summary_reports_all_faulted_runs_without_nan() {
        let idle = fwe_backend_fpga::XdmaJobStats::default();
        assert_eq!(format_qwen35_fpga_summary(idle, None, 0, 0), None);
        assert_eq!(
            format_qwen35_fpga_summary(idle, Some(4), 176, 352).as_deref(),
            Some(
                "FPGA: 0 jobs (K_MAX 4), 0 results, 0.00 GB/s avg DDR4, activation cache hits 0/0 (0.0%), tiled calls 176, faults 352"
            )
        );
    }

    #[test]
    fn cli_inspect_and_tokenize_commands_handle_glm5_fixtures()
    -> Result<(), Box<dyn std::error::Error>> {
        cmd_inspect_spec()?;

        let dir = tempfile::tempdir()?;
        let tiny_path = dir.path().join("tiny.gguf");
        std::fs::write(&tiny_path, fwe_glm5_fixture::tiny_glm5_gguf()?)?;
        let tiny_arg = tiny_path
            .to_str()
            .ok_or("non-utf8 tempdir path")?
            .to_owned();
        cmd_inspect_gguf(std::slice::from_ref(&tiny_arg))?;

        let tok_path = dir.path().join("glm4_tok.gguf");
        std::fs::write(&tok_path, fwe_glm5_fixture::glm4_tokenizer_gguf()?)?;
        let mut gguf = GgufFile::open(&tok_path)?;
        let tokenizer = BpeTokenizer::from_gguf(&mut gguf)?;

        let mut buf = Vec::new();
        write_tokenized_output(&tokenizer, "[gMASK]<sop>skipmerge", true, true, &mut buf)?;
        let ids_str = String::from_utf8(buf)?;
        let ids: Vec<u32> = serde_json::from_str(ids_str.trim())?;
        assert_eq!(ids.len(), 3);

        let mut buf_no_sp = Vec::new();
        write_tokenized_output(&tokenizer, "[gMASK]", false, true, &mut buf_no_sp)?;
        let ids_no_sp: Vec<u32> = serde_json::from_str(String::from_utf8(buf_no_sp)?.trim())?;
        assert!(ids_no_sp.len() > 1);

        // Reject mutually exclusive or missing input flags.
        let tok_arg = tok_path.to_str().ok_or("non-utf8 path")?.to_owned();
        assert!(cmd_tokenize(std::slice::from_ref(&tok_arg)).is_err());
        assert!(
            cmd_tokenize(&[
                tok_arg,
                "--prompt".into(),
                "a".into(),
                "--file".into(),
                "b".into(),
            ])
            .is_err()
        );
        Ok(())
    }
}
