//! Hardware-device conformance runners for the `GLM-5.3-Flash` `IeeeLane32` and `IeeeInt8Tile`
//! shared GPU kernel units.
//!
//! Each runner compiles its shared `.cu` unit with [`CompileOptions::ieee_lane32`] and the
//! caller-supplied vendor prelude (`CUDA_PRELUDE` or `HIP_PRELUDE`), launches the compiled kernels
//! on a live [`DeviceAllocator`] + [`Launch`] backend, and asserts zero differing IEEE-754 bits
//! (`to_bits()`) against the pure-Rust reference math in `fwe-core`.

use core::ffi::CStr;

use fwe_core::backend::{
    CompileOptions, DeviceAllocator, DeviceCodeCompiler, DevicePtr, FnHandle, HostBuffer, HostKind,
    KernelArg, Launch, StreamHandle,
};
use fwe_core::ggml_quant::{IQ2XS_GRID, IQ3XXS_GRID, write_block_scale_headers};
use fwe_core::glm5::{HC_MIX, HC_STREAMS};
use fwe_core::glm5_indexer::IndexerSpec;
use fwe_core::glm5_mla::MlaSpec;
use fwe_core::ieee_glm5_ops::{
    ieee_gemv_f32_scaled, ieee_hc_coefficients, ieee_hc_collapse, ieee_hc_combine, ieee_hc_embed,
    ieee_hc_mean, ieee_l2_norm, ieee_layer_norm, ieee_moe_accumulate, ieee_rms_norm_unweighted,
    ieee_rms_norm_weighted, ieee_route_top_k, ieee_sigmoid_slice, ieee_silu_slice, ieee_softmax,
    ieee_swiglu_clamp,
};
use fwe_core::ieee_int8_tile::{
    MoeActivationMode, MoeWeightLayout, mat_mul_q8_1_ieee_int8_tile, moe_gemv_q8_1_ieee_lane32,
};
use fwe_core::ieee_kda::{IeeeKdaArena, IeeeKdaLayerParams, IeeeKdaProjectedInputs, IeeeKdaSpec};
use fwe_core::ieee_lane32::{IeeeDotWeight, ieee_rsqrt_f32, q8_1_row_bytes, quantize_q8_1_row};
use fwe_core::ieee_mla_indexer::{
    DsaColumnSlot, INDEXER_OPEN_ROW_FACTOR, IeeeDsaSlotCache, KPOOL_SIZE, ieee_indexer_k_norm,
    ieee_indexer_score_pools, ieee_indexer_topk_select, ieee_mla_attend, ieee_mla_kq_scale,
    ieee_mla_rms_norm_mul, visible_kpools,
};
use fwe_core::kda::{GateForm, KDA_CONV_KERNEL};
use fwe_core::splitmix64::SplitMix64;

use crate::{GLM_KDA_UNIT, GLM_MLA_INDEXER_UNIT, GLM_MOE_TILE_UNIT, GLM_SMALL_UNIT};

fn alloc_bytes<B: DeviceAllocator>(
    backend: &mut B,
    host_kind: HostKind,
    pool: &mut Vec<HostBuffer>,
    bytes: &[u8],
) -> Result<(HostBuffer, DevicePtr), String> {
    let buf = backend
        .alloc_host(bytes.len(), host_kind)
        .map_err(|e| format!("alloc_host({} bytes) failed: {e}", bytes.len()))?;
    pool.push(buf);
    backend
        .host_slice_mut(buf)
        .map_err(|e| format!("host_slice_mut failed: {e}"))?
        .copy_from_slice(bytes);
    let ptr = buf
        .mapped_device_ptr()
        .ok_or_else(|| "allocated host buffer missing mapped DevicePtr".to_owned())?;
    Ok((buf, ptr))
}

fn alloc_zeroed<B: DeviceAllocator>(
    backend: &mut B,
    host_kind: HostKind,
    pool: &mut Vec<HostBuffer>,
    byte_len: usize,
) -> Result<(HostBuffer, DevicePtr), String> {
    let buf = backend
        .alloc_host(byte_len, host_kind)
        .map_err(|e| format!("alloc_host({byte_len} bytes) failed: {e}"))?;
    pool.push(buf);
    backend
        .host_slice_mut(buf)
        .map_err(|e| format!("host_slice_mut failed: {e}"))?
        .fill(0);
    let ptr = buf
        .mapped_device_ptr()
        .ok_or_else(|| "allocated host buffer missing mapped DevicePtr".to_owned())?;
    Ok((buf, ptr))
}

fn alloc_f32<B: DeviceAllocator>(
    backend: &mut B,
    host_kind: HostKind,
    pool: &mut Vec<HostBuffer>,
    values: &[f32],
) -> Result<(HostBuffer, DevicePtr), String> {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|v| v.to_bits().to_le_bytes())
        .collect();
    alloc_bytes(backend, host_kind, pool, &bytes)
}

fn alloc_u32<B: DeviceAllocator>(
    backend: &mut B,
    host_kind: HostKind,
    pool: &mut Vec<HostBuffer>,
    values: &[u32],
) -> Result<(HostBuffer, DevicePtr), String> {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    alloc_bytes(backend, host_kind, pool, &bytes)
}

fn write_f32<B: DeviceAllocator>(
    backend: &mut B,
    buf: HostBuffer,
    values: &[f32],
) -> Result<(), String> {
    let slice = backend
        .host_slice_mut(buf)
        .map_err(|e| format!("host_slice_mut failed: {e}"))?;
    let expected = values.len() * 4;
    if slice.len() < expected {
        return Err(format!(
            "host buffer too small: have {} bytes, need {expected}",
            slice.len()
        ));
    }
    for (dst, &v) in slice[..expected]
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(values.iter())
    {
        *dst = v.to_bits().to_le_bytes();
    }
    Ok(())
}

fn read_f32<B: DeviceAllocator>(
    backend: &B,
    buf: HostBuffer,
    count: usize,
) -> Result<Vec<f32>, String> {
    let slice = backend
        .host_slice(buf)
        .map_err(|e| format!("host_slice failed: {e}"))?;
    let bytes = count * 4;
    if slice.len() < bytes {
        return Err(format!(
            "host buffer truncated: have {} bytes, need {bytes}",
            slice.len()
        ));
    }
    Ok(slice[..bytes]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| f32::from_bits(u32::from_le_bytes(*w)))
        .collect())
}

fn read_u32<B: DeviceAllocator>(
    backend: &B,
    buf: HostBuffer,
    count: usize,
) -> Result<Vec<u32>, String> {
    let slice = backend
        .host_slice(buf)
        .map_err(|e| format!("host_slice failed: {e}"))?;
    let bytes = count * 4;
    if slice.len() < bytes {
        return Err(format!(
            "host buffer truncated: have {} bytes, need {bytes}",
            slice.len()
        ));
    }
    Ok(slice[..bytes]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
        .collect())
}

fn read_u16<B: DeviceAllocator>(
    backend: &B,
    buf: HostBuffer,
    count: usize,
) -> Result<Vec<u16>, String> {
    let slice = backend
        .host_slice(buf)
        .map_err(|e| format!("host_slice failed: {e}"))?;
    let bytes = count * 2;
    if slice.len() < bytes {
        return Err(format!(
            "host buffer truncated: have {} bytes, need {bytes}",
            slice.len()
        ));
    }
    Ok(slice[..bytes]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|w| u16::from_le_bytes(*w))
        .collect())
}

fn free_pool<B: DeviceAllocator>(backend: &mut B, pool: Vec<HostBuffer>) -> Result<(), String> {
    let mut first_err: Option<String> = None;
    for buf in pool.into_iter().rev() {
        if let Err(err) = backend.free_host(buf)
            && first_err.is_none()
        {
            first_err = Some(format!("free_host failed: {err}"));
        }
    }
    match first_err {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

fn assert_f32_bits_eq(label: &str, got: &[f32], want: &[f32]) -> Result<(), String> {
    if got.len() != want.len() {
        return Err(format!(
            "{label}: length mismatch got={} want={}",
            got.len(),
            want.len()
        ));
    }
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        if w.is_nan() {
            if !g.is_nan() {
                return Err(format!(
                    "{label}[{i}]: expected NaN, got 0x{:08x}",
                    g.to_bits()
                ));
            }
            continue;
        }
        if g.to_bits() != w.to_bits() {
            return Err(format!(
                "{label}[{i}]: bit mismatch device=0x{:08x} rust=0x{:08x}",
                g.to_bits(),
                w.to_bits()
            ));
        }
    }
    Ok(())
}

fn assert_u32_eq(label: &str, got: &[u32], want: &[u32]) -> Result<(), String> {
    if got != want {
        return Err(format!(
            "{label}: u32 mismatch (first diff at {:?})",
            got.iter()
                .zip(want.iter())
                .enumerate()
                .find(|(_, (a, b))| a != b)
        ));
    }
    Ok(())
}

fn assert_u16_eq(label: &str, got: &[u16], want: &[u16]) -> Result<(), String> {
    if got != want {
        return Err(format!(
            "{label}: u16 mismatch (first diff at {:?})",
            got.iter()
                .zip(want.iter())
                .enumerate()
                .find(|(_, (a, b))| a != b)
        ));
    }
    Ok(())
}

fn next_f32(rng: &mut SplitMix64, scale: f32) -> f32 {
    let r = rng.next_u64();
    let unit = ((r >> 40) as f32) * (1.0_f32 / ((1u64 << 24) as f32));
    (unit * 2.0_f32 - 1.0_f32) * scale
}

/// Verifies every `GLM_SMALL_UNIT` entry point (RMSNorm weighted/unweighted, L2Norm, LayerNorm
/// affine/plain, sigmoid, SiLU, softmax, SwiGLU clamp, 4-stream Sinkhorn-20 mHC, 288-expert
/// top-8 router with a 4-way score tie, MoE accumulation with/without shared expert, and scaled
/// F32 GEMV) bit-for-bit against [`fwe_core::ieee_glm5_ops`].
#[allow(clippy::too_many_lines)]
pub fn verify_glm_small_device_kernels<B, C>(
    backend: &mut B,
    compiler: &C,
    target_id: &str,
    prelude: &str,
    host_kind: HostKind,
) -> Result<(), String>
where
    B: DeviceAllocator + Launch,
    C: DeviceCodeCompiler,
{
    let opts = CompileOptions::ieee_lane32().with_prelude(prelude);
    let compiled = compiler
        .compile(&GLM_SMALL_UNIT, target_id, &opts)
        .map_err(|e| format!("compile glm_small.cu failed: {e}"))?;
    let module = backend
        .load_module(&compiled)
        .map_err(|e| format!("load glm_small module failed: {e}"))?;

    let f_rms_u = backend
        .function(module, c"fwe_glm_rms_norm_f32")
        .map_err(|e| e.to_string())?;
    let f_rms_w = backend
        .function(module, c"fwe_glm_rms_norm_weighted_f32")
        .map_err(|e| e.to_string())?;
    let f_l2 = backend
        .function(module, c"fwe_glm_l2_norm_f32")
        .map_err(|e| e.to_string())?;
    let f_ln_plain = backend
        .function(module, c"fwe_glm_layer_norm_f32")
        .map_err(|e| e.to_string())?;
    let f_ln_aff = backend
        .function(module, c"fwe_glm_layer_norm_affine_f32")
        .map_err(|e| e.to_string())?;
    let f_sig = backend
        .function(module, c"fwe_glm_sigmoid_f32")
        .map_err(|e| e.to_string())?;
    let f_silu = backend
        .function(module, c"fwe_glm_silu_f32")
        .map_err(|e| e.to_string())?;
    let f_softmax = backend
        .function(module, c"fwe_glm_softmax_f32")
        .map_err(|e| e.to_string())?;
    let f_swiglu = backend
        .function(module, c"fwe_glm_swiglu_clamp_f32")
        .map_err(|e| e.to_string())?;
    let f_hc_emb = backend
        .function(module, c"fwe_glm_hc_embed_f32")
        .map_err(|e| e.to_string())?;
    let f_hc_coeff = backend
        .function(module, c"fwe_glm_hc_coefficients_f32")
        .map_err(|e| e.to_string())?;
    let f_hc_col = backend
        .function(module, c"fwe_glm_hc_collapse_f32")
        .map_err(|e| e.to_string())?;
    let f_hc_comb = backend
        .function(module, c"fwe_glm_hc_combine_f32")
        .map_err(|e| e.to_string())?;
    let f_hc_mean = backend
        .function(module, c"fwe_glm_hc_mean_f32")
        .map_err(|e| e.to_string())?;
    let f_router = backend
        .function(module, c"fwe_glm_router_top_k_f32")
        .map_err(|e| e.to_string())?;
    let f_moe = backend
        .function(module, c"fwe_glm_moe_accumulate_f32")
        .map_err(|e| e.to_string())?;
    let f_moe_shared = backend
        .function(module, c"fwe_glm_moe_accumulate_with_shared_f32")
        .map_err(|e| e.to_string())?;
    let f_gemv_f32 = backend
        .function(module, c"fwe_glm_gemv_f32_scaled")
        .map_err(|e| e.to_string())?;

    let cols = 4usize;
    let n_vec = 128usize;
    let n_short = 37usize;
    let hidden = 64usize;
    let n_experts = 288usize;
    let top_k = 8usize;
    let sinkhorn_iters = 20u32;
    let rms_eps = 1e-5_f32;
    let hc_eps = 1e-6_f32;
    let swiglu_limit = 10.0_f32;
    let routing_scale = 2.5_f32;

    let mut rng = SplitMix64::new(0x51a7_c0de_2026_1231);
    let mut x_vec: Vec<f32> = (0..cols * n_vec).map(|_| next_f32(&mut rng, 6.0)).collect();
    x_vec[0] = -0.0_f32;
    x_vec[1] = f32::from_bits(0x0000_0007);
    x_vec[2] = f32::from_bits(0x8000_0123);
    x_vec[3] = -95.0_f32;
    x_vec[4] = 85.0_f32;
    for i in 0..n_vec {
        x_vec[2 * n_vec + i] = f32::from_bits(0x0000_0010 + (i as u32));
    }
    let w_vec: Vec<f32> = (0..n_vec).map(|_| next_f32(&mut rng, 2.0)).collect();
    let b_vec: Vec<f32> = (0..n_vec).map(|_| next_f32(&mut rng, 1.0)).collect();
    let x_short: Vec<f32> = (0..cols * n_short)
        .map(|_| next_f32(&mut rng, 4.0))
        .collect();

    let mut gate_vec: Vec<f32> = (0..cols * n_vec)
        .map(|_| next_f32(&mut rng, 20.0))
        .collect();
    let mut up_vec: Vec<f32> = (0..cols * n_vec)
        .map(|_| next_f32(&mut rng, 20.0))
        .collect();
    gate_vec[0] = -25.0_f32;
    gate_vec[1] = 25.0_f32;
    gate_vec[2] = swiglu_limit;
    gate_vec[3] = f32::from_bits(0x7fc0_0005);
    up_vec[0] = -25.0_f32;
    up_vec[1] = 25.0_f32;
    up_vec[2] = -0.0_f32;
    up_vec[3] = 1.0_f32;

    let emb: Vec<f32> = (0..cols * hidden)
        .map(|_| next_f32(&mut rng, 3.0))
        .collect();
    let hc_mixes: Vec<f32> = (0..cols * HC_MIX)
        .map(|_| next_f32(&mut rng, 3.0))
        .collect();
    let hc_scale = [0.25_f32, 0.35, 0.45];
    let mut hc_base = [0.0_f32; HC_MIX];
    for v in &mut hc_base {
        *v = next_f32(&mut rng, 0.5);
    }
    let hc_y: Vec<f32> = (0..cols * hidden)
        .map(|_| next_f32(&mut rng, 2.0))
        .collect();
    let hc_res: Vec<f32> = (0..cols * HC_STREAMS * hidden)
        .map(|_| next_f32(&mut rng, 2.0))
        .collect();

    let mut router_logits: Vec<f32> = (0..cols * n_experts)
        .map(|_| next_f32(&mut rng, 3.0))
        .collect();
    let mut router_bias: Vec<f32> = (0..n_experts).map(|_| next_f32(&mut rng, 0.25)).collect();
    // 4-way score tie spanning distinct lanes (3, 35, 130, 260) on column 0.
    for &e in &[3usize, 35, 130, 260] {
        router_logits[e] = 5.5_f32;
        router_bias[e] = 0.5_f32;
    }
    // Cold logits on column 3 exercising ROUTER_SUM_FLOOR clamping.
    for e in 0..n_experts {
        router_logits[3 * n_experts + e] = -100.0_f32;
    }
    let mut moe_exps: Vec<f32> = (0..cols * top_k * hidden)
        .map(|_| next_f32(&mut rng, 2.0))
        .collect();
    moe_exps[0] = -0.0_f32;
    let moe_shared: Vec<f32> = (0..cols * hidden)
        .map(|_| next_f32(&mut rng, 1.5))
        .collect();

    let f32_w: Vec<f32> = (0..n_experts * hidden)
        .map(|_| next_f32(&mut rng, 0.4))
        .collect();
    let idx_scale = ieee_rsqrt_f32((128 * 32) as f32);

    let mut pool = Vec::new();
    let run_res = (|| -> Result<(), String> {
        let (_, p_x_vec) = alloc_f32(backend, host_kind, &mut pool, &x_vec)?;
        let (_, p_w_vec) = alloc_f32(backend, host_kind, &mut pool, &w_vec)?;
        let (_, p_b_vec) = alloc_f32(backend, host_kind, &mut pool, &b_vec)?;
        let (_, p_x_short) = alloc_f32(backend, host_kind, &mut pool, &x_short)?;
        let (_, p_gate) = alloc_f32(backend, host_kind, &mut pool, &gate_vec)?;
        let (_, p_up) = alloc_f32(backend, host_kind, &mut pool, &up_vec)?;
        let (_, p_emb) = alloc_f32(backend, host_kind, &mut pool, &emb)?;
        let (_, p_hc_mixes) = alloc_f32(backend, host_kind, &mut pool, &hc_mixes)?;
        let (_, p_hc_scale) = alloc_f32(backend, host_kind, &mut pool, &hc_scale)?;
        let (_, p_hc_base) = alloc_f32(backend, host_kind, &mut pool, &hc_base)?;
        let (_, p_hc_y) = alloc_f32(backend, host_kind, &mut pool, &hc_y)?;
        let (_, p_hc_res) = alloc_f32(backend, host_kind, &mut pool, &hc_res)?;
        let (_, p_r_logits) = alloc_f32(backend, host_kind, &mut pool, &router_logits)?;
        let (_, p_r_bias) = alloc_f32(backend, host_kind, &mut pool, &router_bias)?;
        let (_, p_moe_exps) = alloc_f32(backend, host_kind, &mut pool, &moe_exps)?;
        let (_, p_moe_shared) = alloc_f32(backend, host_kind, &mut pool, &moe_shared)?;
        let (_, p_f32_w) = alloc_f32(backend, host_kind, &mut pool, &f32_w)?;

        let (b_rms_u, p_rms_u) = alloc_zeroed(backend, host_kind, &mut pool, cols * n_vec * 4)?;
        let (b_rms_w, p_rms_w) = alloc_zeroed(backend, host_kind, &mut pool, cols * n_vec * 4)?;
        let (b_l2, p_l2) = alloc_zeroed(backend, host_kind, &mut pool, cols * n_vec * 4)?;
        let (b_ln_plain, p_ln_plain) =
            alloc_zeroed(backend, host_kind, &mut pool, cols * n_short * 4)?;
        let (b_ln_aff, p_ln_aff) = alloc_zeroed(backend, host_kind, &mut pool, cols * n_vec * 4)?;
        let (b_sig, p_sig) = alloc_zeroed(backend, host_kind, &mut pool, cols * n_vec * 4)?;
        let (b_silu, p_silu) = alloc_zeroed(backend, host_kind, &mut pool, cols * n_vec * 4)?;
        let (b_sm, p_sm) = alloc_zeroed(backend, host_kind, &mut pool, cols * n_vec * 4)?;
        let (b_swiglu, p_swiglu) = alloc_zeroed(backend, host_kind, &mut pool, cols * n_vec * 4)?;
        let (b_hc_emb, p_hc_emb) = alloc_zeroed(
            backend,
            host_kind,
            &mut pool,
            cols * HC_STREAMS * hidden * 4,
        )?;
        let (b_hc_pre, p_hc_pre) =
            alloc_zeroed(backend, host_kind, &mut pool, cols * HC_STREAMS * 4)?;
        let (b_hc_post, p_hc_post) =
            alloc_zeroed(backend, host_kind, &mut pool, cols * HC_STREAMS * 4)?;
        let (b_hc_comb, p_hc_comb) = alloc_zeroed(
            backend,
            host_kind,
            &mut pool,
            cols * HC_STREAMS * HC_STREAMS * 4,
        )?;
        let (b_hc_col, p_hc_col) = alloc_zeroed(backend, host_kind, &mut pool, cols * hidden * 4)?;
        let (b_hc_comb_res, p_hc_comb_res) = alloc_zeroed(
            backend,
            host_kind,
            &mut pool,
            cols * HC_STREAMS * hidden * 4,
        )?;
        let (b_hc_mean, p_hc_mean) =
            alloc_zeroed(backend, host_kind, &mut pool, cols * hidden * 4)?;
        let (b_r_exp_norm, p_r_exp_norm) =
            alloc_zeroed(backend, host_kind, &mut pool, cols * top_k * 4)?;
        let (b_r_w_norm, p_r_w_norm) =
            alloc_zeroed(backend, host_kind, &mut pool, cols * top_k * 4)?;
        let (b_r_exp_raw, p_r_exp_raw) =
            alloc_zeroed(backend, host_kind, &mut pool, cols * top_k * 4)?;
        let (b_r_w_raw, p_r_w_raw) = alloc_zeroed(backend, host_kind, &mut pool, cols * top_k * 4)?;
        let (b_moe_only, p_moe_only) =
            alloc_zeroed(backend, host_kind, &mut pool, cols * hidden * 4)?;
        let (b_moe_sh, p_moe_sh) = alloc_zeroed(backend, host_kind, &mut pool, cols * hidden * 4)?;
        let (b_gemv_router, p_gemv_router) =
            alloc_zeroed(backend, host_kind, &mut pool, cols * n_experts * 4)?;
        let (b_gemv_idx, p_gemv_idx) = alloc_zeroed(backend, host_kind, &mut pool, cols * 32 * 4)?;

        let warps = 4u32;
        let row_grid = [(cols as u32).div_ceil(warps), 1, 1];
        let row_blk = [32, warps, 1];
        let vec_grid = [((cols * n_vec) as u32).div_ceil(32), 1, 1];
        let hid_grid = [((cols * hidden) as u32).div_ceil(32), 1, 1];
        let col_grid = [(cols as u32).div_ceil(32), 1, 1];
        let blk1d = [32, 1, 1];

        backend
            .launch(
                f_rms_u,
                row_grid,
                row_blk,
                0,
                &[
                    KernelArg::DevPtr(p_x_vec),
                    KernelArg::DevPtr(p_rms_u),
                    KernelArg::U32(n_vec as u32),
                    KernelArg::U32(cols as u32),
                    KernelArg::F32(rms_eps),
                ],
                StreamHandle::DEFAULT,
            )
            .map_err(|e| e.to_string())?;
        backend
            .launch(
                f_rms_w,
                row_grid,
                row_blk,
                0,
                &[
                    KernelArg::DevPtr(p_x_vec),
                    KernelArg::DevPtr(p_w_vec),
                    KernelArg::DevPtr(p_rms_w),
                    KernelArg::U32(n_vec as u32),
                    KernelArg::U32(cols as u32),
                    KernelArg::F32(rms_eps),
                ],
                StreamHandle::DEFAULT,
            )
            .map_err(|e| e.to_string())?;
        backend
            .launch(
                f_l2,
                row_grid,
                row_blk,
                0,
                &[
                    KernelArg::DevPtr(p_x_vec),
                    KernelArg::DevPtr(p_l2),
                    KernelArg::U32(n_vec as u32),
                    KernelArg::U32(cols as u32),
                    KernelArg::F32(hc_eps),
                ],
                StreamHandle::DEFAULT,
            )
            .map_err(|e| e.to_string())?;
        backend
            .launch(
                f_ln_plain,
                row_grid,
                row_blk,
                0,
                &[
                    KernelArg::DevPtr(p_x_short),
                    KernelArg::DevPtr(p_ln_plain),
                    KernelArg::U32(n_short as u32),
                    KernelArg::U32(cols as u32),
                    KernelArg::F32(hc_eps),
                ],
                StreamHandle::DEFAULT,
            )
            .map_err(|e| e.to_string())?;
        backend
            .launch(
                f_ln_aff,
                row_grid,
                row_blk,
                0,
                &[
                    KernelArg::DevPtr(p_x_vec),
                    KernelArg::DevPtr(p_w_vec),
                    KernelArg::DevPtr(p_b_vec),
                    KernelArg::DevPtr(p_ln_aff),
                    KernelArg::U32(n_vec as u32),
                    KernelArg::U32(cols as u32),
                    KernelArg::F32(hc_eps),
                ],
                StreamHandle::DEFAULT,
            )
            .map_err(|e| e.to_string())?;
        backend
            .launch(
                f_sig,
                vec_grid,
                blk1d,
                0,
                &[
                    KernelArg::DevPtr(p_x_vec),
                    KernelArg::DevPtr(p_sig),
                    KernelArg::U32(n_vec as u32),
                    KernelArg::U32(cols as u32),
                ],
                StreamHandle::DEFAULT,
            )
            .map_err(|e| e.to_string())?;
        backend
            .launch(
                f_silu,
                vec_grid,
                blk1d,
                0,
                &[
                    KernelArg::DevPtr(p_x_vec),
                    KernelArg::DevPtr(p_silu),
                    KernelArg::U32(n_vec as u32),
                    KernelArg::U32(cols as u32),
                ],
                StreamHandle::DEFAULT,
            )
            .map_err(|e| e.to_string())?;
        backend
            .launch(
                f_softmax,
                row_grid,
                row_blk,
                0,
                &[
                    KernelArg::DevPtr(p_x_vec),
                    KernelArg::DevPtr(p_sm),
                    KernelArg::U32(n_vec as u32),
                    KernelArg::U32(cols as u32),
                ],
                StreamHandle::DEFAULT,
            )
            .map_err(|e| e.to_string())?;
        backend
            .launch(
                f_swiglu,
                vec_grid,
                blk1d,
                0,
                &[
                    KernelArg::DevPtr(p_gate),
                    KernelArg::DevPtr(p_up),
                    KernelArg::DevPtr(p_swiglu),
                    KernelArg::U32(n_vec as u32),
                    KernelArg::U32(cols as u32),
                    KernelArg::F32(swiglu_limit),
                ],
                StreamHandle::DEFAULT,
            )
            .map_err(|e| e.to_string())?;
        backend
            .launch(
                f_hc_emb,
                hid_grid,
                blk1d,
                0,
                &[
                    KernelArg::DevPtr(p_emb),
                    KernelArg::DevPtr(p_hc_emb),
                    KernelArg::U32(hidden as u32),
                    KernelArg::U32(cols as u32),
                ],
                StreamHandle::DEFAULT,
            )
            .map_err(|e| e.to_string())?;
        backend
            .launch(
                f_hc_coeff,
                col_grid,
                blk1d,
                0,
                &[
                    KernelArg::DevPtr(p_hc_mixes),
                    KernelArg::DevPtr(p_hc_scale),
                    KernelArg::DevPtr(p_hc_base),
                    KernelArg::DevPtr(p_hc_pre),
                    KernelArg::DevPtr(p_hc_post),
                    KernelArg::DevPtr(p_hc_comb),
                    KernelArg::U32(cols as u32),
                    KernelArg::F32(hc_eps),
                    KernelArg::U32(sinkhorn_iters),
                ],
                StreamHandle::DEFAULT,
            )
            .map_err(|e| e.to_string())?;
        backend
            .launch(
                f_hc_col,
                hid_grid,
                blk1d,
                0,
                &[
                    KernelArg::DevPtr(p_hc_res),
                    KernelArg::DevPtr(p_hc_pre),
                    KernelArg::DevPtr(p_hc_col),
                    KernelArg::U32(hidden as u32),
                    KernelArg::U32(cols as u32),
                ],
                StreamHandle::DEFAULT,
            )
            .map_err(|e| e.to_string())?;
        backend
            .launch(
                f_hc_comb,
                hid_grid,
                blk1d,
                0,
                &[
                    KernelArg::DevPtr(p_hc_y),
                    KernelArg::DevPtr(p_hc_res),
                    KernelArg::DevPtr(p_hc_post),
                    KernelArg::DevPtr(p_hc_comb),
                    KernelArg::DevPtr(p_hc_comb_res),
                    KernelArg::U32(hidden as u32),
                    KernelArg::U32(cols as u32),
                ],
                StreamHandle::DEFAULT,
            )
            .map_err(|e| e.to_string())?;
        backend
            .launch(
                f_hc_mean,
                hid_grid,
                blk1d,
                0,
                &[
                    KernelArg::DevPtr(p_hc_comb_res),
                    KernelArg::DevPtr(p_hc_mean),
                    KernelArg::U32(hidden as u32),
                    KernelArg::U32(cols as u32),
                ],
                StreamHandle::DEFAULT,
            )
            .map_err(|e| e.to_string())?;
        backend
            .launch(
                f_router,
                row_grid,
                row_blk,
                0,
                &[
                    KernelArg::DevPtr(p_r_logits),
                    KernelArg::DevPtr(p_r_bias),
                    KernelArg::DevPtr(p_r_exp_norm),
                    KernelArg::DevPtr(p_r_w_norm),
                    KernelArg::U32(n_experts as u32),
                    KernelArg::U32(top_k as u32),
                    KernelArg::U32(cols as u32),
                    KernelArg::U32(1),
                    KernelArg::F32(routing_scale),
                ],
                StreamHandle::DEFAULT,
            )
            .map_err(|e| e.to_string())?;
        backend
            .launch(
                f_router,
                row_grid,
                row_blk,
                0,
                &[
                    KernelArg::DevPtr(p_r_logits),
                    KernelArg::DevPtr(p_r_bias),
                    KernelArg::DevPtr(p_r_exp_raw),
                    KernelArg::DevPtr(p_r_w_raw),
                    KernelArg::U32(n_experts as u32),
                    KernelArg::U32(top_k as u32),
                    KernelArg::U32(cols as u32),
                    KernelArg::U32(0),
                    KernelArg::F32(routing_scale),
                ],
                StreamHandle::DEFAULT,
            )
            .map_err(|e| e.to_string())?;
        backend
            .launch(
                f_moe,
                hid_grid,
                blk1d,
                0,
                &[
                    KernelArg::DevPtr(p_moe_exps),
                    KernelArg::DevPtr(p_r_w_norm),
                    KernelArg::DevPtr(p_moe_only),
                    KernelArg::U32(hidden as u32),
                    KernelArg::U32(top_k as u32),
                    KernelArg::U32(cols as u32),
                ],
                StreamHandle::DEFAULT,
            )
            .map_err(|e| e.to_string())?;
        backend
            .launch(
                f_moe_shared,
                hid_grid,
                blk1d,
                0,
                &[
                    KernelArg::DevPtr(p_moe_exps),
                    KernelArg::DevPtr(p_r_w_norm),
                    KernelArg::DevPtr(p_moe_shared),
                    KernelArg::DevPtr(p_moe_sh),
                    KernelArg::U32(hidden as u32),
                    KernelArg::U32(top_k as u32),
                    KernelArg::U32(cols as u32),
                ],
                StreamHandle::DEFAULT,
            )
            .map_err(|e| e.to_string())?;
        backend
            .launch(
                f_gemv_f32,
                [(n_experts as u32).div_ceil(warps), cols as u32, 1],
                row_blk,
                0,
                &[
                    KernelArg::DevPtr(p_f32_w),
                    KernelArg::DevPtr(p_emb),
                    KernelArg::DevPtr(p_gemv_router),
                    KernelArg::U32(hidden as u32),
                    KernelArg::U32(n_experts as u32),
                    KernelArg::U32(cols as u32),
                    KernelArg::F32(1.0_f32),
                ],
                StreamHandle::DEFAULT,
            )
            .map_err(|e| e.to_string())?;
        backend
            .launch(
                f_gemv_f32,
                [32u32.div_ceil(warps), cols as u32, 1],
                row_blk,
                0,
                &[
                    KernelArg::DevPtr(p_f32_w),
                    KernelArg::DevPtr(p_emb),
                    KernelArg::DevPtr(p_gemv_idx),
                    KernelArg::U32(hidden as u32),
                    KernelArg::U32(32),
                    KernelArg::U32(cols as u32),
                    KernelArg::F32(idx_scale),
                ],
                StreamHandle::DEFAULT,
            )
            .map_err(|e| e.to_string())?;

        backend
            .synchronize(StreamHandle::DEFAULT)
            .map_err(|e| format!("synchronize glm_small failed: {e}"))?;

        let mut ref_rms_u = vec![0.0_f32; cols * n_vec];
        let mut ref_rms_w = vec![0.0_f32; cols * n_vec];
        let mut ref_l2 = vec![0.0_f32; cols * n_vec];
        let mut ref_ln_plain = vec![0.0_f32; cols * n_short];
        let mut ref_ln_aff = vec![0.0_f32; cols * n_vec];
        let mut ref_sig = vec![0.0_f32; cols * n_vec];
        let mut ref_silu = vec![0.0_f32; cols * n_vec];
        let mut ref_sm = vec![0.0_f32; cols * n_vec];
        let mut ref_swiglu = vec![0.0_f32; cols * n_vec];
        let mut ref_hc_emb = vec![0.0_f32; cols * HC_STREAMS * hidden];
        let mut ref_hc_pre = vec![0.0_f32; cols * HC_STREAMS];
        let mut ref_hc_post = vec![0.0_f32; cols * HC_STREAMS];
        let mut ref_hc_comb = vec![0.0_f32; cols * HC_STREAMS * HC_STREAMS];
        let mut ref_hc_col = vec![0.0_f32; cols * hidden];
        let mut ref_hc_comb_res = vec![0.0_f32; cols * HC_STREAMS * hidden];
        let mut ref_hc_mean = vec![0.0_f32; cols * hidden];
        let mut ref_r_exp_norm = vec![0u32; cols * top_k];
        let mut ref_r_w_norm = vec![0.0_f32; cols * top_k];
        let mut ref_r_exp_raw = vec![0u32; cols * top_k];
        let mut ref_r_w_raw = vec![0.0_f32; cols * top_k];
        let mut ref_moe_only = vec![0.0_f32; cols * hidden];
        let mut ref_moe_sh = vec![0.0_f32; cols * hidden];

        for c in 0..cols {
            let xv = &x_vec[c * n_vec..(c + 1) * n_vec];
            let xs = &x_short[c * n_short..(c + 1) * n_short];
            ieee_rms_norm_unweighted(xv, rms_eps, &mut ref_rms_u[c * n_vec..(c + 1) * n_vec])
                .map_err(|e| e.to_string())?;
            ieee_rms_norm_weighted(
                xv,
                &w_vec,
                rms_eps,
                &mut ref_rms_w[c * n_vec..(c + 1) * n_vec],
            )
            .map_err(|e| e.to_string())?;
            ieee_l2_norm(xv, hc_eps, &mut ref_l2[c * n_vec..(c + 1) * n_vec])
                .map_err(|e| e.to_string())?;
            ieee_layer_norm(
                xs,
                None,
                None,
                hc_eps,
                &mut ref_ln_plain[c * n_short..(c + 1) * n_short],
            )
            .map_err(|e| e.to_string())?;
            ieee_layer_norm(
                xv,
                Some(&w_vec),
                Some(&b_vec),
                hc_eps,
                &mut ref_ln_aff[c * n_vec..(c + 1) * n_vec],
            )
            .map_err(|e| e.to_string())?;
            ieee_sigmoid_slice(xv, &mut ref_sig[c * n_vec..(c + 1) * n_vec])
                .map_err(|e| e.to_string())?;
            ieee_silu_slice(xv, &mut ref_silu[c * n_vec..(c + 1) * n_vec])
                .map_err(|e| e.to_string())?;
            ieee_softmax(xv, &mut ref_sm[c * n_vec..(c + 1) * n_vec]).map_err(|e| e.to_string())?;
            ieee_swiglu_clamp(
                &gate_vec[c * n_vec..(c + 1) * n_vec],
                &up_vec[c * n_vec..(c + 1) * n_vec],
                swiglu_limit,
                &mut ref_swiglu[c * n_vec..(c + 1) * n_vec],
            )
            .map_err(|e| e.to_string())?;

            let s_span = HC_STREAMS * hidden;
            ieee_hc_embed(
                &emb[c * hidden..(c + 1) * hidden],
                &mut ref_hc_emb[c * s_span..(c + 1) * s_span],
            )
            .map_err(|e| e.to_string())?;
            let mut m_arr = [0.0_f32; HC_MIX];
            m_arr.copy_from_slice(&hc_mixes[c * HC_MIX..(c + 1) * HC_MIX]);
            let coeffs = ieee_hc_coefficients(&m_arr, &hc_scale, &hc_base, hc_eps, sinkhorn_iters)
                .map_err(|e| e.to_string())?;
            ref_hc_pre[c * HC_STREAMS..(c + 1) * HC_STREAMS].copy_from_slice(coeffs.pre());
            ref_hc_post[c * HC_STREAMS..(c + 1) * HC_STREAMS].copy_from_slice(coeffs.post());
            for s in 0..HC_STREAMS {
                for d in 0..HC_STREAMS {
                    ref_hc_comb[c * HC_STREAMS * HC_STREAMS + s * HC_STREAMS + d] =
                        coeffs.comb()[s][d];
                }
            }
            ieee_hc_collapse(
                &hc_res[c * s_span..(c + 1) * s_span],
                coeffs.pre(),
                &mut ref_hc_col[c * hidden..(c + 1) * hidden],
            )
            .map_err(|e| e.to_string())?;
            ieee_hc_combine(
                &hc_y[c * hidden..(c + 1) * hidden],
                &hc_res[c * s_span..(c + 1) * s_span],
                coeffs.post(),
                coeffs.comb(),
                &mut ref_hc_comb_res[c * s_span..(c + 1) * s_span],
            )
            .map_err(|e| e.to_string())?;
            ieee_hc_mean(
                &ref_hc_comb_res[c * s_span..(c + 1) * s_span],
                &mut ref_hc_mean[c * hidden..(c + 1) * hidden],
            )
            .map_err(|e| e.to_string())?;

            let meta = ieee_route_top_k(
                &router_logits[c * n_experts..(c + 1) * n_experts],
                &router_bias,
                top_k,
                true,
                routing_scale,
                &mut ref_r_exp_norm[c * top_k..(c + 1) * top_k],
                &mut ref_r_w_norm[c * top_k..(c + 1) * top_k],
            )
            .map_err(|e| e.to_string())?;
            if c == 0 && (!meta.tied() || ref_r_exp_norm[..4] != [3, 35, 130, 260]) {
                return Err("4-way router tie reference setup failed".to_owned());
            }
            ieee_route_top_k(
                &router_logits[c * n_experts..(c + 1) * n_experts],
                &router_bias,
                top_k,
                false,
                routing_scale,
                &mut ref_r_exp_raw[c * top_k..(c + 1) * top_k],
                &mut ref_r_w_raw[c * top_k..(c + 1) * top_k],
            )
            .map_err(|e| e.to_string())?;
            ieee_moe_accumulate(
                &moe_exps[c * top_k * hidden..(c + 1) * top_k * hidden],
                &ref_r_w_norm[c * top_k..(c + 1) * top_k],
                None,
                hidden,
                &mut ref_moe_only[c * hidden..(c + 1) * hidden],
            )
            .map_err(|e| e.to_string())?;
            ieee_moe_accumulate(
                &moe_exps[c * top_k * hidden..(c + 1) * top_k * hidden],
                &ref_r_w_norm[c * top_k..(c + 1) * top_k],
                Some(&moe_shared[c * hidden..(c + 1) * hidden]),
                hidden,
                &mut ref_moe_sh[c * hidden..(c + 1) * hidden],
            )
            .map_err(|e| e.to_string())?;
        }

        let mut ref_gemv_router = vec![0.0_f32; cols * n_experts];
        ieee_gemv_f32_scaled(
            &f32_w,
            &emb,
            hidden,
            n_experts,
            cols,
            1.0_f32,
            &mut ref_gemv_router,
        )
        .map_err(|e| e.to_string())?;
        let mut ref_gemv_idx = vec![0.0_f32; cols * 32];
        ieee_gemv_f32_scaled(
            &f32_w[..32 * hidden],
            &emb,
            hidden,
            32,
            cols,
            idx_scale,
            &mut ref_gemv_idx,
        )
        .map_err(|e| e.to_string())?;

        assert_f32_bits_eq(
            "rms_norm_unweighted",
            &read_f32(backend, b_rms_u, ref_rms_u.len())?,
            &ref_rms_u,
        )?;
        assert_f32_bits_eq(
            "rms_norm_weighted",
            &read_f32(backend, b_rms_w, ref_rms_w.len())?,
            &ref_rms_w,
        )?;
        assert_f32_bits_eq("l2_norm", &read_f32(backend, b_l2, ref_l2.len())?, &ref_l2)?;
        assert_f32_bits_eq(
            "layer_norm_plain",
            &read_f32(backend, b_ln_plain, ref_ln_plain.len())?,
            &ref_ln_plain,
        )?;
        assert_f32_bits_eq(
            "layer_norm_affine",
            &read_f32(backend, b_ln_aff, ref_ln_aff.len())?,
            &ref_ln_aff,
        )?;
        assert_f32_bits_eq(
            "sigmoid",
            &read_f32(backend, b_sig, ref_sig.len())?,
            &ref_sig,
        )?;
        assert_f32_bits_eq(
            "silu",
            &read_f32(backend, b_silu, ref_silu.len())?,
            &ref_silu,
        )?;
        assert_f32_bits_eq("softmax", &read_f32(backend, b_sm, ref_sm.len())?, &ref_sm)?;
        assert_f32_bits_eq(
            "swiglu_clamp",
            &read_f32(backend, b_swiglu, ref_swiglu.len())?,
            &ref_swiglu,
        )?;
        assert_f32_bits_eq(
            "hc_embed",
            &read_f32(backend, b_hc_emb, ref_hc_emb.len())?,
            &ref_hc_emb,
        )?;
        assert_f32_bits_eq(
            "hc_pre",
            &read_f32(backend, b_hc_pre, ref_hc_pre.len())?,
            &ref_hc_pre,
        )?;
        assert_f32_bits_eq(
            "hc_post",
            &read_f32(backend, b_hc_post, ref_hc_post.len())?,
            &ref_hc_post,
        )?;
        assert_f32_bits_eq(
            "hc_comb",
            &read_f32(backend, b_hc_comb, ref_hc_comb.len())?,
            &ref_hc_comb,
        )?;
        assert_f32_bits_eq(
            "hc_collapse",
            &read_f32(backend, b_hc_col, ref_hc_col.len())?,
            &ref_hc_col,
        )?;
        assert_f32_bits_eq(
            "hc_combine",
            &read_f32(backend, b_hc_comb_res, ref_hc_comb_res.len())?,
            &ref_hc_comb_res,
        )?;
        assert_f32_bits_eq(
            "hc_mean",
            &read_f32(backend, b_hc_mean, ref_hc_mean.len())?,
            &ref_hc_mean,
        )?;
        assert_u32_eq(
            "router_experts_norm",
            &read_u32(backend, b_r_exp_norm, ref_r_exp_norm.len())?,
            &ref_r_exp_norm,
        )?;
        assert_f32_bits_eq(
            "router_weights_norm",
            &read_f32(backend, b_r_w_norm, ref_r_w_norm.len())?,
            &ref_r_w_norm,
        )?;
        assert_u32_eq(
            "router_experts_raw",
            &read_u32(backend, b_r_exp_raw, ref_r_exp_raw.len())?,
            &ref_r_exp_raw,
        )?;
        assert_f32_bits_eq(
            "router_weights_raw",
            &read_f32(backend, b_r_w_raw, ref_r_w_raw.len())?,
            &ref_r_w_raw,
        )?;
        assert_f32_bits_eq(
            "moe_accumulate",
            &read_f32(backend, b_moe_only, ref_moe_only.len())?,
            &ref_moe_only,
        )?;
        assert_f32_bits_eq(
            "moe_accumulate_shared",
            &read_f32(backend, b_moe_sh, ref_moe_sh.len())?,
            &ref_moe_sh,
        )?;
        assert_f32_bits_eq(
            "gemv_f32_router",
            &read_f32(backend, b_gemv_router, ref_gemv_router.len())?,
            &ref_gemv_router,
        )?;
        assert_f32_bits_eq(
            "gemv_f32_indexer",
            &read_f32(backend, b_gemv_idx, ref_gemv_idx.len())?,
            &ref_gemv_idx,
        )?;
        Ok(())
    })();

    let free_res = free_pool(backend, pool);
    run_res?;
    free_res
}

/// Verifies `GLM_KDA_UNIT` (`fwe_glm_kda_step_batch` across `k = 4` shuffled slots
/// `[2, 0, 3, 1]` with `head_dim = 128`, solo `k = 1` batch invariance, and
/// `fwe_glm_kda_prefill_seq` across `T = 5` tokens) bit-for-bit against [`fwe_core::ieee_kda`].
#[allow(clippy::too_many_lines)]
pub fn verify_glm_kda_device_kernels<B, C>(
    backend: &mut B,
    compiler: &C,
    target_id: &str,
    prelude: &str,
    host_kind: HostKind,
) -> Result<(), String>
where
    B: DeviceAllocator + Launch,
    C: DeviceCodeCompiler,
{
    let opts = CompileOptions::ieee_lane32().with_prelude(prelude);
    let compiled = compiler
        .compile(&GLM_KDA_UNIT, target_id, &opts)
        .map_err(|e| format!("compile glm_kda.cu failed: {e}"))?;
    let module = backend
        .load_module(&compiled)
        .map_err(|e| format!("load glm_kda module failed: {e}"))?;
    let f_step = backend
        .function(module, c"fwe_glm_kda_step_batch")
        .map_err(|e| e.to_string())?;
    let f_prefill = backend
        .function(module, c"fwe_glm_kda_prefill_seq")
        .map_err(|e| e.to_string())?;

    let heads = 4usize;
    let head_dim = 128usize;
    let num_slots = 4usize;
    let gate_bound = -5.0_f32;
    let rms_eps = 1e-5_f32;
    let spec = IeeeKdaSpec::new(
        heads,
        head_dim,
        GateForm::LowerBoundSigmoid { bound: gate_bound },
        rms_eps,
    )
    .map_err(|e| e.to_string())?;
    let inner = spec.inner();
    let slot_ids = [2u32, 0, 3, 1];
    let k_cols = slot_ids.len();
    let n_steps = 4usize;
    let prefill_tokens = 5usize;

    let mut rng = SplitMix64::new(0x4b44_415f_2026_1231);
    let q_conv_w: Vec<f32> = (0..inner * KDA_CONV_KERNEL)
        .map(|_| next_f32(&mut rng, 0.5))
        .collect();
    let k_conv_w: Vec<f32> = (0..inner * KDA_CONV_KERNEL)
        .map(|_| next_f32(&mut rng, 0.5))
        .collect();
    let v_conv_w: Vec<f32> = (0..inner * KDA_CONV_KERNEL)
        .map(|_| next_f32(&mut rng, 0.5))
        .collect();
    let dt_bias: Vec<f32> = (0..inner).map(|_| next_f32(&mut rng, 0.5)).collect();
    let ssm_a: Vec<f32> = (0..heads).map(|h| -0.05_f32 - (h as f32) * 0.07).collect();
    let norm_w: Vec<f32> = (0..head_dim)
        .map(|_| 0.8 + next_f32(&mut rng, 0.3))
        .collect();

    let params = IeeeKdaLayerParams {
        q_conv_w: &q_conv_w,
        k_conv_w: &k_conv_w,
        v_conv_w: &v_conv_w,
        dt_bias: &dt_bias,
        ssm_a: &ssm_a,
        norm_w: &norm_w,
    };

    let make_step_inputs = |rng: &mut SplitMix64, count: usize| {
        let q: Vec<f32> = (0..count * inner).map(|_| next_f32(rng, 1.5)).collect();
        let k: Vec<f32> = (0..count * inner).map(|_| next_f32(rng, 1.5)).collect();
        let v: Vec<f32> = (0..count * inner).map(|_| next_f32(rng, 1.5)).collect();
        let f: Vec<f32> = (0..count * inner).map(|_| next_f32(rng, 2.0)).collect();
        let b: Vec<f32> = (0..count * heads).map(|_| next_f32(rng, 1.5)).collect();
        let g: Vec<f32> = (0..count * inner).map(|_| next_f32(rng, 1.5)).collect();
        (q, k, v, f, b, g)
    };

    let steps: Vec<_> = (0..n_steps)
        .map(|_| make_step_inputs(&mut rng, k_cols))
        .collect();
    let prefill_in = make_step_inputs(&mut rng, prefill_tokens);

    let conv_total = num_slots * spec.conv_slot_len();
    let state_total = num_slots * spec.state_slot_len();

    let mut pool = Vec::new();
    let run_res = (|| -> Result<(), String> {
        let (_, p_q_cw) = alloc_f32(backend, host_kind, &mut pool, &q_conv_w)?;
        let (_, p_k_cw) = alloc_f32(backend, host_kind, &mut pool, &k_conv_w)?;
        let (_, p_v_cw) = alloc_f32(backend, host_kind, &mut pool, &v_conv_w)?;
        let (_, p_dt) = alloc_f32(backend, host_kind, &mut pool, &dt_bias)?;
        let (_, p_a) = alloc_f32(backend, host_kind, &mut pool, &ssm_a)?;
        let (_, p_nw) = alloc_f32(backend, host_kind, &mut pool, &norm_w)?;

        // Part A: `k = 4` shuffled `slot_ids = [2, 0, 3, 1]` across `n_steps = 4`.
        let (b_conv, p_conv) = alloc_zeroed(backend, host_kind, &mut pool, conv_total * 4)?;
        let (b_state, p_state) = alloc_zeroed(backend, host_kind, &mut pool, state_total * 4)?;
        let (_, p_slots) = alloc_u32(backend, host_kind, &mut pool, &slot_ids)?;
        let (b_q, p_q) = alloc_zeroed(backend, host_kind, &mut pool, k_cols * inner * 4)?;
        let (b_k, p_k) = alloc_zeroed(backend, host_kind, &mut pool, k_cols * inner * 4)?;
        let (b_v, p_v) = alloc_zeroed(backend, host_kind, &mut pool, k_cols * inner * 4)?;
        let (b_f, p_f) = alloc_zeroed(backend, host_kind, &mut pool, k_cols * inner * 4)?;
        let (b_b, p_b) = alloc_zeroed(backend, host_kind, &mut pool, k_cols * heads * 4)?;
        let (b_g, p_g) = alloc_zeroed(backend, host_kind, &mut pool, k_cols * inner * 4)?;
        let (b_out, p_out) = alloc_zeroed(backend, host_kind, &mut pool, k_cols * inner * 4)?;

        let mut ref_arena = IeeeKdaArena::new_boxed(spec, num_slots).map_err(|e| e.to_string())?;
        let mut ref_out = vec![0.0_f32; k_cols * inner];
        let mut batched_slot3_outs: Vec<Vec<f32>> = Vec::with_capacity(n_steps);

        let warps_per_blk = 2u32;
        let step_grid = [((k_cols * heads) as u32).div_ceil(warps_per_blk), 1, 1];
        let step_blk = [32, warps_per_blk, 1];

        for (step_idx, (q, k, v, f, b, g)) in steps.iter().enumerate() {
            write_f32(backend, b_q, q)?;
            write_f32(backend, b_k, k)?;
            write_f32(backend, b_v, v)?;
            write_f32(backend, b_f, f)?;
            write_f32(backend, b_b, b)?;
            write_f32(backend, b_g, g)?;

            backend
                .launch(
                    f_step,
                    step_grid,
                    step_blk,
                    0,
                    &[
                        KernelArg::DevPtr(p_conv),
                        KernelArg::DevPtr(p_state),
                        KernelArg::DevPtr(p_slots),
                        KernelArg::DevPtr(p_q),
                        KernelArg::DevPtr(p_k),
                        KernelArg::DevPtr(p_v),
                        KernelArg::DevPtr(p_f),
                        KernelArg::DevPtr(p_b),
                        KernelArg::DevPtr(p_g),
                        KernelArg::DevPtr(p_q_cw),
                        KernelArg::DevPtr(p_k_cw),
                        KernelArg::DevPtr(p_v_cw),
                        KernelArg::DevPtr(p_dt),
                        KernelArg::DevPtr(p_a),
                        KernelArg::DevPtr(p_nw),
                        KernelArg::DevPtr(p_out),
                        KernelArg::U32(heads as u32),
                        KernelArg::U32(head_dim as u32),
                        KernelArg::U32(k_cols as u32),
                        KernelArg::F32(gate_bound),
                        KernelArg::F32(rms_eps),
                    ],
                    StreamHandle::DEFAULT,
                )
                .map_err(|e| e.to_string())?;
            backend
                .synchronize(StreamHandle::DEFAULT)
                .map_err(|e| e.to_string())?;

            let inputs = IeeeKdaProjectedInputs {
                q_proj: q,
                k_proj: k,
                v_proj: v,
                f_proj: f,
                beta_proj: b,
                out_gate_proj: g,
            };
            ref_arena
                .step_projected_batch(&slot_ids, &params, &inputs, &mut ref_out)
                .map_err(|e| e.to_string())?;

            let got_out = read_f32(backend, b_out, ref_out.len())?;
            assert_f32_bits_eq(
                &format!("kda_step_batch[{step_idx}]_out"),
                &got_out,
                &ref_out,
            )?;
            // Slot 3 lives at batch column index 2 in `slot_ids = [2, 0, 3, 1]`.
            batched_slot3_outs.push(got_out[2 * inner..3 * inner].to_vec());
        }

        let got_conv = read_f32(backend, b_conv, conv_total)?;
        let got_state = read_f32(backend, b_state, state_total)?;
        assert_f32_bits_eq("kda_step_batch_conv", &got_conv, ref_arena.conv_arena())?;
        assert_f32_bits_eq("kda_step_batch_state", &got_state, ref_arena.state_arena())?;

        // Part B: Solo `k = 1` invariance check on `slot_id = 3`.
        let (b_solo_conv, p_solo_conv) =
            alloc_zeroed(backend, host_kind, &mut pool, conv_total * 4)?;
        let (b_solo_state, p_solo_state) =
            alloc_zeroed(backend, host_kind, &mut pool, state_total * 4)?;
        let (_, p_solo_slot) = alloc_u32(backend, host_kind, &mut pool, &[3u32])?;
        let (b_sq, p_sq) = alloc_zeroed(backend, host_kind, &mut pool, inner * 4)?;
        let (b_sk, p_sk) = alloc_zeroed(backend, host_kind, &mut pool, inner * 4)?;
        let (b_sv, p_sv) = alloc_zeroed(backend, host_kind, &mut pool, inner * 4)?;
        let (b_sf, p_sf) = alloc_zeroed(backend, host_kind, &mut pool, inner * 4)?;
        let (b_sb, p_sb) = alloc_zeroed(backend, host_kind, &mut pool, heads * 4)?;
        let (b_sg, p_sg) = alloc_zeroed(backend, host_kind, &mut pool, inner * 4)?;
        let (b_sout, p_sout) = alloc_zeroed(backend, host_kind, &mut pool, inner * 4)?;

        let solo_grid = [(heads as u32).div_ceil(warps_per_blk), 1, 1];
        for (step_idx, (q, k, v, f, b, g)) in steps.iter().enumerate() {
            write_f32(backend, b_sq, &q[2 * inner..3 * inner])?;
            write_f32(backend, b_sk, &k[2 * inner..3 * inner])?;
            write_f32(backend, b_sv, &v[2 * inner..3 * inner])?;
            write_f32(backend, b_sf, &f[2 * inner..3 * inner])?;
            write_f32(backend, b_sb, &b[2 * heads..3 * heads])?;
            write_f32(backend, b_sg, &g[2 * inner..3 * inner])?;
            backend
                .launch(
                    f_step,
                    solo_grid,
                    step_blk,
                    0,
                    &[
                        KernelArg::DevPtr(p_solo_conv),
                        KernelArg::DevPtr(p_solo_state),
                        KernelArg::DevPtr(p_solo_slot),
                        KernelArg::DevPtr(p_sq),
                        KernelArg::DevPtr(p_sk),
                        KernelArg::DevPtr(p_sv),
                        KernelArg::DevPtr(p_sf),
                        KernelArg::DevPtr(p_sb),
                        KernelArg::DevPtr(p_sg),
                        KernelArg::DevPtr(p_q_cw),
                        KernelArg::DevPtr(p_k_cw),
                        KernelArg::DevPtr(p_v_cw),
                        KernelArg::DevPtr(p_dt),
                        KernelArg::DevPtr(p_a),
                        KernelArg::DevPtr(p_nw),
                        KernelArg::DevPtr(p_sout),
                        KernelArg::U32(heads as u32),
                        KernelArg::U32(head_dim as u32),
                        KernelArg::U32(1),
                        KernelArg::F32(gate_bound),
                        KernelArg::F32(rms_eps),
                    ],
                    StreamHandle::DEFAULT,
                )
                .map_err(|e| e.to_string())?;
            backend
                .synchronize(StreamHandle::DEFAULT)
                .map_err(|e| e.to_string())?;
            let solo_out = read_f32(backend, b_sout, inner)?;
            assert_f32_bits_eq(
                &format!("kda_solo_invariance[{step_idx}]_out"),
                &solo_out,
                &batched_slot3_outs[step_idx],
            )?;
        }
        let solo_conv = read_f32(backend, b_solo_conv, conv_total)?;
        let solo_state = read_f32(backend, b_solo_state, state_total)?;
        let c_len = spec.conv_slot_len();
        let s_len = spec.state_slot_len();
        assert_f32_bits_eq(
            "kda_solo_invariance_conv",
            &solo_conv[3 * c_len..4 * c_len],
            &got_conv[3 * c_len..4 * c_len],
        )?;
        assert_f32_bits_eq(
            "kda_solo_invariance_state",
            &solo_state[3 * s_len..4 * s_len],
            &got_state[3 * s_len..4 * s_len],
        )?;

        // Part C: `fwe_glm_kda_prefill_seq` with `T = 5` tokens on `slot_id = 1`.
        let (b_pre_conv, p_pre_conv) = alloc_zeroed(backend, host_kind, &mut pool, conv_total * 4)?;
        let (b_pre_state, p_pre_state) =
            alloc_zeroed(backend, host_kind, &mut pool, state_total * 4)?;
        let (_, p_pq) = alloc_f32(backend, host_kind, &mut pool, &prefill_in.0)?;
        let (_, p_pk) = alloc_f32(backend, host_kind, &mut pool, &prefill_in.1)?;
        let (_, p_pv) = alloc_f32(backend, host_kind, &mut pool, &prefill_in.2)?;
        let (_, p_pf) = alloc_f32(backend, host_kind, &mut pool, &prefill_in.3)?;
        let (_, p_pb) = alloc_f32(backend, host_kind, &mut pool, &prefill_in.4)?;
        let (_, p_pg) = alloc_f32(backend, host_kind, &mut pool, &prefill_in.5)?;
        let (b_pout, p_pout) =
            alloc_zeroed(backend, host_kind, &mut pool, prefill_tokens * inner * 4)?;

        backend
            .launch(
                f_prefill,
                solo_grid,
                step_blk,
                0,
                &[
                    KernelArg::DevPtr(p_pre_conv),
                    KernelArg::DevPtr(p_pre_state),
                    KernelArg::U32(1),
                    KernelArg::DevPtr(p_pq),
                    KernelArg::DevPtr(p_pk),
                    KernelArg::DevPtr(p_pv),
                    KernelArg::DevPtr(p_pf),
                    KernelArg::DevPtr(p_pb),
                    KernelArg::DevPtr(p_pg),
                    KernelArg::DevPtr(p_q_cw),
                    KernelArg::DevPtr(p_k_cw),
                    KernelArg::DevPtr(p_v_cw),
                    KernelArg::DevPtr(p_dt),
                    KernelArg::DevPtr(p_a),
                    KernelArg::DevPtr(p_nw),
                    KernelArg::DevPtr(p_pout),
                    KernelArg::U32(heads as u32),
                    KernelArg::U32(head_dim as u32),
                    KernelArg::U32(prefill_tokens as u32),
                    KernelArg::F32(gate_bound),
                    KernelArg::F32(rms_eps),
                ],
                StreamHandle::DEFAULT,
            )
            .map_err(|e| e.to_string())?;
        backend
            .synchronize(StreamHandle::DEFAULT)
            .map_err(|e| e.to_string())?;

        let mut ref_pre_arena =
            IeeeKdaArena::new_boxed(spec, num_slots).map_err(|e| e.to_string())?;
        let mut ref_pre_out = vec![0.0_f32; prefill_tokens * inner];
        let pre_inputs = IeeeKdaProjectedInputs {
            q_proj: &prefill_in.0,
            k_proj: &prefill_in.1,
            v_proj: &prefill_in.2,
            f_proj: &prefill_in.3,
            beta_proj: &prefill_in.4,
            out_gate_proj: &prefill_in.5,
        };
        ref_pre_arena
            .prefill_projected_slot(1, &params, &pre_inputs, prefill_tokens, &mut ref_pre_out)
            .map_err(|e| e.to_string())?;

        assert_f32_bits_eq(
            "kda_prefill_seq_out",
            &read_f32(backend, b_pout, ref_pre_out.len())?,
            &ref_pre_out,
        )?;
        assert_f32_bits_eq(
            "kda_prefill_seq_conv",
            &read_f32(backend, b_pre_conv, conv_total)?,
            ref_pre_arena.conv_arena(),
        )?;
        assert_f32_bits_eq(
            "kda_prefill_seq_state",
            &read_f32(backend, b_pre_state, state_total)?,
            ref_pre_arena.state_arena(),
        )?;
        Ok(())
    })();

    let free_res = free_pool(backend, pool);
    run_res?;
    free_res
}

/// Verifies every `GLM_MLA_INDEXER_UNIT` entry point (`rms_norm_mul`, `k_norm`,
/// `latent_append_f16`, `cache_push_and_fold` across `2049` tokens so `512` pools fold plus `1`
/// open-pool tail token, `score_pools`, `topk_select`, and `mla_attend` across a shuffled
/// multi-slot `ColumnPlan`) bit-for-bit against [`fwe_core::ieee_mla_indexer`].
#[allow(clippy::too_many_lines)]
pub fn verify_glm_mla_indexer_device_kernels<B, C>(
    backend: &mut B,
    compiler: &C,
    target_id: &str,
    prelude: &str,
    host_kind: HostKind,
) -> Result<(), String>
where
    B: DeviceAllocator + Launch,
    C: DeviceCodeCompiler,
{
    let opts = CompileOptions::ieee_lane32().with_prelude(prelude);
    let compiled = compiler
        .compile(&GLM_MLA_INDEXER_UNIT, target_id, &opts)
        .map_err(|e| format!("compile glm_mla_indexer.cu failed: {e}"))?;
    let module = backend
        .load_module(&compiled)
        .map_err(|e| format!("load glm_mla_indexer module failed: {e}"))?;

    let f_rms = backend
        .function(module, c"fwe_glm_mla_rms_norm_mul")
        .map_err(|e| e.to_string())?;
    let f_knorm = backend
        .function(module, c"fwe_glm_indexer_k_norm")
        .map_err(|e| e.to_string())?;
    let f_append = backend
        .function(module, c"fwe_glm_mla_latent_append_f16")
        .map_err(|e| e.to_string())?;
    let f_push_fold = backend
        .function(module, c"fwe_glm_indexer_cache_push_and_fold")
        .map_err(|e| e.to_string())?;
    let f_score = backend
        .function(module, c"fwe_glm_indexer_score_pools")
        .map_err(|e| e.to_string())?;
    let f_topk = backend
        .function(module, c"fwe_glm_indexer_topk_select")
        .map_err(|e| e.to_string())?;
    let f_attend = backend
        .function(module, c"fwe_glm_mla_attend")
        .map_err(|e| e.to_string())?;

    let n_slots = 3usize;
    let slot_max_tokens = 2052usize;
    let slot_max_pools = slot_max_tokens / KPOOL_SIZE; // 513
    let mla_heads = 4usize;
    let latent = 64usize;
    let idx_heads = 4usize;
    let idx_dim = 64usize;
    let pool_budget = 64usize;
    let max_pools_stride = 512usize;
    let max_sel_stride = pool_budget * KPOOL_SIZE + (KPOOL_SIZE - 1); // 259
    let eps = 1e-5_f32;

    let mla_spec = MlaSpec::new(mla_heads, 64, latent, 192, 128, eps).map_err(|e| e.to_string())?;
    let idx_spec = IndexerSpec::new(
        idx_heads,
        idx_dim,
        KPOOL_SIZE,
        pool_budget * KPOOL_SIZE,
        eps,
    )
    .map_err(|e| e.to_string())?;
    let kq_scale = ieee_mla_kq_scale(&mla_spec);

    let mut rng = SplitMix64::new(0x4d4c_415f_2026_1231);
    let rms_in: Vec<f32> = (0..n_slots * latent)
        .map(|_| next_f32(&mut rng, 3.0))
        .collect();
    let rms_w: Vec<f32> = (0..latent).map(|_| 0.7 + next_f32(&mut rng, 0.4)).collect();
    let kn_in: Vec<f32> = (0..n_slots * idx_dim)
        .map(|_| next_f32(&mut rng, 3.0))
        .collect();
    let kn_w: Vec<f32> = (0..idx_dim)
        .map(|_| 0.8 + next_f32(&mut rng, 0.3))
        .collect();
    let kn_b: Vec<f32> = (0..idx_dim).map(|_| next_f32(&mut rng, 0.25)).collect();
    let ape: Vec<f32> = (0..KPOOL_SIZE * idx_dim)
        .map(|_| next_f32(&mut rng, 0.5))
        .collect();

    // Slot 0 gets 2049 tokens (512 folded pools + 1 open-pool tail token at pos 2048).
    // Slot 1 gets 15 tokens (3 folded pools + 3 open-pool tail tokens).
    // Slot 2 gets 35 tokens (8 folded pools + 3 open-pool tail tokens).
    let slot_lens = [2049usize, 15, 35];
    let total_prefix_toks = (slot_lens[0] - 1) + (slot_lens[1] - 1) + (slot_lens[2] - 1);
    let total_all_toks = total_prefix_toks + n_slots;
    let tok_latents: Vec<f32> = (0..total_all_toks * latent)
        .map(|_| next_f32(&mut rng, 1.25))
        .collect();
    let tok_keys: Vec<f32> = (0..total_all_toks * idx_dim)
        .map(|_| next_f32(&mut rng, 1.25))
        .collect();
    let tok_gates: Vec<f32> = (0..total_all_toks * idx_dim)
        .map(|_| next_f32(&mut rng, 1.0))
        .collect();

    // Shuffled multi-slot ColumnPlan for the final step across all 3 slots.
    let final_order = [2usize, 0, 1];
    let final_slots: Vec<DsaColumnSlot> = final_order
        .iter()
        .map(|&s| DsaColumnSlot::new(s, slot_lens[s] - 1))
        .collect();
    let final_slot_ids_u32: Vec<u32> = final_slots.iter().map(|s| s.slot_id as u32).collect();
    let final_positions_u32: Vec<u32> = final_slots.iter().map(|s| s.position as u32).collect();
    if visible_kpools(final_slots[1].position) != 512 {
        return Err("expected slot 0 at pos 2048 to have 512 visible folded k-pools".to_owned());
    }

    let idx_queries: Vec<f32> = (0..n_slots * idx_heads * idx_dim)
        .map(|_| next_f32(&mut rng, 1.5))
        .collect();
    let idx_head_weights: Vec<f32> = (0..n_slots * idx_heads)
        .map(|_| 0.1 + next_f32(&mut rng, 0.5).abs())
        .collect();
    let mla_queries: Vec<f32> = (0..n_slots * mla_heads * latent)
        .map(|_| next_f32(&mut rng, 1.2))
        .collect();

    let mut pool = Vec::new();
    let run_res = (|| -> Result<(), String> {
        // 1. RMSNorm + k_norm.
        let (_, p_rms_in) = alloc_f32(backend, host_kind, &mut pool, &rms_in)?;
        let (_, p_rms_w) = alloc_f32(backend, host_kind, &mut pool, &rms_w)?;
        let (b_rms_out, p_rms_out) =
            alloc_zeroed(backend, host_kind, &mut pool, n_slots * latent * 4)?;
        let (_, p_kn_in) = alloc_f32(backend, host_kind, &mut pool, &kn_in)?;
        let (_, p_kn_w) = alloc_f32(backend, host_kind, &mut pool, &kn_w)?;
        let (_, p_kn_b) = alloc_f32(backend, host_kind, &mut pool, &kn_b)?;
        let (b_kn_out, p_kn_out) =
            alloc_zeroed(backend, host_kind, &mut pool, n_slots * idx_dim * 4)?;

        backend
            .launch(
                f_rms,
                [n_slots as u32, 1, 1],
                [32, 1, 1],
                0,
                &[
                    KernelArg::DevPtr(p_rms_in),
                    KernelArg::DevPtr(p_rms_w),
                    KernelArg::DevPtr(p_rms_out),
                    KernelArg::U32(latent as u32),
                    KernelArg::U32(n_slots as u32),
                    KernelArg::F32(eps),
                ],
                StreamHandle::DEFAULT,
            )
            .map_err(|e| e.to_string())?;
        backend
            .launch(
                f_knorm,
                [n_slots as u32, 1, 1],
                [32, 1, 1],
                0,
                &[
                    KernelArg::DevPtr(p_kn_in),
                    KernelArg::DevPtr(p_kn_w),
                    KernelArg::DevPtr(p_kn_b),
                    KernelArg::DevPtr(p_kn_out),
                    KernelArg::U32(idx_dim as u32),
                    KernelArg::U32(n_slots as u32),
                    KernelArg::F32(eps),
                ],
                StreamHandle::DEFAULT,
            )
            .map_err(|e| e.to_string())?;
        backend
            .synchronize(StreamHandle::DEFAULT)
            .map_err(|e| e.to_string())?;

        let mut ref_rms = vec![0.0_f32; n_slots * latent];
        ieee_mla_rms_norm_mul(&rms_in, &rms_w, latent, n_slots, eps, &mut ref_rms)
            .map_err(|e| e.to_string())?;
        let mut ref_kn = vec![0.0_f32; n_slots * idx_dim];
        ieee_indexer_k_norm(&kn_in, &kn_w, &kn_b, idx_dim, n_slots, eps, &mut ref_kn)
            .map_err(|e| e.to_string())?;
        assert_f32_bits_eq(
            "mla_rms_norm_mul",
            &read_f32(backend, b_rms_out, ref_rms.len())?,
            &ref_rms,
        )?;
        assert_f32_bits_eq(
            "indexer_k_norm",
            &read_f32(backend, b_kn_out, ref_kn.len())?,
            &ref_kn,
        )?;

        // 2. Multi-slot latent append + indexer push & fold (including 2049 tokens on slot 0).
        let (_, p_tok_latents) = alloc_f32(backend, host_kind, &mut pool, &tok_latents)?;
        let (_, p_tok_keys) = alloc_f32(backend, host_kind, &mut pool, &tok_keys)?;
        let (_, p_tok_gates) = alloc_f32(backend, host_kind, &mut pool, &tok_gates)?;
        let (_, p_ape) = alloc_f32(backend, host_kind, &mut pool, &ape)?;

        let mut prefix_slot_ids = Vec::with_capacity(total_prefix_toks);
        let mut prefix_positions = Vec::with_capacity(total_prefix_toks);
        for (slot_id, &len) in slot_lens.iter().enumerate() {
            for pos in 0..(len - 1) {
                prefix_slot_ids.push(slot_id as u32);
                prefix_positions.push(pos as u32);
            }
        }
        let (_, p_prefix_slots) = alloc_u32(backend, host_kind, &mut pool, &prefix_slot_ids)?;
        let (_, p_prefix_pos) = alloc_u32(backend, host_kind, &mut pool, &prefix_positions)?;
        let (_, p_final_slots) = alloc_u32(backend, host_kind, &mut pool, &final_slot_ids_u32)?;
        let (_, p_final_pos) = alloc_u32(backend, host_kind, &mut pool, &final_positions_u32)?;

        let latent_cache_elems = n_slots * slot_max_tokens * latent;
        let open_cache_elems = n_slots * KPOOL_SIZE * INDEXER_OPEN_ROW_FACTOR * idx_dim;
        let pooled_cache_elems = n_slots * slot_max_pools * idx_dim;
        let (b_latent_cache, p_latent_cache) =
            alloc_zeroed(backend, host_kind, &mut pool, latent_cache_elems * 2)?;
        let (b_open_cache, p_open_cache) =
            alloc_zeroed(backend, host_kind, &mut pool, open_cache_elems * 2)?;
        let (b_pooled_cache, p_pooled_cache) =
            alloc_zeroed(backend, host_kind, &mut pool, pooled_cache_elems * 2)?;

        let mut ref_cache = IeeeDsaSlotCache::new(&mla_spec, &idx_spec, n_slots, slot_max_tokens)
            .map_err(|e| e.to_string())?;

        // Queue prefix tokens sequentially on the single stream so every `pos % 4 == 3` fold
        // observes the preceding open rows, then sync once.
        let lat_grid_1 = [(latent as u32).div_ceil(32), 1, 1];
        let idx_grid_1 = [(idx_dim as u32).div_ceil(32), 1, 1];
        for step in 0..total_prefix_toks {
            let lat_slice = p_tok_latents
                .slice(step * latent * 4, latent * 4)
                .map_err(|e| e.to_string())?;
            let key_slice = p_tok_keys
                .slice(step * idx_dim * 4, idx_dim * 4)
                .map_err(|e| e.to_string())?;
            let gate_slice = p_tok_gates
                .slice(step * idx_dim * 4, idx_dim * 4)
                .map_err(|e| e.to_string())?;
            let sid_slice = p_prefix_slots
                .slice(step * 4, 4)
                .map_err(|e| e.to_string())?;
            let pos_slice = p_prefix_pos.slice(step * 4, 4).map_err(|e| e.to_string())?;

            backend
                .launch(
                    f_append,
                    lat_grid_1,
                    [32, 1, 1],
                    0,
                    &[
                        KernelArg::DevPtr(lat_slice),
                        KernelArg::DevPtr(sid_slice),
                        KernelArg::DevPtr(pos_slice),
                        KernelArg::DevPtr(p_latent_cache),
                        KernelArg::U32(latent as u32),
                        KernelArg::U32(slot_max_tokens as u32),
                        KernelArg::U32(1),
                    ],
                    StreamHandle::DEFAULT,
                )
                .map_err(|e| e.to_string())?;
            backend
                .launch(
                    f_push_fold,
                    idx_grid_1,
                    [32, 1, 1],
                    0,
                    &[
                        KernelArg::DevPtr(key_slice),
                        KernelArg::DevPtr(gate_slice),
                        KernelArg::DevPtr(p_ape),
                        KernelArg::DevPtr(sid_slice),
                        KernelArg::DevPtr(pos_slice),
                        KernelArg::DevPtr(p_open_cache),
                        KernelArg::DevPtr(p_pooled_cache),
                        KernelArg::U32(idx_dim as u32),
                        KernelArg::U32(slot_max_pools as u32),
                        KernelArg::U32(1),
                    ],
                    StreamHandle::DEFAULT,
                )
                .map_err(|e| e.to_string())?;

            let s = prefix_slot_ids[step] as usize;
            ref_cache
                .append_columns(
                    &[s],
                    &tok_latents[step * latent..(step + 1) * latent],
                    &tok_keys[step * idx_dim..(step + 1) * idx_dim],
                    &tok_gates[step * idx_dim..(step + 1) * idx_dim],
                    &ape,
                )
                .map_err(|e| e.to_string())?;
        }

        // Final multi-slot `ColumnPlan` batch appending `[slot 2 @ 34, slot 0 @ 2048, slot 1 @ 14]`
        // in one launch so slot 0 reaches 2049 tokens (`512` folded pools + `1` open tail token).
        let final_lat_slice = p_tok_latents
            .slice(total_prefix_toks * latent * 4, n_slots * latent * 4)
            .map_err(|e| e.to_string())?;
        let final_key_slice = p_tok_keys
            .slice(total_prefix_toks * idx_dim * 4, n_slots * idx_dim * 4)
            .map_err(|e| e.to_string())?;
        let final_gate_slice = p_tok_gates
            .slice(total_prefix_toks * idx_dim * 4, n_slots * idx_dim * 4)
            .map_err(|e| e.to_string())?;
        backend
            .launch(
                f_append,
                [(latent as u32).div_ceil(32), n_slots as u32, 1],
                [32, 1, 1],
                0,
                &[
                    KernelArg::DevPtr(final_lat_slice),
                    KernelArg::DevPtr(p_final_slots),
                    KernelArg::DevPtr(p_final_pos),
                    KernelArg::DevPtr(p_latent_cache),
                    KernelArg::U32(latent as u32),
                    KernelArg::U32(slot_max_tokens as u32),
                    KernelArg::U32(n_slots as u32),
                ],
                StreamHandle::DEFAULT,
            )
            .map_err(|e| e.to_string())?;
        backend
            .launch(
                f_push_fold,
                [(idx_dim as u32).div_ceil(32), n_slots as u32, 1],
                [32, 1, 1],
                0,
                &[
                    KernelArg::DevPtr(final_key_slice),
                    KernelArg::DevPtr(final_gate_slice),
                    KernelArg::DevPtr(p_ape),
                    KernelArg::DevPtr(p_final_slots),
                    KernelArg::DevPtr(p_final_pos),
                    KernelArg::DevPtr(p_open_cache),
                    KernelArg::DevPtr(p_pooled_cache),
                    KernelArg::U32(idx_dim as u32),
                    KernelArg::U32(slot_max_pools as u32),
                    KernelArg::U32(n_slots as u32),
                ],
                StreamHandle::DEFAULT,
            )
            .map_err(|e| e.to_string())?;

        let appended = ref_cache
            .append_columns(
                &final_order,
                &tok_latents[total_prefix_toks * latent..total_all_toks * latent],
                &tok_keys[total_prefix_toks * idx_dim..total_all_toks * idx_dim],
                &tok_gates[total_prefix_toks * idx_dim..total_all_toks * idx_dim],
                &ape,
            )
            .map_err(|e| e.to_string())?;
        if appended != final_slots {
            return Err("final ColumnPlan slot positions mismatched".to_owned());
        }

        // 3. Score pools, topk select, and MLA attend across the shuffled multi-slot batch.
        let (_, p_idx_q) = alloc_f32(backend, host_kind, &mut pool, &idx_queries)?;
        let (_, p_idx_hw) = alloc_f32(backend, host_kind, &mut pool, &idx_head_weights)?;
        let (b_scores, p_scores) = alloc_zeroed(
            backend,
            host_kind,
            &mut pool,
            n_slots * max_pools_stride * 4,
        )?;
        let (b_sel_toks, p_sel_toks) =
            alloc_zeroed(backend, host_kind, &mut pool, n_slots * max_sel_stride * 4)?;
        let (b_sel_cnt, p_sel_cnt) = alloc_zeroed(backend, host_kind, &mut pool, n_slots * 4)?;
        let (b_cut_tied, p_cut_tied) = alloc_zeroed(backend, host_kind, &mut pool, n_slots * 4)?;
        let (b_err, p_err) = alloc_zeroed(backend, host_kind, &mut pool, n_slots * 4)?;
        let (_, p_mla_q) = alloc_f32(backend, host_kind, &mut pool, &mla_queries)?;
        let (b_mla_out, p_mla_out) = alloc_zeroed(
            backend,
            host_kind,
            &mut pool,
            n_slots * mla_heads * latent * 4,
        )?;

        let score_warps = 4u32;
        backend
            .launch(
                f_score,
                [
                    (max_pools_stride as u32).div_ceil(score_warps),
                    n_slots as u32,
                    1,
                ],
                [32, score_warps, 1],
                0,
                &[
                    KernelArg::DevPtr(p_idx_q),
                    KernelArg::DevPtr(p_idx_hw),
                    KernelArg::DevPtr(p_pooled_cache),
                    KernelArg::DevPtr(p_final_slots),
                    KernelArg::DevPtr(p_final_pos),
                    KernelArg::DevPtr(p_scores),
                    KernelArg::U32(idx_heads as u32),
                    KernelArg::U32(idx_dim as u32),
                    KernelArg::U32(slot_max_pools as u32),
                    KernelArg::U32(max_pools_stride as u32),
                    KernelArg::U32(n_slots as u32),
                ],
                StreamHandle::DEFAULT,
            )
            .map_err(|e| e.to_string())?;
        backend
            .launch(
                f_topk,
                [n_slots as u32, 1, 1],
                [32, 1, 1],
                0,
                &[
                    KernelArg::DevPtr(p_scores),
                    KernelArg::DevPtr(p_final_pos),
                    KernelArg::DevPtr(p_sel_toks),
                    KernelArg::DevPtr(p_sel_cnt),
                    KernelArg::DevPtr(p_cut_tied),
                    KernelArg::DevPtr(p_err),
                    KernelArg::U32(pool_budget as u32),
                    KernelArg::U32(max_pools_stride as u32),
                    KernelArg::U32(max_sel_stride as u32),
                    KernelArg::U32(n_slots as u32),
                ],
                StreamHandle::DEFAULT,
            )
            .map_err(|e| e.to_string())?;
        backend
            .launch(
                f_attend,
                [mla_heads as u32, n_slots as u32, 1],
                [32, 1, 1],
                0,
                &[
                    KernelArg::DevPtr(p_mla_q),
                    KernelArg::DevPtr(p_latent_cache),
                    KernelArg::DevPtr(p_final_slots),
                    KernelArg::DevPtr(p_final_pos),
                    KernelArg::DevPtr(p_sel_toks),
                    KernelArg::DevPtr(p_sel_cnt),
                    KernelArg::DevPtr(p_mla_out),
                    KernelArg::U32(mla_heads as u32),
                    KernelArg::U32(latent as u32),
                    KernelArg::U32(slot_max_tokens as u32),
                    KernelArg::U32(max_sel_stride as u32),
                    KernelArg::F32(kq_scale),
                    KernelArg::U32(n_slots as u32),
                ],
                StreamHandle::DEFAULT,
            )
            .map_err(|e| e.to_string())?;
        backend
            .synchronize(StreamHandle::DEFAULT)
            .map_err(|e| e.to_string())?;

        assert_u16_eq(
            "mla_latent_cache_f16",
            &read_u16(backend, b_latent_cache, latent_cache_elems)?,
            ref_cache.latent_cache(),
        )?;
        assert_u16_eq(
            "indexer_open_cache_f16",
            &read_u16(backend, b_open_cache, open_cache_elems)?,
            ref_cache.open_cache(),
        )?;
        assert_u16_eq(
            "indexer_pooled_cache_f16",
            &read_u16(backend, b_pooled_cache, pooled_cache_elems)?,
            ref_cache.pooled_cache(),
        )?;

        let mut ref_scores = vec![0.0_f32; n_slots * max_pools_stride];
        ieee_indexer_score_pools(
            &idx_queries,
            &idx_head_weights,
            ref_cache.pooled_cache(),
            &final_slots,
            idx_heads,
            idx_dim,
            slot_max_pools,
            max_pools_stride,
            &mut ref_scores,
        )
        .map_err(|e| e.to_string())?;
        let got_scores = read_f32(backend, b_scores, ref_scores.len())?;
        for (col, slot) in final_slots.iter().enumerate() {
            let vis = visible_kpools(slot.position);
            let off = col * max_pools_stride;
            assert_f32_bits_eq(
                &format!("indexer_score_pools[col={col}]"),
                &got_scores[off..off + vis],
                &ref_scores[off..off + vis],
            )?;
        }

        let mut ref_sel_toks = vec![0u32; n_slots * max_sel_stride];
        let mut ref_sel_cnt = vec![0u32; n_slots];
        let mut ref_cut_tied = vec![0u32; n_slots];
        ieee_indexer_topk_select(
            &ref_scores,
            &final_slots,
            pool_budget,
            max_pools_stride,
            max_sel_stride,
            &mut ref_sel_toks,
            &mut ref_sel_cnt,
            &mut ref_cut_tied,
        )
        .map_err(|e| e.to_string())?;
        assert_u32_eq(
            "indexer_topk_error_out",
            &read_u32(backend, b_err, n_slots)?,
            &vec![0u32; n_slots],
        )?;
        let got_sel_cnt = read_u32(backend, b_sel_cnt, n_slots)?;
        assert_u32_eq("indexer_topk_counts", &got_sel_cnt, &ref_sel_cnt)?;
        assert_u32_eq(
            "indexer_topk_cut_tied",
            &read_u32(backend, b_cut_tied, n_slots)?,
            &ref_cut_tied,
        )?;
        let got_sel_toks = read_u32(backend, b_sel_toks, ref_sel_toks.len())?;
        for (col, &cnt_u32) in ref_sel_cnt.iter().enumerate() {
            let cnt = cnt_u32 as usize;
            let off = col * max_sel_stride;
            assert_u32_eq(
                &format!("indexer_topk_tokens[col={col}]"),
                &got_sel_toks[off..off + cnt],
                &ref_sel_toks[off..off + cnt],
            )?;
        }
        // Slot 0 (batch col 1) must have selected `64 * 4 + 1 = 257` tokens including tail pos 2048.
        if ref_sel_cnt[1] != 257 || ref_sel_toks[max_sel_stride + 256] != 2048 {
            return Err("expected 512-pool + 1-tail selection on slot 0".to_owned());
        }

        let mut ref_mla_out = vec![0.0_f32; n_slots * mla_heads * latent];
        ieee_mla_attend(
            &mla_queries,
            ref_cache.latent_cache(),
            &final_slots,
            &ref_sel_toks,
            &ref_sel_cnt,
            mla_heads,
            latent,
            slot_max_tokens,
            max_sel_stride,
            kq_scale,
            &mut ref_mla_out,
        )
        .map_err(|e| e.to_string())?;
        assert_f32_bits_eq(
            "mla_attend_out",
            &read_f32(backend, b_mla_out, ref_mla_out.len())?,
            &ref_mla_out,
        )?;
        Ok(())
    })();

    let free_res = free_pool(backend, pool);
    run_res?;
    free_res
}

/// Verifies `GLM_MOE_TILE_UNIT` across all 9 [`IeeeDotWeight`] formats for both
/// `fwe_glm_moe_gemv_*` (slot-mapped MoE GEMV with non-zero bank offset and solo invariance) and
/// `fwe_glm_int8_tile_*` (hardware Tensor Core / WMMA `INT8 x INT8 -> INT32` prefill GEMM at
/// `out_dim = 19`, `n_cols = 9` and `33`, `in_dim = 512`, positive/negative/subnormal `f16`
/// scales) bit-for-bit against [`fwe_core::ieee_int8_tile`].
#[allow(clippy::too_many_lines)]
pub fn verify_glm_moe_and_int8_tile_device_kernels<B, C>(
    backend: &mut B,
    compiler: &C,
    target_id: &str,
    prelude: &str,
    host_kind: HostKind,
) -> Result<(), String>
where
    B: DeviceAllocator + Launch,
    C: DeviceCodeCompiler,
{
    let opts = CompileOptions::ieee_lane32().with_prelude(prelude);
    let compiled = compiler
        .compile(&GLM_MOE_TILE_UNIT, target_id, &opts)
        .map_err(|e| format!("compile glm_moe_tile.cu failed: {e}"))?;
    let module = backend
        .load_module(&compiled)
        .map_err(|e| format!("load glm_moe_tile module failed: {e}"))?;

    let formats: [(IeeeDotWeight, &CStr, &CStr); 9] = [
        (
            IeeeDotWeight::Q8_0,
            c"fwe_glm_moe_gemv_q8_0",
            c"fwe_glm_int8_tile_q8_0",
        ),
        (
            IeeeDotWeight::Q4K,
            c"fwe_glm_moe_gemv_q4_k",
            c"fwe_glm_int8_tile_q4_k",
        ),
        (
            IeeeDotWeight::Q5K,
            c"fwe_glm_moe_gemv_q5_k",
            c"fwe_glm_int8_tile_q5_k",
        ),
        (
            IeeeDotWeight::Q6K,
            c"fwe_glm_moe_gemv_q6_k",
            c"fwe_glm_int8_tile_q6_k",
        ),
        (
            IeeeDotWeight::Q2K,
            c"fwe_glm_moe_gemv_q2_k",
            c"fwe_glm_int8_tile_q2_k",
        ),
        (
            IeeeDotWeight::Q3K,
            c"fwe_glm_moe_gemv_q3_k",
            c"fwe_glm_int8_tile_q3_k",
        ),
        (
            IeeeDotWeight::Iq2Xs,
            c"fwe_glm_moe_gemv_iq2_xs",
            c"fwe_glm_int8_tile_iq2_xs",
        ),
        (
            IeeeDotWeight::Iq3Xxs,
            c"fwe_glm_moe_gemv_iq3_xxs",
            c"fwe_glm_int8_tile_iq3_xxs",
        ),
        (
            IeeeDotWeight::Iq4Xs,
            c"fwe_glm_moe_gemv_iq4_xs",
            c"fwe_glm_int8_tile_iq4_xs",
        ),
    ];

    let resolved: Vec<(IeeeDotWeight, FnHandle, FnHandle)> = formats
        .iter()
        .map(|&(w, moe_sym, tile_sym)| -> Result<_, String> {
            let f_moe = backend
                .function(module, moe_sym)
                .map_err(|e| e.to_string())?;
            let f_tile = backend
                .function(module, tile_sym)
                .map_err(|e| e.to_string())?;
            Ok((w, f_moe, f_tile))
        })
        .collect::<Result<_, _>>()?;

    const IN_DIM: usize = 512;
    const OUT_DIM: usize = 19;
    const MAX_TILE_COLS: usize = 33;
    const TILE_COLS: [usize; 2] = [9, MAX_TILE_COLS];
    const MOE_N_COLS: usize = 3;
    const MOE_TOP_K: usize = 2;
    const MOE_PAIRS: usize = MOE_N_COLS * MOE_TOP_K;
    const MOE_N_SLOTS: usize = 5;
    const MOE_TENSOR_OFFSET: usize = 256;

    let mut acts = vec![0.0_f32; MAX_TILE_COLS * IN_DIM];
    for c in 0..MAX_TILE_COLS {
        for i in 0..IN_DIM {
            acts[c * IN_DIM + i] = (((i + c * 31) as f32) * 0.041).sin() * 0.6;
        }
    }
    let min_norm = f32::from_bits(0x0080_0000);
    acts[0..32].fill(0.0);
    acts[0] = min_norm;
    acts[1] = -0.5_f32 * min_norm;
    acts[2] = 0.25_f32 * min_norm;
    acts[3] = f32::from_bits(0x0000_0001);

    let y_row_bytes = q8_1_row_bytes(IN_DIM).map_err(|e| e.to_string())?;
    let mut y_q8_1 = vec![0u8; MAX_TILE_COLS * y_row_bytes];
    for c in 0..MAX_TILE_COLS {
        quantize_q8_1_row(
            &acts[c * IN_DIM..(c + 1) * IN_DIM],
            &mut y_q8_1[c * y_row_bytes..(c + 1) * y_row_bytes],
        )
        .map_err(|e| e.to_string())?;
    }

    let slot_indices = [4u32, 1, 2, 0, 3, 2];
    let iq2_grid_bytes: Vec<u8> = IQ2XS_GRID.iter().flat_map(|v| v.to_le_bytes()).collect();
    let iq3_grid_bytes: Vec<u8> = IQ3XXS_GRID.iter().flat_map(|v| v.to_le_bytes()).collect();

    let mut pool = Vec::new();
    let run_res = (|| -> Result<(), String> {
        let (_, p_y) = alloc_bytes(backend, host_kind, &mut pool, &y_q8_1)?;
        let (_, p_slots) = alloc_u32(backend, host_kind, &mut pool, &slot_indices)?;
        let (_, p_iq2) = alloc_bytes(backend, host_kind, &mut pool, &iq2_grid_bytes)?;
        let (_, p_iq3) = alloc_bytes(backend, host_kind, &mut pool, &iq3_grid_bytes)?;
        let (b_tile_out, p_tile_out) =
            alloc_zeroed(backend, host_kind, &mut pool, MAX_TILE_COLS * OUT_DIM * 4)?;
        let (b_moe_out, p_moe_out) =
            alloc_zeroed(backend, host_kind, &mut pool, MOE_PAIRS * OUT_DIM * 4)?;
        let (b_solo_out, p_solo_out) = alloc_zeroed(backend, host_kind, &mut pool, OUT_DIM * 4)?;

        for &(weight, f_moe, f_tile) in &resolved {
            let qtype = weight.quant_type();
            let row_bytes = qtype.row_bytes(IN_DIM).map_err(|e| e.to_string())?;
            let mat_bytes = OUT_DIM * row_bytes;
            let slot_stride = (MOE_TENSOR_OFFSET + mat_bytes).next_multiple_of(256);
            let layout = MoeWeightLayout::bank_slots(
                weight,
                IN_DIM,
                OUT_DIM,
                slot_stride,
                MOE_TENSOR_OFFSET,
                MOE_N_SLOTS,
            )
            .map_err(|e| e.to_string())?;

            let mut bank = vec![0x5a_u8; layout.required_bytes()];
            for s in 0..MOE_N_SLOTS {
                let start = s * slot_stride + MOE_TENSOR_OFFSET;
                let mat = &mut bank[start..start + mat_bytes];
                for r in 0..OUT_DIM {
                    let row = &mut mat[r * row_bytes..(r + 1) * row_bytes];
                    for (idx, b) in row.iter_mut().enumerate() {
                        *b = ((s * 43 + r * 19 + idx * 37 + 7) & 0xff) as u8;
                    }
                    let scale_f16: u16 = match (s + r) % 3 {
                        0 => 0x2c00, // positive normal
                        1 => 0xac00, // negative normal
                        _ => 0x0001, // positive subnormal
                    };
                    for sb in row.chunks_exact_mut(qtype.block_bytes()) {
                        write_block_scale_headers(qtype, sb, scale_f16, 0x2800);
                    }
                }
            }

            let shared_region = fwe_core::backend::SharedHostRegion::new(bank.clone())
                .map_err(|e| e.to_string())?;
            let p_bank = backend
                .register_host(shared_region)
                .map_err(|e| e.to_string())?;
            let fmt_res = (|| -> Result<(), String> {
                if !p_bank.is_read_only() {
                    return Err("register_host must yield a read-only DevicePtr".to_owned());
                }
                let p_moe_base = p_bank
                    .slice(MOE_TENSOR_OFFSET, bank.len() - MOE_TENSOR_OFFSET)
                    .map_err(|e| e.to_string())?;
                let p_tile_w = p_bank
                    .slice(MOE_TENSOR_OFFSET, mat_bytes)
                    .map_err(|e| e.to_string())?;
                let tile_w_host = &bank[MOE_TENSOR_OFFSET..MOE_TENSOR_OFFSET + mat_bytes];

                // 1. `fwe_glm_int8_tile_*` for `n_cols = 9` and `n_cols = 33`.
                let mut col9_out = Vec::new();
                for &n_cols in &TILE_COLS {
                    let mut args = vec![
                        KernelArg::DevPtr(p_tile_w),
                        KernelArg::DevPtr(p_y),
                        KernelArg::DevPtr(p_tile_out),
                        KernelArg::U32(IN_DIM as u32),
                        KernelArg::U32(OUT_DIM as u32),
                        KernelArg::U32(n_cols as u32),
                    ];
                    if weight == IeeeDotWeight::Iq2Xs {
                        args.insert(1, KernelArg::DevPtr(p_iq2));
                    } else if weight == IeeeDotWeight::Iq3Xxs {
                        args.insert(1, KernelArg::DevPtr(p_iq3));
                    }
                    backend
                        .launch(
                            f_tile,
                            [
                                (OUT_DIM as u32).div_ceil(32),
                                (n_cols as u32).div_ceil(32),
                                1,
                            ],
                            [32, 4, 1],
                            0,
                            &args,
                            StreamHandle::DEFAULT,
                        )
                        .map_err(|e| e.to_string())?;
                    backend
                        .synchronize(StreamHandle::DEFAULT)
                        .map_err(|e| e.to_string())?;

                    let got = read_f32(backend, b_tile_out, n_cols * OUT_DIM)?;
                    let mut want = vec![0.0_f32; n_cols * OUT_DIM];
                    mat_mul_q8_1_ieee_int8_tile(
                        weight,
                        tile_w_host,
                        &y_q8_1[..n_cols * y_row_bytes],
                        IN_DIM,
                        OUT_DIM,
                        n_cols,
                        &mut want,
                    )
                    .map_err(|e| e.to_string())?;
                    assert_f32_bits_eq(&format!("int8_tile_{qtype:?}_n{n_cols}"), &got, &want)?;
                    if n_cols == 9 {
                        col9_out = got;
                    } else {
                        assert_f32_bits_eq(
                            &format!("int8_tile_{qtype:?}_col_count_invariance"),
                            &got[..9 * OUT_DIM],
                            &col9_out,
                        )?;
                    }
                }

                // Negative control: column 0 and column 1 must differ on at least one row.
                if (0..OUT_DIM).all(|r| col9_out[r].to_bits() == col9_out[OUT_DIM + r].to_bits()) {
                    return Err(format!(
                        "int8_tile_{qtype:?}: swapped-column negative control matched identically"
                    ));
                }

                // 2. `fwe_glm_moe_gemv_*` for both `SharedPerColumn` and `PerRoutedSlot`.
                let mut shared_last_pair = Vec::new();
                for mode in [
                    MoeActivationMode::SharedPerColumn,
                    MoeActivationMode::PerRoutedSlot,
                ] {
                    let mut args = vec![
                        KernelArg::DevPtr(p_moe_base),
                        KernelArg::DevPtr(p_slots),
                        KernelArg::DevPtr(p_y),
                        KernelArg::DevPtr(p_moe_out),
                        KernelArg::U64(slot_stride as u64),
                        KernelArg::U32(IN_DIM as u32),
                        KernelArg::U32(OUT_DIM as u32),
                        KernelArg::U32(MOE_N_COLS as u32),
                        KernelArg::U32(MOE_TOP_K as u32),
                        KernelArg::U32(mode.device_flag()),
                    ];
                    if weight == IeeeDotWeight::Iq2Xs {
                        args.insert(1, KernelArg::DevPtr(p_iq2));
                    } else if weight == IeeeDotWeight::Iq3Xxs {
                        args.insert(1, KernelArg::DevPtr(p_iq3));
                    }
                    backend
                        .launch(
                            f_moe,
                            [(OUT_DIM as u32).div_ceil(4), MOE_PAIRS as u32, 1],
                            [32, 4, 1],
                            0,
                            &args,
                            StreamHandle::DEFAULT,
                        )
                        .map_err(|e| e.to_string())?;
                    backend
                        .synchronize(StreamHandle::DEFAULT)
                        .map_err(|e| e.to_string())?;

                    let got = read_f32(backend, b_moe_out, MOE_PAIRS * OUT_DIM)?;
                    let act_rows = match mode {
                        MoeActivationMode::SharedPerColumn => MOE_N_COLS,
                        MoeActivationMode::PerRoutedSlot => MOE_PAIRS,
                    };
                    let mut want = vec![0.0_f32; MOE_PAIRS * OUT_DIM];
                    moe_gemv_q8_1_ieee_lane32(
                        layout,
                        &bank,
                        &slot_indices,
                        &y_q8_1[..act_rows * y_row_bytes],
                        MOE_N_COLS,
                        MOE_TOP_K,
                        mode,
                        &mut want,
                    )
                    .map_err(|e| e.to_string())?;
                    assert_f32_bits_eq(&format!("moe_gemv_{qtype:?}_{mode:?}"), &got, &want)?;
                    if mode == MoeActivationMode::SharedPerColumn {
                        shared_last_pair =
                            got[(MOE_PAIRS - 1) * OUT_DIM..MOE_PAIRS * OUT_DIM].to_vec();
                    }
                }

                // 3. Solo `(n_cols = 1, top_k = 1)` invariance check against pair 5 (col 2, slot 2).
                let p_slot5 = p_slots.slice(5 * 4, 4).map_err(|e| e.to_string())?;
                let p_y_col2 = p_y
                    .slice(2 * y_row_bytes, y_row_bytes)
                    .map_err(|e| e.to_string())?;
                let mut solo_args = vec![
                    KernelArg::DevPtr(p_moe_base),
                    KernelArg::DevPtr(p_slot5),
                    KernelArg::DevPtr(p_y_col2),
                    KernelArg::DevPtr(p_solo_out),
                    KernelArg::U64(slot_stride as u64),
                    KernelArg::U32(IN_DIM as u32),
                    KernelArg::U32(OUT_DIM as u32),
                    KernelArg::U32(1),
                    KernelArg::U32(1),
                    KernelArg::U32(0),
                ];
                if weight == IeeeDotWeight::Iq2Xs {
                    solo_args.insert(1, KernelArg::DevPtr(p_iq2));
                } else if weight == IeeeDotWeight::Iq3Xxs {
                    solo_args.insert(1, KernelArg::DevPtr(p_iq3));
                }
                backend
                    .launch(
                        f_moe,
                        [(OUT_DIM as u32).div_ceil(4), 1, 1],
                        [32, 4, 1],
                        0,
                        &solo_args,
                        StreamHandle::DEFAULT,
                    )
                    .map_err(|e| e.to_string())?;
                backend
                    .synchronize(StreamHandle::DEFAULT)
                    .map_err(|e| e.to_string())?;
                let solo_got = read_f32(backend, b_solo_out, OUT_DIM)?;
                assert_f32_bits_eq(
                    &format!("moe_gemv_{qtype:?}_solo_invariance"),
                    &solo_got,
                    &shared_last_pair,
                )?;
                Ok(())
            })();

            let fmt_unreg = backend.unregister_host(p_bank).map_err(|e| e.to_string());
            fmt_res?;
            fmt_unreg?;
        }

        Ok(())
    })();

    let free_res = free_pool(backend, pool);
    run_res?;
    free_res
}
