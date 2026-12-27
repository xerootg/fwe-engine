//! Multi-threaded AVX2 + FMA K-column Gated DeltaNet (`Conv1d + SiLU` and recurrent delta rule)
//! host execution, bit-identical (`to_bits()`) to `fwe_core::gdn::GdnColumnsJob::execute_reference`.
//!
//! `fwe-core` executes `recurrent_step_with_gate_act` one column at a time on a single thread
//! without the `fma` target feature, walking `state[i * dv + j]` with `i` in the inner loop
//! (512-byte cache-line stride at `dv = 128`) and calling libm `fmaf` tens of millions of times
//! per token. This module tiles all `k` (`1..=MAX_BATCH_COLUMNS`) columns inside each independent
//! value head so each head's `dk * dv` state stays resident in private L2 cache across the entire
//! batch, flips `j` (`0..dv`) into the contiguous inner loop so `#[target_feature(enable = "avx2,fma")]`
//! emits 8-wide `vmulps` / `vfmadd213ps` instructions in the exact per-element rounding order, and
//! spreads the independent channels and value heads across `RowWorkerPool`.

#[cfg(target_arch = "x86_64")]
use core::sync::atomic::{AtomicBool, Ordering};

use fwe_core::gdn::{GdnColumnsJob, GdnError};
#[cfg(target_arch = "x86_64")]
use fwe_core::gdn::{GdnHeadMapping, QK_L2_NORM_EPS, discretize_head};
#[cfg(target_arch = "x86_64")]
use fwe_core::ops::{GdnOutputGateAct, MathError, l2_norm, rms_norm_gated_with_act, silu};
#[cfg(target_arch = "x86_64")]
use fwe_core::tensor::MAX_BATCH_COLUMNS;

use crate::pool::RowWorkerPool;
#[cfg(target_arch = "x86_64")]
use crate::simd_x86::{DisjointMutF32Ptr, all_finite_avx2, has_avx2_fma};

/// Maximum value heads handled by stack-allocated per-column discretization tables.
#[cfg(target_arch = "x86_64")]
const MAX_GDN_V_HEADS: usize = 64;

/// Maximum key or value head dimension handled by stack-allocated per-head scratch vectors.
#[cfg(target_arch = "x86_64")]
const MAX_GDN_HEAD_DIM: usize = 256;

/// Channels grouped per worker task during `k`-column depthwise causal `Conv1d + SiLU`.
#[cfg(target_arch = "x86_64")]
const CONV_CHANNEL_TILE: usize = 64;

/// Executes `job` using multi-threaded AVX2 + FMA channel/head tiling when supported, falling back
/// cleanly to `job.execute_reference()` otherwise.
pub(crate) fn execute_gdn_columns(
    pool: &mut RowWorkerPool,
    use_avx2: bool,
    job: &mut GdnColumnsJob<'_>,
) -> Result<(), GdnError> {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 && has_avx2_fma() {
        let spec = job.state.spec();
        let k = job.k;
        let conv_dim = job.state.conv_dim();
        if (1..=MAX_BATCH_COLUMNS).contains(&k)
            && spec.num_value_heads() <= MAX_GDN_V_HEADS
            && spec.key_head_dim() <= MAX_GDN_HEAD_DIM
            && spec.value_head_dim() <= MAX_GDN_HEAD_DIM
            && job.mixed_conv_scratch.len() >= k.saturating_mul(conv_dim)
        {
            return execute_gdn_columns_x86(pool, job);
        }
    }

    let _ = (pool, use_avx2);
    job.execute_reference()
}

#[cfg(target_arch = "x86_64")]
fn execute_gdn_columns_x86(
    pool: &mut RowWorkerPool,
    job: &mut GdnColumnsJob<'_>,
) -> Result<(), GdnError> {
    let spec = job.state.spec();
    let nk = spec.num_key_heads();
    let dk = spec.key_head_dim();
    let nv = spec.num_value_heads();
    let dv = spec.value_head_dim();
    let conv_k = spec.conv_kernel_dim();
    let conv_dim = job.state.conv_dim();
    let key_dim = nk * dk;
    let val_dim = nv * dv;
    let group = nv / nk;
    let k = job.k;

    if job.mixed_qkv_in.len() != k * conv_dim {
        return Err(GdnError::SliceLengthMismatch {
            name: "mixed_qkv_in",
            expected: k * conv_dim,
            actual: job.mixed_qkv_in.len(),
        });
    }
    if job.z.len() != k * val_dim {
        return Err(GdnError::SliceLengthMismatch {
            name: "z",
            expected: k * val_dim,
            actual: job.z.len(),
        });
    }
    if job.output.len() != k * val_dim {
        return Err(GdnError::SliceLengthMismatch {
            name: "output",
            expected: k * val_dim,
            actual: job.output.len(),
        });
    }
    if job.a.len() != k * nv {
        return Err(GdnError::SliceLengthMismatch {
            name: "a",
            expected: k * nv,
            actual: job.a.len(),
        });
    }
    if job.b.len() != k * nv {
        return Err(GdnError::SliceLengthMismatch {
            name: "b",
            expected: k * nv,
            actual: job.b.len(),
        });
    }
    if job.conv_weight.len() != conv_dim * conv_k {
        return Err(GdnError::SliceLengthMismatch {
            name: "conv_weight",
            expected: conv_dim * conv_k,
            actual: job.conv_weight.len(),
        });
    }
    if job.a_param.len() != nv {
        return Err(GdnError::SliceLengthMismatch {
            name: "a_param",
            expected: nv,
            actual: job.a_param.len(),
        });
    }
    if job.dt_bias.len() != nv {
        return Err(GdnError::SliceLengthMismatch {
            name: "dt_bias",
            expected: nv,
            actual: job.dt_bias.len(),
        });
    }
    if job.norm_weight.len() != dv {
        return Err(GdnError::SliceLengthMismatch {
            name: "norm_weight",
            expected: dv,
            actual: job.norm_weight.len(),
        });
    }
    if !job.rms_norm_eps.is_finite() || job.rms_norm_eps <= 0.0 {
        return Err(GdnError::Math(MathError::InvalidEps));
    }
    if let Some(ref snap) = job.snapshot {
        if snap.col >= k {
            return Err(GdnError::SliceLengthMismatch {
                name: "snapshot.col",
                expected: k,
                actual: snap.col,
            });
        }
        if snap.conv_window.len() != conv_dim * conv_k {
            return Err(GdnError::SliceLengthMismatch {
                name: "snapshot.conv_window",
                expected: conv_dim * conv_k,
                actual: snap.conv_window.len(),
            });
        }
        if snap.recurrent_state.len() != nv * dk * dv {
            return Err(GdnError::SliceLengthMismatch {
                name: "snapshot.recurrent_state",
                expected: nv * dk * dv,
                actual: snap.recurrent_state.len(),
            });
        }
    }

    // Validate input finiteness and precompute all (col, vh) discretizations before mutating
    // either `conv_window` or `recurrent_state` so input errors leave state untouched.
    // SAFETY: runtime CPUID confirmed AVX2 + FMA in `execute_gdn_columns`.
    let inputs_finite = unsafe {
        all_finite_avx2(job.mixed_qkv_in)
            && all_finite_avx2(job.conv_weight)
            && all_finite_avx2(job.z)
            && all_finite_avx2(job.norm_weight)
    };
    if !inputs_finite {
        return Err(GdnError::Math(MathError::NonFiniteValue));
    }

    let mut discretized = [[(0.0_f32, 0.0_f32); MAX_GDN_V_HEADS]; MAX_BATCH_COLUMNS];
    for (col, disc_col) in discretized.iter_mut().take(k).enumerate() {
        let a_col = &job.a[col * nv..(col + 1) * nv];
        let b_col = &job.b[col * nv..(col + 1) * nv];
        for vh in 0..nv {
            disc_col[vh] = discretize_head(
                a_col[vh],
                b_col[vh],
                job.a_param[vh],
                job.dt_bias[vh],
                job.decay_convention,
            )?;
        }
    }

    let (conv_window, recurrent_state) = job.state.state_slices_mut();

    // 1. Evaluate all `k` columns of depthwise causal Conv1d + SiLU into `mixed_conv_scratch`
    //    before mutating `conv_window`, so any non-finite conv accumulator or activation aborts
    //    cleanly with both `conv_window` and `recurrent_state` untouched.
    let conv_tiles = conv_dim.div_ceil(CONV_CHANNEL_TILE);
    let conv_scratch = &mut job.mixed_conv_scratch[..k * conv_dim];
    let conv_scratch_ptr = DisjointMutF32Ptr(conv_scratch.as_mut_ptr());
    let conv_non_finite = AtomicBool::new(false);
    let mixed_qkv_in = job.mixed_qkv_in;
    let conv_weight = job.conv_weight;
    let conv_win_ro: &[f32] = conv_window;

    let run_conv_tile = |tile_idx: usize| {
        let ch_start = tile_idx * CONV_CHANNEL_TILE;
        let ch_end = (ch_start + CONV_CHANNEL_TILE).min(conv_dim);
        let conv_scratch_ptr = &conv_scratch_ptr;
        // SAFETY: runtime CPUID confirmed AVX2 + FMA; each tile writes only channels
        // `ch_start..ch_end` inside each column row `c * conv_dim + ch` (`ch < conv_dim`,
        // `c < k`), which are pairwise disjoint across `tile_idx`.
        let ok = unsafe {
            eval_conv1d_tile_avx2(
                conv_win_ro,
                mixed_qkv_in,
                conv_weight,
                conv_scratch_ptr.0,
                conv_dim,
                conv_k,
                k,
                ch_start,
                ch_end,
            )
        };
        if !ok {
            conv_non_finite.store(true, Ordering::Relaxed);
        }
    };
    pool.execute_indexed(conv_tiles, &run_conv_tile)
        .map_err(|_| GdnError::CapacityOverflow)?;
    if conv_non_finite.load(Ordering::Relaxed) {
        return Err(GdnError::Math(MathError::NonFiniteValue));
    }

    // 2. Execute all `k` columns of the recurrent delta rule + gated RMSNorm in parallel across
    //    the `nv` independent value heads (`vh in 0..nv`), keeping each head's `dk * dv` state
    //    resident in L2 cache across the entire batch.
    let head_state_elems = dk * dv;
    let rec_ptr = DisjointMutF32Ptr(recurrent_state.as_mut_ptr());
    let out_ptr = DisjointMutF32Ptr(job.output.as_mut_ptr());
    let snap_col = job.snapshot.as_ref().map(|s| s.col);
    let snap_rec_ptr = job
        .snapshot
        .as_mut()
        .map(|s| DisjointMutF32Ptr(s.recurrent_state.as_mut_ptr()));
    let mixed_conv_ro: &[f32] = conv_scratch;
    let z = job.z;
    let norm_weight = job.norm_weight;
    let head_mapping = job.head_mapping;
    let gate_act = job.gate_act;
    let rms_norm_eps = job.rms_norm_eps;
    let q_scale = 1.0_f32 / (dk as f32).sqrt();
    let rec_non_finite = AtomicBool::new(false);

    let run_value_head = |vh: usize| {
        let rec_ptr = &rec_ptr;
        let out_ptr = &out_ptr;
        let snap_rec_ptr = &snap_rec_ptr;
        // SAFETY: `vh < nv` is issued to at most one worker; `state_vh` (`[vh*dk*dv..(vh+1)*dk*dv]`),
        // `snap_vh`, and each column's output head (`[c*val_dim + vh*dv .. c*val_dim + (vh+1)*dv]`)
        // are pairwise disjoint across `vh`. Runtime CPUID confirmed AVX2 + FMA.
        let ok = unsafe {
            let state_vh = core::slice::from_raw_parts_mut(
                rec_ptr.0.add(vh * head_state_elems),
                head_state_elems,
            );
            let snap_vh = snap_rec_ptr.as_ref().map(|p| {
                core::slice::from_raw_parts_mut(p.0.add(vh * head_state_elems), head_state_elems)
            });
            eval_gdn_value_head_columns_avx2(
                vh,
                nk,
                dk,
                dv,
                key_dim,
                val_dim,
                conv_dim,
                group,
                k,
                q_scale,
                head_mapping,
                gate_act,
                rms_norm_eps,
                state_vh,
                snap_col,
                snap_vh,
                mixed_conv_ro,
                z,
                norm_weight,
                &discretized,
                out_ptr.0,
            )
        };
        if !ok {
            rec_non_finite.store(true, Ordering::Relaxed);
        }
    };
    pool.execute_indexed(nv, &run_value_head)
        .map_err(|_| GdnError::CapacityOverflow)?;
    if rec_non_finite.load(Ordering::Relaxed) {
        return Err(GdnError::Math(MathError::NonFiniteValue));
    }

    // 3. Commit post-step `conv_window` (and optional `snapshot.conv_window`) using the exact
    //    `timeline = [conv_window[0..conv_k], x_0, ..., x_{k-1}]` shift rule.
    if let Some(ref mut snap) = job.snapshot {
        let sc = snap.col;
        write_shifted_conv_window(
            conv_window,
            mixed_qkv_in,
            conv_dim,
            conv_k,
            sc + 1,
            snap.conv_window,
        );
    }
    advance_conv_window_in_place(conv_window, mixed_qkv_in, conv_dim, conv_k, k);
    Ok(())
}

#[cfg(target_arch = "x86_64")]
fn write_shifted_conv_window(
    conv_window: &[f32],
    mixed_qkv_in: &[f32],
    conv_dim: usize,
    conv_k: usize,
    shifts: usize,
    dst: &mut [f32],
) {
    for ch in 0..conv_dim {
        let win = &conv_window[ch * conv_k..(ch + 1) * conv_k];
        let out_win = &mut dst[ch * conv_k..(ch + 1) * conv_k];
        for (tap, slot) in out_win.iter_mut().enumerate() {
            let t = shifts + tap;
            *slot = if t < conv_k {
                win[t]
            } else {
                mixed_qkv_in[(t - conv_k) * conv_dim + ch]
            };
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn advance_conv_window_in_place(
    conv_window: &mut [f32],
    mixed_qkv_in: &[f32],
    conv_dim: usize,
    conv_k: usize,
    shifts: usize,
) {
    if shifts < conv_k {
        let keep = conv_k - shifts;
        for ch in 0..conv_dim {
            let win = &mut conv_window[ch * conv_k..(ch + 1) * conv_k];
            win.copy_within(shifts..conv_k, 0);
            for (c, slot) in win[keep..conv_k].iter_mut().enumerate() {
                *slot = mixed_qkv_in[c * conv_dim + ch];
            }
        }
    } else {
        let first_col = shifts - conv_k;
        for ch in 0..conv_dim {
            let win = &mut conv_window[ch * conv_k..(ch + 1) * conv_k];
            for (tap, slot) in win.iter_mut().enumerate() {
                *slot = mixed_qkv_in[(first_col + tap) * conv_dim + ch];
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_conv1d_tile_avx2(
    conv_window: &[f32],
    mixed_qkv_in: &[f32],
    conv_weight: &[f32],
    conv_out_ptr: *mut f32,
    conv_dim: usize,
    conv_k: usize,
    k: usize,
    ch_start: usize,
    ch_end: usize,
) -> bool {
    let mut all_ok = true;
    for ch in ch_start..ch_end {
        let win = &conv_window[ch * conv_k..(ch + 1) * conv_k];
        let w = &conv_weight[ch * conv_k..(ch + 1) * conv_k];
        for c in 0..k {
            let mut acc = 0.0_f32;
            for (tap, &wt) in w.iter().enumerate() {
                let t = c + 1 + tap;
                let sample = if t < conv_k {
                    win[t]
                } else {
                    mixed_qkv_in[(t - conv_k) * conv_dim + ch]
                };
                acc = wt.mul_add(sample, acc);
            }
            let y = silu(acc);
            if !acc.is_finite() || !y.is_finite() {
                all_ok = false;
            }
            // SAFETY: caller verified `c < k`, `ch < conv_dim`, and disjoint `[ch_start..ch_end)`.
            unsafe {
                *conv_out_ptr.add(c * conv_dim + ch) = y;
            }
        }
    }
    all_ok
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_gdn_value_head_columns_avx2(
    vh: usize,
    nk: usize,
    dk: usize,
    dv: usize,
    key_dim: usize,
    val_dim: usize,
    conv_dim: usize,
    group: usize,
    k: usize,
    q_scale: f32,
    head_mapping: GdnHeadMapping,
    gate_act: GdnOutputGateAct,
    rms_norm_eps: f32,
    state_vh: &mut [f32],
    snap_col: Option<usize>,
    mut snap_vh: Option<&mut [f32]>,
    mixed_conv: &[f32],
    z: &[f32],
    norm_weight: &[f32],
    discretized: &[[(f32, f32); MAX_GDN_V_HEADS]; MAX_BATCH_COLUMNS],
    out_base_ptr: *mut f32,
) -> bool {
    let kh = head_mapping.key_head(vh, nk, group);
    let mut q_norm_buf = [0.0_f32; MAX_GDN_HEAD_DIM];
    let mut k_norm_buf = [0.0_f32; MAX_GDN_HEAD_DIM];
    let mut kv_mem_buf = [0.0_f32; MAX_GDN_HEAD_DIM];
    let mut delta_buf = [0.0_f32; MAX_GDN_HEAD_DIM];
    let mut head_out_buf = [0.0_f32; MAX_GDN_HEAD_DIM];

    for (c, disc_col) in discretized.iter().take(k).enumerate() {
        let mc = &mixed_conv[c * conv_dim..(c + 1) * conv_dim];
        let q_raw = &mc[kh * dk..(kh + 1) * dk];
        let k_raw = &mc[key_dim + kh * dk..key_dim + (kh + 1) * dk];
        let v_vec = &mc[2 * key_dim + vh * dv..2 * key_dim + (vh + 1) * dv];

        let q_norm = &mut q_norm_buf[..dk];
        let k_norm = &mut k_norm_buf[..dk];
        if l2_norm(q_raw, QK_L2_NORM_EPS, q_norm).is_err() {
            return false;
        }
        for qv in q_norm.iter_mut() {
            *qv *= q_scale;
        }
        if l2_norm(k_raw, QK_L2_NORM_EPS, k_norm).is_err() {
            return false;
        }

        let (decay, beta) = disc_col[vh];

        let kv_mem = &mut kv_mem_buf[..dv];
        kv_mem.fill(0.0_f32);
        for (i, &ki) in k_norm.iter().enumerate() {
            let row = &mut state_vh[i * dv..(i + 1) * dv];
            for (s_ref, km_ref) in row.iter_mut().zip(kv_mem.iter_mut()) {
                let s = *s_ref * decay;
                *s_ref = s;
                *km_ref = s.mul_add(ki, *km_ref);
            }
        }

        let delta = &mut delta_buf[..dv];
        for ((d_ref, &vj), &km) in delta.iter_mut().zip(v_vec.iter()).zip(kv_mem.iter()) {
            *d_ref = (vj - km) * beta;
        }

        let head_out = &mut head_out_buf[..dv];
        head_out.fill(0.0_f32);
        for (i, (&ki, &qi)) in k_norm.iter().zip(q_norm.iter()).enumerate() {
            let row = &mut state_vh[i * dv..(i + 1) * dv];
            for ((s_ref, &dj), out_ref) in row.iter_mut().zip(delta.iter()).zip(head_out.iter_mut())
            {
                let updated = ki.mul_add(dj, *s_ref);
                *s_ref = updated;
                *out_ref = updated.mul_add(qi, *out_ref);
            }
        }

        if snap_col == Some(c)
            && let Some(ref mut dst_snap) = snap_vh
        {
            dst_snap.copy_from_slice(state_vh);
        }

        let z_head = &z[c * val_dim + vh * dv..c * val_dim + (vh + 1) * dv];
        // SAFETY: `c < k`, `vh < nv`, and `dst_head` spans `[c * val_dim + vh * dv .. + dv]`,
        // which is pairwise disjoint across `vh` and sequentially accessed across `c`.
        let dst_head =
            unsafe { core::slice::from_raw_parts_mut(out_base_ptr.add(c * val_dim + vh * dv), dv) };
        if rms_norm_gated_with_act(
            head_out,
            norm_weight,
            z_head,
            gate_act,
            rms_norm_eps,
            dst_head,
        )
        .is_err()
        {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use crate::CpuBackend;
    use fwe_core::config::LinearAttentionSpec;
    use fwe_core::gdn::{
        GdnColumnsJob, GdnDecayConvention, GdnError, GdnHeadMapping, GdnLayerState, GdnSnapshotOut,
    };
    use fwe_core::ops::{GdnOutputGateAct, MathError};
    use fwe_core::splitmix64::SplitMix64;
    use fwe_core::tensor::MAX_BATCH_COLUMNS;

    fn next_f32(rng: &mut SplitMix64, scale: f32) -> f32 {
        (((rng.next_u64() >> 32) as u32 & 0xffff) as f32 / 32768.0 - 1.0) * scale
    }

    #[test]
    fn tiled_avx2_gdn_matches_core_reference_bit_for_bit() -> Result<(), Box<dyn std::error::Error>>
    {
        let specs = [
            // Qwen4-like power-of-two AVX2 geometry (Sigmoid, NegExpA, Cyclic)
            (
                LinearAttentionSpec::new(4, 4, 128, 8, 128)?,
                GdnDecayConvention::NegExpA,
                GdnHeadMapping::Cyclic,
                GdnOutputGateAct::Sigmoid,
            ),
            // Qwen3.8-like 3:1 group ratio (Silu, LogA, Grouped)
            (
                LinearAttentionSpec::new(4, 2, 64, 6, 64)?,
                GdnDecayConvention::LogA,
                GdnHeadMapping::Grouped,
                GdnOutputGateAct::Silu,
            ),
            // Non-multiple-of-8 dimensions & 3-tap kernel
            (
                LinearAttentionSpec::new(3, 3, 19, 9, 23)?,
                GdnDecayConvention::NegExpA,
                GdnHeadMapping::Grouped,
                GdnOutputGateAct::Sigmoid,
            ),
        ];

        let mut rng = SplitMix64::new(0x6491_2026_1227_cafe);
        for (spec, decay_conv, head_map, gate_act) in specs {
            let conv_k = spec.conv_kernel_dim();
            let nv = spec.num_value_heads();
            let dk = spec.key_head_dim();
            let dv = spec.value_head_dim();
            let val_dim = nv * dv;
            let state_probe = GdnLayerState::new_boxed(spec)?;
            let conv_dim = state_probe.conv_dim();

            let conv_w: Vec<f32> = (0..conv_dim * conv_k)
                .map(|_| next_f32(&mut rng, 0.35))
                .collect();
            let a_param: Vec<f32> = (0..nv)
                .map(|_| match decay_conv {
                    GdnDecayConvention::LogA => next_f32(&mut rng, 1.2),
                    GdnDecayConvention::NegExpA => -next_f32(&mut rng, 1.5).abs() - 0.01,
                })
                .collect();
            let dt_bias: Vec<f32> = (0..nv).map(|_| next_f32(&mut rng, 0.25)).collect();
            let norm_w: Vec<f32> = (0..dv).map(|_| 0.8 + next_f32(&mut rng, 0.3)).collect();
            let init_conv: Vec<f32> = (0..conv_dim * conv_k)
                .map(|_| next_f32(&mut rng, 0.4))
                .collect();
            let init_rec: Vec<f32> = (0..nv * dk * dv).map(|_| next_f32(&mut rng, 0.2)).collect();

            for k in [1usize, 2, 3, 5, 8, MAX_BATCH_COLUMNS] {
                let qkv: Vec<f32> = (0..k * conv_dim).map(|_| next_f32(&mut rng, 0.9)).collect();
                let z: Vec<f32> = (0..k * val_dim).map(|_| next_f32(&mut rng, 1.4)).collect();
                let a: Vec<f32> = (0..k * nv).map(|_| next_f32(&mut rng, 2.0)).collect();
                let b: Vec<f32> = (0..k * nv).map(|_| next_f32(&mut rng, 2.0)).collect();
                let snap_cols: &[usize] = if k == 1 { &[0] } else { &[0, k / 2, k - 1] };

                for &snap_col in snap_cols {
                    let mut ref_state = GdnLayerState::new_boxed(spec)?;
                    ref_state.restore_state(&init_conv, &init_rec)?;
                    let mut ref_scratch = vec![0.0_f32; conv_dim];
                    let mut ref_out = vec![0.0_f32; k * val_dim];
                    let mut ref_snap_conv = vec![0.0_f32; conv_dim * conv_k];
                    let mut ref_snap_rec = vec![0.0_f32; nv * dk * dv];
                    {
                        let mut ref_job = GdnColumnsJob {
                            state: &mut ref_state,
                            k,
                            mixed_qkv_in: &qkv,
                            z: &z,
                            a: &a,
                            b: &b,
                            conv_weight: &conv_w,
                            a_param: &a_param,
                            dt_bias: &dt_bias,
                            norm_weight: &norm_w,
                            decay_convention: decay_conv,
                            head_mapping: head_map,
                            gate_act,
                            rms_norm_eps: 1e-6,
                            snapshot: Some(GdnSnapshotOut {
                                col: snap_col,
                                conv_window: &mut ref_snap_conv,
                                recurrent_state: &mut ref_snap_rec,
                            }),
                            mixed_conv_scratch: &mut ref_scratch,
                            output: &mut ref_out,
                        };
                        ref_job.execute_reference()?;
                    }

                    for threads in [1usize, 4, 16] {
                        let mut backend = CpuBackend::host_ddr5_profile_with_threads(64, threads)?;
                        let mut got_state = GdnLayerState::new_boxed(spec)?;
                        got_state.restore_state(&init_conv, &init_rec)?;
                        let mut got_scratch = vec![0.0_f32; k * conv_dim];
                        let mut got_out = vec![0.0_f32; k * val_dim];
                        let mut got_snap_conv = vec![0.0_f32; conv_dim * conv_k];
                        let mut got_snap_rec = vec![0.0_f32; nv * dk * dv];

                        let mut job = GdnColumnsJob {
                            state: &mut got_state,
                            k,
                            mixed_qkv_in: &qkv,
                            z: &z,
                            a: &a,
                            b: &b,
                            conv_weight: &conv_w,
                            a_param: &a_param,
                            dt_bias: &dt_bias,
                            norm_weight: &norm_w,
                            decay_convention: decay_conv,
                            head_mapping: head_map,
                            gate_act,
                            rms_norm_eps: 1e-6,
                            snapshot: Some(GdnSnapshotOut {
                                col: snap_col,
                                conv_window: &mut got_snap_conv,
                                recurrent_state: &mut got_snap_rec,
                            }),
                            mixed_conv_scratch: &mut got_scratch,
                            output: &mut got_out,
                        };
                        backend.execute_gdn_columns(&mut job)?;

                        for (idx, (&g, &w)) in got_out.iter().zip(&ref_out).enumerate() {
                            assert_eq!(
                                g.to_bits(),
                                w.to_bits(),
                                "out mismatch k={k} snap={snap_col} threads={threads} idx={idx}"
                            );
                        }
                        for (idx, (&g, &w)) in got_state
                            .conv_window()
                            .iter()
                            .zip(ref_state.conv_window())
                            .enumerate()
                        {
                            assert_eq!(g.to_bits(), w.to_bits(), "conv_window idx={idx}");
                        }
                        for (idx, (&g, &w)) in got_state
                            .recurrent_state()
                            .iter()
                            .zip(ref_state.recurrent_state())
                            .enumerate()
                        {
                            assert_eq!(g.to_bits(), w.to_bits(), "recurrent_state idx={idx}");
                        }
                        for (idx, (&g, &w)) in got_snap_conv.iter().zip(&ref_snap_conv).enumerate()
                        {
                            assert_eq!(g.to_bits(), w.to_bits(), "snap_conv idx={idx}");
                        }
                        for (idx, (&g, &w)) in got_snap_rec.iter().zip(&ref_snap_rec).enumerate() {
                            assert_eq!(g.to_bits(), w.to_bits(), "snap_rec idx={idx}");
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn tiled_avx2_gdn_errors_leave_state_untouched() -> Result<(), Box<dyn std::error::Error>> {
        let spec = LinearAttentionSpec::new(4, 2, 16, 4, 16)?;
        let mut backend = CpuBackend::host_ddr5_profile_with_threads(64, 4)?;
        let mut state = GdnLayerState::new_boxed(spec)?;
        let conv_dim = state.conv_dim();
        let val_dim = 4 * 16;
        let k = 4usize;

        let init_conv = vec![0.25_f32; conv_dim * 4];
        let init_rec = vec![-0.125_f32; 4 * 16 * 16];
        state.restore_state(&init_conv, &init_rec)?;

        let qkv = vec![0.5_f32; k * conv_dim];
        let mut bad_z = vec![0.5_f32; k * val_dim];
        bad_z[k * val_dim - 1] = f32::NAN;
        let a = vec![-1.0_f32; k * 4];
        let b = vec![0.5_f32; k * 4];
        let conv_w = vec![0.1_f32; conv_dim * 4];
        let a_param = vec![-0.3_f32; 4];
        let dt_bias = vec![0.0_f32; 4];
        let norm_w = vec![1.0_f32; 16];
        let mut scratch = vec![0.0_f32; k * conv_dim];
        let mut out = vec![0.0_f32; k * val_dim];

        let mut job = GdnColumnsJob {
            state: &mut state,
            k,
            mixed_qkv_in: &qkv,
            z: &bad_z,
            a: &a,
            b: &b,
            conv_weight: &conv_w,
            a_param: &a_param,
            dt_bias: &dt_bias,
            norm_weight: &norm_w,
            decay_convention: GdnDecayConvention::NegExpA,
            head_mapping: GdnHeadMapping::Cyclic,
            gate_act: GdnOutputGateAct::Sigmoid,
            rms_norm_eps: 1e-6,
            snapshot: None,
            mixed_conv_scratch: &mut scratch,
            output: &mut out,
        };
        assert_eq!(
            job.execute_reference(),
            Err(GdnError::Math(MathError::NonFiniteValue))
        );
        assert_eq!(job.state.conv_window(), init_conv.as_slice());
        assert_eq!(job.state.recurrent_state(), init_rec.as_slice());

        assert_eq!(
            backend.execute_gdn_columns(&mut job),
            Err(GdnError::Math(MathError::NonFiniteValue))
        );
        assert_eq!(state.conv_window(), init_conv.as_slice());
        assert_eq!(state.recurrent_state(), init_rec.as_slice());
        Ok(())
    }
}
