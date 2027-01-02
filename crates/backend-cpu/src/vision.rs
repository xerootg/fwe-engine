//! The `glm5v` vision tower's matrix products, convolutions and attention spread over the
//! [`CpuBackend`] worker pool.
//!
//! Every output value is computed by the same `fwe-core` function the single-threaded
//! [`SequentialVisionOps`](fwe_core::glm5_vision_tower::SequentialVisionOps) calls, on the same
//! inputs; only which thread computes which value changes. So the results carry the same bits at
//! any thread count.

use fwe_core::glm5_vision_tower::{
    Glm5VisionTowerError, VisionAttnPrecision, VisionAttnTile, VisionMatrix, VisionMatrixOps,
    VisionTensorSlice, VisionVector, attend_one_query, check_attention, check_convolution,
    check_projection, convolve_one, gather_head_major_kv, prepare_convolution_input,
    prepare_convolution_kernel, prepare_projection_input, project_one,
};

use crate::CpuBackend;

/// Target work-item count multiplier per worker thread for output-buffer partitioning.
const CHUNKS_PER_THREAD: usize = 4;

/// [`VisionMatrixOps`] over a [`CpuBackend`]'s worker pool: projections, convolutions and
/// attention partition the output buffer into a worker-count-bounded set of contiguous chunks.
///
/// Reusable buffers live in a [`CpuVisionScratch`]: owned by the ops ([`Self::new`], dropped
/// with them) or borrowed ([`Self::with_scratch`]) so they carry over from image to image.
#[derive(Debug)]
pub struct CpuVisionOps<'a> {
    backend: &'a mut CpuBackend,
    scratch: ScratchSlot<'a>,
}

#[derive(Debug)]
enum ScratchSlot<'a> {
    Owned(CpuVisionScratch),
    Borrowed(&'a mut CpuVisionScratch),
}

impl<'a> CpuVisionOps<'a> {
    /// Ops with their own scratch, freed when they are dropped.
    #[must_use]
    pub fn new(backend: &'a mut CpuBackend) -> Self {
        Self {
            backend,
            scratch: ScratchSlot::Owned(CpuVisionScratch::new()),
        }
    }

    /// Ops that reuse `scratch`: keep it next to the [`Glm5VisionScratch`] of an encoding thread
    /// and a warm call at the same or a smaller image size allocates no attention or kernel
    /// buffers.
    ///
    /// [`Glm5VisionScratch`]: fwe_core::glm5_vision_tower::Glm5VisionScratch
    #[must_use]
    pub const fn with_scratch(
        backend: &'a mut CpuBackend,
        scratch: &'a mut CpuVisionScratch,
    ) -> Self {
        Self {
            backend,
            scratch: ScratchSlot::Borrowed(scratch),
        }
    }

    /// The scratch these ops use.
    #[must_use]
    pub fn scratch(&self) -> &CpuVisionScratch {
        match &self.scratch {
            ScratchSlot::Owned(s) => s,
            ScratchSlot::Borrowed(s) => s,
        }
    }

    fn parts(&mut self) -> (&mut CpuBackend, &mut CpuVisionScratch) {
        let scratch = match &mut self.scratch {
            ScratchSlot::Owned(s) => s,
            ScratchSlot::Borrowed(s) => &mut **s,
        };
        (&mut *self.backend, scratch)
    }
}

/// Buffers [`CpuVisionOps`] reuses across calls: head-major keys and values, one attention tile
/// per work item and a `Bf16` convolution kernel widened to `F32`. They grow to the largest
/// shape seen and keep their capacity.
#[derive(Debug, Clone, Default)]
pub struct CpuVisionScratch {
    k_heads: Vec<f32>,
    v_heads: Vec<f32>,
    tiles: Vec<VisionAttnTile>,
    widened_kernel: Vec<f32>,
}

impl CpuVisionScratch {
    /// Empty buffers; they grow on first use.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Bytes of buffer capacity currently held.
    #[must_use]
    pub fn capacity(&self) -> usize {
        let f32s = self.k_heads.capacity()
            + self.v_heads.capacity()
            + self.widened_kernel.capacity()
            + self
                .tiles
                .iter()
                .map(VisionAttnTile::capacity)
                .sum::<usize>();
        f32s * size_of::<f32>() + self.tiles.capacity() * size_of::<VisionAttnTile>()
    }

    /// At least `count` tiles sized for heads of `d_head` values; new tiles are only allocated
    /// when `count` grows, and a tile's buffer only when `d_head` does.
    fn tiles_of(
        tiles: &mut Vec<VisionAttnTile>,
        count: usize,
        d_head: usize,
    ) -> Result<&mut [VisionAttnTile], Glm5VisionTowerError> {
        if tiles.len() < count {
            tiles.resize_with(count, VisionAttnTile::default);
        }
        let tiles = &mut tiles[..count];
        for tile in tiles.iter_mut() {
            tile.set_head_width(d_head)?;
        }
        Ok(tiles)
    }
}

/// One contiguous slice of a `[n_cols][rows]` output buffer and the first error its computation met.
struct OutChunk<'o> {
    offset: usize,
    out: &'o mut [f32],
    err: Option<Glm5VisionTowerError>,
}

/// Partitions `out` (`[n_cols][rows]`) into at most `n_threads.max(1) * CHUNKS_PER_THREAD`
/// contiguous mutable slices so work-item descriptor count is bounded by the worker count.
fn partition_output(out: &mut [f32], n_threads: usize) -> Vec<OutChunk<'_>> {
    if out.is_empty() {
        return Vec::new();
    }
    let max_chunks = n_threads.max(1).saturating_mul(CHUNKS_PER_THREAD);
    let per_chunk = out.len().div_ceil(max_chunks).max(1);
    let n_chunks = out.len().div_ceil(per_chunk);
    let mut items = Vec::with_capacity(n_chunks);
    for (idx, chunk) in out.chunks_mut(per_chunk).enumerate() {
        items.push(OutChunk {
            offset: idx * per_chunk,
            out: chunk,
            err: None,
        });
    }
    items
}

fn first_error(items: Vec<OutChunk<'_>>) -> Result<(), Glm5VisionTowerError> {
    match items.into_iter().find_map(|i| i.err) {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

impl VisionMatrixOps for CpuVisionOps<'_> {
    fn project_columns(
        &mut self,
        weight: VisionMatrix<'_>,
        input: &[f32],
        n_cols: usize,
        bias: Option<VisionVector<'_>>,
        bf16_in_scratch: &mut [u16],
        out: &mut [f32],
    ) -> Result<(), Glm5VisionTowerError> {
        check_projection(weight, input, n_cols, bias, bf16_in_scratch, out)?;
        prepare_projection_input(weight, input, bf16_in_scratch)?;
        let (backend, _) = self.parts();
        let rows = weight.rows();
        let cols = weight.cols();
        let quantized: &[u16] = bf16_in_scratch;
        let is_bf16 = matches!(weight.slice(), VisionTensorSlice::Bf16(_));
        let mut items = partition_output(out, backend.num_threads());
        backend.for_each_mut(&mut items, &|_, item: &mut OutChunk<'_>| {
            let mut col = item.offset / rows;
            let mut row = item.offset % rows;
            for o in item.out.iter_mut() {
                let x = &input[col * cols..(col + 1) * cols];
                let xq = if is_bf16 {
                    &quantized[col * cols..(col + 1) * cols]
                } else {
                    &[][..]
                };
                match project_one(weight, row, x, xq, bias) {
                    Ok(v) => *o = v,
                    Err(e) => {
                        item.err = Some(e);
                        return;
                    }
                }
                row += 1;
                if row == rows {
                    row = 0;
                    col += 1;
                }
            }
        })?;
        first_error(items)
    }

    fn convolve_columns(
        &mut self,
        kernel: VisionMatrix<'_>,
        im2col: &[f32],
        n_cols: usize,
        f16_scratch: &mut [u16],
        out: &mut [f32],
    ) -> Result<(), Glm5VisionTowerError> {
        check_convolution(kernel, im2col, n_cols, f16_scratch, out)?;
        prepare_convolution_input(kernel, im2col, f16_scratch)?;
        let (backend, scratch) = self.parts();
        prepare_convolution_kernel(kernel, &mut scratch.widened_kernel);
        let widened: &[f32] = &scratch.widened_kernel;
        let rows = kernel.rows();
        let cols = kernel.cols();
        let halves: &[u16] = f16_scratch;
        let is_f32 = matches!(kernel.slice(), VisionTensorSlice::F32(_));
        let mut items = partition_output(out, backend.num_threads());
        backend.for_each_mut(&mut items, &|_, item: &mut OutChunk<'_>| {
            let mut col = item.offset / rows;
            let mut row = item.offset % rows;
            for o in item.out.iter_mut() {
                let x = &im2col[col * cols..(col + 1) * cols];
                let xh = if is_f32 {
                    &halves[col * cols..(col + 1) * cols]
                } else {
                    &[][..]
                };
                match convolve_one(kernel, row, x, xh, widened) {
                    Ok(v) => *o = v,
                    Err(e) => {
                        item.err = Some(e);
                        return;
                    }
                }
                row += 1;
                if row == rows {
                    row = 0;
                    col += 1;
                }
            }
        })?;
        first_error(items)
    }

    fn attend_full(
        &mut self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        n_patches: usize,
        n_heads: usize,
        d_head: usize,
        scale: f32,
        precision: VisionAttnPrecision,
        out: &mut [f32],
    ) -> Result<(), Glm5VisionTowerError> {
        check_attention(q, k, v, n_patches, n_heads, d_head, out)?;
        let (backend, scratch) = self.parts();
        gather_head_major_kv(
            k,
            v,
            n_patches,
            n_heads,
            d_head,
            precision,
            &mut scratch.k_heads,
            &mut scratch.v_heads,
        )?;
        let width = n_heads * d_head;
        let head_len = n_patches * d_head;
        // Up to `CHUNKS_PER_THREAD` blocks of query patches per worker thread.
        let per_item = n_patches
            .div_ceil(backend.num_threads().max(1) * CHUNKS_PER_THREAD)
            .max(1);
        let n_items = n_patches.div_ceil(per_item);
        let CpuVisionScratch {
            k_heads,
            v_heads,
            tiles,
            ..
        } = scratch;
        let tiles = CpuVisionScratch::tiles_of(tiles, n_items, d_head)?;
        let mut items: Vec<AttnItem<'_>> = out
            .chunks_mut(per_item * width)
            .zip(tiles.iter_mut())
            .enumerate()
            .map(|(i, (chunk, tile))| AttnItem {
                first: i * per_item,
                out: chunk,
                tile,
                err: None,
            })
            .collect();
        let (k_heads, v_heads): (&[f32], &[f32]) = (k_heads, v_heads);
        backend.for_each_mut(&mut items, &|_, item: &mut AttnItem<'_>| {
            for (r, out_row) in item.out.chunks_exact_mut(width).enumerate() {
                let p = item.first + r;
                let q_row = &q[p * width..(p + 1) * width];
                for (h, out_head) in out_row.chunks_exact_mut(d_head).enumerate() {
                    if let Err(e) = attend_one_query(
                        &q_row[h * d_head..(h + 1) * d_head],
                        &k_heads[h * head_len..(h + 1) * head_len],
                        &v_heads[h * head_len..(h + 1) * head_len],
                        n_patches,
                        scale,
                        precision,
                        item.tile,
                        out_head,
                    ) {
                        item.err = Some(e);
                        return;
                    }
                }
            }
        })?;
        match items.into_iter().find_map(|i| i.err) {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

/// One block of query patches of an attention call, with its own tile.
struct AttnItem<'o> {
    first: usize,
    out: &'o mut [f32],
    tile: &'o mut VisionAttnTile,
    err: Option<Glm5VisionTowerError>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use fwe_core::glm5_mla::FA_TILE;
    use fwe_core::glm5_vision::{Glm5VisionConfig, RgbImage, preprocess_glm5_image};
    use fwe_core::glm5_vision_tower::{
        Glm5VisionBlock, Glm5VisionScratch, Glm5VisionTowerTensors, OwnedGlm5VisionTower,
        OwnedVisionMatrix, OwnedVisionVector, SequentialVisionOps, VisionTensorData,
        encode_glm5_preprocessed_image,
    };
    use fwe_core::quant::f32_to_bf16;
    use fwe_core::splitmix64::SplitMix64;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    fn draws(seed: u64, len: usize) -> Vec<f32> {
        let mut rng = SplitMix64::new(seed);
        (0..len)
            .map(|_| ((rng.next_u64() >> 40) as f32 / (1_u32 << 24) as f32) * 2.0 - 1.0)
            .collect()
    }

    fn bits(x: &[f32]) -> Vec<u32> {
        x.iter().map(|v| v.to_bits()).collect()
    }

    #[test]
    fn products_and_convolutions_match_sequential_bits_at_any_thread_count() -> TestResult {
        // Non-power-of-two row, feature and column counts so chunk boundaries fall mid-column.
        let (rows, cols, n_cols) = (130, 37, 9);
        let wf = draws(1, rows * cols);
        let wb: Vec<u16> = draws(2, rows * cols)
            .iter()
            .map(|&v| f32_to_bf16(v))
            .collect();
        let bias = draws(3, rows);
        let input = draws(4, n_cols * cols);
        let f32_matrix = VisionMatrix::new(rows, cols, VisionTensorSlice::F32(&wf))?;
        let bf16_matrix = VisionMatrix::new(rows, cols, VisionTensorSlice::Bf16(&wb))?;
        let bias = VisionVector::new(VisionTensorSlice::F32(&bias))?;
        for threads in [1, 3, 4] {
            let mut backend = CpuBackend::host_ddr5_profile_with_threads(64, threads)?;
            for matrix in [f32_matrix, bf16_matrix] {
                let mut want = vec![0.0_f32; n_cols * rows];
                let mut got = vec![0.0_f32; n_cols * rows];
                let mut s1 = vec![0_u16; input.len()];
                let mut s2 = vec![0_u16; input.len()];
                let mut seq = SequentialVisionOps::new();
                seq.project_columns(matrix, &input, n_cols, Some(bias), &mut s1, &mut want)?;
                CpuVisionOps::new(&mut backend).project_columns(
                    matrix,
                    &input,
                    n_cols,
                    Some(bias),
                    &mut s2,
                    &mut got,
                )?;
                assert_eq!(bits(&got), bits(&want), "projection, {threads} threads");
                seq.convolve_columns(matrix, &input, n_cols, &mut s1, &mut want)?;
                CpuVisionOps::new(&mut backend)
                    .convolve_columns(matrix, &input, n_cols, &mut s2, &mut got)?;
                assert_eq!(bits(&got), bits(&want), "convolution, {threads} threads");
            }
            let mut short = vec![0.0_f32; 3];
            assert!(
                CpuVisionOps::new(&mut backend)
                    .project_columns(f32_matrix, &input, n_cols, None, &mut [], &mut short)
                    .is_err()
            );
        }
        Ok(())
    }

    #[test]
    fn attention_matches_sequential_bits_at_any_thread_count() -> TestResult {
        let (heads, d) = (2, 16);
        for n_patches in [7, 64, 150] {
            let len = n_patches * heads * d;
            let (q, k, v) = (draws(10, len), draws(11, len), draws(12, len));
            for precision in [VisionAttnPrecision::F16Kv, VisionAttnPrecision::F32] {
                let mut want = vec![0.0_f32; len];
                SequentialVisionOps::new()
                    .attend_full(&q, &k, &v, n_patches, heads, d, 0.25, precision, &mut want)?;
                for threads in [1, 3, 4] {
                    let mut backend = CpuBackend::host_ddr5_profile_with_threads(64, threads)?;
                    let mut got = vec![0.0_f32; len];
                    CpuVisionOps::new(&mut backend)
                        .attend_full(&q, &k, &v, n_patches, heads, d, 0.25, precision, &mut got)?;
                    assert_eq!(
                        bits(&got),
                        bits(&want),
                        "{n_patches} patches, {threads} threads"
                    );
                }
            }
        }
        Ok(())
    }

    /// A random tower: patch 2, merge 2, width 8 in two heads of 4, one block, projection 8.
    /// Every block and projector matrix is `Bf16`; the alternate patch kernel and the merger are
    /// `Bf16` too, so the widened-kernel convolution path runs.
    fn two_head_tower() -> Result<OwnedGlm5VisionTower, Box<dyn std::error::Error>> {
        let cfg = Glm5VisionConfig::new(
            2, 2, 16, 8, 8, 1, 2, 8, 8, 16, 4096, 10.0, 1e-6, 10_000.0, [0.0; 3], [1.0; 3],
        )?;
        let mut seed = 100;
        let mut mat = |rows: usize, cols: usize, bf16: bool| {
            seed += 1;
            let v = draws(seed, rows * cols);
            let data = if bf16 {
                VisionTensorData::Bf16(v.iter().map(|&x| f32_to_bf16(x * 0.5)).collect())
            } else {
                VisionTensorData::F32(v.iter().map(|&x| x * 0.5).collect())
            };
            OwnedVisionMatrix::new(rows, cols, data)
        };
        let mut seed = 200;
        let mut vec_of = |len: usize, centre: f32| {
            seed += 1;
            let v: Box<[f32]> = draws(seed, len).iter().map(|d| centre + 0.25 * d).collect();
            OwnedVisionVector::new(VisionTensorData::F32(v))
        };
        let block = Glm5VisionBlock {
            ln1: vec_of(8, 1.0)?,
            attn_qkv: mat(24, 8, true)?,
            attn_qkv_bias: vec_of(24, 0.0)?,
            attn_q_norm: vec_of(4, 1.0)?,
            attn_k_norm: vec_of(4, 1.0)?,
            attn_out: mat(8, 8, true)?,
            attn_out_bias: vec_of(8, 0.0)?,
            ln2: vec_of(8, 1.0)?,
            ffn_gate: mat(8, 8, true)?,
            ffn_gate_bias: vec_of(8, 0.0)?,
            ffn_up: mat(8, 8, true)?,
            ffn_up_bias: vec_of(8, 0.0)?,
            ffn_down: mat(8, 8, true)?,
            ffn_down_bias: vec_of(8, 0.0)?,
        };
        let tensors = Glm5VisionTowerTensors {
            patch_embd: mat(8, 12, false)?,
            patch_embd_alt: mat(8, 12, true)?,
            patch_embd_bias: vec_of(8, 0.0)?,
            blocks: vec![block],
            post_ln: vec_of(8, 1.0)?,
            patch_merger: mat(8, 32, true)?,
            patch_merger_bias: vec_of(8, 0.0)?,
            fc: mat(8, 8, true)?,
            post_norm: vec_of(8, 1.0)?,
            post_norm_bias: vec_of(8, 0.0)?,
            mm_gate: mat(8, 8, true)?,
            mm_up: mat(8, 8, true)?,
            mm_down: mat(8, 8, true)?,
        };
        Ok(OwnedGlm5VisionTower::new(cfg, tensors)?)
    }

    fn test_image(w: u32, h: u32) -> Result<RgbImage, Box<dyn std::error::Error>> {
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                for c in 0..3 {
                    rgb.push(((x * 37 + y * 101 + c * 67 + (x * y) % 251) & 255) as u8);
                }
            }
        }
        Ok(RgbImage::new(w, h, rgb)?)
    }

    #[test]
    fn two_head_tower_matches_sequential_bits_on_both_attention_paths() -> TestResult {
        let tower = two_head_tower()?;
        let weights = tower.weights();
        assert_eq!(weights.config().head_count(), 2);
        let img = test_image(40, 32)?;
        let tiled = preprocess_glm5_image(&img, weights.config())?;
        let one_query =
            preprocess_glm5_image(&img, &weights.config().with_token_budget(Some(1), Some(4))?)?;
        for (pre, tiled_path) in [(&tiled, true), (&one_query, false)] {
            let n_patches = pre.n_output_tokens() as usize * 4;
            assert_eq!(n_patches >= FA_TILE, tiled_path, "{n_patches} patches");
            for precision in [VisionAttnPrecision::F16Kv, VisionAttnPrecision::F32] {
                let want = encode_glm5_preprocessed_image(
                    &weights,
                    pre,
                    precision,
                    &mut SequentialVisionOps::new(),
                    &mut Glm5VisionScratch::new(),
                )?;
                for threads in [1, 3, 4] {
                    let mut backend = CpuBackend::host_ddr5_profile_with_threads(64, threads)?;
                    let got = encode_glm5_preprocessed_image(
                        &weights,
                        pre,
                        precision,
                        &mut CpuVisionOps::new(&mut backend),
                        &mut Glm5VisionScratch::new(),
                    )?;
                    let differing = bits(&got)
                        .iter()
                        .zip(bits(&want))
                        .filter(|(a, b)| **a != *b)
                        .count();
                    assert_eq!(got.len(), want.len());
                    assert_eq!(
                        differing, 0,
                        "{n_patches} patches, {precision:?}, {threads} threads"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn warm_calls_reuse_the_scratch_capacity() -> TestResult {
        let tower = two_head_tower()?;
        let weights = tower.weights();
        let img = test_image(40, 32)?;
        let large = preprocess_glm5_image(&img, weights.config())?;
        let small =
            preprocess_glm5_image(&img, &weights.config().with_token_budget(Some(1), Some(4))?)?;
        let mut backend = CpuBackend::host_ddr5_profile_with_threads(64, 3)?;
        let mut scratch = CpuVisionScratch::new();
        let mut activations = Glm5VisionScratch::new();
        let mut encode = |pre, scratch: &mut CpuVisionScratch, activations: &mut _| {
            encode_glm5_preprocessed_image(
                &weights,
                pre,
                VisionAttnPrecision::F16Kv,
                &mut CpuVisionOps::with_scratch(&mut backend, scratch),
                activations,
            )
        };
        let first = encode(&large, &mut scratch, &mut activations)?;
        let capacity = scratch.capacity();
        let bytes = activations.allocated_bytes();
        let without_tile_rows = (scratch.k_heads.capacity()
            + scratch.v_heads.capacity()
            + scratch.widened_kernel.capacity())
            * size_of::<f32>()
            + scratch.tiles.capacity() * size_of::<VisionAttnTile>();
        assert!(
            capacity > without_tile_rows,
            "tile row buffer capacity is accounted for"
        );
        let second = encode(&large, &mut scratch, &mut activations)?;
        assert_eq!(bits(&second), bits(&first));
        assert_eq!(scratch.capacity(), capacity, "same shape");
        assert_eq!(activations.allocated_bytes(), bytes, "same shape");
        encode(&small, &mut scratch, &mut activations)?;
        assert_eq!(scratch.capacity(), capacity, "smaller shape");
        assert_eq!(activations.allocated_bytes(), bytes, "smaller shape");
        // Owned scratch starts empty and is reachable for inspection.
        assert_eq!(CpuVisionOps::new(&mut backend).scratch().capacity(), 0);

        // `partition_output` stays bounded by `n_threads.max(1) * CHUNKS_PER_THREAD` and covers
        // the output slice contiguously without gaps.
        let mut sample = vec![0.0_f32; 1_170];
        for n_threads in [0, 1, 3, 22] {
            let chunks = partition_output(&mut sample, n_threads);
            assert!(chunks.len() <= n_threads.max(1) * CHUNKS_PER_THREAD);
            let mut next = 0usize;
            for c in &chunks {
                assert_eq!(c.offset, next);
                next += c.out.len();
            }
            assert_eq!(next, 1_170);
        }
        assert!(partition_output(&mut [], 4).is_empty());
        Ok(())
    }
}
