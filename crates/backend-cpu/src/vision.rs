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
    prepare_projection_input, project_one,
};

use crate::CpuBackend;

/// Output rows one work item of a projection or convolution computes for one column.
const ROW_BLOCK: usize = 64;

/// [`VisionMatrixOps`] over a [`CpuBackend`]'s worker pool: projections and convolutions split
/// into (column, block of output rows) items, attention into blocks of query patches.
#[derive(Debug)]
pub struct CpuVisionOps<'a>(pub &'a mut CpuBackend);

/// One block of outputs and the first error its computation met.
struct Item<'o> {
    col: usize,
    row0: usize,
    out: &'o mut [f32],
    err: Option<Glm5VisionTowerError>,
}

/// Splits `out` (`[n_cols][rows]`) into items of at most [`ROW_BLOCK`] rows of one column.
fn row_items(out: &mut [f32], rows: usize) -> Vec<Item<'_>> {
    let mut items = Vec::with_capacity(out.len() / rows.max(1) * rows.div_ceil(ROW_BLOCK));
    for (col, column) in out.chunks_exact_mut(rows).enumerate() {
        for (block, chunk) in column.chunks_mut(ROW_BLOCK).enumerate() {
            items.push(Item {
                col,
                row0: block * ROW_BLOCK,
                out: chunk,
                err: None,
            });
        }
    }
    items
}

fn first_error(items: Vec<Item<'_>>) -> Result<(), Glm5VisionTowerError> {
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
        let cols = weight.cols();
        let quantized: &[u16] = bf16_in_scratch;
        let is_bf16 = matches!(weight.slice(), VisionTensorSlice::Bf16(_));
        let mut items = row_items(out, weight.rows());
        self.0.for_each_mut(&mut items, &|_, item: &mut Item<'_>| {
            let x = &input[item.col * cols..(item.col + 1) * cols];
            let xq = if is_bf16 {
                &quantized[item.col * cols..(item.col + 1) * cols]
            } else {
                &[][..]
            };
            for (i, o) in item.out.iter_mut().enumerate() {
                match project_one(weight, item.row0 + i, x, xq, bias) {
                    Ok(v) => *o = v,
                    Err(e) => {
                        item.err = Some(e);
                        return;
                    }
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
        let cols = kernel.cols();
        let halves: &[u16] = f16_scratch;
        let is_f32 = matches!(kernel.slice(), VisionTensorSlice::F32(_));
        let mut items = row_items(out, kernel.rows());
        self.0.for_each_mut(&mut items, &|_, item: &mut Item<'_>| {
            let x = &im2col[item.col * cols..(item.col + 1) * cols];
            let xh = if is_f32 {
                &halves[item.col * cols..(item.col + 1) * cols]
            } else {
                &[][..]
            };
            let mut widened = Vec::new();
            for (i, o) in item.out.iter_mut().enumerate() {
                match convolve_one(kernel, item.row0 + i, x, xh, &mut widened) {
                    Ok(v) => *o = v,
                    Err(e) => {
                        item.err = Some(e);
                        return;
                    }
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
        let (mut k_heads, mut v_heads) = (Vec::new(), Vec::new());
        gather_head_major_kv(
            k,
            v,
            n_patches,
            n_heads,
            d_head,
            precision,
            &mut k_heads,
            &mut v_heads,
        );
        let width = n_heads * d_head;
        let head_len = n_patches * d_head;
        // About four blocks of query patches per thread.
        let per_item = n_patches.div_ceil(self.0.num_threads().max(1) * 4).max(1);
        let mut items: Vec<Item<'_>> = out
            .chunks_mut(per_item * width)
            .enumerate()
            .map(|(i, chunk)| Item {
                col: i * per_item,
                row0: 0,
                out: chunk,
                err: None,
            })
            .collect();
        let (k_heads, v_heads) = (&k_heads, &v_heads);
        self.0.for_each_mut(&mut items, &|_, item: &mut Item<'_>| {
            let mut tile = VisionAttnTile::new(d_head);
            for (r, out_row) in item.out.chunks_exact_mut(width).enumerate() {
                let p = item.col + r;
                let q_row = &q[p * width..(p + 1) * width];
                for (h, out_head) in out_row.chunks_exact_mut(d_head).enumerate() {
                    if let Err(e) = attend_one_query(
                        &q_row[h * d_head..(h + 1) * d_head],
                        &k_heads[h * head_len..(h + 1) * head_len],
                        &v_heads[h * head_len..(h + 1) * head_len],
                        n_patches,
                        scale,
                        precision,
                        &mut tile,
                        out_head,
                    ) {
                        item.err = Some(e);
                        return;
                    }
                }
            }
        })?;
        first_error(items)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fwe_core::glm5_vision_tower::SequentialVisionOps;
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
        // 130 rows: two whole row blocks and a short one; 37 input values (not a whole SIMD step).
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
                CpuVisionOps(&mut backend).project_columns(
                    matrix,
                    &input,
                    n_cols,
                    Some(bias),
                    &mut s2,
                    &mut got,
                )?;
                assert_eq!(bits(&got), bits(&want), "projection, {threads} threads");
                seq.convolve_columns(matrix, &input, n_cols, &mut s1, &mut want)?;
                CpuVisionOps(&mut backend)
                    .convolve_columns(matrix, &input, n_cols, &mut s2, &mut got)?;
                assert_eq!(bits(&got), bits(&want), "convolution, {threads} threads");
            }
            let mut short = vec![0.0_f32; 3];
            assert!(
                CpuVisionOps(&mut backend)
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
                    CpuVisionOps(&mut backend)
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
}
