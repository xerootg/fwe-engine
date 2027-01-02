//! Host CPU backend executing K-column IQ4_XS x Q8_K row slices.
//!
//! Combines a persistent zero-lock P-core worker pool with bit-exact AVX2 + FMA decode-once
//! K-column kernels, matching `fwe_core::quant::vec_dot_iq4_xs_q8_k` bit-for-bit.

pub(crate) mod gdn_x86;
pub(crate) mod gqa_x86;
pub(crate) mod pool;
pub(crate) mod qsa_x86;

/// Largest `k * top_k` slot count the grouped MoE batch dispatch accepts in one call.
pub use crate::pool::MAX_MOE_BATCH_SLOTS;
pub use crate::pool::moe_swiglu_merge_rows;
pub(crate) mod scalar_fma_x86;
pub(crate) mod simd_mixed_x86;
pub(crate) mod simd_x86;

use fwe_core::attention::{AttentionError, KvCacheView, KvPrecision, SparseGqaColumn};
use fwe_core::backend::{
    BackendError, DeviceCapabilities, MemoryTopology, RowSliceBackend, RowSliceJob,
};
use fwe_core::config::AttentionSpec;
use fwe_core::gdn::{GdnColumnsJob, GdnError};
use fwe_core::ggml_quant::QuantType;
use fwe_core::quant::{Iq4XsBlock, Q8KBlock};
use fwe_core::qwen4::{QsaIndexerColumn, QsaIndexerSpec, Qwen4Error};
use fwe_core::reference_order::ReferenceOrder;
use fwe_core::tensor::{ColumnBatch, DeviceKind, MAX_BATCH_COLUMNS, WeightFormat};

use crate::gqa_x86::{
    MAX_GQA_GROUP_SIZE, MAX_KV_SEQ_SPLITS, MAX_PREALLOC_HEAD_DIM, MAX_PREALLOC_KV_HEADS,
    MAX_SCALAR_HEAD_DIM, merge_gqa_partials, partial_head_stride,
};
use crate::pool::RowWorkerPool;
use crate::simd_x86::has_avx2_fma;

/// Compile-time floating-point reference order implemented by `fwe-backend-cpu` on GGML models.
pub const REFERENCE_ORDER: ReferenceOrder = ReferenceOrder::GgmlCpuNeon;

/// Default worker thread count targeting DDR5 bandwidth saturation on workstation P-cores.
pub const DEFAULT_CPU_THREADS: usize = 8;

/// Returns a short compile- and runtime-resolved label identifying the active host CPU
/// reduction kernel (`"neon"`, `"avx2-fma"`, or `"scalar"`) for cache compatibility keys.
#[must_use]
pub fn active_cpu_kernel_label() -> &'static str {
    if cfg!(target_arch = "aarch64") {
        "neon"
    } else if has_avx2_fma() {
        "avx2-fma"
    } else {
        "scalar"
    }
}

/// Quantized 3D MoE expert projection (`[in_dim, out_dim, num_experts]`) slice view.
#[derive(Debug, Clone, Copy)]
pub enum MoeExpertMatrix<'a> {
    /// Contiguous IQ4_XS super-block stream paired with pre-quantized Q8_K activations.
    Iq4Xs {
        blocks: &'a [Iq4XsBlock],
        sb_per_row: usize,
    },
    /// Zero-copy per-expert byte-record slices containing 2-byte-aligned little-endian IQ4_XS
    /// super-blocks starting at `byte_offset` inside each record.
    Iq4XsRecords {
        records: &'a [&'a [u8]],
        byte_offset: usize,
        sb_per_row: usize,
    },
    /// Contiguous raw GGML mixed-quantized byte stream paired with F32 activations.
    Mixed {
        qtype: QuantType,
        raw: &'a [u8],
        row_bytes: usize,
    },
    /// Zero-copy per-expert byte-record slices containing raw GGML mixed-quantized rows starting
    /// at `byte_offset` inside each record.
    MixedRecords {
        qtype: QuantType,
        records: &'a [&'a [u8]],
        byte_offset: usize,
        row_bytes: usize,
    },
}

/// Pending completion token for `CpuBackend`.
#[derive(Debug, Clone, Copy)]
pub struct CpuPending {
    output_len: usize,
}

/// Zero-allocation host CPU matmul backend with persistent worker pool and pre-allocated scratch.
#[derive(Debug)]
pub struct CpuBackend {
    capabilities: DeviceCapabilities,
    pool: RowWorkerPool,
    use_avx2: bool,
    scratch: Vec<f32>,
    gqa_partials: Vec<f32>,
}

impl CpuBackend {
    /// Creates a host CPU backend sized once for `max_rows` and up to `MAX_BATCH_COLUMNS`.
    pub fn new(
        name: impl Into<String>,
        memory_bytes: u64,
        sustained_bandwidth_gbps: f64,
        l3_cache_bytes: usize,
        max_rows: usize,
        num_threads: usize,
    ) -> Result<Self, BackendError> {
        let capabilities = DeviceCapabilities::new(
            DeviceKind::Cpu,
            name,
            MemoryTopology::UnifiedFlat,
            memory_bytes,
            sustained_bandwidth_gbps,
            l3_cache_bytes,
            vec![WeightFormat::CpuTiledIq4Xs],
            QuantType::ALL.to_vec(),
        )?;
        Self::from_capabilities(capabilities, max_rows, num_threads)
    }

    /// Static capabilities for the standard workstation host profile (no scratch or threads).
    pub fn host_ddr5_capabilities() -> Result<DeviceCapabilities, BackendError> {
        DeviceCapabilities::new(
            DeviceKind::Cpu,
            "Host CPU (AVX2/AVX-VNNI DDR5)",
            MemoryTopology::UnifiedFlat,
            32 * 1024 * 1024 * 1024,
            70.0,
            25 * 1024 * 1024,
            vec![WeightFormat::CpuTiledIq4Xs],
            QuantType::ALL.to_vec(),
        )
    }

    /// Standard workstation host profile (dual-channel DDR5, 8-thread worker pool).
    pub fn host_ddr5_profile(max_rows: usize) -> Result<Self, BackendError> {
        Self::host_ddr5_profile_with_threads(max_rows, DEFAULT_CPU_THREADS)
    }

    /// Workstation host profile with an explicit worker thread count.
    pub fn host_ddr5_profile_with_threads(
        max_rows: usize,
        num_threads: usize,
    ) -> Result<Self, BackendError> {
        let capabilities = Self::host_ddr5_capabilities()?;
        Self::from_capabilities(capabilities, max_rows, num_threads)
    }

    fn from_capabilities(
        capabilities: DeviceCapabilities,
        max_rows: usize,
        num_threads: usize,
    ) -> Result<Self, BackendError> {
        let pool = RowWorkerPool::new(num_threads)
            .map_err(|_| BackendError::HardwareUnavailable("failed to spawn CPU worker pool"))?;
        let scratch_len = max_rows
            .checked_mul(MAX_BATCH_COLUMNS)
            .ok_or(BackendError::InvalidCapability("max_rows scratch overflow"))?;
        let prealloc_stride = partial_head_stride(MAX_PREALLOC_HEAD_DIM).ok_or(
            BackendError::InvalidCapability("GQA prealloc stride overflow"),
        )?;
        let prealloc_partials = MAX_PREALLOC_KV_HEADS
            .checked_mul(MAX_KV_SEQ_SPLITS)
            .and_then(|t| t.checked_mul(MAX_GQA_GROUP_SIZE))
            .and_then(|t| t.checked_mul(prealloc_stride))
            .ok_or(BackendError::InvalidCapability(
                "GQA prealloc size overflow",
            ))?;
        Ok(Self {
            capabilities,
            pool,
            use_avx2: has_avx2_fma(),
            scratch: vec![0.0_f32; scratch_len],
            // Pre-allocate once for up to 16 KV heads x 4 splits x 16 group x (256 + 2) floats (~1 MiB).
            gqa_partials: vec![0.0_f32; prealloc_partials],
        })
    }

    #[must_use]
    pub const fn num_threads(&self) -> usize {
        self.pool.num_threads()
    }

    #[must_use]
    pub const fn avx2_enabled(&self) -> bool {
        self.use_avx2
    }

    /// Wakes the leading `active_threads.saturating_sub(1)` background workers ahead of an
    /// upcoming CPU dispatch so kernel wake latency overlaps the preceding accelerator stage.
    pub fn prewake(&mut self, active_threads: usize) {
        self.pool.prewake(active_threads);
    }

    /// Wakes all background workers ahead of a full-width CPU dispatch.
    pub fn prewake_all(&mut self) {
        self.pool.prewake_all();
    }

    /// Returns `true` if `fwe-backend-cpu` has a dedicated register-level AVX2+FMA mixed-quant
    /// kernel for `qtype` (rather than falling back to scalar dequantize + tiled dot).
    ///
    /// `F16` and `BF16` stay `false` on purpose: their `scalar_fma_x86` path keeps the
    /// reference's sequential reduction order (one FMA per weight, no SIMD across the row), and
    /// callers use this predicate to decide which FFN matrices may stay CPU-resident when the
    /// GPU is full. Half-precision rows belong on the GPU first.
    #[must_use]
    pub const fn has_avx2_mixed_kernel(qtype: QuantType) -> bool {
        matches!(
            qtype,
            QuantType::F32
                | QuantType::Q8_0
                | QuantType::Iq4Nl
                | QuantType::Q4K
                | QuantType::Q5K
                | QuantType::Q6K
        )
    }

    /// Adds `alpha[s] * sublayer_out` into every Hyper-Connection stream, bit-identical to
    /// `fwe_core::qwen4::hc_combine_in_place`, using FMA instructions when this backend runs
    /// its AVX2 kernels.
    pub fn hc_combine_in_place(
        &self,
        streams: &mut [f32],
        alpha: &[f32],
        sublayer_out: &[f32],
    ) -> Result<(), Qwen4Error> {
        scalar_fma_x86::hc_combine_in_place(streams, alpha, sublayer_out, self.use_avx2)
    }

    /// Returns `true` if this backend instance executes `qtype` via a dedicated AVX2+FMA kernel.
    #[must_use]
    pub const fn uses_avx2_for_mixed(&self, qtype: QuantType) -> bool {
        self.use_avx2 && Self::has_avx2_mixed_kernel(qtype)
    }

    /// Quantizes `columns` column-major f32 activation columns of `in_dim` floats into
    /// `sb_per_row` Q8_K super-blocks each, spreading super-blocks over the persistent worker
    /// pool. Returns the leading `columns * sb_per_row` blocks of `scratch`, laid out
    /// `[col * sb_per_row + block]`; each block is bit-identical to `Q8KBlock::quantize`.
    ///
    /// Requires `input.len() == columns * in_dim` and `sb_per_row * QK_K <= in_dim`.
    pub fn quantize_q8k_columns<'a>(
        &mut self,
        input: &[f32],
        in_dim: usize,
        columns: usize,
        sb_per_row: usize,
        scratch: &'a mut [Q8KBlock],
    ) -> Result<&'a [Q8KBlock], BackendError> {
        let needed = columns
            .checked_mul(sb_per_row)
            .ok_or(BackendError::InvalidCapability("Q8_K block count overflow"))?;
        let available = scratch.len();
        let out = scratch
            .get_mut(..needed)
            .ok_or(BackendError::OutputSliceLengthMismatch {
                expected: needed,
                actual: available,
            })?;
        self.pool
            .execute_quantize_q8k(input, in_dim, columns, sb_per_row, out)?;
        Ok(out)
    }

    /// Executes an IQ4_XS x Q8_K matrix directly into caller-owned `output` (`k * total_rows`)
    /// using the persistent zero-lock worker pool and AVX2+FMA decode-once kernels.
    pub fn execute_iq4_xs_direct(
        &mut self,
        weight_blocks: &[Iq4XsBlock],
        activation_blocks: &[Q8KBlock],
        sb_per_row: usize,
        total_rows: usize,
        columns: ColumnBatch,
        output: &mut [f32],
    ) -> Result<(), BackendError> {
        self.pool.execute_rows(
            weight_blocks,
            activation_blocks,
            sb_per_row,
            total_rows,
            columns.get(),
            self.use_avx2,
            output,
        )
    }

    /// Executes a mixed-quant GGML matrix (`F32`/`F16`/`BF16`/`Q8_0`/`Q2_K`..`Q6_K`/`IQ*`)
    /// directly into caller-owned `output` (`k * total_rows`) using the persistent worker pool.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_mixed_quant_k_columns(
        &mut self,
        qtype: QuantType,
        raw_weights: &[u8],
        in_dim: usize,
        total_rows: usize,
        columns: ColumnBatch,
        activations: &[f32],
        output: &mut [f32],
    ) -> Result<(), BackendError> {
        self.pool.execute_mixed_rows(
            qtype,
            raw_weights,
            in_dim,
            total_rows,
            columns.get(),
            self.use_avx2,
            activations,
            output,
        )
    }

    /// Executes a 2-bit CPTC 8-state trellis matrix directly into caller-owned `output`
    /// (`k * total_rows`) across the persistent zero-lock worker pool.
    pub fn execute_cptc_k_columns(
        &mut self,
        encoded_weights: &[u8],
        in_dim: usize,
        total_rows: usize,
        columns: ColumnBatch,
        activations: &[f32],
        output: &mut [f32],
    ) -> Result<(), BackendError> {
        self.pool.execute_cptc_rows(
            encoded_weights,
            in_dim,
            total_rows,
            columns.get(),
            activations,
            output,
        )
    }

    /// Executes fused multi-expert MoE `gate + up + SwiGLU` across all `expert_indices.len()`
    /// active experts in a single worker-pool dispatch, writing slot-major `hidden_out[slot * ff + r]`.
    ///
    /// Requires exact lengths: `x_f32.len() == in_dim` and `hidden_out.len() == expert_indices.len() * ff`.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_moe_gate_up_swiglu(
        &mut self,
        gate_mat: MoeExpertMatrix<'_>,
        gate_expert_rows: usize,
        gate_row_offset: usize,
        up_mat: MoeExpertMatrix<'_>,
        up_expert_rows: usize,
        up_row_offset: usize,
        in_dim: usize,
        ff: usize,
        num_experts: usize,
        expert_indices: &[usize],
        x_f32: &[f32],
        x_q8k: Option<&[Q8KBlock]>,
        hidden_out: &mut [f32],
    ) -> Result<(), BackendError> {
        self.pool.execute_moe_gate_up_swiglu(
            gate_mat,
            gate_expert_rows,
            gate_row_offset,
            up_mat,
            up_expert_rows,
            up_row_offset,
            in_dim,
            ff,
            num_experts,
            expert_indices,
            x_f32,
            x_q8k,
            self.use_avx2,
            hidden_out,
        )
    }

    /// Executes fused multi-expert MoE `down` projection and weighted sum across all
    /// `expert_indices.len()` active experts in a single worker-pool dispatch.
    ///
    /// Accumulates in exact slot order (`0..expert_indices.len()`), bit-identical to summing
    /// each expert sequentially into `out`. Requires exact lengths:
    /// `hidden_f32.len() == expert_indices.len() * ff` and `out.len() == out_dim`.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_moe_down_weighted_sum(
        &mut self,
        down_mat: MoeExpertMatrix<'_>,
        ff: usize,
        out_dim: usize,
        num_experts: usize,
        expert_indices: &[usize],
        expert_weights: &[f32],
        hidden_f32: &[f32],
        hidden_q8k: Option<&[Q8KBlock]>,
        out: &mut [f32],
    ) -> Result<(), BackendError> {
        self.pool.execute_moe_down_weighted_sum(
            down_mat,
            ff,
            out_dim,
            num_experts,
            expert_indices,
            expert_weights,
            hidden_f32,
            hidden_q8k,
            self.use_avx2,
            out,
        )
    }

    /// Executes K-column expert-grouped MoE `gate + up + SwiGLU` across `unique_experts` for
    /// intermediate rows `[first_row..ff)` in a single worker-pool dispatch, sharing L1-hot
    /// expert rows across columns that selected the same expert. Rows `[0..first_row)` are left
    /// for [`moe_swiglu_merge_rows`] to fill from another device's gate and up results.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_moe_batch_gate_up_swiglu(
        &mut self,
        gate_mat: MoeExpertMatrix<'_>,
        gate_expert_rows: usize,
        gate_row_offset: usize,
        up_mat: MoeExpertMatrix<'_>,
        up_expert_rows: usize,
        up_row_offset: usize,
        in_dim: usize,
        ff: usize,
        first_row: usize,
        num_experts: usize,
        k: usize,
        top_k: usize,
        unique_experts: &[usize],
        group_offsets: &[usize],
        group_slots: &[usize],
        slot_cols: &[u32],
        x_f32: &[f32],
        x_q8k: Option<&[Q8KBlock]>,
        hidden_out: &mut [f32],
    ) -> Result<(), BackendError> {
        self.pool.execute_moe_batch_gate_up_swiglu(
            gate_mat,
            gate_expert_rows,
            gate_row_offset,
            up_mat,
            up_expert_rows,
            up_row_offset,
            in_dim,
            ff,
            first_row,
            num_experts,
            k,
            top_k,
            unique_experts,
            group_offsets,
            group_slots,
            slot_cols,
            x_f32,
            x_q8k,
            self.use_avx2,
            hidden_out,
        )
    }

    /// Executes K-column expert-grouped MoE `down` projection and weighted sum in a single
    /// worker-pool dispatch, bit-identical to sequential `K=1` `execute_moe_down_weighted_sum`.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_moe_batch_down_weighted_sum(
        &mut self,
        down_mat: MoeExpertMatrix<'_>,
        ff: usize,
        out_dim: usize,
        num_experts: usize,
        k: usize,
        top_k: usize,
        unique_experts: &[usize],
        group_offsets: &[usize],
        group_slots: &[usize],
        slot_ids: &[u32],
        expert_weights: &[f32],
        hidden_f32: &[f32],
        hidden_q8k: Option<&[Q8KBlock]>,
        out: &mut [f32],
    ) -> Result<(), BackendError> {
        self.pool.execute_moe_batch_down_weighted_sum(
            down_mat,
            ff,
            out_dim,
            num_experts,
            k,
            top_k,
            unique_experts,
            group_offsets,
            group_slots,
            slot_ids,
            expert_weights,
            hidden_f32,
            hidden_q8k,
            self.use_avx2,
            out,
        )
    }

    /// Executes K-column expert-grouped MoE `gate + up + SwiGLU` across a subset of routed slots
    /// (`group_slots.len() <= k * top_k`), writing only those slots of `hidden_out[slot * ff + r]`
    /// while another accelerator computes the remaining slots concurrently.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_moe_subset_gate_up_swiglu(
        &mut self,
        gate_mat: MoeExpertMatrix<'_>,
        gate_expert_rows: usize,
        gate_row_offset: usize,
        up_mat: MoeExpertMatrix<'_>,
        up_expert_rows: usize,
        up_row_offset: usize,
        in_dim: usize,
        ff: usize,
        num_experts: usize,
        k: usize,
        top_k: usize,
        unique_experts: &[usize],
        group_offsets: &[usize],
        group_slots: &[usize],
        slot_cols: &[u32],
        x_f32: &[f32],
        x_q8k: Option<&[Q8KBlock]>,
        hidden_out: &mut [f32],
    ) -> Result<(), BackendError> {
        self.pool.execute_moe_subset_gate_up_swiglu(
            gate_mat,
            gate_expert_rows,
            gate_row_offset,
            up_mat,
            up_expert_rows,
            up_row_offset,
            in_dim,
            ff,
            num_experts,
            k,
            top_k,
            unique_experts,
            group_offsets,
            group_slots,
            slot_cols,
            x_f32,
            x_q8k,
            self.use_avx2,
            hidden_out,
        )
    }

    /// Executes K-column expert-grouped MoE `down` projection across a subset of routed slots
    /// (`group_slots.len() <= k * top_k`), writing unweighted `slot_down_out[slot * out_dim + row]`
    /// for each slot in `group_slots` so the caller can reduce all `0..top_k` slots per column in
    /// exact router order after co-scheduled FPGA slots complete.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_moe_subset_down_slots(
        &mut self,
        down_mat: MoeExpertMatrix<'_>,
        ff: usize,
        out_dim: usize,
        num_experts: usize,
        k: usize,
        top_k: usize,
        unique_experts: &[usize],
        group_offsets: &[usize],
        group_slots: &[usize],
        slot_ids: &[u32],
        hidden_f32: &[f32],
        hidden_q8k: Option<&[Q8KBlock]>,
        slot_down_out: &mut [f32],
    ) -> Result<(), BackendError> {
        self.pool.execute_moe_subset_down_slots(
            down_mat,
            ff,
            out_dim,
            num_experts,
            k,
            top_k,
            unique_experts,
            group_offsets,
            group_slots,
            slot_ids,
            hidden_f32,
            hidden_q8k,
            self.use_avx2,
            slot_down_out,
        )
    }
    /// Calls `f(i, &mut items[i])` once per item, spreading items over the worker pool.
    ///
    /// Each worker receives a disjoint contiguous range of items, so every `&mut` handed to `f`
    /// is unique. Returns after every call has finished.
    pub fn for_each_mut<T, F>(&mut self, items: &mut [T], f: &F) -> Result<(), BackendError>
    where
        T: Send,
        F: Fn(usize, &mut T) + Sync + ?Sized,
    {
        struct ItemsPtr<T>(*mut T);
        // SAFETY: the pool hands each index to exactly one thread, so sharing the base pointer
        // only ever yields disjoint `&mut T` (and `T: Send` lets them cross threads).
        unsafe impl<T: Send> Sync for ItemsPtr<T> {}
        let n = items.len();
        let base = ItemsPtr(items.as_mut_ptr());
        let call = |i: usize| {
            let base = &base;
            // SAFETY: `i < n` (the pool only issues indices in `0..n`) and no other call receives
            // the same `i`, so this is the only live reference to `items[i]`.
            let item = unsafe { &mut *base.0.add(i) };
            f(i, item);
        };
        self.pool.execute_indexed(n, &call)
    }

    /// Returns `true` when `execute_gqa_decode_step` can execute `(spec, precision)` with
    /// zero hot-path allocations on this backend instance.
    #[must_use]
    pub fn supports_gqa_decode(&self, spec: AttentionSpec, precision: KvPrecision) -> bool {
        let head_dim = spec.head_dim();
        let group_size = spec.query_heads_per_kv();
        if group_size == 0 || group_size > MAX_GQA_GROUP_SIZE {
            return false;
        }
        let uses_avx2_path =
            self.use_avx2 && head_dim.is_multiple_of(8) && precision != KvPrecision::F16;
        if !uses_avx2_path && head_dim > MAX_SCALAR_HEAD_DIM {
            return false;
        }
        if precision == KvPrecision::Q8_0
            && uses_avx2_path
            && !head_dim.is_multiple_of(fwe_core::quant::QK8_0)
        {
            return false;
        }
        let Some(stride) = partial_head_stride(head_dim) else {
            return false;
        };
        let Some(task_stride) = group_size.checked_mul(stride) else {
            return false;
        };
        let num_kv = spec.num_key_value_heads();
        let Some(max_req_partials) = num_kv
            .checked_mul(MAX_KV_SEQ_SPLITS)
            .and_then(|t| t.checked_mul(task_stride))
        else {
            return false;
        };
        max_req_partials <= self.gqa_partials.len()
    }

    /// Executes one multi-threaded AVX2+FMA GQA-grouped Flash-Decoding attention step over a
    /// host-resident KV cache (`F32`/`F16`/`Q8_0`) with zero hot-path allocations.
    pub fn execute_gqa_decode_step(
        &mut self,
        spec: AttentionSpec,
        q_normed: &[f32],
        gate: Option<&[f32]>,
        kv_cache: KvCacheView<'_>,
        out: &mut [f32],
    ) -> Result<(), BackendError> {
        if kv_cache.spec() != spec {
            return Err(BackendError::InvalidCapability(
                "KV cache attention spec does not match requested spec",
            ));
        }
        let head_dim = spec.head_dim();
        let q_dim = spec
            .num_attention_heads()
            .checked_mul(head_dim)
            .ok_or(BackendError::InvalidCapability("GQA q_dim overflow"))?;
        if q_normed.len() != q_dim {
            return Err(BackendError::ActivationSliceLengthMismatch {
                expected: q_dim,
                actual: q_normed.len(),
            });
        }
        match (spec.output_gate(), gate) {
            (true, Some(g)) => {
                if g.len() != q_dim {
                    return Err(BackendError::ActivationSliceLengthMismatch {
                        expected: q_dim,
                        actual: g.len(),
                    });
                }
            }
            (true, None) => {
                return Err(BackendError::InvalidCapability(
                    "attention spec requires an output gate slice",
                ));
            }
            (false, Some(_)) => {
                return Err(BackendError::InvalidCapability(
                    "unexpected output gate slice for ungated attention spec",
                ));
            }
            (false, None) => {}
        }
        if out.len() != q_dim {
            return Err(BackendError::OutputSliceLengthMismatch {
                expected: q_dim,
                actual: out.len(),
            });
        }
        if spec.query_heads_per_kv() > MAX_GQA_GROUP_SIZE {
            return Err(BackendError::InvalidCapability(
                "GQA group size exceeds host AVX2 limit",
            ));
        }
        let stride = partial_head_stride(head_dim)
            .ok_or(BackendError::InvalidCapability("GQA stride overflow"))?;
        let task_stride = spec
            .query_heads_per_kv()
            .checked_mul(stride)
            .ok_or(BackendError::InvalidCapability("GQA task_stride overflow"))?;

        let seq_len = kv_cache.seq_len();
        let num_kv = spec.num_key_value_heads();
        let splits = gqa_kv_splits(seq_len);
        let req_partials = num_kv
            .checked_mul(splits)
            .and_then(|t| t.checked_mul(task_stride))
            .ok_or(BackendError::InvalidCapability("GQA partials overflow"))?;
        if req_partials > self.gqa_partials.len() {
            return Err(BackendError::InvalidCapability(
                "GQA partials buffer under-allocated",
            ));
        }

        self.pool.execute_gqa_partials(
            spec,
            q_normed,
            kv_cache,
            splits,
            task_stride,
            self.use_avx2,
            &mut self.gqa_partials[..req_partials],
        )?;
        if !merge_gqa_partials(spec, gate, splits, &self.gqa_partials[..req_partials], out) {
            return Err(BackendError::InvalidCapability(
                "host GQA softmax merge encountered non-finite value",
            ));
        }
        Ok(())
    }

    /// Executes `k` columns of causal `Conv1d + SiLU` and Gated DeltaNet recurrent updates across
    /// `RowWorkerPool` using AVX2 + FMA, bit-identical (`to_bits()`) to `fwe-core`.
    pub fn execute_gdn_columns(&mut self, job: &mut GdnColumnsJob<'_>) -> Result<(), GdnError> {
        crate::gdn_x86::execute_gdn_columns(&mut self.pool, self.use_avx2, job)
    }

    /// Scores Qwen4 QSA indexer pooled key blocks across `RowWorkerPool` using AVX2 + FMA,
    /// bit-identical (`to_bits()`) to `fwe-core`.
    pub fn execute_qsa_indexer_scores(
        &mut self,
        spec: QsaIndexerSpec,
        pooled_k: &[f32],
        columns: &[QsaIndexerColumn<'_>],
        scores_stride: usize,
        scores_out: &mut [f32],
    ) -> Result<(), Qwen4Error> {
        crate::qsa_x86::execute_qsa_indexer_scores(
            &mut self.pool,
            self.use_avx2,
            spec,
            pooled_k,
            columns,
            scores_stride,
            scores_out,
        )
    }

    /// Executes dense or sparse GQA across all `(column, query_head)` pairs over `RowWorkerPool`
    /// using AVX2 + FMA, bit-identical (`to_bits()`) to `fwe-core`.
    pub fn execute_sparse_gqa_columns(
        &mut self,
        spec: AttentionSpec,
        kv_cache: KvCacheView<'_>,
        columns: &[SparseGqaColumn<'_>],
        head_scores_stride: usize,
        scores_scratch: &mut [f32],
        output: &mut [f32],
    ) -> Result<(), AttentionError> {
        crate::qsa_x86::execute_sparse_gqa_columns(
            &mut self.pool,
            self.use_avx2,
            spec,
            kv_cache,
            columns,
            head_scores_stride,
            scores_scratch,
            output,
        )
    }
}

/// Fixed KV-sequence partition count for host GQA online-softmax reduction.
///
/// Kept independent of `RowWorkerPool::num_threads` so host CPU outputs and stage digests are
/// bit-identical across every thread count.
#[inline]
const fn gqa_kv_splits(seq_len: usize) -> usize {
    if seq_len < 64 {
        1
    } else {
        let s = seq_len / 32;
        if s > MAX_KV_SEQ_SPLITS {
            MAX_KV_SEQ_SPLITS
        } else {
            s
        }
    }
}

impl RowSliceBackend for CpuBackend {
    type Pending = CpuPending;

    fn capabilities(&self) -> &DeviceCapabilities {
        &self.capabilities
    }

    fn submit_row_slice(&mut self, job: &RowSliceJob<'_>) -> Result<Self::Pending, BackendError> {
        job.validate()?;
        let output_len = job.output_len();
        if output_len > self.scratch.len() {
            return Err(BackendError::OutputSliceLengthMismatch {
                expected: self.scratch.len(),
                actual: output_len,
            });
        }
        self.pool.execute_rows(
            job.weight_blocks,
            job.activation_blocks,
            job.shape.super_blocks_per_row(),
            job.rows.len(),
            job.columns.get(),
            self.use_avx2,
            &mut self.scratch[..output_len],
        )?;
        Ok(CpuPending { output_len })
    }

    fn finish_row_slice(
        &mut self,
        pending: Self::Pending,
        output: &mut [f32],
    ) -> Result<(), BackendError> {
        if output.len() != pending.output_len {
            return Err(BackendError::OutputSliceLengthMismatch {
                expected: pending.output_len,
                actual: output.len(),
            });
        }
        output.copy_from_slice(&self.scratch[..pending.output_len]);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fwe_core::quant::{Iq4XsBlock, Q8KBlock, QK_K, vec_dot_iq4_xs_q8_k};
    use fwe_core::tensor::{ColumnBatch, MatrixShape, RowRange};

    #[test]
    fn half_precision_rows_are_not_avx2_mixed_kernels() {
        // Load placement keeps F16/BF16 FFN matrices GPU-first; only the register-level
        // AVX2 formats may stay CPU-resident when the GPU is full.
        for half in [QuantType::F16, QuantType::Bf16] {
            assert!(!CpuBackend::has_avx2_mixed_kernel(half), "{half:?}");
        }
        for simd in [
            QuantType::F32,
            QuantType::Q8_0,
            QuantType::Iq4Nl,
            QuantType::Q4K,
            QuantType::Q5K,
            QuantType::Q6K,
        ] {
            assert!(CpuBackend::has_avx2_mixed_kernel(simd), "{simd:?}");
        }
    }

    #[test]
    fn for_each_mut_visits_every_item_once_across_threads() -> Result<(), Box<dyn std::error::Error>>
    {
        let mut backend = CpuBackend::host_ddr5_profile_with_threads(64, 4)?;
        for n in [0usize, 1, 3, 4, 7, 32] {
            let mut items: Vec<(usize, u32)> = vec![(usize::MAX, 0); n];
            backend.for_each_mut(&mut items, &|i, item: &mut (usize, u32)| {
                item.0 = i;
                item.1 += 1;
            })?;
            for (i, &(seen, calls)) in items.iter().enumerate() {
                assert_eq!((seen, calls), (i, 1), "n={n} item {i}");
            }
        }
        Ok(())
    }

    /// Deterministic activations with a wide dynamic range and mixed signs, so every super-block
    /// gets its own scale and some values land on rounding ties.
    fn synthetic_activations(len: usize, seed: usize) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let x = i.wrapping_mul(2_654_435_761).wrapping_add(seed * 97) % 20_011;
                let magnitude = 1.0 + ((i / QK_K + seed) % 7) as f32 * 3.5;
                ((x as f32) - 10_005.0) * 1.0e-4 * magnitude
            })
            .collect()
    }

    fn serial_q8k(
        input: &[f32],
        in_dim: usize,
        k: usize,
        sb_per_row: usize,
    ) -> Result<Vec<Q8KBlock>, fwe_core::quant::QuantError> {
        let mut out = Vec::with_capacity(k * sb_per_row);
        for col in 0..k {
            for sb in 0..sb_per_row {
                let base = col * in_dim + sb * QK_K;
                out.push(Q8KBlock::quantize(&input[base..base + QK_K])?);
            }
        }
        Ok(out)
    }

    fn assert_blocks_bit_identical(got: &[Q8KBlock], want: &[Q8KBlock], ctx: &str) {
        assert_eq!(got.len(), want.len(), "{ctx}: block count");
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert_eq!(g.d().to_bits(), w.d().to_bits(), "{ctx}: block {i} scale");
            assert_eq!(g.qs(), w.qs(), "{ctx}: block {i} values");
        }
    }

    #[test]
    fn pooled_q8k_quantize_is_bit_identical_to_serial() -> Result<(), Box<dyn std::error::Error>> {
        // Production FFN widths (5120 hidden, 17408 intermediate) plus odd super-block counts
        // that leave uneven per-thread remainders and counts below the parallel threshold.
        let widths_sb = [1usize, 2, 3, 5, 7, 13, 20, 33, 67, 68];
        let mut pooled = CpuBackend::host_ddr5_profile_with_threads(1, 16)?;
        let mut single = CpuBackend::host_ddr5_profile_with_threads(1, 1)?;
        for &sb_per_row in &widths_sb {
            let in_dim = sb_per_row * QK_K;
            for k in 1..=8 {
                let input = synthetic_activations(k * in_dim, sb_per_row + k);
                let want = serial_q8k(&input, in_dim, k, sb_per_row)?;
                let mut scratch = vec![Q8KBlock::zero(); 8 * 68 + 3];
                let ctx = format!("width {in_dim} k {k}");
                let got =
                    pooled.quantize_q8k_columns(&input, in_dim, k, sb_per_row, &mut scratch)?;
                assert_blocks_bit_identical(got, &want, &ctx);
                let got =
                    single.quantize_q8k_columns(&input, in_dim, k, sb_per_row, &mut scratch)?;
                assert_blocks_bit_identical(got, &want, &ctx);
            }
        }
        Ok(())
    }

    #[test]
    fn pooled_q8k_quantize_honours_column_stride() -> Result<(), Box<dyn std::error::Error>> {
        // Columns wider than the quantized prefix: the tail of each column is skipped.
        let (in_dim, sb_per_row, k) = (9 * QK_K + 40, 9, 5);
        let input = synthetic_activations(k * in_dim, 3);
        let want = serial_q8k(&input, in_dim, k, sb_per_row)?;
        let mut backend = CpuBackend::host_ddr5_profile_with_threads(1, 4)?;
        let mut scratch = vec![Q8KBlock::zero(); k * sb_per_row];
        let got = backend.quantize_q8k_columns(&input, in_dim, k, sb_per_row, &mut scratch)?;
        assert_blocks_bit_identical(got, &want, "strided");
        Ok(())
    }

    #[test]
    fn pooled_q8k_quantize_rejects_bad_geometry_and_non_finite_input()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut backend = CpuBackend::host_ddr5_profile_with_threads(1, 4)?;
        let (in_dim, sb_per_row, k) = (20 * QK_K, 20, 4);
        let mut input = synthetic_activations(k * in_dim, 1);
        let mut scratch = vec![Q8KBlock::zero(); k * sb_per_row];
        assert!(
            backend
                .quantize_q8k_columns(&input[1..], in_dim, k, sb_per_row, &mut scratch)
                .is_err()
        );
        assert!(
            backend
                .quantize_q8k_columns(&input, in_dim, k, sb_per_row + 1, &mut scratch)
                .is_err()
        );
        assert!(
            backend
                .quantize_q8k_columns(&input, in_dim, k, sb_per_row, &mut scratch[1..])
                .is_err()
        );
        // A NaN in the last column's last block fails on a background worker, and one in the
        // first block fails on the calling thread.
        for pos in [k * in_dim - 1, 0] {
            let saved = input[pos];
            input[pos] = f32::NAN;
            assert!(
                backend
                    .quantize_q8k_columns(&input, in_dim, k, sb_per_row, &mut scratch)
                    .is_err()
            );
            input[pos] = saved;
        }
        let mut single = CpuBackend::host_ddr5_profile_with_threads(1, 1)?;
        input[QK_K + 5] = f32::INFINITY;
        assert!(
            single
                .quantize_q8k_columns(&input, in_dim, k, sb_per_row, &mut scratch)
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn cpu_backend_matches_core_reference_across_k_columns()
    -> Result<(), Box<dyn std::error::Error>> {
        // 300 rows on 4 threads (> 64-row worker tile per thread) exercises multi-tile dispatch.
        let rows_n = 300usize;
        let shape = MatrixShape::new(rows_n, 512)?;
        let rows = RowRange::new(0, rows_n, rows_n)?;
        let cols = ColumnBatch::new(3)?;

        let mut weights = Vec::new();
        for r in 0..rows_n {
            for sb in 0..2 {
                let mut qs = [0u8; 128];
                for (i, b) in qs.iter_mut().enumerate() {
                    *b = (((i + r * 5 + sb * 13) & 0x0f) as u8)
                        | ((((i * 3 + r + sb) & 0x0f) as u8) << 4);
                }
                weights.push(Iq4XsBlock::from_parts(
                    0x3c00,
                    0xaaaa,
                    [0x21, 0x32, 0x10, 0x43],
                    qs,
                ));
            }
        }

        let mut acts = Vec::new();
        for c in 0..3 {
            for sb in 0..2 {
                let mut f = [0.0_f32; QK_K];
                for (i, v) in f.iter_mut().enumerate() {
                    *v = (((i + c * 17 + sb * 7) as f32) - 100.0) * 0.02;
                }
                acts.push(Q8KBlock::quantize(&f)?);
            }
        }

        let mut backend = CpuBackend::host_ddr5_profile_with_threads(rows_n, 4)?;
        let job = RowSliceJob {
            shape,
            rows,
            columns: cols,
            weight_blocks: &weights,
            activation_blocks: &acts,
        };
        let pending = backend.submit_row_slice(&job)?;
        let mut out = vec![0.0_f32; 3 * rows_n];
        backend.finish_row_slice(pending, &mut out)?;

        for col in 0..3 {
            for row in 0..rows_n {
                let expected = vec_dot_iq4_xs_q8_k(
                    &weights[row * 2..(row + 1) * 2],
                    &acts[col * 2..(col + 1) * 2],
                )?;
                assert_eq!(out[col * rows_n + row].to_bits(), expected.to_bits());
            }
        }
        Ok(())
    }

    #[test]
    fn cpu_backend_cptc_trellis_pool_matches_core_reference_bit_for_bit()
    -> Result<(), Box<dyn std::error::Error>> {
        let rows = 37usize;
        let cols = 512usize;
        let rb = fwe_core::cptc::cptc_row_bytes(cols)?;
        let mut encoded = vec![0u8; rows * rb];
        let mut f32_row = vec![0.0_f32; cols];
        for r in 0..rows {
            for (c, v) in f32_row.iter_mut().enumerate() {
                *v = ((((r * 13 + c * 7) % 101) as f32) - 50.0) * 0.01;
            }
            fwe_core::cptc::quantize_cptc_row(&f32_row, &mut encoded[r * rb..(r + 1) * rb])?;
        }

        let k = 6usize;
        let mut acts = vec![0.0_f32; k * cols];
        for (i, v) in acts.iter_mut().enumerate() {
            *v = (((i * 29) % 89) as f32 - 44.0) * 0.02;
        }
        let mut backend = CpuBackend::host_ddr5_profile_with_threads(rows, 4)?;
        let mut out = vec![0.0_f32; k * rows];
        backend.execute_cptc_k_columns(
            &encoded,
            cols,
            rows,
            ColumnBatch::new(k)?,
            &acts,
            &mut out,
        )?;

        let mut ref_cols = vec![0.0_f32; k];
        for r in 0..rows {
            fwe_core::cptc::dot_cptc_row_k_columns(
                &encoded[r * rb..(r + 1) * rb],
                cols,
                k,
                &acts,
                &mut ref_cols,
            )?;
            for (c, &expected) in ref_cols.iter().enumerate() {
                assert_eq!(out[c * rows + r].to_bits(), expected.to_bits());
            }
        }
        Ok(())
    }

    #[test]
    fn cpu_backend_prewake_and_narrow_to_wide_quantize_stays_bit_exact()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut backend = CpuBackend::host_ddr5_profile_with_threads(64, 8)?;
        let mut scratch = vec![Q8KBlock::zero(); 32];

        backend.prewake(3);
        let narrow_in = synthetic_activations(3 * QK_K, 11);
        let narrow_want = serial_q8k(&narrow_in, 3 * QK_K, 1, 3)?;
        let narrow_got = backend.quantize_q8k_columns(&narrow_in, 3 * QK_K, 1, 3, &mut scratch)?;
        assert_blocks_bit_identical(narrow_got, &narrow_want, "prewake narrow");

        backend.prewake_all();
        let wide_in = synthetic_activations(2 * 8 * QK_K, 23);
        let wide_want = serial_q8k(&wide_in, 8 * QK_K, 2, 8)?;
        let wide_got = backend.quantize_q8k_columns(&wide_in, 8 * QK_K, 2, 8, &mut scratch)?;
        assert_blocks_bit_identical(wide_got, &wide_want, "prewake wide");
        Ok(())
    }
}
