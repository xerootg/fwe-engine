//! Unified inference engine abstraction over Qwen3.8 (`qwen35`) and Qwen4 (`qwen4exp`).
//!
//! Auto-detects checkpoint architecture from `.gguf` (single or multi-shard) or `.fwe` model
//! bundles so `fwe generate` and `fwe serve` execute both model families through one shared
//! prefill, decode, prefix-cache, and speculative verification pipeline.

use std::path::Path;

use fwe_core::attention::KvPrecision;
use fwe_formats::gguf::{GgufFile, ShardedGgufFile};
use fwe_formats::model_bundle::{DEFAULT_BUNDLE_MANIFEST, ModelBundleReader};
use fwe_formats::tokenizer::BpeTokenizer;
use fwe_runtime::cache::{HybridLayerCache, LayerCache, TrunkSnapshot};
use fwe_runtime::model::{Qwen35Runner, argmax_token};
use fwe_runtime::qwen4_model::{Qwen4Cache, Qwen4ForwardProfile, Qwen4Runner, Qwen4TrunkSnapshot};
use fwe_runtime::seq_state::SeqState;

use crate::gguf_model::{CudaStateConfig, FpgaSplitConfig, GgufCpuModel};
use crate::qwen4_model::Qwen4GgufModel;

/// Active model + runner + optional speculative snapshot for either Qwen3.8 or Qwen4.
#[allow(clippy::large_enum_variant)]
pub(crate) enum ActiveEngine {
    Qwen35 {
        model: GgufCpuModel,
        runner: Box<Qwen35Runner>,
        snap: Option<Box<TrunkSnapshot>>,
    },
    Qwen4 {
        model: Qwen4GgufModel,
        runner: Box<Qwen4Runner>,
        snap: Option<Box<Qwen4TrunkSnapshot>>,
    },
}

/// One conversation's engine state while another conversation is bound to the engine.
///
/// Holds the runner's [`SeqState`] and the conversation's own speculative snapshot (a snapshot
/// belongs to the cache it was allocated from).
pub(crate) enum EngineSeq {
    Qwen35 {
        seq: Box<SeqState<HybridLayerCache>>,
        snap: Option<Box<TrunkSnapshot>>,
    },
    Qwen4 {
        seq: Box<SeqState<Qwen4Cache>>,
        snap: Option<Box<Qwen4TrunkSnapshot>>,
    },
}

impl ActiveEngine {
    /// Allocates an empty conversation for [`Self::swap_sequence`], with a speculative snapshot
    /// when the engine was loaded for speculative decoding.
    pub(crate) fn new_sequence(&self) -> Result<EngineSeq, String> {
        match self {
            Self::Qwen35 { runner, snap, .. } => {
                let seq = runner.new_sequence().map_err(|err| err.to_string())?;
                let snap = match snap {
                    Some(_) => Some(
                        seq.cache()
                            .allocate_trunk_snapshot()
                            .map_err(|err| err.to_string())?,
                    ),
                    None => None,
                };
                Ok(EngineSeq::Qwen35 { seq, snap })
            }
            Self::Qwen4 { runner, snap, .. } => {
                let seq = runner.new_sequence().map_err(|err| err.to_string())?;
                let snap = match snap {
                    Some(_) => Some(
                        seq.cache()
                            .allocate_trunk_snapshot()
                            .map_err(|err| err.to_string())?,
                    ),
                    None => None,
                };
                Ok(EngineSeq::Qwen4 { seq, snap })
            }
        }
    }

    /// Binds `parked` and leaves the previously bound conversation in its place.
    ///
    /// Nothing moves on error (accelerator-resident state, or a conversation of another engine).
    pub(crate) fn swap_sequence(&mut self, parked: &mut EngineSeq) -> Result<(), String> {
        match (self, parked) {
            (
                Self::Qwen35 { runner, snap, .. },
                EngineSeq::Qwen35 {
                    seq,
                    snap: parked_snap,
                },
            ) => {
                runner.swap_sequence(seq).map_err(|err| err.to_string())?;
                std::mem::swap(snap, parked_snap);
                Ok(())
            }
            (
                Self::Qwen4 { runner, snap, .. },
                EngineSeq::Qwen4 {
                    seq,
                    snap: parked_snap,
                },
            ) => {
                runner.swap_sequence(seq).map_err(|err| err.to_string())?;
                std::mem::swap(snap, parked_snap);
                Ok(())
            }
            _ => Err("conversation state belongs to another model family".to_owned()),
        }
    }

    /// Loads a tokenizer and active engine from a single/sharded `.gguf` or `.fwe` model bundle.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load(
        model_path: &Path,
        threads: usize,
        max_seq_len: usize,
        kv_precision: KvPrecision,
        gpu_vram_bytes: u64,
        fpga_cfg: Option<&FpgaSplitConfig>,
        use_speculative: bool,
        accel_qsa: bool,
    ) -> Result<(BpeTokenizer, Self), Box<dyn std::error::Error>> {
        let is_bundle = model_path.is_dir() || model_path.join(DEFAULT_BUNDLE_MANIFEST).is_file();
        if is_bundle {
            let cuda_state = (gpu_vram_bytes > 0).then_some(CudaStateConfig {
                max_seq_len,
                kv_precision,
                enable_snapshots: use_speculative,
                accel_qsa,
            });
            let reader = ModelBundleReader::open(model_path)?;
            let tokenizer = reader.load_tokenizer()?;
            let model = GgufCpuModel::from_model_bundle(
                &reader,
                threads,
                gpu_vram_bytes,
                cuda_state,
                fpga_cfg,
            )?;
            let runner =
                Qwen35Runner::new_boxed(model.config().clone(), max_seq_len, kv_precision)?;
            let snap = if use_speculative {
                Some(runner.allocate_trunk_snapshot()?)
            } else {
                None
            };
            return Ok((
                tokenizer,
                Self::Qwen35 {
                    model,
                    runner,
                    snap,
                },
            ));
        }

        let mut sharded = ShardedGgufFile::open(model_path)?;
        if sharded.architecture() == Some("qwen4exp") {
            let cuda_state = (gpu_vram_bytes > 0).then_some(CudaStateConfig {
                max_seq_len,
                kv_precision,
                enable_snapshots: use_speculative,
                accel_qsa,
            });
            let tokenizer = BpeTokenizer::from_sharded_gguf(&mut sharded)?;
            let model = Qwen4GgufModel::from_sharded_gguf_with_state(
                sharded,
                threads,
                gpu_vram_bytes,
                cuda_state,
                fpga_cfg,
            )?;
            let runner = Qwen4Runner::new_boxed(model.config().clone(), max_seq_len, kv_precision)?;
            let snap = if use_speculative {
                Some(runner.allocate_trunk_snapshot()?)
            } else {
                None
            };
            return Ok((
                tokenizer,
                Self::Qwen4 {
                    model,
                    runner,
                    snap,
                },
            ));
        }
        drop(sharded);

        let cuda_state = (gpu_vram_bytes > 0).then_some(CudaStateConfig {
            max_seq_len,
            kv_precision,
            enable_snapshots: use_speculative,
            accel_qsa,
        });
        let mut gguf = GgufFile::open(model_path)?;
        let tokenizer = BpeTokenizer::from_gguf(&mut gguf)?;
        let model =
            GgufCpuModel::from_gguf(&mut gguf, threads, gpu_vram_bytes, cuda_state, fpga_cfg)?;
        let runner = Qwen35Runner::new_boxed(model.config().clone(), max_seq_len, kv_precision)?;
        let snap = if use_speculative {
            Some(runner.allocate_trunk_snapshot()?)
        } else {
            None
        };
        Ok((
            tokenizer,
            Self::Qwen35 {
                model,
                runner,
                snap,
            },
        ))
    }

    pub(crate) fn arch_label(&self) -> &'static str {
        match self {
            Self::Qwen35 { .. } => "qwen35",
            Self::Qwen4 { .. } => "qwen4exp",
        }
    }

    pub(crate) fn vocab_size(&self) -> usize {
        match self {
            Self::Qwen35 { model, .. } => model.config().vocab_size(),
            Self::Qwen4 { model, .. } => model.config().vocab_size(),
        }
    }

    pub(crate) fn eos_token_id(&self) -> u32 {
        match self {
            Self::Qwen35 { model, .. } => model.config().eos_token_id(),
            Self::Qwen4 { model, .. } => model.config().eos_token_id(),
        }
    }

    pub(crate) fn has_mtp(&self) -> bool {
        match self {
            Self::Qwen35 { model, .. } => model.has_mtp(),
            Self::Qwen4 { model, .. } => model.has_mtp(),
        }
    }

    pub(crate) fn trunk_position(&self) -> usize {
        match self {
            Self::Qwen35 { runner, .. } => runner.trunk_position(),
            Self::Qwen4 { runner, .. } => runner.trunk_position(),
        }
    }

    pub(crate) fn mtp_position(&self) -> Option<usize> {
        match self {
            Self::Qwen35 { runner, .. } => runner.mtp_position(),
            Self::Qwen4 { model, runner, .. } => runner.mtp_seq_len().filter(|_| model.has_mtp()),
        }
    }

    pub(crate) fn has_last_hidden(&self, col: usize) -> bool {
        match self {
            Self::Qwen35 { runner, .. } => runner.last_normed_hidden(col).is_some(),
            Self::Qwen4 { runner, .. } => runner.has_last_trunk_col(col),
        }
    }

    pub(crate) fn reset(&mut self) -> Result<(), String> {
        match self {
            Self::Qwen35 { model, runner, .. } => runner
                .reset_with_weights(model)
                .map_err(|err| err.to_string()),
            Self::Qwen4 { model, runner, .. } => runner
                .reset_with_weights(model)
                .map_err(|err| err.to_string()),
        }
    }

    pub(crate) fn set_profile_enabled(&mut self, enabled: bool) {
        match self {
            Self::Qwen35 { model, .. } => model.set_profile_enabled(enabled),
            Self::Qwen4 { runner, .. } => runner.set_profile_enabled(enabled),
        }
    }

    /// Starts the per-call IQ4_XS projection trace (Qwen3.8 only).
    pub(crate) fn enable_call_trace(&mut self, capacity: usize) -> Result<(), String> {
        match self {
            Self::Qwen35 { model, .. } => model
                .enable_call_trace(capacity)
                .map_err(|err| err.to_string()),
            Self::Qwen4 { .. } => Err("`--call-trace` supports qwen35 models only".to_owned()),
        }
    }

    pub(crate) fn reset_profile(&mut self) {
        match self {
            Self::Qwen35 { model, .. } => model.reset_profile(),
            Self::Qwen4 { model, runner, .. } => {
                runner.reset_profile();
                model.reset_moe_stats();
            }
        }
    }

    pub(crate) fn qwen4_model(&self) -> Option<&Qwen4GgufModel> {
        match self {
            Self::Qwen35 { .. } => None,
            Self::Qwen4 { model, .. } => Some(model),
        }
    }

    pub(crate) fn qwen35_model(&self) -> Option<&GgufCpuModel> {
        match self {
            Self::Qwen35 { model, .. } => Some(model),
            Self::Qwen4 { .. } => None,
        }
    }

    pub(crate) fn qwen4_profile(&self) -> Option<Qwen4ForwardProfile> {
        match self {
            Self::Qwen35 { .. } => None,
            Self::Qwen4 { runner, .. } => Some(runner.profile()),
        }
    }

    pub(crate) fn format_load_summary(
        &self,
        load_secs: f64,
        kv_precision: KvPrecision,
        extra: &str,
    ) -> String {
        match self {
            Self::Qwen35 { model, .. } => format!(
                "Loaded {:.2} GiB weights in {:.2}s (arch=qwen35, threads={}, avx2={}, gpu_vram={:.1} MiB [kv={}, gdn={}], fpga_ddr4={:.1} MiB [{} matrices, cpu={:?}, poll={:?}], kv={:?}, {extra})",
                model.resident_weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
                load_secs,
                model.num_threads(),
                model.avx2_enabled(),
                model.cuda_vram_allocated_bytes() as f64 / (1024.0 * 1024.0),
                model.cuda_kv_layers(),
                model.cuda_gdn_layers(),
                model.fpga_ddr4_used_bytes() as f64 / (1024.0 * 1024.0),
                model.fpga_split_matrices(),
                model.fpga_pinned_cpu(),
                model.fpga_poll_mode(),
                kv_precision,
            ),
            Self::Qwen4 { model, .. } => format!(
                "Loaded {:.2} GiB resident + {:.2} GiB lazy NVMe Engram in {:.2}s (arch=qwen4exp, threads={}, avx2={}, gpu_vram={:.1} MiB [gdn={}, qsa_kv={}+{}, qsa_idx={}], {}kv={:?}, {extra})",
                model.resident_weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
                model.lazy_engram_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
                load_secs,
                model.num_threads(),
                model.avx2_enabled(),
                model.cuda_vram_allocated_bytes() as f64 / (1024.0 * 1024.0),
                model.cuda_gdn_layers(),
                model.cuda_qsa_kv_layers(),
                usize::from(model.cuda_mtp_qsa_active()),
                model.cuda_qsa_idx_layers(),
                model.fpga_split().map_or_else(String::new, |f| format!(
                    "fpga_ddr4={:.1} MiB [{}/{} layers, {} of {} gate+up rows per expert, max_k={}, cpu={:?}], ",
                    f.ddr4_used_bytes() as f64 / (1024.0 * 1024.0),
                    f.placed_layers(),
                    model.config().num_layers(),
                    f.rows(),
                    model.config().moe().expert_intermediate_size(),
                    f.max_k(),
                    f.pinned_cpu(),
                )),
                kv_precision,
            ),
        }
    }

    pub(crate) fn forward_prefill_chunk(
        &mut self,
        chunk: &[u32],
        compute_last_logits: bool,
    ) -> Result<Option<&[f32]>, String> {
        match self {
            Self::Qwen35 { model, runner, .. } => runner
                .forward_prefill_chunk(model, chunk, compute_last_logits)
                .map_err(|err| err.to_string()),
            Self::Qwen4 { model, runner, .. } => runner
                .forward_prefill_chunk(model, chunk, compute_last_logits)
                .map_err(|err| err.to_string()),
        }
    }

    pub(crate) fn forward_single_token(&mut self, tok: u32) -> Result<&[f32], String> {
        match self {
            Self::Qwen35 { model, runner, .. } => {
                let vocab = model.config().vocab_size();
                let logits = runner
                    .forward_columns(model, &[tok])
                    .map_err(|err| err.to_string())?;
                Ok(&logits[..vocab])
            }
            Self::Qwen4 { model, runner, .. } => runner
                .forward_columns(model, &[tok])
                .map_err(|err| err.to_string()),
        }
    }

    pub(crate) fn sync_mtp_kv(
        &mut self,
        next_tok: u32,
        trunk_col: usize,
        pos_u32: u32,
    ) -> Result<(), String> {
        match self {
            Self::Qwen35 { model, runner, .. } => runner
                .sync_mtp_kv_from_trunk_col(model, next_tok, trunk_col, pos_u32)
                .map_err(|err| err.to_string()),
            Self::Qwen4 { model, runner, .. } => runner
                .sync_mtp_kv_from_trunk_col(model, trunk_col, next_tok)
                .map_err(|err| err.to_string()),
        }
    }

    pub(crate) fn forward_mtp_from_trunk(
        &mut self,
        draft_tok: u32,
        trunk_col: usize,
        pos_u32: u32,
    ) -> Result<&[f32], String> {
        match self {
            Self::Qwen35 { model, runner, .. } => runner
                .forward_mtp_draft_from_trunk_col(model, draft_tok, trunk_col, pos_u32)
                .map_err(|err| err.to_string()),
            Self::Qwen4 { model, runner, .. } => runner
                .forward_mtp_draft_from_trunk_col(model, trunk_col, draft_tok)
                .map_err(|err| err.to_string()),
        }
    }

    pub(crate) fn forward_mtp_from_hidden(
        &mut self,
        draft_tok: u32,
        pos_u32: u32,
    ) -> Result<&[f32], String> {
        match self {
            Self::Qwen35 { model, runner, .. } => runner
                .forward_mtp_draft_from_mtp_hidden(model, draft_tok, pos_u32)
                .map_err(|err| err.to_string()),
            Self::Qwen4 { model, runner, .. } => runner
                .forward_mtp_draft_from_mtp_hidden(model, draft_tok)
                .map_err(|err| err.to_string()),
        }
    }

    pub(crate) fn rollback_mtp_to(&mut self, new_seq_len: usize) -> Result<(), String> {
        match self {
            Self::Qwen35 { runner, .. } => runner
                .rollback_mtp_to(new_seq_len)
                .map_err(|err| err.to_string()),
            Self::Qwen4 { model, runner, .. } => runner
                .rollback_mtp_to_with_weights(model, new_seq_len)
                .map_err(|err| err.to_string()),
        }
    }

    /// Runs a greedy speculative verification batch `verify_tokens = [cur_tok, drafts[0..m]]`,
    /// capturing the pre-rejection rollback snapshot and returning `(accepted, next_tok)`.
    ///
    /// Writes the winning column's logits into `last_logits_out` (when `Some`) for `accepted == m`
    /// and `accepted == 0` on Qwen3.8, and for every `accepted` (`0..=m`) on Qwen4 (avoiding a
    /// redundant `lm_head` projection during partial-acceptance replay).
    pub(crate) fn run_verify_batch(
        &mut self,
        verify_tokens: &[u32],
        mut last_logits_out: Option<&mut [f32]>,
    ) -> Result<(usize, u32), String> {
        if verify_tokens.len() < 2 {
            return Err("verify batch requires at least 2 tokens".to_owned());
        }
        let vocab_size = self.vocab_size();
        if let Some(ref dst) = last_logits_out
            && dst.len() != vocab_size
        {
            return Err(format!(
                "last_logits_out length {} does not match vocab_size {vocab_size}",
                dst.len()
            ));
        }
        let m = verify_tokens.len() - 1;
        let drafts = &verify_tokens[1..];
        match self {
            Self::Qwen35 {
                model,
                runner,
                snap,
            } => {
                let vocab = model.config().vocab_size();
                let snap_ref = snap
                    .as_mut()
                    .ok_or_else(|| "missing Qwen3.8 trunk snapshot".to_owned())?;
                let logits = runner
                    .forward_columns_with_snapshot(model, verify_tokens, Some((snap_ref, 0)))
                    .map_err(|err| err.to_string())?;
                let mut accepted = 0usize;
                let mut mismatch_tok = 0u32;
                for (j, &draft) in drafts.iter().enumerate() {
                    let v_next = argmax_token(&logits[j * vocab..(j + 1) * vocab])
                        .map_err(|err| err.to_string())?;
                    if v_next == draft {
                        accepted += 1;
                    } else {
                        mismatch_tok = v_next;
                        break;
                    }
                }
                if accepted == m {
                    let col_logits = &logits[m * vocab..(m + 1) * vocab];
                    if let Some(dst) = last_logits_out {
                        dst.copy_from_slice(col_logits);
                    }
                    let bonus = argmax_token(col_logits).map_err(|err| err.to_string())?;
                    Ok((m, bonus))
                } else {
                    if accepted == 0
                        && let Some(dst) = last_logits_out
                    {
                        dst.copy_from_slice(&logits[..vocab]);
                    }
                    Ok((accepted, mismatch_tok))
                }
            }
            Self::Qwen4 {
                model,
                runner,
                snap,
            } => {
                let snap_ref = snap
                    .as_mut()
                    .ok_or_else(|| "missing Qwen4 trunk snapshot".to_owned())?;
                let _ = runner
                    .forward_prefill_chunk_with_col0_snapshot(model, verify_tokens, false, snap_ref)
                    .map_err(|err| err.to_string())?;
                let mut accepted = 0usize;
                let mut mismatch_tok = 0u32;
                for (j, &draft) in drafts.iter().enumerate() {
                    let col_logits = runner
                        .project_trunk_col_logits(model, j)
                        .map_err(|err| err.to_string())?;
                    let v_next = argmax_token(col_logits).map_err(|err| err.to_string())?;
                    if v_next == draft {
                        accepted += 1;
                    } else {
                        if let Some(dst) = last_logits_out.as_deref_mut() {
                            dst.copy_from_slice(col_logits);
                        }
                        mismatch_tok = v_next;
                        break;
                    }
                }
                if accepted == m {
                    let col_logits = runner
                        .project_trunk_col_logits(model, m)
                        .map_err(|err| err.to_string())?;
                    if let Some(dst) = last_logits_out {
                        dst.copy_from_slice(col_logits);
                    }
                    let bonus = argmax_token(col_logits).map_err(|err| err.to_string())?;
                    Ok((m, bonus))
                } else {
                    Ok((accepted, mismatch_tok))
                }
            }
        }
    }

    /// Commits a verified prefix (`accepted` in `0..=m`) after `run_verify_batch`, rolling back
    /// any rejected suffix, replaying only the verified prefix if `0 < accepted < m`, syncing MTP
    /// KV if `use_mtp`, and returning `(new_h_col, new_h_pos)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn commit_verify_outcome(
        &mut self,
        verify_tokens: &[u32],
        accepted: usize,
        pos_t0: u32,
        use_mtp: bool,
        max_seq_len: usize,
        last_logits_out: Option<&mut [f32]>,
    ) -> Result<(usize, u32), String> {
        if verify_tokens.len() < 2 {
            return Err("verify batch requires at least 2 tokens".to_owned());
        }
        let m = verify_tokens.len() - 1;
        if accepted > m {
            return Err(format!(
                "accepted draft count {accepted} exceeds draft count {m}"
            ));
        }
        let vocab_size = self.vocab_size();
        if let Some(ref dst) = last_logits_out
            && dst.len() != vocab_size
        {
            return Err(format!(
                "last_logits_out length {} does not match vocab_size {vocab_size}",
                dst.len()
            ));
        }
        let drafts = &verify_tokens[1..];
        match self {
            Self::Qwen35 {
                model,
                runner,
                snap,
            } => {
                let vocab = model.config().vocab_size();
                if accepted == m {
                    if use_mtp {
                        for (j, &dtok) in drafts.iter().enumerate() {
                            if runner.mtp_position().unwrap_or(max_seq_len) < max_seq_len {
                                let sync_pos = pos_t0
                                    .checked_add(
                                        u32::try_from(j).map_err(|_| "pos overflow".to_owned())?,
                                    )
                                    .ok_or("MTP sync position overflow")?;
                                runner
                                    .sync_mtp_kv_from_trunk_col(model, dtok, j, sync_pos)
                                    .map_err(|err| err.to_string())?;
                            }
                        }
                    }
                    let new_pos = pos_t0
                        .checked_add(u32::try_from(m).map_err(|_| "pos overflow".to_owned())?)
                        .ok_or("trunk position overflow")?;
                    Ok((m, new_pos))
                } else if accepted == 0 {
                    let snap_ref = snap
                        .as_ref()
                        .ok_or_else(|| "missing Qwen3.8 trunk snapshot".to_owned())?;
                    runner
                        .restore_trunk_snapshot_with_weights(model, snap_ref)
                        .map_err(|err| err.to_string())?;
                    Ok((0, pos_t0))
                } else {
                    let snap_ref = snap
                        .as_ref()
                        .ok_or_else(|| "missing Qwen3.8 trunk snapshot".to_owned())?;
                    runner
                        .restore_trunk_snapshot_with_weights(model, snap_ref)
                        .map_err(|err| err.to_string())?;
                    if use_mtp && runner.mtp_position().unwrap_or(max_seq_len) < max_seq_len {
                        runner
                            .sync_mtp_kv_from_trunk_col(model, drafts[0], 0, pos_t0)
                            .map_err(|err| err.to_string())?;
                    }
                    let replay = &drafts[..accepted];
                    let replay_logits = runner
                        .forward_columns(model, replay)
                        .map_err(|err| err.to_string())?;
                    let last_rep = accepted - 1;
                    if let Some(dst) = last_logits_out {
                        dst.copy_from_slice(
                            &replay_logits[last_rep * vocab..(last_rep + 1) * vocab],
                        );
                    }
                    if use_mtp {
                        for (j, &dtok) in replay.iter().enumerate().skip(1) {
                            if runner.mtp_position().unwrap_or(max_seq_len) < max_seq_len {
                                let sync_pos = pos_t0
                                    .checked_add(
                                        u32::try_from(j).map_err(|_| "pos overflow".to_owned())?,
                                    )
                                    .ok_or("MTP sync position overflow")?;
                                runner
                                    .sync_mtp_kv_from_trunk_col(model, dtok, j - 1, sync_pos)
                                    .map_err(|err| err.to_string())?;
                            }
                        }
                    }
                    let new_pos = pos_t0
                        .checked_add(
                            u32::try_from(accepted).map_err(|_| "pos overflow".to_owned())?,
                        )
                        .ok_or("trunk position overflow")?;
                    Ok((last_rep, new_pos))
                }
            }
            Self::Qwen4 {
                model,
                runner,
                snap,
            } => {
                if accepted == m {
                    if use_mtp {
                        for (j, &dtok) in drafts.iter().enumerate() {
                            if runner.mtp_seq_len().unwrap_or(max_seq_len) < max_seq_len {
                                runner
                                    .sync_mtp_kv_from_trunk_col(model, j, dtok)
                                    .map_err(|err| err.to_string())?;
                            }
                        }
                    }
                    let new_pos = pos_t0
                        .checked_add(u32::try_from(m).map_err(|_| "pos overflow".to_owned())?)
                        .ok_or("trunk position overflow")?;
                    Ok((m, new_pos))
                } else if accepted == 0 {
                    // Post-col-0 snapshot already includes `verify_tokens[0]` (`cur_tok`) and its
                    // hidden state at `last_trunk_col = 0`, so zero-acceptance requires zero replay.
                    let snap_ref = snap
                        .as_ref()
                        .ok_or_else(|| "missing Qwen4 trunk snapshot".to_owned())?;
                    runner
                        .restore_trunk_with_weights(model, snap_ref)
                        .map_err(|err| err.to_string())?;
                    Ok((0, pos_t0))
                } else {
                    let snap_ref = snap
                        .as_ref()
                        .ok_or_else(|| "missing Qwen4 trunk snapshot".to_owned())?;
                    runner
                        .restore_trunk_with_weights(model, snap_ref)
                        .map_err(|err| err.to_string())?;
                    if use_mtp && runner.mtp_seq_len().unwrap_or(max_seq_len) < max_seq_len {
                        runner
                            .sync_mtp_kv_from_trunk_col(model, 0, drafts[0])
                            .map_err(|err| err.to_string())?;
                    }
                    let replay = &drafts[..accepted];
                    // Winning mismatch logits were already captured in `run_verify_batch`, so skip
                    // recomputing `output_hc_*` + `lm_head` during rollback replay.
                    let _ = runner
                        .forward_prefill_chunk(model, replay, false)
                        .map_err(|err| err.to_string())?;
                    if use_mtp {
                        for (j, &dtok) in replay.iter().enumerate().skip(1) {
                            if runner.mtp_seq_len().unwrap_or(max_seq_len) < max_seq_len {
                                runner
                                    .sync_mtp_kv_from_trunk_col(model, j - 1, dtok)
                                    .map_err(|err| err.to_string())?;
                            }
                        }
                    }
                    let new_pos = pos_t0
                        .checked_add(
                            u32::try_from(accepted).map_err(|_| "pos overflow".to_owned())?,
                        )
                        .ok_or("trunk position overflow")?;
                    Ok((accepted - 1, new_pos))
                }
            }
        }
    }
}
