//! Bounded multimodal image processing and image-span prefix safety for `fwe serve`.
//!
//! Owns:
//! - [`ImageSpan`] and exact prefix-compatibility rules shared across resident slots,
//!   sequence checkpoints, the RAM prompt cache, and the disk `FWED` prompt cache.
//! - [`VisionProcessor`]: a single-worker serialized image decode + `glm5v` ViT pool running
//!   outside the slot lock so concurrent HTTP connections neither multiply decode memory peaks
//!   nor stall active text decode slots, paired with a byte-bounded LRU embedding cache.
//! - Strict media validation, SSRF-safe base64/`data:` payload extraction, and single-pass
//!   prompt token expansion with message-boundary shifting.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use fwe_backend_cpu::{CpuBackend, CpuVisionOps, CpuVisionScratch};
use fwe_core::glm5::GLM5_IMAGE_TOKEN_ID;
use fwe_core::glm5_vision::{Glm5VisionConfig, RgbImage, plan_glm5_canvas, preprocess_glm5_image};
use fwe_core::glm5_vision_tower::{
    Glm5VisionScratch, VisionAttnPrecision, encode_glm5_preprocessed_image,
};
use fwe_formats::image_io::{EncodedDataUrlImage, parse_data_url_image};
use fwe_formats::mmproj::LoadedGlm5Mmproj;
use fwe_formats::tokenizer::BpeTokenizer;

use crate::chat::{
    ChatJson, ChatMessage, ContentPart, EmittedImagePart, MessageContent, RenderedChatPrompt,
};
use crate::encode_with_image_placeholder;

/// Maximum number of images accepted in a single HTTP request.
pub(super) const MAX_IMAGES_PER_REQUEST: usize = 32;

/// Maximum decoded RGB pixel buffer retained between planning and ViT encoding (4 MiB).
/// Larger images are released immediately after canvas planning and decoded one at a time
/// during encoding so concurrent images never multiply decoded pixel memory.
const INLINE_DECODED_RGB_CAP_BYTES: usize = 4 * 1024 * 1024;

/// Byte cap on cached projected image embeddings (64 MiB).
const VISION_CACHE_MAX_BYTES: usize = 64 * 1024 * 1024;

/// Maximum cached image entries held by [`VisionProcessor`].
const VISION_CACHE_MAX_ENTRIES: usize = 16;

/// One expanded image placeholder run inside a prompt's token sequence: its starting token
/// index, its length (`>= 1`), and the domain-separated BLAKE3 digest binding the encoded image
/// bytes, active pixel budget, and projector weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ImageSpan {
    pub(super) start: usize,
    pub(super) len: usize,
    pub(super) digest: [u8; 32],
}

/// Borrowed `(tokens, image_spans)` prompt identity passed across the cache tiers.
#[derive(Debug, Clone, Copy)]
pub(super) struct PromptKey<'a> {
    pub(super) tokens: &'a [u32],
    pub(super) image_spans: &'a [ImageSpan],
}

impl<'a> PromptKey<'a> {
    pub(super) const fn new(tokens: &'a [u32], image_spans: &'a [ImageSpan]) -> Self {
        Self {
            tokens,
            image_spans,
        }
    }
}

/// Validates that `spans` are well-formed for a sequence of `token_len` tokens: each span has
/// `len >= 1`, lies within `0..=token_len`, and is strictly ascending and non-overlapping.
pub(super) fn validate_image_spans(spans: &[ImageSpan], token_len: usize) -> Result<(), String> {
    let mut prev_end = 0usize;
    for span in spans {
        if span.len == 0 {
            return Err("image span length must be >= 1".to_owned());
        }
        let end = span
            .start
            .checked_add(span.len)
            .ok_or_else(|| "image span end overflow".to_owned())?;
        if end > token_len {
            return Err(format!(
                "image span {}..{end} extends past {token_len} tokens",
                span.start
            ));
        }
        if span.start < prev_end {
            return Err(format!(
                "image span at {} overlaps or is out of order after {prev_end}",
                span.start
            ));
        }
        prev_end = end;
    }
    Ok(())
}

/// Retains every span that starts strictly before `token_count` (the spans touched by the
/// prefix `tokens[..token_count]`).
pub(super) fn spans_before(spans: &[ImageSpan], token_count: usize) -> Box<[ImageSpan]> {
    spans
        .iter()
        .copied()
        .take_while(|span| span.start < token_count)
        .collect::<Vec<_>>()
        .into_boxed_slice()
}

/// Whether `cached_spans` and `prompt_spans` agree on every image span starting before
/// `prefix_len`. Requiring full `ImageSpan` equality (start, length, and digest) ensures that
/// even a checkpoint boundary falling mid-image only matches when the partial rows came from the
/// exact same image, active pixel budget, and projector.
pub(super) fn image_spans_compatible_up_to(
    cached_spans: &[ImageSpan],
    prompt_spans: &[ImageSpan],
    prefix_len: usize,
) -> bool {
    let mut cached_it = cached_spans
        .iter()
        .take_while(|span| span.start < prefix_len);
    let mut prompt_it = prompt_spans
        .iter()
        .take_while(|span| span.start < prefix_len);
    loop {
        match (cached_it.next(), prompt_it.next()) {
            (None, None) => return true,
            (Some(a), Some(b)) if a == b => continue,
            _ => return false,
        }
    }
}

/// Longest prefix length where both token IDs and image spans are compatible between a cached
/// sequence and a prompt. Caps the raw `u32` longest common prefix at the earliest span start
/// where `cached_spans` and `prompt_spans` diverge.
pub(super) fn max_compatible_prefix_len(
    cached_tokens: &[u32],
    cached_spans: &[ImageSpan],
    prompt_tokens: &[u32],
    prompt_spans: &[ImageSpan],
) -> usize {
    let raw_lcp = cached_tokens
        .iter()
        .zip(prompt_tokens)
        .take_while(|(a, b)| a == b)
        .count();
    let mut cached_it = cached_spans.iter().take_while(|span| span.start < raw_lcp);
    let mut prompt_it = prompt_spans.iter().take_while(|span| span.start < raw_lcp);
    loop {
        match (cached_it.next(), prompt_it.next()) {
            (None, None) => return raw_lcp,
            (Some(a), Some(b)) if a == b => continue,
            (Some(a), Some(b)) => return raw_lcp.min(a.start.min(b.start)),
            (Some(a), None) => return raw_lcp.min(a.start),
            (None, Some(b)) => return raw_lcp.min(b.start),
        }
    }
}

/// Whether `prompt_tokens` starts with `cached_tokens` AND every image span within
/// `cached_tokens.len()` matches identically.
pub(super) fn prefix_matches_with_spans(
    cached_tokens: &[u32],
    cached_spans: &[ImageSpan],
    prompt_tokens: &[u32],
    prompt_spans: &[ImageSpan],
) -> bool {
    prompt_tokens.starts_with(cached_tokens)
        && image_spans_compatible_up_to(cached_spans, prompt_spans, cached_tokens.len())
}

/// Domain-separated BLAKE3 digest binding a decoded image's raw encoded bytes, decoded pixel
/// dimensions, the active vision pixel budget, and the projector's weights digest.
pub(super) fn image_span_digest(
    decoded_image_digest: &[u8; 32],
    width: u32,
    height: u32,
    vision_config: &Glm5VisionConfig,
    mmproj_digest: &[u8; 32],
) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"fwe.glm5v.image_span.v1\0");
    hasher.update(decoded_image_digest);
    hasher.update(&width.to_le_bytes());
    hasher.update(&height.to_le_bytes());
    hasher.update(&vision_config.image_min_pixels().to_le_bytes());
    hasher.update(&vision_config.image_max_pixels().to_le_bytes());
    hasher.update(mmproj_digest);
    *hasher.finalize().as_bytes()
}

/// Domain-separated BLAKE3 key over the declared format tag and raw encoded image bytes used
/// to hit [`VisionEmbeddingCache`] before decoding pixels.
fn raw_image_cache_key(format_tag: &str, raw_digest: &[u8; 32]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"fwe.glm5v.raw_image_cache.v1\0");
    hasher.update(&(format_tag.len() as u64).to_le_bytes());
    hasher.update(format_tag.as_bytes());
    hasher.update(raw_digest);
    *hasher.finalize().as_bytes()
}

/// Derives a 32-hex-char `model.weights` identity when `--mmproj` is active by folding the
/// base text-model weights identity with the projector's [`LoadedGlm5Mmproj::weights_digest`]
/// and active pixel budget. Never called when `--mmproj` is omitted.
pub(super) fn vision_model_weights_identity(
    base_weights: &str,
    mmproj_digest: &[u8; 32],
    vision_config: &Glm5VisionConfig,
) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"fwe.glm5v.model_weights.v1\0");
    hasher.update(&(base_weights.len() as u64).to_le_bytes());
    hasher.update(base_weights.as_bytes());
    hasher.update(mmproj_digest);
    hasher.update(&vision_config.image_min_pixels().to_le_bytes());
    hasher.update(&vision_config.image_max_pixels().to_le_bytes());
    let digest = hasher.finalize();
    digest.as_bytes()[..16]
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Borrowed image payload extracted from an OpenAI or Anthropic request part.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ImagePayloadRef<'a> {
    DataUrl(&'a str),
    Base64 { media_type: &'a str, data: &'a str },
}

/// Planned token count and cache digest for one image (computed without running ViT).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PlannedImage {
    pub(super) n_output_tokens: usize,
    pub(super) digest: [u8; 32],
}

/// Encoded projected embeddings for all images in one prompt, in emission order.
#[derive(Debug, Clone)]
pub(super) struct PreparedPromptImages {
    pub(super) plans: Vec<PlannedImage>,
    pub(super) embeddings: Arc<[f32]>,
    pub(super) hidden: usize,
}

/// One LRU-cached projected image entry keyed by `(format_tag, raw_digest)`.
struct CachedImageEntry {
    raw_key: [u8; 32],
    plan: PlannedImage,
    embeddings: Arc<[f32]>,
    bytes: usize,
}

/// Byte- and entry-bounded LRU cache of projected image embeddings.
struct VisionEmbeddingCache {
    entries: VecDeque<CachedImageEntry>,
    total_bytes: usize,
    max_bytes: usize,
    max_entries: usize,
}

impl VisionEmbeddingCache {
    fn new(max_bytes: usize, max_entries: usize) -> Self {
        Self {
            entries: VecDeque::new(),
            total_bytes: 0,
            max_bytes,
            max_entries,
        }
    }

    fn get(&mut self, raw_key: &[u8; 32]) -> Option<(PlannedImage, Arc<[f32]>)> {
        let pos = self.entries.iter().position(|e| &e.raw_key == raw_key)?;
        let entry = self.entries.remove(pos)?;
        let out = (entry.plan, Arc::clone(&entry.embeddings));
        self.entries.push_back(entry);
        Some(out)
    }

    fn insert(&mut self, raw_key: [u8; 32], plan: PlannedImage, embeddings: Arc<[f32]>) {
        let bytes = embeddings.len().saturating_mul(size_of::<f32>());
        if self.max_entries == 0 || bytes > self.max_bytes {
            return;
        }
        if let Some(pos) = self.entries.iter().position(|e| e.raw_key == raw_key)
            && let Some(old) = self.entries.remove(pos)
        {
            self.total_bytes = self.total_bytes.saturating_sub(old.bytes);
        }
        while !self.entries.is_empty()
            && (self.entries.len() >= self.max_entries
                || self.total_bytes.saturating_add(bytes) > self.max_bytes)
        {
            if let Some(evicted) = self.entries.pop_front() {
                self.total_bytes = self.total_bytes.saturating_sub(evicted.bytes);
            }
        }
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        self.entries.push_back(CachedImageEntry {
            raw_key,
            plan,
            embeddings,
            bytes,
        });
    }
}

enum PendingImageSource {
    Decoded(RgbImage),
    Encoded(EncodedDataUrlImage),
    DuplicateOf(usize),
}

enum PlannedWork {
    Cached {
        plan: PlannedImage,
        embeddings: Arc<[f32]>,
    },
    Pending {
        raw_key: [u8; 32],
        plan: PlannedImage,
        source: PendingImageSource,
    },
}

/// Reusable worker state held behind a single permit so concurrent HTTP connections serialize
/// image decoding and ViT execution without multiplying decode peaks or reallocating scratch.
struct VisionWorker {
    cpu: CpuBackend,
    cpu_scratch: CpuVisionScratch,
    vision_scratch: Glm5VisionScratch,
    cache: VisionEmbeddingCache,
    #[cfg(test)]
    vit_runs: usize,
}

/// Bounded multimodal image processor owned by `SharedState` when `fwe serve --mmproj` is set.
pub(super) struct VisionProcessor {
    mmproj: LoadedGlm5Mmproj,
    vision_config: Glm5VisionConfig,
    hidden: usize,
    worker: Mutex<VisionWorker>,
}

impl VisionProcessor {
    /// Builds a [`VisionProcessor`] over an already-validated projector and active vision
    /// configuration, pre-allocating a CPU worker pool with `threads` workers.
    pub(super) fn new(
        mmproj: LoadedGlm5Mmproj,
        vision_config: Glm5VisionConfig,
        hidden: usize,
        threads: usize,
    ) -> Result<Self, String> {
        let cpu = CpuBackend::host_ddr5_profile_with_threads(hidden.max(1), threads.max(1))
            .map_err(|err| format!("vision CPU backend: {err}"))?;
        Ok(Self {
            mmproj,
            vision_config,
            hidden,
            worker: Mutex::new(VisionWorker {
                cpu,
                cpu_scratch: CpuVisionScratch::new(),
                vision_scratch: Glm5VisionScratch::new(),
                cache: VisionEmbeddingCache::new(VISION_CACHE_MAX_BYTES, VISION_CACHE_MAX_ENTRIES),
                #[cfg(test)]
                vit_runs: 0,
            }),
        })
    }

    /// Plans each image's canvas token count and span digest under the bounded worker permit
    /// without running the vision transformer (used by `/v1/messages/count_tokens`). Repeated
    /// images already in the LRU cache reuse their planned token count without re-decoding
    /// pixels.
    pub(super) fn plan_only(
        &self,
        sources: &[ImagePayloadRef<'_>],
    ) -> Result<Vec<PlannedImage>, String> {
        if sources.is_empty() {
            return Ok(Vec::new());
        }
        check_image_count_limit(sources.len())?;
        let mut worker = self
            .worker
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mmproj_digest = self.mmproj.weights_digest();
        let mut plans = Vec::with_capacity(sources.len());
        let mut seen_keys: Vec<([u8; 32], PlannedImage)> = Vec::new();
        for &src in sources {
            let encoded = parse_payload(src)?;
            let raw_key = raw_image_cache_key(encoded.format_tag(), encoded.digest());
            if let Some((plan, _)) = worker.cache.get(&raw_key) {
                plans.push(plan);
                continue;
            }
            if let Some((_, plan)) = seen_keys.iter().find(|(k, _)| *k == raw_key) {
                plans.push(*plan);
                continue;
            }
            let rgb = encoded
                .decode()
                .map_err(|err| format!("invalid image payload: {err}"))?;
            let plan_canvas = plan_glm5_canvas(rgb.width(), rgb.height(), &self.vision_config)
                .map_err(|err| format!("vision canvas plan failed: {err}"))?;
            let n_output_tokens = plan_canvas.n_output_tokens() as usize;
            if n_output_tokens == 0 {
                return Err("image planned zero output tokens".to_owned());
            }
            let digest = image_span_digest(
                encoded.digest(),
                rgb.width(),
                rgb.height(),
                &self.vision_config,
                &mmproj_digest,
            );
            let plan = PlannedImage {
                n_output_tokens,
                digest,
            };
            seen_keys.push((raw_key, plan));
            plans.push(plan);
        }
        Ok(plans)
    }

    /// Plans every image under the worker lock, rejects any request whose expanded prompt length
    /// reaches `max_seq_len` before running ViT or allocating embedding buffers, and then encodes
    /// uncached images into a single contiguous projected embedding buffer.
    pub(super) fn encode_images_bounded(
        &self,
        sources: &[ImagePayloadRef<'_>],
        base_token_len: usize,
        max_seq_len: usize,
    ) -> Result<PreparedPromptImages, String> {
        if sources.is_empty() {
            return Ok(PreparedPromptImages {
                plans: Vec::new(),
                embeddings: Arc::from([] as [f32; 0]),
                hidden: self.hidden,
            });
        }
        check_image_count_limit(sources.len())?;
        if base_token_len >= max_seq_len {
            return Err(format!(
                "prompt token count {base_token_len} exceeds context length {max_seq_len}"
            ));
        }

        let mut worker = self
            .worker
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mmproj_digest = self.mmproj.weights_digest();
        let mut planned: Vec<PlannedWork> = Vec::with_capacity(sources.len());
        let mut expanded_prompt_len = base_token_len;
        let mut total_image_tokens = 0usize;

        for &src in sources {
            let encoded = parse_payload(src)?;
            let raw_key = raw_image_cache_key(encoded.format_tag(), encoded.digest());
            let item = if let Some((plan, embeddings)) = worker.cache.get(&raw_key) {
                PlannedWork::Cached { plan, embeddings }
            } else if let Some((earlier_idx, earlier_plan)) =
                planned.iter().enumerate().find_map(|(idx, p)| match p {
                    PlannedWork::Pending {
                        raw_key: k, plan, ..
                    } if *k == raw_key => Some((idx, *plan)),
                    _ => None,
                })
            {
                PlannedWork::Pending {
                    raw_key,
                    plan: earlier_plan,
                    source: PendingImageSource::DuplicateOf(earlier_idx),
                }
            } else {
                let rgb = encoded
                    .decode()
                    .map_err(|err| format!("invalid image payload: {err}"))?;
                let plan_canvas = plan_glm5_canvas(rgb.width(), rgb.height(), &self.vision_config)
                    .map_err(|err| format!("vision canvas plan failed: {err}"))?;
                let n_output_tokens = plan_canvas.n_output_tokens() as usize;
                if n_output_tokens == 0 {
                    return Err("image planned zero output tokens".to_owned());
                }
                let digest = image_span_digest(
                    encoded.digest(),
                    rgb.width(),
                    rgb.height(),
                    &self.vision_config,
                    &mmproj_digest,
                );
                let source = if rgb.pixels().len() <= INLINE_DECODED_RGB_CAP_BYTES {
                    PendingImageSource::Decoded(rgb)
                } else {
                    drop(rgb);
                    PendingImageSource::Encoded(encoded)
                };
                PlannedWork::Pending {
                    raw_key,
                    plan: PlannedImage {
                        n_output_tokens,
                        digest,
                    },
                    source,
                }
            };

            let n_output_tokens = match &item {
                PlannedWork::Cached { plan, .. } | PlannedWork::Pending { plan, .. } => {
                    plan.n_output_tokens
                }
            };
            if n_output_tokens == 0 {
                return Err("image planned zero output tokens".to_owned());
            }
            expanded_prompt_len = expanded_prompt_len
                .checked_add(n_output_tokens - 1)
                .ok_or_else(|| "expanded prompt token count overflow".to_owned())?;
            if expanded_prompt_len >= max_seq_len {
                return Err(format!(
                    "prompt token count {expanded_prompt_len} exceeds context length {max_seq_len}"
                ));
            }
            total_image_tokens = total_image_tokens
                .checked_add(n_output_tokens)
                .ok_or_else(|| "total image token count overflow".to_owned())?;
            planned.push(item);
        }

        let total_elems = total_image_tokens
            .checked_mul(self.hidden)
            .ok_or_else(|| "total image embedding size overflow".to_owned())?;
        let tower_weights = self.mmproj.tower_weights();

        if planned.len() == 1 {
            let only = planned
                .pop()
                .ok_or_else(|| "missing planned image entry".to_owned())?;
            let (plan, embeddings) = match only {
                PlannedWork::Cached { plan, embeddings } => (plan, embeddings),
                PlannedWork::Pending {
                    raw_key,
                    plan,
                    source,
                } => {
                    let rgb = match source {
                        PendingImageSource::Decoded(rgb) => rgb,
                        PendingImageSource::Encoded(encoded) => encoded
                            .decode()
                            .map_err(|err| format!("invalid image payload: {err}"))?,
                        PendingImageSource::DuplicateOf(_) => {
                            return Err("single planned image cannot be a duplicate".to_owned());
                        }
                    };
                    let emb = self.run_vit_for_image(&mut worker, &tower_weights, &rgb, plan)?;
                    let shared: Arc<[f32]> = Arc::from(emb);
                    worker.cache.insert(raw_key, plan, Arc::clone(&shared));
                    (plan, shared)
                }
            };
            return Ok(PreparedPromptImages {
                plans: vec![plan],
                embeddings,
                hidden: self.hidden,
            });
        }

        let mut merged = Vec::with_capacity(total_elems);
        let mut plans = Vec::with_capacity(planned.len());
        let mut item_ranges: Vec<(usize, usize)> = Vec::with_capacity(planned.len());

        for item in planned {
            let range_start = merged.len();
            match item {
                PlannedWork::Cached { plan, embeddings } => {
                    merged.extend_from_slice(&embeddings);
                    plans.push(plan);
                }
                PlannedWork::Pending {
                    raw_key,
                    plan,
                    source,
                } => {
                    match source {
                        PendingImageSource::DuplicateOf(earlier_idx) => {
                            let &(start, end) = item_ranges
                                .get(earlier_idx)
                                .ok_or_else(|| "invalid duplicate image index".to_owned())?;
                            merged.extend_from_within(start..end);
                        }
                        PendingImageSource::Decoded(rgb) => {
                            let emb =
                                self.run_vit_for_image(&mut worker, &tower_weights, &rgb, plan)?;
                            merged.extend_from_slice(&emb);
                            worker.cache.insert(raw_key, plan, Arc::from(emb));
                        }
                        PendingImageSource::Encoded(encoded) => {
                            let rgb = encoded
                                .decode()
                                .map_err(|err| format!("invalid image payload: {err}"))?;
                            let emb =
                                self.run_vit_for_image(&mut worker, &tower_weights, &rgb, plan)?;
                            merged.extend_from_slice(&emb);
                            worker.cache.insert(raw_key, plan, Arc::from(emb));
                        }
                    }
                    plans.push(plan);
                }
            }
            item_ranges.push((range_start, merged.len()));
        }

        if merged.len() != total_elems {
            return Err(format!(
                "merged image embeddings length {} did not match planned {total_elems}",
                merged.len()
            ));
        }

        Ok(PreparedPromptImages {
            plans,
            embeddings: Arc::from(merged),
            hidden: self.hidden,
        })
    }

    /// Decodes and encodes every image in `sources` in order under the bounded worker permit,
    /// reusing cached projected rows on repeated hits.
    #[cfg(test)]
    pub(super) fn encode_images(
        &self,
        sources: &[ImagePayloadRef<'_>],
    ) -> Result<PreparedPromptImages, String> {
        self.encode_images_bounded(sources, 0, usize::MAX)
    }

    fn run_vit_for_image(
        &self,
        worker: &mut VisionWorker,
        tower_weights: &fwe_core::glm5_vision_tower::Glm5VisionTowerWeights<'_>,
        rgb: &RgbImage,
        plan: PlannedImage,
    ) -> Result<Vec<f32>, String> {
        let pre = preprocess_glm5_image(rgb, &self.vision_config)
            .map_err(|err| format!("vision preprocessing failed: {err}"))?;
        let n_toks = pre.n_output_tokens() as usize;
        if n_toks != plan.n_output_tokens {
            return Err(format!(
                "vision preprocessing produced {n_toks} tokens, expected planned {}",
                plan.n_output_tokens
            ));
        }
        #[cfg(test)]
        {
            worker.vit_runs = worker.vit_runs.saturating_add(1);
        }
        let VisionWorker {
            cpu,
            cpu_scratch,
            vision_scratch,
            ..
        } = worker;
        let mut ops = CpuVisionOps::with_scratch(cpu, cpu_scratch);
        let emb = encode_glm5_preprocessed_image(
            tower_weights,
            &pre,
            VisionAttnPrecision::F16Kv,
            &mut ops,
            vision_scratch,
        )
        .map_err(|err| format!("vision encoder failed: {err}"))?;
        let expected = n_toks
            .checked_mul(self.hidden)
            .ok_or_else(|| "vision embedding size overflow".to_owned())?;
        if emb.len() != expected {
            return Err(format!(
                "vision projector returned {} values for {n_toks} tokens of width {}",
                emb.len(),
                self.hidden
            ));
        }
        Ok(emb)
    }

    #[cfg(test)]
    pub(super) fn cache_len_for_test(&self) -> usize {
        self.worker
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .cache
            .entries
            .len()
    }

    #[cfg(test)]
    pub(super) fn vit_runs_for_test(&self) -> usize {
        self.worker
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .vit_runs
    }
}

fn check_image_count_limit(count: usize) -> Result<(), String> {
    if count > MAX_IMAGES_PER_REQUEST {
        return Err(format!(
            "request contains {count} images, exceeding maximum of {MAX_IMAGES_PER_REQUEST}"
        ));
    }
    Ok(())
}

fn parse_payload(src: ImagePayloadRef<'_>) -> Result<EncodedDataUrlImage, String> {
    match src {
        ImagePayloadRef::DataUrl(url) => parse_data_url_image(url, None),
        ImagePayloadRef::Base64 { media_type, data } => {
            parse_data_url_image(data, Some(media_type))
        }
    }
    .map_err(|err| format!("invalid image payload: {err}"))
}

fn is_unsupported_media_kind(kind: &str) -> bool {
    matches!(
        kind,
        "video"
            | "video_url"
            | "audio"
            | "audio_url"
            | "input_audio"
            | "document"
            | "file"
            | "input_image"
    )
}

fn find_field<'a>(fields: &'a [(String, ChatJson)], name: &str) -> Option<&'a ChatJson> {
    fields.iter().find(|(k, _)| k == name).map(|(_, v)| v)
}

fn is_data_url(raw: &str) -> bool {
    raw.get(..5)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("data:"))
}

/// Validates and extracts an [`ImagePayloadRef`] from an OpenAI (`image_url` / `image`) or
/// Anthropic-converted (`image`) content part's JSON fields. Strictly refuses non-`data:` URLs.
pub(super) fn extract_image_payload_from_fields<'a>(
    kind: &str,
    fields: &'a [(String, ChatJson)],
) -> Result<ImagePayloadRef<'a>, String> {
    match kind {
        "image_url" => {
            let val = find_field(fields, "image_url")
                .ok_or_else(|| "`image_url` part is missing `image_url` field".to_owned())?;
            let url = match val {
                ChatJson::String(s) => s.as_str(),
                ChatJson::Object(members) => {
                    if let Some(detail) = find_field(members, "detail") {
                        match detail {
                            ChatJson::Null => {}
                            ChatJson::String(s)
                                if matches!(s.as_str(), "auto" | "low" | "high") => {}
                            _ => {
                                return Err(
                                    "`image_url.detail` must be \"auto\", \"low\", or \"high\""
                                        .to_owned(),
                                );
                            }
                        }
                    }
                    match find_field(members, "url") {
                        Some(ChatJson::String(s)) => s.as_str(),
                        _ => {
                            return Err("`image_url.url` must be a non-empty string".to_owned());
                        }
                    }
                }
                _ => {
                    return Err("`image_url` must be an object or string".to_owned());
                }
            };
            if !is_data_url(url) {
                return Err(
                    "external image URLs are not supported; pass a base64 data: URL".to_owned(),
                );
            }
            Ok(ImagePayloadRef::DataUrl(url))
        }
        "image" => {
            if let Some(src_val) = find_field(fields, "source") {
                let src_members = src_val
                    .as_object()
                    .ok_or_else(|| "`image.source` must be a JSON object".to_owned())?;
                let src_type = find_field(src_members, "type")
                    .and_then(ChatJson::as_str)
                    .ok_or_else(|| "`image.source.type` must be a string".to_owned())?;
                match src_type {
                    "base64" => {
                        let media_type = find_field(src_members, "media_type")
                            .and_then(ChatJson::as_str)
                            .filter(|mt| {
                                mt.len() > "image/".len()
                                    && mt
                                        .get(..6)
                                        .is_some_and(|p| p.eq_ignore_ascii_case("image/"))
                            })
                            .ok_or_else(|| {
                                "`image.source.media_type` must be an `image/...` MIME type"
                                    .to_owned()
                            })?;
                        let data = find_field(src_members, "data")
                            .and_then(ChatJson::as_str)
                            .ok_or_else(|| "`image.source.data` must be a string".to_owned())?;
                        if is_data_url(data) {
                            Ok(ImagePayloadRef::DataUrl(data))
                        } else {
                            Ok(ImagePayloadRef::Base64 { media_type, data })
                        }
                    }
                    "url" => Err(
                        "external image URLs are not supported; pass source.type = \"base64\""
                            .to_owned(),
                    ),
                    other => Err(format!(
                        "unsupported `image.source.type` `{other}` (expected \"base64\")"
                    )),
                }
            } else if let Some(ChatJson::String(data)) = find_field(fields, "data") {
                if is_data_url(data) {
                    Ok(ImagePayloadRef::DataUrl(data))
                } else if let Some(ChatJson::String(media_type)) = find_field(fields, "media_type")
                {
                    Ok(ImagePayloadRef::Base64 { media_type, data })
                } else {
                    Err("external image URLs are not supported; pass a base64 data: URL".to_owned())
                }
            } else {
                Err("`image` part requires `source` or `data`".to_owned())
            }
        }
        other => Err(format!("unsupported image part type `{other}`")),
    }
}

/// Validates every media part across all messages (including `tool` `output` arrays and
/// `tool_responses` arrays if present), rejecting unsupported media (`video`, `audio`,
/// `document`) and rejecting images when `vision_enabled` is false or payloads are malformed.
pub(super) fn validate_request_media(
    messages: &[ChatMessage],
    vision_enabled: bool,
) -> Result<(), String> {
    let check_json_array = |items: &[ChatJson]| -> Result<(), String> {
        for item in items {
            let Some(members) = item.as_object() else {
                continue;
            };
            let kind = find_field(members, "type").and_then(ChatJson::as_str);
            if let Some(k) = kind {
                if is_unsupported_media_kind(k) {
                    return Err(format!("unsupported media content block type `{k}`"));
                }
                if matches!(k, "image" | "image_url") {
                    if !vision_enabled {
                        return Err("image input requires a server started with --mmproj".into());
                    }
                    let _ = extract_image_payload_from_fields(k, members)?;
                }
            }
        }
        Ok(())
    };

    for msg in messages {
        if let Some(MessageContent::Parts(parts)) = msg.content.as_ref() {
            for part in parts {
                if let ContentPart::Object { kind, extra, .. } = part {
                    if let Some(k) = kind.as_deref() {
                        if is_unsupported_media_kind(k) {
                            return Err(format!("unsupported media content block type `{k}`"));
                        }
                        if matches!(k, "image" | "image_url") {
                            if !vision_enabled {
                                return Err(
                                    "image input requires a server started with --mmproj".into()
                                );
                            }
                            let _ = extract_image_payload_from_fields(k, extra)?;
                        }
                    }
                    if let Some(ChatJson::Array(items)) = find_field(extra, "output") {
                        check_json_array(items)?;
                    }
                }
            }
        }
        if let Some(ChatJson::Array(responses)) = find_field(&msg.extra, "tool_responses") {
            for resp in responses {
                if let Some(members) = resp.as_object()
                    && let Some(ChatJson::Array(items)) = find_field(members, "output")
                {
                    check_json_array(items)?;
                }
            }
        }
    }
    Ok(())
}

/// Extracts borrowed [`ImagePayloadRef`]s from the exact emitted image list produced by
/// `chat_glm.rs`.
pub(super) fn extract_emitted_image_payloads<'a>(
    emitted: &'a [EmittedImagePart],
) -> Result<Vec<ImagePayloadRef<'a>>, String> {
    emitted
        .iter()
        .map(|part| extract_image_payload_from_fields(&part.kind, &part.fields))
        .collect()
}

/// Resolves the `<|image|>` placeholder token ID for `tokenizer`, falling back to
/// [`GLM5_IMAGE_TOKEN_ID`] when a compact fixture vocabulary omits `<|image|>`.
pub(super) fn resolve_image_token_id(tokenizer: &BpeTokenizer) -> u32 {
    tokenizer
        .token_id(concat!("<|", "image", "|>"))
        .unwrap_or(GLM5_IMAGE_TOKEN_ID)
}

/// Expanded prompt tokens, shifted message boundaries, and sorted image spans.
pub(super) struct EncodedMultimodalPrompt {
    pub(super) tokens: Vec<u32>,
    pub(super) message_tokens: Vec<usize>,
    pub(super) image_spans: Vec<ImageSpan>,
}

/// Unexpanded tokenized prompt segments with trusted `<|image|>` placeholder indices recorded
/// before any image decoding or ViT execution runs.
struct BaseTokenizedPrompt {
    tokens: Vec<u32>,
    message_tokens: Vec<usize>,
    placeholder_positions: Vec<usize>,
}

/// Fully prepared multimodal (or text-only) prompt ready for slot admission.
pub(super) struct PreparedMultimodalPrompt {
    pub(super) tokens: Vec<u32>,
    pub(super) message_tokens: Vec<usize>,
    pub(super) image_spans: Vec<ImageSpan>,
    pub(super) image_embeddings: Option<(Arc<[f32]>, usize, u32)>,
}

/// Tokenizes `rendered` once without expanding `<|image|>` placeholders, recording every
/// trusted placeholder position and refusing any untrusted (`parse_special == false`) segment
/// that emits `image_token_id`.
fn tokenize_rendered_prompt_base(
    rendered: &RenderedChatPrompt,
    tokenizer: &BpeTokenizer,
    image_token_id: u32,
) -> Result<BaseTokenizedPrompt, String> {
    let mut tokens = Vec::new();
    let mut message_tokens = Vec::with_capacity(rendered.message_end_segments.len());
    let mut placeholder_positions = Vec::new();
    let mut next_end = 0usize;

    for (seg_idx, seg) in rendered.segments.iter().enumerate() {
        while next_end < rendered.message_end_segments.len()
            && rendered.message_end_segments[next_end] == seg_idx
        {
            message_tokens.push(tokens.len());
            next_end += 1;
        }
        if seg.text.is_empty() {
            continue;
        }
        if !seg.parse_special {
            let seg_tokens = tokenizer.encode(&seg.text, false);
            if seg_tokens.contains(&image_token_id) {
                return Err("literal prompt segment produced an image placeholder token".to_owned());
            }
            tokens.extend(seg_tokens);
            continue;
        }
        let seg_tokens = encode_with_image_placeholder(tokenizer, &seg.text, true, image_token_id);
        for tok in seg_tokens {
            if tok == image_token_id {
                placeholder_positions.push(tokens.len());
            }
            tokens.push(tok);
        }
    }
    while next_end < rendered.message_end_segments.len() {
        message_tokens.push(tokens.len());
        next_end += 1;
    }

    Ok(BaseTokenizedPrompt {
        tokens,
        message_tokens,
        placeholder_positions,
    })
}

/// Expands every trusted `<|image|>` placeholder recorded in `base` according to `plans`,
/// shifting `message_tokens` and recording validated [`ImageSpan`]s in one linear pass.
fn expand_base_prompt_with_plans(
    base: BaseTokenizedPrompt,
    plans: &[PlannedImage],
    image_token_id: u32,
) -> Result<EncodedMultimodalPrompt, String> {
    if base.placeholder_positions.len() > plans.len() {
        return Err(format!(
            "rendered prompt emitted more <|image|> placeholders than the {} image(s) extracted",
            plans.len()
        ));
    }
    if base.placeholder_positions.len() < plans.len() {
        return Err(format!(
            "rendered prompt emitted {} <|image|> placeholder(s), expected {}",
            base.placeholder_positions.len(),
            plans.len()
        ));
    }
    if plans.is_empty() {
        return Ok(EncodedMultimodalPrompt {
            tokens: base.tokens,
            message_tokens: base.message_tokens,
            image_spans: Vec::new(),
        });
    }

    let mut extra_tokens = 0usize;
    for plan in plans {
        if plan.n_output_tokens == 0 {
            return Err("image encoded to zero output tokens".to_owned());
        }
        extra_tokens = extra_tokens
            .checked_add(plan.n_output_tokens - 1)
            .ok_or_else(|| "expanded prompt token count overflow".to_owned())?;
    }
    let final_len = base
        .tokens
        .len()
        .checked_add(extra_tokens)
        .ok_or_else(|| "expanded prompt token count overflow".to_owned())?;

    let mut out = Vec::with_capacity(final_len);
    let mut spans = Vec::with_capacity(plans.len());
    let mut cursor = 0usize;
    for (&placeholder_pos, plan) in base.placeholder_positions.iter().zip(plans) {
        out.extend_from_slice(&base.tokens[cursor..placeholder_pos]);
        let start = out.len();
        out.extend(std::iter::repeat_n(image_token_id, plan.n_output_tokens));
        spans.push(ImageSpan {
            start,
            len: plan.n_output_tokens,
            digest: plan.digest,
        });
        cursor = placeholder_pos + 1;
    }
    out.extend_from_slice(&base.tokens[cursor..]);

    let mut shifted_boundaries = Vec::with_capacity(base.message_tokens.len());
    let mut p_idx = 0usize;
    let mut cumulative_shift = 0usize;
    for boundary in base.message_tokens {
        while p_idx < base.placeholder_positions.len()
            && base.placeholder_positions[p_idx] < boundary
        {
            cumulative_shift += plans[p_idx].n_output_tokens - 1;
            p_idx += 1;
        }
        shifted_boundaries.push(boundary + cumulative_shift);
    }

    validate_image_spans(&spans, out.len())?;
    Ok(EncodedMultimodalPrompt {
        tokens: out,
        message_tokens: shifted_boundaries,
        image_spans: spans,
    })
}

/// Tokenizes `rendered`, expanding each `<|image|>` placeholder in `parse_special: true`
/// segments to `plans[k].n_output_tokens` copies of `image_token_id`, recording the resulting
/// [`ImageSpan`]s, and computing shifted per-message boundary token indices in one pass.
pub(super) fn encode_rendered_prompt_with_images(
    rendered: &RenderedChatPrompt,
    tokenizer: &BpeTokenizer,
    plans: &[PlannedImage],
    image_token_id: u32,
) -> Result<EncodedMultimodalPrompt, String> {
    let base = tokenize_rendered_prompt_base(rendered, tokenizer, image_token_id)?;
    expand_base_prompt_with_plans(base, plans, image_token_id)
}

/// Prepares a rendered prompt for inference across both OpenAI `/v1/chat/completions` and
/// Anthropic `/v1/messages`: tokenizes segments first, enforces [`MAX_IMAGES_PER_REQUEST`] and
/// the `max_seq_len` context bound before running ViT or allocating projected embeddings, and
/// returns the expanded tokens, shifted message boundaries, image spans, and contiguous image
/// embeddings.
pub(super) fn prepare_prompt_for_execution(
    rendered: &RenderedChatPrompt,
    tokenizer: &BpeTokenizer,
    vision: Option<&VisionProcessor>,
    max_seq_len: usize,
) -> Result<PreparedMultimodalPrompt, String> {
    if rendered.emitted_images.is_empty() {
        let (tokens, message_tokens) = if vision.is_some() {
            let image_token_id = resolve_image_token_id(tokenizer);
            let encoded =
                encode_rendered_prompt_with_images(rendered, tokenizer, &[], image_token_id)?;
            (encoded.tokens, encoded.message_tokens)
        } else {
            rendered.encode_with_message_boundaries(tokenizer)
        };
        if tokens.is_empty() || tokens.len() >= max_seq_len {
            return Err(format!(
                "prompt token count {} outside valid range 1..{max_seq_len}",
                tokens.len()
            ));
        }
        return Ok(PreparedMultimodalPrompt {
            tokens,
            message_tokens,
            image_spans: Vec::new(),
            image_embeddings: None,
        });
    }

    let Some(vision) = vision else {
        return Err("image input requires a server started with --mmproj".to_owned());
    };
    check_image_count_limit(rendered.emitted_images.len())?;
    let payloads = extract_emitted_image_payloads(&rendered.emitted_images)?;
    let image_token_id = resolve_image_token_id(tokenizer);
    let base = tokenize_rendered_prompt_base(rendered, tokenizer, image_token_id)?;
    if base.placeholder_positions.len() != payloads.len() {
        return Err(format!(
            "rendered prompt emitted {} <|image|> placeholder(s), expected {}",
            base.placeholder_positions.len(),
            payloads.len()
        ));
    }
    if base.tokens.is_empty() || base.tokens.len() >= max_seq_len {
        return Err(format!(
            "prompt token count {} exceeds context length {max_seq_len}",
            base.tokens.len()
        ));
    }

    let prepared = vision.encode_images_bounded(&payloads, base.tokens.len(), max_seq_len)?;
    let encoded = expand_base_prompt_with_plans(base, &prepared.plans, image_token_id)?;
    if encoded.tokens.is_empty() || encoded.tokens.len() >= max_seq_len {
        return Err(format!(
            "prompt token count {} outside valid range 1..{max_seq_len}",
            encoded.tokens.len()
        ));
    }

    Ok(PreparedMultimodalPrompt {
        tokens: encoded.tokens,
        message_tokens: encoded.message_tokens,
        image_spans: encoded.image_spans,
        image_embeddings: Some((prepared.embeddings, prepared.hidden, image_token_id)),
    })
}

/// Computes the exact expanded prompt token count for `/v1/messages/count_tokens` using canvas
/// planning only (never running ViT) while enforcing [`MAX_IMAGES_PER_REQUEST`] and the literal
/// `<|image|>` segment invariant.
pub(super) fn count_prompt_tokens(
    rendered: &RenderedChatPrompt,
    tokenizer: &BpeTokenizer,
    vision: Option<&VisionProcessor>,
) -> Result<usize, String> {
    if rendered.emitted_images.is_empty() {
        return if vision.is_some() {
            let image_token_id = resolve_image_token_id(tokenizer);
            let encoded =
                encode_rendered_prompt_with_images(rendered, tokenizer, &[], image_token_id)?;
            Ok(encoded.tokens.len())
        } else {
            let (tokens, _) = rendered.encode_with_message_boundaries(tokenizer);
            Ok(tokens.len())
        };
    }

    let Some(vision) = vision else {
        return Err("image input requires a server started with --mmproj".to_owned());
    };
    check_image_count_limit(rendered.emitted_images.len())?;
    let payloads = extract_emitted_image_payloads(&rendered.emitted_images)?;
    let image_token_id = resolve_image_token_id(tokenizer);
    let base = tokenize_rendered_prompt_base(rendered, tokenizer, image_token_id)?;
    let plans = vision.plan_only(&payloads)?;
    let encoded = expand_base_prompt_with_plans(base, &plans, image_token_id)?;
    Ok(encoded.tokens.len())
}

/// Pure-Rust base64 encoder for self-contained multimodal tests (avoids extra CLI crate deps).
#[cfg(test)]
pub(crate) fn encode_test_base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0];
        let b1 = chunk.get(1).copied().unwrap_or(0);
        let b2 = chunk.get(2).copied().unwrap_or(0);
        let triple = (u32::from(b0) << 16) | (u32::from(b1) << 8) | u32::from(b2);
        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Pure-Rust valid uncompressed 24-bit RGB PNG encoder for self-contained multimodal tests.
#[cfg(test)]
pub(crate) fn encode_test_png(width: u32, height: u32, rgb: &[u8]) -> Vec<u8> {
    fn crc32(bytes: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFF_u32;
        for &b in bytes {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = if crc & 1 != 0 {
                    (crc >> 1) ^ 0xEDB8_8320
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    }
    fn adler32(bytes: &[u8]) -> u32 {
        const MOD: u32 = 65_521;
        let mut s1 = 1_u32;
        let mut s2 = 0_u32;
        for &b in bytes {
            s1 = (s1 + u32::from(b)) % MOD;
            s2 = (s2 + s1) % MOD;
        }
        (s2 << 16) | s1
    }
    fn push_chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let start = out.len();
        out.extend_from_slice(tag);
        out.extend_from_slice(data);
        let crc = crc32(&out[start..]);
        out.extend_from_slice(&crc.to_be_bytes());
    }

    let row_bytes = width as usize * 3;
    let mut raw = Vec::with_capacity(height as usize * (row_bytes + 1));
    for y in 0..height as usize {
        raw.push(0u8); // filter type 0 (None)
        raw.extend_from_slice(&rgb[y * row_bytes..(y + 1) * row_bytes]);
    }
    // Valid zlib stream using uncompressed DEFLATE stored blocks (max 65,535 bytes each).
    let mut zlib = Vec::with_capacity(raw.len() + 64);
    zlib.extend_from_slice(&[0x78, 0x01]);
    let mut offset = 0usize;
    while offset < raw.len() {
        let block_len = (raw.len() - offset).min(65_535);
        let is_final = offset + block_len == raw.len();
        zlib.push(u8::from(is_final));
        let len_u16 = block_len as u16;
        zlib.extend_from_slice(&len_u16.to_le_bytes());
        zlib.extend_from_slice(&(!len_u16).to_le_bytes());
        zlib.extend_from_slice(&raw[offset..offset + block_len]);
        offset += block_len;
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut png = Vec::with_capacity(zlib.len() + 64);
    png.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit RGB
    push_chunk(&mut png, b"IHDR", &ihdr);
    push_chunk(&mut png, b"IDAT", &zlib);
    push_chunk(&mut png, b"IEND", &[]);
    png
}

#[cfg(test)]
mod tests {
    use super::*;
    use fwe_core::glm5::GLM5_IMAGE_TOKEN_ID;
    use fwe_glm5_fixture::mmproj::{synthetic_rgb, tiny_glm5v_mmproj_gguf};

    fn span(start: usize, len: usize, tag: u8) -> ImageSpan {
        ImageSpan {
            start,
            len,
            digest: [tag; 32],
        }
    }

    #[test]
    fn image_span_prefix_compatibility_handles_exact_partial_and_mismatched_spans() {
        let a = [span(5, 16, 0xAA)];
        let b = [span(5, 16, 0xBB)];
        let a_wider = [span(5, 20, 0xAA)];
        let two_a = [span(5, 16, 0xAA), span(25, 16, 0xCC)];
        let two_b = [span(5, 16, 0xAA), span(25, 16, 0xDD)];

        // Before the diverging image starts, both sequences are compatible.
        assert!(image_spans_compatible_up_to(&a, &b, 0));
        assert!(image_spans_compatible_up_to(&a, &b, 5));
        // Inside or past a diverging image (even mid-span at 10), they are incompatible.
        assert!(!image_spans_compatible_up_to(&a, &b, 6));
        assert!(!image_spans_compatible_up_to(&a, &b, 10));
        assert!(!image_spans_compatible_up_to(&a, &b, 21));
        // Same digest with different span length (different pixel budget) is incompatible.
        assert!(!image_spans_compatible_up_to(&a, &a_wider, 10));
        // Matching first image, diverging second image.
        assert!(image_spans_compatible_up_to(&two_a, &two_b, 21));
        assert!(image_spans_compatible_up_to(&two_a, &two_b, 25));
        assert!(!image_spans_compatible_up_to(&two_a, &two_b, 26));
        // Matching same image even mid-span.
        assert!(image_spans_compatible_up_to(&a, &a, 10));

        // `max_compatible_prefix_len` caps identical u32 token arrays at the first diverging span.
        let same_tokens = vec![GLM5_IMAGE_TOKEN_ID; 45];
        assert_eq!(
            max_compatible_prefix_len(&same_tokens, &a, &same_tokens, &b),
            5
        );
        assert_eq!(
            max_compatible_prefix_len(&same_tokens, &two_a, &same_tokens, &two_b),
            25
        );
        assert_eq!(
            max_compatible_prefix_len(&same_tokens, &a, &same_tokens, &[]),
            5
        );
        assert_eq!(
            max_compatible_prefix_len(&same_tokens, &two_a, &same_tokens, &two_a),
            45
        );
        assert_eq!(spans_before(&two_a, 25).as_ref(), &[span(5, 16, 0xAA)]);
        assert_eq!(spans_before(&two_a, 5).as_ref(), &[]);
    }

    #[test]
    fn extract_image_payload_rejects_external_urls_and_accepts_base64_shapes()
    -> Result<(), Box<dyn std::error::Error>> {
        for url in [
            "https://example.com/a.png",
            "http://127.0.0.1/a.png",
            "file:///etc/passwd",
            "ftp://example.com/a.png",
        ] {
            let fields = vec![(
                "image_url".to_owned(),
                ChatJson::Object(vec![("url".to_owned(), ChatJson::String(url.to_owned()))]),
            )];
            assert!(
                extract_image_payload_from_fields("image_url", &fields).is_err(),
                "{url} must be rejected"
            );
        }

        let anthropic_url = vec![(
            "source".to_owned(),
            ChatJson::Object(vec![
                ("type".to_owned(), ChatJson::String("url".to_owned())),
                (
                    "url".to_owned(),
                    ChatJson::String("https://example.com/a.png".to_owned()),
                ),
            ]),
        )];
        assert!(extract_image_payload_from_fields("image", &anthropic_url).is_err());

        let data_url = vec![(
            "image_url".to_owned(),
            ChatJson::Object(vec![
                (
                    "url".to_owned(),
                    ChatJson::String("DATA:image/png;base64,AAAA".to_owned()),
                ),
                ("detail".to_owned(), ChatJson::String("high".to_owned())),
            ]),
        )];
        assert_eq!(
            extract_image_payload_from_fields("image_url", &data_url)?,
            ImagePayloadRef::DataUrl("DATA:image/png;base64,AAAA")
        );

        let b64_src = vec![(
            "source".to_owned(),
            ChatJson::Object(vec![
                ("type".to_owned(), ChatJson::String("base64".to_owned())),
                (
                    "media_type".to_owned(),
                    ChatJson::String("image/png".to_owned()),
                ),
                ("data".to_owned(), ChatJson::String("AAAA".to_owned())),
            ]),
        )];
        assert_eq!(
            extract_image_payload_from_fields("image", &b64_src)?,
            ImagePayloadRef::Base64 {
                media_type: "image/png",
                data: "AAAA",
            }
        );
        Ok(())
    }

    #[test]
    fn vision_processor_plans_encodes_and_hits_lru_cache() -> Result<(), Box<dyn std::error::Error>>
    {
        let dir = tempfile::tempdir()?;
        let mmproj_path = dir.path().join("mmproj.gguf");
        std::fs::write(&mmproj_path, tiny_glm5v_mmproj_gguf()?)?;
        let mmproj = LoadedGlm5Mmproj::open(&mmproj_path)?;
        let vision_cfg = mmproj.vision_config().clone();
        let hidden = vision_cfg.projection_dim() as usize;
        let proc = VisionProcessor::new(mmproj, vision_cfg, hidden, 2)?;

        let png = encode_test_png(28, 28, &synthetic_rgb(28, 28));
        let data_url = format!("data:image/png;base64,{}", encode_test_base64(&png));
        let src = [ImagePayloadRef::DataUrl(&data_url)];

        // `plan_only` computes token count & digest without populating the ViT embedding cache.
        let planned = proc.plan_only(&src)?;
        assert_eq!(planned.len(), 1);
        assert_eq!(planned[0].n_output_tokens, 16);
        assert_eq!(proc.cache_len_for_test(), 0);

        // First `encode_images` runs ViT and populates the cache.
        let first = proc.encode_images(&src)?;
        assert_eq!(first.plans, planned);
        assert_eq!(first.embeddings.len(), 16 * hidden);
        assert_eq!(proc.cache_len_for_test(), 1);

        // Second `encode_images` hits the LRU cache without re-running ViT and yields bit-identical rows.
        assert_eq!(proc.vit_runs_for_test(), 1);
        let second = proc.encode_images(&src)?;
        assert_eq!(proc.vit_runs_for_test(), 1);
        assert_eq!(second.plans, first.plans);
        assert_eq!(
            first
                .embeddings
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            second
                .embeddings
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );

        // Pre-ViT context gate: rejecting when planned expanded tokens >= max_seq_len runs zero ViT.
        let png2 = encode_test_png(28, 28, &vec![200u8; 28 * 28 * 3]);
        let data_url2 = format!("data:image/png;base64,{}", encode_test_base64(&png2));
        let src2 = [ImagePayloadRef::DataUrl(&data_url2)];
        let runs_before = proc.vit_runs_for_test();
        let cache_before = proc.cache_len_for_test();
        let err = proc
            .encode_images_bounded(&src2, 20, 32)
            .err()
            .ok_or("expected context-length rejection before ViT")?;
        assert!(err.contains("exceeds context length"), "{err}");
        assert_eq!(proc.vit_runs_for_test(), runs_before);
        assert_eq!(proc.cache_len_for_test(), cache_before);

        // Image-count gate: > MAX_IMAGES_PER_REQUEST fails before any decode or ViT run.
        let too_many = vec![ImagePayloadRef::DataUrl(&data_url2); MAX_IMAGES_PER_REQUEST + 1];
        let cap_err = proc
            .encode_images_bounded(&too_many, 4, 8192)
            .err()
            .ok_or("expected image-count cap rejection")?;
        assert!(cap_err.contains("exceeding maximum"), "{cap_err}");
        assert_eq!(proc.vit_runs_for_test(), runs_before);
        assert_eq!(proc.cache_len_for_test(), cache_before);

        // Duplicate uncached images in one request run ViT only once and produce contiguous rows.
        let dup_src = [
            ImagePayloadRef::DataUrl(&data_url2),
            ImagePayloadRef::DataUrl(&data_url2),
        ];
        let dup_out = proc.encode_images_bounded(&dup_src, 4, 256)?;
        assert_eq!(proc.vit_runs_for_test(), runs_before + 1);
        assert_eq!(dup_out.plans.len(), 2);
        assert_eq!(dup_out.embeddings.len(), 32 * hidden);
        assert_eq!(
            &dup_out.embeddings[..16 * hidden],
            &dup_out.embeddings[16 * hidden..]
        );
        Ok(())
    }

    #[test]
    fn image_span_digest_and_model_weights_bind_mmproj_budget_and_dimensions()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let mmproj_path = dir.path().join("mmproj.gguf");
        std::fs::write(&mmproj_path, tiny_glm5v_mmproj_gguf()?)?;
        let mmproj = LoadedGlm5Mmproj::open(&mmproj_path)?;
        let cfg_default = mmproj.vision_config().clone();
        let cfg_alt_budget = cfg_default.with_token_budget(Some(4), Some(64))?;

        let raw_digest = [0x11; 32];
        let mmproj_a = [0xAA; 32];
        let mmproj_b = [0xBB; 32];

        // Distinct projector digests produce distinct span digests and weights identities.
        let span_a = image_span_digest(&raw_digest, 28, 28, &cfg_default, &mmproj_a);
        let span_b = image_span_digest(&raw_digest, 28, 28, &cfg_default, &mmproj_b);
        assert_ne!(span_a, span_b);

        let weights_a = vision_model_weights_identity("base-weights", &mmproj_a, &cfg_default);
        let weights_b = vision_model_weights_identity("base-weights", &mmproj_b, &cfg_default);
        assert_ne!(weights_a, weights_b);

        // Distinct pixel budgets produce distinct span digests and weights identities.
        let span_alt_budget = image_span_digest(&raw_digest, 28, 28, &cfg_alt_budget, &mmproj_a);
        assert_ne!(span_a, span_alt_budget);
        let weights_alt_budget =
            vision_model_weights_identity("base-weights", &mmproj_a, &cfg_alt_budget);
        assert_ne!(weights_a, weights_alt_budget);

        // Distinct decoded dimensions produce distinct span digests.
        let span_alt_dims = image_span_digest(&raw_digest, 56, 28, &cfg_default, &mmproj_a);
        assert_ne!(span_a, span_alt_dims);
        Ok(())
    }

    #[test]
    fn encode_rendered_prompt_enforces_placeholder_alignment_and_literal_guard()
    -> Result<(), Box<dyn std::error::Error>> {
        use crate::chat::{PromptSegment, RenderFlags, ToolParamSchemas};
        use fwe_formats::gguf::GgufFile;
        use fwe_glm5_fixture::tiny_glm5_gguf;

        let dir = tempfile::tempdir()?;
        let model_path = dir.path().join("tiny_glm5.gguf");
        std::fs::write(&model_path, tiny_glm5_gguf()?)?;
        let mut gguf = GgufFile::open(&model_path)?;
        let tokenizer = BpeTokenizer::from_gguf(&mut gguf)?;
        let image_token_id = resolve_image_token_id(&tokenizer);

        let make_rendered = |segments: Vec<PromptSegment>| RenderedChatPrompt {
            message_end_segments: vec![segments.len()],
            chain_element_of: vec![0],
            render_flags: RenderFlags {
                enable_thinking: false,
                preserve_thinking: false,
                reasoning_effort: None,
                add_generation_prompt: false,
            },
            started_in_think: false,
            has_tools: false,
            tool_schemas: ToolParamSchemas::default(),
            emitted_images: Vec::new(),
            segments,
        };

        let rendered = make_rendered(vec![
            PromptSegment {
                text: concat!(
                    "<|",
                    "begin_of_image",
                    "|><|",
                    "image",
                    "|><|",
                    "end_of_image",
                    "|>"
                )
                .to_owned(),
                parse_special: true,
            },
            PromptSegment {
                text: "Describe.".to_owned(),
                parse_special: false,
            },
        ]);
        let one_plan = [PlannedImage {
            n_output_tokens: 4,
            digest: [0x12; 32],
        }];
        let two_plans = [
            one_plan[0],
            PlannedImage {
                n_output_tokens: 4,
                digest: [0x34; 32],
            },
        ];

        // Exact 1:1 placeholder match succeeds.
        let ok =
            encode_rendered_prompt_with_images(&rendered, &tokenizer, &one_plan, image_token_id)?;
        assert_eq!(ok.image_spans.len(), 1);
        assert_eq!(ok.image_spans[0].len, 4);

        // Fewer placeholders than plans is rejected.
        assert!(
            encode_rendered_prompt_with_images(&rendered, &tokenizer, &two_plans, image_token_id)
                .is_err()
        );
        // More placeholders than plans is rejected.
        assert!(
            encode_rendered_prompt_with_images(&rendered, &tokenizer, &[], image_token_id).is_err()
        );

        // A literal segment producing `image_token_id` is rejected structurally.
        let lit_tokens = tokenizer.encode("Describe.", false);
        let colliding_id = *lit_tokens.first().ok_or("expected literal tokens")?;
        let lit_only = make_rendered(vec![PromptSegment {
            text: "Describe.".to_owned(),
            parse_special: false,
        }]);
        let lit_err = encode_rendered_prompt_with_images(&lit_only, &tokenizer, &[], colliding_id)
            .err()
            .ok_or("expected literal image token collision error")?;
        assert!(lit_err.contains("literal prompt segment"), "{lit_err}");
        Ok(())
    }
}
