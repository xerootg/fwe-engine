//! Pure-Rust GPT-2 byte-level BPE tokenizer for Qwen (`qwen35`, `qwen4`) and GLM-5.3-Flash
//! (`glm4` / `glm5`) GGUF checkpoints.
//!
//! Zero external tokenizer/regex dependencies: loads vocabulary, merge ranks, pre-tokenizer
//! mode, and special/added token metadata directly from a `GgufFile` under strict memory caps.

use core::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::fmt;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::gguf::{GgufError, GgufFile, GgufValue, ShardedGgufFile};
use crate::io::{BoundedIoError, read_bounded, write_atomic};
use crate::unicode_cat::{is_unicode_letter, is_unicode_mark, is_unicode_number};

/// Hard cap on serialized bundle tokenizer JSON file size (128 MiB).
pub const MAX_TOKENIZER_JSON_BYTES: u64 = 128 * 1024 * 1024;

/// Hard cap on vocabulary token count loaded from GGUF.
pub const MAX_VOCAB_SIZE: usize = 524_288;
/// Hard cap on total UTF-8 vocabulary string bytes (64 MiB).
pub const MAX_VOCAB_BYTES: usize = 64 * 1024 * 1024;
/// Hard cap on BPE merge rules loaded from GGUF.
pub const MAX_MERGES_COUNT: usize = 524_288;
/// Hard cap on total UTF-8 merge string bytes (64 MiB).
pub const MAX_MERGES_BYTES: usize = 64 * 1024 * 1024;

/// GGUF `token_type` discriminants (`llama_token_type`).
pub const TOKEN_TYPE_NORMAL: i32 = 1;
pub const TOKEN_TYPE_UNKNOWN: i32 = 2;
pub const TOKEN_TYPE_CONTROL: i32 = 3;
pub const TOKEN_TYPE_USER_DEFINED: i32 = 4;
pub const TOKEN_TYPE_UNUSED: i32 = 5;
pub const TOKEN_TYPE_BYTE: i32 = 6;

/// Pre-tokenization regex family selected by `tokenizer.ggml.pre`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PreTokenizer {
    /// Qwen2 / Qwen3.8 (`qwen2`, `qwen35`, `default`, or omitted): single-digit `\p{N}`.
    Qwen2,
    /// Qwen4 (`qwen4`): single-digit `\p{N}` and `[\p{L}\p{M}]+` word bodies.
    Qwen4,
    /// GLM-4 / GLM-5.3-Flash (`glm4`, `glm5`): `\p{N}{1,3}` 1-to-3 digit runs and `\p{L}+` words.
    Glm4,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TokenKind {
    Normal,
    Control,
    UserDefined,
    Unused,
}

#[derive(Debug, Clone)]
struct AddedToken {
    text: String,
    id: u32,
    is_control: bool,
}

/// Byte-level BPE tokenizer loaded from a GGUF checkpoint.
#[derive(Debug, Clone)]
pub struct BpeTokenizer {
    vocab: Vec<String>,
    token_kinds: Vec<TokenKind>,
    added_tokens: Vec<AddedToken>,
    added_first_bytes_all: [bool; 256],
    added_first_bytes_user: [bool; 256],
    byte_to_id: [u32; 256],
    byte_to_unicode: [char; 256],
    /// Direct lookup table populated when `ignore_merges == true` (`qwen4`, `glm4`, `glm5`).
    direct_token_to_id: HashMap<String, u32>,
    pre_tokenizer: PreTokenizer,
    ignore_merges: bool,
    merges: HashMap<(u32, u32), (u32, u32)>,
    unicode_to_byte: HashMap<char, u8>,
    bos_token_id: Option<u32>,
    eos_token_ids: Vec<u32>,
    pad_token_id: Option<u32>,
}

impl BpeTokenizer {
    /// Loads a GPT-2 byte-level BPE tokenizer from shard 0 of a `ShardedGgufFile`.
    pub fn from_sharded_gguf(gguf: &mut ShardedGgufFile) -> Result<Self, TokenizerError> {
        let vocab = gguf
            .read_string_array("tokenizer.ggml.tokens", MAX_VOCAB_SIZE, MAX_VOCAB_BYTES)
            .map_err(TokenizerError::Gguf)?;
        if vocab.is_empty() {
            return Err(TokenizerError::EmptyVocabulary);
        }
        let merges_raw = gguf
            .read_string_array("tokenizer.ggml.merges", MAX_MERGES_COUNT, MAX_MERGES_BYTES)
            .map_err(TokenizerError::Gguf)?;
        let token_types = gguf
            .read_i32_array("tokenizer.ggml.token_type", MAX_VOCAB_SIZE)
            .map_err(TokenizerError::Gguf)?;
        Self::from_loaded_metadata(gguf.metadata(), vocab, &merges_raw, token_types.as_deref())
    }

    /// Loads a GPT-2 byte-level BPE tokenizer directly from an open `GgufFile`.
    pub fn from_gguf(gguf: &mut GgufFile) -> Result<Self, TokenizerError> {
        let vocab = gguf
            .read_string_array("tokenizer.ggml.tokens", MAX_VOCAB_SIZE, MAX_VOCAB_BYTES)
            .map_err(TokenizerError::Gguf)?;
        if vocab.is_empty() {
            return Err(TokenizerError::EmptyVocabulary);
        }
        let merges_raw = gguf
            .read_string_array("tokenizer.ggml.merges", MAX_MERGES_COUNT, MAX_MERGES_BYTES)
            .map_err(TokenizerError::Gguf)?;
        let token_types = gguf
            .read_i32_array("tokenizer.ggml.token_type", MAX_VOCAB_SIZE)
            .map_err(TokenizerError::Gguf)?;
        Self::from_loaded_metadata(gguf.metadata(), vocab, &merges_raw, token_types.as_deref())
    }

    fn from_loaded_metadata(
        metadata: &HashMap<String, GgufValue>,
        vocab: Vec<String>,
        merges_raw: &[String],
        token_types: Option<&[i32]>,
    ) -> Result<Self, TokenizerError> {
        if let Some(tt) = token_types
            && tt.len() != vocab.len()
        {
            return Err(TokenizerError::TokenTypeLengthMismatch {
                vocab_len: vocab.len(),
                token_types_len: tt.len(),
            });
        }
        if let Some(model_val) = metadata.get("tokenizer.ggml.model") {
            let model_str =
                model_val
                    .as_str()
                    .ok_or(TokenizerError::Gguf(GgufError::InvalidMetadataValue(
                        "tokenizer.ggml.model",
                    )))?;
            if model_str != "gpt2" {
                return Err(TokenizerError::UnsupportedModel(model_str.to_owned()));
            }
        }

        let (pre_tokenizer, ignore_merges) = match metadata.get("tokenizer.ggml.pre") {
            None => (PreTokenizer::Qwen2, false),
            Some(val) => {
                let pre =
                    val.as_str()
                        .ok_or(TokenizerError::Gguf(GgufError::InvalidMetadataValue(
                            "tokenizer.ggml.pre",
                        )))?;
                match pre {
                    "default" | "qwen2" | "qwen35" => (PreTokenizer::Qwen2, false),
                    "qwen4" => (PreTokenizer::Qwen4, true),
                    "glm4" | "glm5" => (PreTokenizer::Glm4, true),
                    other => return Err(TokenizerError::UnsupportedPreTokenizer(other.to_owned())),
                }
            }
        };

        let add_bos = match metadata.get("tokenizer.ggml.add_bos_token") {
            None => false,
            Some(v) => v
                .as_bool()
                .ok_or(TokenizerError::Gguf(GgufError::InvalidMetadataValue(
                    "tokenizer.ggml.add_bos_token",
                )))?,
        };
        let bos_token_id = if pre_tokenizer == PreTokenizer::Glm4 && !add_bos {
            // GLM-5.3-Flash has no BOS token (`SPEC.md` §9, `llama-vocab.cpp` `glm4`/`glm5`
            // pre-type), even though GGUF conversion writes `[gMASK]` to `bos_token_id`.
            None
        } else {
            checked_opt_u32_meta(metadata, "tokenizer.ggml.bos_token_id")?
        };

        let mut eos_token_ids = Vec::with_capacity(3);
        for key in [
            "tokenizer.ggml.eos_token_id",
            "tokenizer.ggml.eot_token_id",
            "tokenizer.ggml.eom_token_id",
        ] {
            if let Some(id) = checked_opt_u32_meta(metadata, key)?
                && !eos_token_ids.contains(&id)
            {
                eos_token_ids.push(id);
            }
        }
        let pad_token_id = checked_opt_u32_meta(metadata, "tokenizer.ggml.padding_token_id")?;

        Self::from_parts_with_pre(
            vocab,
            merges_raw,
            token_types,
            pre_tokenizer,
            ignore_merges,
            bos_token_id,
            eos_token_ids,
            pad_token_id,
        )
    }

    /// Atomically persists this tokenizer into a compact bundle JSON file (`tokenizer.json`)
    /// so subsequent startups skip GGUF string-array parsing.
    pub fn write_bundle_json(&self, path: &Path) -> Result<(), TokenizerError> {
        let mut special_ids = Vec::new();
        let mut user_defined_ids = Vec::new();
        let mut unused_ids = Vec::new();
        for (i, &kind) in self.token_kinds.iter().enumerate() {
            let id = i as u32;
            match kind {
                TokenKind::Normal => {}
                TokenKind::Control => special_ids.push(id),
                TokenKind::UserDefined => user_defined_ids.push(id),
                TokenKind::Unused => unused_ids.push(id),
            }
        }
        let mut merges: Vec<[u32; 4]> = self
            .merges
            .iter()
            .map(|(&(l, r), &(rank, merged))| [l, r, rank, merged])
            .collect();
        merges.sort_unstable_by_key(|m| m[2]);

        let dto = TokenizerBundleDto {
            vocab: &self.vocab,
            special_ids,
            user_defined_ids,
            unused_ids,
            merges,
            pre_tokenizer: self.pre_tokenizer,
            ignore_merges: self.ignore_merges,
            bos_token_id: self.bos_token_id,
            eos_token_ids: &self.eos_token_ids,
            pad_token_id: self.pad_token_id,
        };
        let payload = serde_json::to_vec(&dto).map_err(TokenizerError::Json)?;
        write_atomic(path, &payload).map_err(TokenizerError::Io)
    }

    /// Loads and strictly validates a `BpeTokenizer` from a bundle `tokenizer.json` file.
    pub fn from_bundle_json(path: &Path) -> Result<Self, TokenizerError> {
        let raw =
            read_bounded(path, MAX_TOKENIZER_JSON_BYTES).map_err(TokenizerError::BoundedIo)?;
        let dto: TokenizerBundleOwnedDto =
            serde_json::from_slice(&raw).map_err(TokenizerError::Json)?;
        if dto.vocab.is_empty() {
            return Err(TokenizerError::EmptyVocabulary);
        }
        if dto.vocab.len() > MAX_VOCAB_SIZE
            || dto.special_ids.len() > MAX_VOCAB_SIZE
            || dto.user_defined_ids.len() > MAX_VOCAB_SIZE
            || dto.unused_ids.len() > MAX_VOCAB_SIZE
        {
            return Err(TokenizerError::VocabOverflow);
        }
        let vocab_len = dto.vocab.len();
        let mut token_to_id: HashMap<&str, u32> = HashMap::with_capacity(vocab_len);
        for (idx, tok) in dto.vocab.iter().enumerate() {
            let id = u32::try_from(idx).map_err(|_| TokenizerError::VocabOverflow)?;
            token_to_id.entry(tok.as_str()).or_insert(id);
        }

        let byte_to_unicode = build_gpt2_byte_to_unicode();
        let mut unicode_to_byte = HashMap::with_capacity(256);
        let mut byte_to_id = [0u32; 256];
        let mut ch_buf = [0u8; 4];
        for (byte_val, &ch) in byte_to_unicode.iter().enumerate() {
            unicode_to_byte.insert(ch, byte_val as u8);
            let s = ch.encode_utf8(&mut ch_buf);
            let id = *token_to_id
                .get(s)
                .ok_or(TokenizerError::MissingByteToken(byte_val as u8))?;
            byte_to_id[byte_val] = id;
        }

        let mut token_kinds = vec![TokenKind::Normal; vocab_len];
        for (ids, kind) in [
            (&dto.unused_ids, TokenKind::Unused),
            (&dto.user_defined_ids, TokenKind::UserDefined),
            (&dto.special_ids, TokenKind::Control),
        ] {
            for &id in ids {
                let idx = id as usize;
                if idx >= vocab_len {
                    return Err(TokenizerError::InvalidTokenId {
                        token_id: id,
                        vocab_size: vocab_len,
                    });
                }
                if token_kinds[idx] != TokenKind::Normal && token_kinds[idx] != kind {
                    return Err(TokenizerError::InvalidTokenId {
                        token_id: id,
                        vocab_size: vocab_len,
                    });
                }
                token_kinds[idx] = kind;
            }
        }
        let (added_tokens, added_first_bytes_all, added_first_bytes_user) =
            build_added_tokens(&dto.vocab, &token_kinds);

        if dto.merges.len() > MAX_MERGES_COUNT {
            return Err(TokenizerError::VocabOverflow);
        }
        let mut merges = HashMap::with_capacity(dto.merges.len());
        for [l, r, rank, merged] in dto.merges {
            for id in [l, r, merged] {
                if (id as usize) >= vocab_len {
                    return Err(TokenizerError::InvalidTokenId {
                        token_id: id,
                        vocab_size: vocab_len,
                    });
                }
            }
            let left_str = dto.vocab[l as usize].as_str();
            let right_str = dto.vocab[r as usize].as_str();
            let merged_str = dto.vocab[merged as usize].as_str();
            if left_str.len().checked_add(right_str.len()) != Some(merged_str.len())
                || !merged_str.starts_with(left_str)
                || !merged_str.ends_with(right_str)
            {
                return Err(TokenizerError::InvalidMergeRule {
                    left: l,
                    right: r,
                    merged,
                });
            }
            merges.entry((l, r)).or_insert((rank, merged));
        }

        for opt_id in [dto.bos_token_id, dto.pad_token_id]
            .into_iter()
            .flatten()
            .chain(dto.eos_token_ids.iter().copied())
        {
            if (opt_id as usize) >= vocab_len {
                return Err(TokenizerError::InvalidTokenId {
                    token_id: opt_id,
                    vocab_size: vocab_len,
                });
            }
        }
        let mut eos_token_ids = Vec::with_capacity(dto.eos_token_ids.len());
        for id in dto.eos_token_ids {
            if !eos_token_ids.contains(&id) {
                eos_token_ids.push(id);
            }
        }

        let direct_token_to_id = build_direct_lookup(&dto.vocab, &token_kinds, dto.ignore_merges);

        Ok(Self {
            vocab: dto.vocab,
            token_kinds,
            added_tokens,
            added_first_bytes_all,
            added_first_bytes_user,
            byte_to_id,
            byte_to_unicode,
            direct_token_to_id,
            pre_tokenizer: dto.pre_tokenizer,
            ignore_merges: dto.ignore_merges,
            merges,
            unicode_to_byte,
            bos_token_id: dto.bos_token_id,
            eos_token_ids,
            pad_token_id: dto.pad_token_id,
        })
    }

    /// A merge-free byte-level tokenizer: ids `0..256` are the 256 bytes in GPT-2 byte-to-unicode
    /// order, followed by `controls` as control tokens; `eos`, when given, must name one of them.
    /// Every UTF-8 string encodes and decodes losslessly.
    pub fn byte_level(controls: &[&str], eos: Option<&str>) -> Result<Self, TokenizerError> {
        let mut vocab: Vec<String> = build_gpt2_byte_to_unicode()
            .iter()
            .map(char::to_string)
            .collect();
        let mut types = vec![TOKEN_TYPE_NORMAL; vocab.len()];
        for control in controls {
            if control.is_empty() || vocab.iter().any(|t| t == control) {
                return Err(TokenizerError::InvalidControlToken((*control).to_owned()));
            }
            vocab.push((*control).to_owned());
            types.push(TOKEN_TYPE_CONTROL);
        }
        let eos_id = match eos {
            None => None,
            Some(name) => {
                let index = vocab
                    .iter()
                    .skip(256)
                    .position(|t| t == name)
                    .ok_or_else(|| TokenizerError::UnknownEosToken(name.to_owned()))?;
                Some(u32::try_from(256 + index).map_err(|_| TokenizerError::VocabOverflow)?)
            }
        };
        Self::from_parts(vocab, &[], Some(&types), None, eos_id, None)
    }

    /// Constructs a tokenizer from in-memory vocabulary, merges, and optional token types.
    pub fn from_parts(
        vocab: Vec<String>,
        merges_raw: &[String],
        token_types: Option<&[i32]>,
        bos_token_id: Option<u32>,
        eos_token_id: Option<u32>,
        pad_token_id: Option<u32>,
    ) -> Result<Self, TokenizerError> {
        Self::from_parts_with_options(
            vocab,
            merges_raw,
            token_types,
            bos_token_id,
            eos_token_id,
            pad_token_id,
            false,
        )
    }

    /// Constructs a tokenizer with explicit `ignore_merges` control (`true` for Qwen4).
    pub fn from_parts_with_options(
        vocab: Vec<String>,
        merges_raw: &[String],
        token_types: Option<&[i32]>,
        bos_token_id: Option<u32>,
        eos_token_id: Option<u32>,
        pad_token_id: Option<u32>,
        ignore_merges: bool,
    ) -> Result<Self, TokenizerError> {
        let pre = if ignore_merges {
            PreTokenizer::Qwen4
        } else {
            PreTokenizer::Qwen2
        };
        Self::from_parts_with_pre(
            vocab,
            merges_raw,
            token_types,
            pre,
            ignore_merges,
            bos_token_id,
            eos_token_id.into_iter().collect(),
            pad_token_id,
        )
    }

    /// Constructs a tokenizer with an explicit pre-tokenizer regex family, `ignore_merges` flag,
    /// and ordered end-of-sequence token IDs.
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts_with_pre(
        vocab: Vec<String>,
        merges_raw: &[String],
        token_types: Option<&[i32]>,
        pre_tokenizer: PreTokenizer,
        ignore_merges: bool,
        bos_token_id: Option<u32>,
        eos_token_ids: Vec<u32>,
        pad_token_id: Option<u32>,
    ) -> Result<Self, TokenizerError> {
        if vocab.is_empty() {
            return Err(TokenizerError::EmptyVocabulary);
        }
        if vocab.len() > MAX_VOCAB_SIZE || merges_raw.len() > MAX_MERGES_COUNT {
            return Err(TokenizerError::VocabOverflow);
        }
        if let Some(tt) = token_types
            && tt.len() != vocab.len()
        {
            return Err(TokenizerError::TokenTypeLengthMismatch {
                vocab_len: vocab.len(),
                token_types_len: tt.len(),
            });
        }

        let vocab_len = vocab.len();
        for opt_id in [bos_token_id, pad_token_id]
            .into_iter()
            .flatten()
            .chain(eos_token_ids.iter().copied())
        {
            if (opt_id as usize) >= vocab_len {
                return Err(TokenizerError::InvalidTokenId {
                    token_id: opt_id,
                    vocab_size: vocab_len,
                });
            }
        }
        let mut unique_eos = Vec::with_capacity(eos_token_ids.len());
        for id in eos_token_ids {
            if !unique_eos.contains(&id) {
                unique_eos.push(id);
            }
        }

        let mut token_to_id: HashMap<&str, u32> = HashMap::with_capacity(vocab_len);
        for (idx, tok) in vocab.iter().enumerate() {
            let id = u32::try_from(idx).map_err(|_| TokenizerError::VocabOverflow)?;
            token_to_id.entry(tok.as_str()).or_insert(id);
        }

        let byte_to_unicode = build_gpt2_byte_to_unicode();
        let mut unicode_to_byte = HashMap::with_capacity(256);
        let mut byte_to_id = [0u32; 256];
        let mut ch_buf = [0u8; 4];
        for (byte_val, &ch) in byte_to_unicode.iter().enumerate() {
            unicode_to_byte.insert(ch, byte_val as u8);
            let s = ch.encode_utf8(&mut ch_buf);
            let id = *token_to_id
                .get(s)
                .ok_or(TokenizerError::MissingByteToken(byte_val as u8))?;
            byte_to_id[byte_val] = id;
        }

        let mut merges: HashMap<(u32, u32), (u32, u32)> = HashMap::with_capacity(merges_raw.len());
        let mut merged_buf = String::new();
        for (rank_idx, rule) in merges_raw.iter().enumerate() {
            let Some((left, right)) = rule.split_once(' ') else {
                continue;
            };
            let (Some(&left_id), Some(&right_id)) = (token_to_id.get(left), token_to_id.get(right))
            else {
                continue;
            };
            merged_buf.clear();
            merged_buf.push_str(left);
            merged_buf.push_str(right);
            if let Some(&merged_id) = token_to_id.get(merged_buf.as_str()) {
                let rank = u32::try_from(rank_idx).map_err(|_| TokenizerError::VocabOverflow)?;
                merges
                    .entry((left_id, right_id))
                    .or_insert((rank, merged_id));
            }
        }

        let mut token_kinds = vec![TokenKind::Normal; vocab_len];
        if let Some(tt) = token_types {
            for (idx, &t) in tt.iter().enumerate() {
                token_kinds[idx] = match t {
                    TOKEN_TYPE_NORMAL => TokenKind::Normal,
                    TOKEN_TYPE_CONTROL | TOKEN_TYPE_UNKNOWN => TokenKind::Control,
                    TOKEN_TYPE_USER_DEFINED => TokenKind::UserDefined,
                    TOKEN_TYPE_UNUSED => TokenKind::Unused,
                    TOKEN_TYPE_BYTE => return Err(TokenizerError::ByteFallbackNotSupported),
                    _ => TokenKind::Unused,
                };
            }
            apply_fork_token_attr_overrides(&vocab, &mut token_kinds);
        }
        let (added_tokens, added_first_bytes_all, added_first_bytes_user) =
            build_added_tokens(&vocab, &token_kinds);
        let direct_token_to_id = build_direct_lookup(&vocab, &token_kinds, ignore_merges);

        Ok(Self {
            vocab,
            token_kinds,
            added_tokens,
            added_first_bytes_all,
            added_first_bytes_user,
            byte_to_id,
            byte_to_unicode,
            direct_token_to_id,
            pre_tokenizer,
            ignore_merges,
            merges,
            unicode_to_byte,
            bos_token_id,
            eos_token_ids: unique_eos,
            pad_token_id,
        })
    }

    #[must_use]
    pub const fn pre_tokenizer(&self) -> PreTokenizer {
        self.pre_tokenizer
    }

    #[must_use]
    pub const fn ignore_merges(&self) -> bool {
        self.ignore_merges
    }

    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    #[must_use]
    pub const fn bos_token_id(&self) -> Option<u32> {
        self.bos_token_id
    }

    /// Primary EOS token ID (`tokenizer.ggml.eos_token_id`), if configured.
    #[must_use]
    pub fn eos_token_id(&self) -> Option<u32> {
        self.eos_token_ids.first().copied()
    }

    /// All end-of-sequence stop token IDs (`eos_token_id`, `eot_token_id`, `eom_token_id`).
    #[must_use]
    pub fn eos_token_ids(&self) -> &[u32] {
        &self.eos_token_ids
    }

    /// Returns whether `token_id` is one of the configured end-of-sequence stop tokens.
    #[must_use]
    pub fn is_eos_token(&self, token_id: u32) -> bool {
        self.eos_token_ids.contains(&token_id)
    }

    #[must_use]
    pub const fn pad_token_id(&self) -> Option<u32> {
        self.pad_token_id
    }

    /// Returns whether `token_id` is a special control token (`TOKEN_TYPE_CONTROL`).
    #[must_use]
    pub fn is_special_token(&self, token_id: u32) -> bool {
        self.token_kinds
            .get(token_id as usize)
            .is_some_and(|&k| k == TokenKind::Control)
    }

    /// Returns whether `token_id` is a non-special added token (`TOKEN_TYPE_USER_DEFINED`).
    #[must_use]
    pub fn is_user_defined_token(&self, token_id: u32) -> bool {
        self.token_kinds
            .get(token_id as usize)
            .is_some_and(|&k| k == TokenKind::UserDefined)
    }

    /// Looks up the token ID for an exact vocabulary or added token string.
    #[must_use]
    pub fn token_id(&self, token: &str) -> Option<u32> {
        if let Some(added) = self.added_tokens.iter().find(|a| a.text == token) {
            return Some(added.id);
        }
        self.vocab
            .iter()
            .position(|s| s == token)
            .and_then(|idx| u32::try_from(idx).ok())
    }

    /// Encodes `text` into token IDs, partitioning added tokens longest-first (`llama-vocab.cpp`
    /// `tokenizer_st_partition`: user-defined added tokens always, control tokens only when
    /// `parse_special` is `true`) before pre-tokenization and byte-level BPE merging.
    #[must_use]
    pub fn encode(&self, text: &str, parse_special: bool) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut scratch = BpeEncodeScratch::default();
        let first_bytes = if parse_special {
            &self.added_first_bytes_all
        } else {
            &self.added_first_bytes_user
        };
        if !text.bytes().any(|b| first_bytes[usize::from(b)]) {
            self.encode_plain(text, &mut scratch, &mut out);
            return out;
        }

        let mut fragments = vec![TextFragment::Raw(text)];
        let mut next_fragments = Vec::new();
        for added in &self.added_tokens {
            if !parse_special && added.is_control {
                continue;
            }
            let pat = added.text.as_str();
            let mut changed = false;
            next_fragments.clear();
            for &frag in &fragments {
                match frag {
                    TextFragment::Token(id) => next_fragments.push(TextFragment::Token(id)),
                    TextFragment::Raw(raw) => {
                        let mut rest = raw;
                        while let Some(pos) = rest.find(pat) {
                            changed = true;
                            if pos > 0 {
                                next_fragments.push(TextFragment::Raw(&rest[..pos]));
                            }
                            next_fragments.push(TextFragment::Token(added.id));
                            rest = &rest[pos + pat.len()..];
                        }
                        if !rest.is_empty() {
                            next_fragments.push(TextFragment::Raw(rest));
                        }
                    }
                }
            }
            if changed {
                core::mem::swap(&mut fragments, &mut next_fragments);
            }
        }

        for frag in fragments {
            match frag {
                TextFragment::Token(id) => out.push(id),
                TextFragment::Raw(raw) => self.encode_plain(raw, &mut scratch, &mut out),
            }
        }
        out
    }

    /// Decodes a sequence of token IDs into UTF-8 text (losslessly recombining multi-byte UTF-8
    /// sequences split across adjacent byte-level BPE tokens). Control tokens are omitted when
    /// `skip_special` is `true`; user-defined added tokens (e.g. `<think>`, `<tool_call>`) render
    /// their literal text regardless of `skip_special`.
    pub fn decode(&self, tokens: &[u32], skip_special: bool) -> Result<String, TokenizerError> {
        let mut out = String::new();
        let mut pending_bytes: Vec<u8> = Vec::new();

        for &id in tokens {
            let idx = id as usize;
            let Some(piece) = self.vocab.get(idx) else {
                return Err(TokenizerError::InvalidTokenId {
                    token_id: id,
                    vocab_size: self.vocab.len(),
                });
            };
            match self.token_kinds[idx] {
                TokenKind::Unused => {
                    if !pending_bytes.is_empty() {
                        out.push_str(&String::from_utf8_lossy(&pending_bytes));
                        pending_bytes.clear();
                    }
                }
                TokenKind::Control => {
                    if !pending_bytes.is_empty() {
                        out.push_str(&String::from_utf8_lossy(&pending_bytes));
                        pending_bytes.clear();
                    }
                    if !skip_special {
                        out.push_str(piece);
                    }
                }
                TokenKind::UserDefined => {
                    if !pending_bytes.is_empty() {
                        out.push_str(&String::from_utf8_lossy(&pending_bytes));
                        pending_bytes.clear();
                    }
                    out.push_str(piece);
                }
                TokenKind::Normal => {
                    for ch in piece.chars() {
                        if let Some(&b) = self.unicode_to_byte.get(&ch) {
                            pending_bytes.push(b);
                        } else {
                            let mut buf = [0u8; 4];
                            pending_bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        }
                    }
                }
            }
        }
        if !pending_bytes.is_empty() {
            out.push_str(&String::from_utf8_lossy(&pending_bytes));
        }
        Ok(out)
    }

    /// Decodes a single token ID into raw bytes (useful for incremental streaming output).
    pub fn decode_token_bytes(
        &self,
        token_id: u32,
        skip_special: bool,
    ) -> Result<Vec<u8>, TokenizerError> {
        let idx = token_id as usize;
        let Some(piece) = self.vocab.get(idx) else {
            return Err(TokenizerError::InvalidTokenId {
                token_id,
                vocab_size: self.vocab.len(),
            });
        };
        match self.token_kinds[idx] {
            TokenKind::Unused => Ok(Vec::new()),
            TokenKind::Control => Ok(if skip_special {
                Vec::new()
            } else {
                piece.as_bytes().to_vec()
            }),
            TokenKind::UserDefined => Ok(piece.as_bytes().to_vec()),
            TokenKind::Normal => {
                let mut bytes = Vec::with_capacity(piece.len());
                for ch in piece.chars() {
                    if let Some(&b) = self.unicode_to_byte.get(&ch) {
                        bytes.push(b);
                    } else {
                        let mut buf = [0u8; 4];
                        bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
                Ok(bytes)
            }
        }
    }

    fn encode_plain(&self, text: &str, scratch: &mut BpeEncodeScratch, out: &mut Vec<u32>) {
        for piece in PreTokenIter::new(text, self.pre_tokenizer) {
            if self.ignore_merges {
                scratch.direct_buf.clear();
                for &b in piece.as_bytes() {
                    scratch
                        .direct_buf
                        .push(self.byte_to_unicode[usize::from(b)]);
                }
                if let Some(&tok_id) = self.direct_token_to_id.get(scratch.direct_buf.as_str()) {
                    out.push(tok_id);
                    continue;
                }
            }
            let bytes = piece.as_bytes();
            if bytes.len() == 1 {
                out.push(self.byte_to_id[usize::from(bytes[0])]);
                continue;
            }

            scratch.symbols.clear();
            scratch.heap.clear();
            let n = bytes.len();
            for (i, &b) in bytes.iter().enumerate() {
                scratch.symbols.push(BpeSymbol {
                    id: self.byte_to_id[usize::from(b)],
                    prev: if i == 0 { -1 } else { (i - 1) as i32 },
                    next: if i + 1 == n { -1 } else { (i + 1) as i32 },
                    generation: 0,
                    alive: true,
                });
            }
            for i in 0..(n - 1) {
                let l_id = scratch.symbols[i].id;
                let r_id = scratch.symbols[i + 1].id;
                if let Some(&(rank, merged)) = self.merges.get(&(l_id, r_id)) {
                    scratch.heap.push(BpeBigram {
                        rank,
                        left: i as u32,
                        right: (i + 1) as u32,
                        left_gen: 0,
                        right_gen: 0,
                        merged,
                    });
                }
            }

            while let Some(bigram) = scratch.heap.pop() {
                let l = bigram.left as usize;
                let r = bigram.right as usize;
                if !scratch.symbols[l].alive
                    || !scratch.symbols[r].alive
                    || scratch.symbols[l].generation != bigram.left_gen
                    || scratch.symbols[r].generation != bigram.right_gen
                {
                    continue;
                }

                scratch.symbols[l].id = bigram.merged;
                scratch.symbols[l].generation += 1;
                scratch.symbols[r].alive = false;
                let next = scratch.symbols[r].next;
                scratch.symbols[l].next = next;
                if next >= 0 {
                    scratch.symbols[next as usize].prev = l as i32;
                }

                let prev = scratch.symbols[l].prev;
                if prev >= 0 {
                    let p = prev as usize;
                    if let Some(&(rank, merged)) = self
                        .merges
                        .get(&(scratch.symbols[p].id, scratch.symbols[l].id))
                    {
                        scratch.heap.push(BpeBigram {
                            rank,
                            left: p as u32,
                            right: l as u32,
                            left_gen: scratch.symbols[p].generation,
                            right_gen: scratch.symbols[l].generation,
                            merged,
                        });
                    }
                }
                if next >= 0 {
                    let nx = next as usize;
                    if let Some(&(rank, merged)) = self
                        .merges
                        .get(&(scratch.symbols[l].id, scratch.symbols[nx].id))
                    {
                        scratch.heap.push(BpeBigram {
                            rank,
                            left: l as u32,
                            right: nx as u32,
                            left_gen: scratch.symbols[l].generation,
                            right_gen: scratch.symbols[nx].generation,
                            merged,
                        });
                    }
                }
            }

            let mut cur = 0i32;
            while cur >= 0 {
                let sym = &scratch.symbols[cur as usize];
                if sym.alive {
                    out.push(sym.id);
                }
                cur = sym.next;
            }
        }
    }
}

#[derive(Clone, Copy)]
enum TextFragment<'a> {
    Raw(&'a str),
    Token(u32),
}

#[derive(Default)]
struct BpeEncodeScratch {
    direct_buf: String,
    symbols: Vec<BpeSymbol>,
    heap: BinaryHeap<BpeBigram>,
}

struct BpeSymbol {
    id: u32,
    prev: i32,
    next: i32,
    generation: u32,
    alive: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct BpeBigram {
    rank: u32,
    left: u32,
    right: u32,
    left_gen: u32,
    right_gen: u32,
    merged: u32,
}

impl Ord for BpeBigram {
    fn cmp(&self, other: &Self) -> Ordering {
        // BinaryHeap is a max-heap; invert so smallest `rank`, then smallest `left`, pops first
        // (`llama-vocab.cpp` `llm_bigram_bpe::comparator`).
        other
            .rank
            .cmp(&self.rank)
            .then_with(|| other.left.cmp(&self.left))
    }
}

impl PartialOrd for BpeBigram {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn build_added_tokens(
    vocab: &[String],
    token_kinds: &[TokenKind],
) -> (Vec<AddedToken>, [bool; 256], [bool; 256]) {
    let mut added = Vec::new();
    let mut first_all = [false; 256];
    let mut first_user = [false; 256];
    for (idx, (&kind, text)) in token_kinds.iter().zip(vocab).enumerate() {
        if text.is_empty() {
            continue;
        }
        let is_control = match kind {
            TokenKind::Control => true,
            TokenKind::UserDefined => false,
            TokenKind::Normal | TokenKind::Unused => continue,
        };
        let b0 = usize::from(text.as_bytes()[0]);
        first_all[b0] = true;
        if !is_control {
            first_user[b0] = true;
        }
        added.push(AddedToken {
            text: text.clone(),
            id: idx as u32,
            is_control,
        });
    }
    added.sort_by(|a, b| {
        b.text
            .len()
            .cmp(&a.text.len())
            .then_with(|| a.id.cmp(&b.id))
    });
    (added, first_all, first_user)
}

/// Applies `llama-vocab.cpp`'s load-time attribute overrides (`lines 3075-3436`) so control-looking
/// FIM/EOG tokens marked `TOKEN_TYPE_USER_DEFINED` in GGUF metadata (such as `<|code_prefix|>`,
/// `<|code_middle|>`, `<|code_suffix|>`) behave as control tokens under `parse_special == false`
/// and `decode(..., skip_special = true)`.
fn apply_fork_token_attr_overrides(vocab: &[String], token_kinds: &mut [TokenKind]) {
    let mut fim_pre_set = false;
    let mut fim_suf_set = false;
    let mut fim_mid_set = false;
    let mut fim_pad_set = false;
    let mut fim_rep_set = false;
    let mut fim_sep_set = false;
    let mut has_return = false;
    let mut has_call = false;
    let mut has_flush = false;
    let mut end_idx: Option<usize> = None;
    let mut s_idx: Option<usize> = None;
    let mut has_normal_s_marker = false;

    for (idx, tok) in vocab.iter().enumerate() {
        let s = tok.as_str();
        if matches!(
            s,
            "<rfl:parameter name=\"" | "<|tool_response>" | "<|plamo:eos|>"
        ) {
            has_normal_s_marker = true;
        }
        if s == "<|return|>" {
            has_return = true;
        } else if s == "<|call|>" || s == "<|calls|>" {
            has_call = true;
        } else if s == "<|flush|>" {
            has_flush = true;
        } else if s == "<|end|>" {
            end_idx = Some(idx);
        } else if s == "</s>" {
            s_idx = Some(idx);
        }

        let mut force_control = matches!(
            s,
            "<|eot_id|>"
                | "<|eot|>"
                | "<|im_end|>"
                | "<|end|>"
                | "<|return|>"
                | "<|call|>"
                | "<|flush|>"
                | "<|calls|>"
                | "<end_of_turn>"
                | "<|endoftext|>"
                | "</s>"
                | "<|eom_id|>"
                | "<EOT>"
                | "_<EOT>"
                | "[EOT]"
                | "[EOS]"
                | "<|end_of_text|>"
                | "<end_of_utterance>"
                | "<eos>"
                | "<turn|>"
                | "<|tool_response>"
                | "<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>"
                | "[e~["
                | "<|ifm|im_end|>"
        );

        if !fim_pre_set
            && matches!(
                s,
                "<|fim_prefix|>"
                    | "<fim-prefix>"
                    | "<fim_prefix>"
                    | "<\u{ff5c}fim\u{2581}begin\u{ff5c}>"
                    | "<PRE>"
                    | "\u{2581}<PRE>"
                    | "<|code_prefix|>"
                    | "<|prefix|>"
                    | "<|plamo:fim_prefix|>"
            )
        {
            fim_pre_set = true;
            force_control = true;
        }
        if !fim_suf_set
            && matches!(
                s,
                "<|fim_suffix|>"
                    | "<fim-suffix>"
                    | "<fim_suffix>"
                    | "<\u{ff5c}fim\u{2581}hole\u{ff5c}>"
                    | "<SUF>"
                    | "\u{2581}<SUF>"
                    | "<|code_suffix|>"
                    | "<|suffix|>"
                    | "<|plamo:fim_suffix|>"
            )
        {
            fim_suf_set = true;
            force_control = true;
        }
        if !fim_mid_set
            && matches!(
                s,
                "<|fim_middle|>"
                    | "<fim-middle>"
                    | "<fim_middle>"
                    | "<\u{ff5c}fim\u{2581}end\u{ff5c}>"
                    | "<MID>"
                    | "\u{2581}<MID>"
                    | "<|code_middle|>"
                    | "<|middle|>"
                    | "<|plamo:fim_middle|>"
            )
        {
            fim_mid_set = true;
            force_control = true;
        }
        if !fim_pad_set
            && matches!(
                s,
                "<|fim_pad|>" | "<fim-pad>" | "<fim_pad>" | "<PAD>" | "[PAD]"
            )
        {
            fim_pad_set = true;
            force_control = true;
        }
        if !fim_rep_set
            && matches!(
                s,
                "<|fim_repo|>" | "<|repo_name|>" | "<fim-repo>" | "<REPO>" | "<reponame>"
            )
        {
            fim_rep_set = true;
            force_control = true;
        }
        if !fim_sep_set && matches!(s, "<|file_sep|>" | "<|plamo:file_separator|>") {
            fim_sep_set = true;
            force_control = true;
        }

        if force_control && token_kinds[idx] != TokenKind::Unused {
            token_kinds[idx] = TokenKind::Control;
        }
        if matches!(
            s,
            "<|channel|>" | "<|message|>" | "<|start|>" | "<|constrain|>"
        ) {
            token_kinds[idx] = TokenKind::UserDefined;
        }
    }

    if let Some(idx) = end_idx
        && ((has_return && has_call) || (has_call && has_flush))
    {
        token_kinds[idx] = TokenKind::UserDefined;
    }
    if let Some(idx) = s_idx
        && has_normal_s_marker
    {
        token_kinds[idx] = TokenKind::Normal;
    }
}

fn build_direct_lookup(
    vocab: &[String],
    token_kinds: &[TokenKind],
    ignore_merges: bool,
) -> HashMap<String, u32> {
    if !ignore_merges {
        return HashMap::new();
    }
    let mut map = HashMap::with_capacity(vocab.len());
    for (idx, (tok, &kind)) in vocab.iter().zip(token_kinds).enumerate() {
        if kind == TokenKind::Normal {
            map.entry(tok.clone()).or_insert(idx as u32);
        }
    }
    map
}

fn checked_opt_u32_meta(
    metadata: &HashMap<String, GgufValue>,
    key: &'static str,
) -> Result<Option<u32>, TokenizerError> {
    let Some(val) = metadata.get(key) else {
        return Ok(None);
    };
    let raw = val
        .as_u64()
        .ok_or(TokenizerError::Gguf(GgufError::InvalidMetadataValue(key)))?;
    u32::try_from(raw)
        .map(Some)
        .map_err(|_| TokenizerError::Gguf(GgufError::InvalidMetadataValue(key)))
}

/// Builds the canonical GPT-2 256-byte -> Unicode scalar bijection table.
fn build_gpt2_byte_to_unicode() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut is_direct = [false; 256];
    for b in 0x21u8..=0x7eu8 {
        is_direct[usize::from(b)] = true;
    }
    for b in 0xa1u8..=0xacu8 {
        is_direct[usize::from(b)] = true;
    }
    for b in 0xaeu8..=0xffu8 {
        is_direct[usize::from(b)] = true;
    }
    let mut extra = 0u32;
    for b in 0..256usize {
        if is_direct[b] {
            table[b] = char::from(b as u8);
        } else {
            // `256 + extra` is always in `0x0100..=0x0143`, strictly valid Unicode scalar values.
            if let Some(ch) = char::from_u32(256 + extra) {
                table[b] = ch;
            }
            extra += 1;
        }
    }
    table
}

/// Zero-dependency pre-tokenizer matching Qwen2/Qwen3.8, Qwen4, and GLM-4/GLM-5 (`glm4`):
/// - Qwen2 / Qwen3.8: `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
/// - Qwen4: `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
/// - Glm4: `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
struct PreTokenIter<'a> {
    rest: &'a str,
    mode: PreTokenizer,
}

impl<'a> PreTokenIter<'a> {
    const fn new(text: &'a str, mode: PreTokenizer) -> Self {
        Self { rest: text, mode }
    }
}

impl<'a> Iterator for PreTokenIter<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<Self::Item> {
        if self.rest.is_empty() {
            return None;
        }
        let s = self.rest;
        let len = next_pretoken_len(s, self.mode);
        let piece = &s[..len];
        self.rest = &s[len..];
        Some(piece)
    }
}

fn is_letter(c: char, mode: PreTokenizer) -> bool {
    match mode {
        PreTokenizer::Qwen2 => c.is_alphabetic(),
        PreTokenizer::Qwen4 | PreTokenizer::Glm4 => is_unicode_letter(c),
    }
}

fn is_word_body(c: char, mode: PreTokenizer) -> bool {
    match mode {
        PreTokenizer::Qwen2 => c.is_alphabetic(),
        PreTokenizer::Qwen4 => is_unicode_letter(c) || is_unicode_mark(c),
        PreTokenizer::Glm4 => is_unicode_letter(c),
    }
}

fn is_number(c: char, mode: PreTokenizer) -> bool {
    match mode {
        PreTokenizer::Qwen2 => c.is_numeric(),
        PreTokenizer::Qwen4 | PreTokenizer::Glm4 => is_unicode_number(c),
    }
}

const fn max_number_run(mode: PreTokenizer) -> usize {
    match mode {
        PreTokenizer::Qwen2 | PreTokenizer::Qwen4 => 1,
        PreTokenizer::Glm4 => 3,
    }
}

fn is_newline(c: char) -> bool {
    c == '\r' || c == '\n'
}

fn match_contraction_len(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    if b.first().copied() != Some(b'\'') || b.len() < 2 {
        return None;
    }
    let c1 = b[1].to_ascii_lowercase();
    if b.len() >= 3 {
        let c2 = b[2].to_ascii_lowercase();
        if matches!((c1, c2), (b'r', b'e') | (b'v', b'e') | (b'l', b'l')) {
            return Some(3);
        }
    }
    if matches!(c1, b's' | b't' | b'm' | b'd') {
        return Some(2);
    }
    None
}

fn next_pretoken_len(s: &str, mode: PreTokenizer) -> usize {
    // Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if let Some(len) = match_contraction_len(s) {
        return len;
    }

    let mut chars = s.char_indices();
    let Some((_, first)) = chars.next() else {
        return 0;
    };

    // Branch 2: [^\r\n\p{L}\p{N}]?\p{L}+ (or [\p{L}\p{M}]+ for Qwen4)
    if is_word_body(first, mode) {
        let mut end = first.len_utf8();
        for (idx, c) in chars {
            if is_word_body(c, mode) {
                end = idx + c.len_utf8();
            } else {
                break;
            }
        }
        return end;
    }
    if !is_newline(first) && !is_letter(first, mode) && !is_number(first, mode) {
        let mut look = chars.clone();
        if let Some((second_idx, second)) = look.next()
            && is_word_body(second, mode)
        {
            let mut end = second_idx + second.len_utf8();
            for (idx, c) in look {
                if is_word_body(c, mode) {
                    end = idx + c.len_utf8();
                } else {
                    break;
                }
            }
            return end;
        }
    }

    // Branch 3: \p{N} (Qwen) or \p{N}{1,3} (Glm4)
    if is_number(first, mode) {
        let limit = max_number_run(mode);
        let mut count = 1usize;
        let mut end = first.len_utf8();
        for (idx, c) in chars {
            if count < limit && is_number(c, mode) {
                count += 1;
                end = idx + c.len_utf8();
            } else {
                break;
            }
        }
        return end;
    }

    // Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n]* (or [^\s\p{L}\p{M}\p{N}] for Qwen4)
    let punct_start = if first == ' ' {
        let mut look = chars.clone();
        match look.next() {
            Some((idx, c))
                if !c.is_whitespace() && !is_word_body(c, mode) && !is_number(c, mode) =>
            {
                Some((idx, c, look))
            }
            _ => None,
        }
    } else if !first.is_whitespace() {
        Some((0, first, chars.clone()))
    } else {
        None
    };
    if let Some((start_idx, c0, mut it)) = punct_start {
        let mut end = start_idx + c0.len_utf8();
        let mut trailing_nl = false;
        for (idx, c) in &mut it {
            if !trailing_nl && !c.is_whitespace() && !is_word_body(c, mode) && !is_number(c, mode) {
                end = idx + c.len_utf8();
            } else if is_newline(c) {
                trailing_nl = true;
                end = idx + c.len_utf8();
            } else {
                break;
            }
        }
        return end;
    }

    // Branches 5, 6, 7: whitespace runs (\s*[\r\n]+ | \s+(?!\S) | \s+)
    let mut ws_end = first.len_utf8();
    let mut last_nl_end = if is_newline(first) {
        Some(first.len_utf8())
    } else {
        None
    };
    let mut prev_ws_end = 0usize;
    let mut followed_by_non_ws = false;

    for (idx, c) in chars {
        if c.is_whitespace() {
            prev_ws_end = ws_end;
            ws_end = idx + c.len_utf8();
            if is_newline(c) {
                last_nl_end = Some(ws_end);
            }
        } else {
            followed_by_non_ws = true;
            break;
        }
    }

    // Branch 5: \s*[\r\n]+
    if let Some(nl_end) = last_nl_end {
        return nl_end;
    }
    // Branch 6: \s+(?!\S)
    if followed_by_non_ws && prev_ws_end > 0 {
        return prev_ws_end;
    }
    // Branch 7: \s+
    ws_end
}

#[derive(Serialize)]
struct TokenizerBundleDto<'a> {
    vocab: &'a [String],
    special_ids: Vec<u32>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    user_defined_ids: Vec<u32>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    unused_ids: Vec<u32>,
    merges: Vec<[u32; 4]>,
    pre_tokenizer: PreTokenizer,
    #[serde(skip_serializing_if = "core::ops::Not::not")]
    ignore_merges: bool,
    bos_token_id: Option<u32>,
    eos_token_ids: &'a [u32],
    pad_token_id: Option<u32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TokenizerBundleOwnedDto {
    vocab: Vec<String>,
    special_ids: Vec<u32>,
    #[serde(default)]
    user_defined_ids: Vec<u32>,
    #[serde(default)]
    unused_ids: Vec<u32>,
    merges: Vec<[u32; 4]>,
    pre_tokenizer: PreTokenizer,
    #[serde(default)]
    ignore_merges: bool,
    bos_token_id: Option<u32>,
    eos_token_ids: Vec<u32>,
    pad_token_id: Option<u32>,
}

/// Errors encountered while loading or using a GGUF or bundle BPE tokenizer.
#[derive(Debug)]
pub enum TokenizerError {
    Gguf(GgufError),
    BoundedIo(BoundedIoError),
    Io(std::io::Error),
    Json(serde_json::Error),
    EmptyVocabulary,
    /// `tokenizer.ggml.model` is not `"gpt2"`.
    UnsupportedModel(String),
    /// `tokenizer.ggml.pre` names an unimplemented pre-tokenizer regex family.
    UnsupportedPreTokenizer(String),
    /// SentencePiece-style `<0xXX>` byte-fallback tokens (`TOKEN_TYPE_BYTE`) are rejected.
    ByteFallbackNotSupported,
    /// The requested end-of-sequence token is not among the control tokens.
    UnknownEosToken(String),
    /// A control token is empty or repeats an existing token.
    InvalidControlToken(String),
    VocabOverflow,
    MissingByteToken(u8),
    TokenTypeLengthMismatch {
        vocab_len: usize,
        token_types_len: usize,
    },
    InvalidTokenId {
        token_id: u32,
        vocab_size: usize,
    },
    InvalidMergeRule {
        left: u32,
        right: u32,
        merged: u32,
    },
}

impl fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gguf(err) => write!(f, "tokenizer GGUF error: {err}"),
            Self::BoundedIo(err) => write!(f, "tokenizer bounded I/O error: {err}"),
            Self::Io(err) => write!(f, "tokenizer I/O error: {err}"),
            Self::Json(err) => write!(f, "tokenizer JSON error: {err}"),
            Self::EmptyVocabulary => write!(f, "tokenizer vocabulary is empty"),
            Self::UnsupportedModel(m) => {
                write!(f, "unsupported tokenizer model `{m}` (expected `gpt2`)")
            }
            Self::UnsupportedPreTokenizer(p) => {
                write!(f, "unsupported pre-tokenizer `{p}`")
            }
            Self::ByteFallbackNotSupported => {
                write!(
                    f,
                    "byte-fallback tokens are not supported in byte-level BPE"
                )
            }
            Self::InvalidControlToken(name) => {
                write!(
                    f,
                    "control token `{name}` is empty or repeats an existing token"
                )
            }
            Self::UnknownEosToken(name) => {
                write!(f, "end-of-sequence token `{name}` is not a control token")
            }
            Self::VocabOverflow => write!(f, "tokenizer index exceeds u32"),
            Self::MissingByteToken(b) => {
                write!(
                    f,
                    "byte-level BPE vocabulary missing token for byte 0x{b:02x}"
                )
            }
            Self::TokenTypeLengthMismatch {
                vocab_len,
                token_types_len,
            } => write!(
                f,
                "token_type length ({token_types_len}) does not match vocab length ({vocab_len})"
            ),
            Self::InvalidTokenId {
                token_id,
                vocab_size,
            } => write!(
                f,
                "token ID {token_id} out of range for vocabulary size {vocab_size}"
            ),
            Self::InvalidMergeRule {
                left,
                right,
                merged,
            } => write!(
                f,
                "invalid BPE merge rule ({left}, {right}) -> {merged}: output token does not equal left + right"
            ),
        }
    }
}

impl std::error::Error for TokenizerError {}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_tokenizer() -> Result<BpeTokenizer, TokenizerError> {
        let b2u = build_gpt2_byte_to_unicode();
        let mut vocab: Vec<String> = b2u.iter().map(|ch| ch.to_string()).collect();
        let mut types = vec![1i32; 256];

        // Add merged tokens: "he", "ll", "lo", "hello", "Ġworld"
        vocab.push("he".to_owned());
        types.push(1);
        vocab.push("ll".to_owned());
        types.push(1);
        vocab.push("hel".to_owned());
        types.push(1);
        vocab.push("hell".to_owned());
        types.push(1);
        vocab.push("hello".to_owned());
        types.push(1);
        vocab.push("<|im_start|>".to_owned());
        types.push(TOKEN_TYPE_CONTROL);
        vocab.push("<|im_end|>".to_owned());
        types.push(TOKEN_TYPE_CONTROL);

        let merges = vec![
            "h e".to_owned(),
            "he l".to_owned(),
            "hel l".to_owned(),
            "hell o".to_owned(),
        ];
        BpeTokenizer::from_parts(vocab, &merges, Some(&types), None, Some(262), None)
    }

    #[test]
    fn byte_level_round_trips_text_and_controls() -> Result<(), TokenizerError> {
        let tok = BpeTokenizer::byte_level(&["<|im_start|>", "<|im_end|>"], Some("<|im_end|>"))?;
        assert!(BpeTokenizer::byte_level(&["<|im_end|>"], Some("<|eos|>")).is_err());
        assert!(BpeTokenizer::byte_level(&[""], None).is_err());
        assert!(BpeTokenizer::byte_level(&["<|x|>", "<|x|>"], None).is_err());
        assert!(BpeTokenizer::byte_level(&["a"], None).is_err());
        assert_eq!(tok.vocab_size(), 258);
        assert_eq!(tok.eos_token_id(), Some(257));
        let text = "<|im_start|>user\nhé llo<|im_end|>";
        let ids = tok.encode(text, true);
        assert_eq!(ids.first(), Some(&256));
        assert_eq!(ids.last(), Some(&257));
        assert_eq!(tok.decode(&ids, false)?, text);
        Ok(())
    }

    #[test]
    fn gpt2_byte_unicode_bijection_covers_all_256_bytes() {
        let b2u = build_gpt2_byte_to_unicode();
        let mut seen = std::collections::HashSet::new();
        for ch in b2u {
            assert!(seen.insert(ch));
        }
        assert_eq!(seen.len(), 256);
        assert_eq!(b2u[b' ' as usize], 'Ġ');
        assert_eq!(b2u[b'\n' as usize], 'Ċ');
        assert_eq!(b2u[b'A' as usize], 'A');
    }

    #[test]
    fn qwen_pretokenizer_splits_contractions_digits_and_spaces() {
        let pieces: Vec<&str> =
            PreTokenIter::new("Hello, I'm 42!\n  next", PreTokenizer::Qwen2).collect();
        assert_eq!(
            pieces,
            vec!["Hello", ",", " I", "'m", " ", "4", "2", "!\n", " ", " next"]
        );
        // Qwen4 mode preserves combining marks (\p{M}) and uses exact Unicode \p{L} (splitting Nl `Ⅲ`).
        let q4_pieces: Vec<&str> =
            PreTokenIter::new("cafe\u{0301}! \u{2162}abc", PreTokenizer::Qwen4).collect();
        assert_eq!(q4_pieces, vec!["cafe\u{0301}", "!", " ", "\u{2162}", "abc"]);
        let q35_pieces: Vec<&str> =
            PreTokenIter::new("cafe\u{0301}!", PreTokenizer::Qwen2).collect();
        assert_eq!(q35_pieces, vec!["cafe", "\u{0301}!"]);
        // Glm4 mode groups 1..=3 Unicode numbers (\p{N}{1,3}) and keeps \p{M} out of \p{L}+.
        let glm4_pieces: Vec<&str> = PreTokenIter::new(
            "cafe\u{0301}! 2026 1234567 \u{2162}\u{2162}\u{2162}\u{2162}abc I'LL",
            PreTokenizer::Glm4,
        )
        .collect();
        assert_eq!(
            glm4_pieces,
            vec![
                "cafe",
                "\u{0301}!",
                " ",
                "202",
                "6",
                " ",
                "123",
                "456",
                "7",
                " ",
                "\u{2162}\u{2162}\u{2162}",
                "\u{2162}",
                "abc",
                " I",
                "'LL",
            ]
        );
    }

    #[test]
    fn bpe_encode_and_decode_roundtrip_with_specials_and_utf8() -> Result<(), TokenizerError> {
        let tok = synthetic_tokenizer()?;
        let text = "<|im_start|>hello 🌍 2026<|im_end|>";
        let ids = tok.encode(text, true);
        assert_eq!(ids[0], 261); // <|im_start|>
        assert_eq!(ids[1], 260); // merged "hello"
        assert_eq!(*ids.last().ok_or(TokenizerError::EmptyVocabulary)?, 262); // <|im_end|>
        assert_eq!(tok.decode(&ids, false)?, text);
        assert_eq!(tok.decode(&ids, true)?, "hello 🌍 2026");

        // Verify atomic bundle JSON roundtrip reproduces identical encode/decode & special IDs.
        let dir = tempfile::tempdir().map_err(TokenizerError::Io)?;
        let tok_path = dir.path().join("tokenizer.json");
        tok.write_bundle_json(&tok_path)?;
        let reloaded = BpeTokenizer::from_bundle_json(&tok_path)?;
        assert_eq!(reloaded.encode(text, true), ids);
        assert_eq!(reloaded.decode(&ids, false)?, text);
        assert_eq!(reloaded.eos_token_id(), tok.eos_token_id());
        Ok(())
    }

    #[test]
    fn bundle_json_rejects_inconsistent_merge_output_token() -> Result<(), TokenizerError> {
        let tok = synthetic_tokenizer()?;
        let dir = tempfile::tempdir().map_err(TokenizerError::Io)?;
        let tok_path = dir.path().join("bad_tokenizer.json");
        tok.write_bundle_json(&tok_path)?;

        // Corrupt the first merge rule's output token ID so `left + right != merged`.
        let raw = std::fs::read_to_string(&tok_path).map_err(TokenizerError::Io)?;
        let mut json: serde_json::Value =
            serde_json::from_str(&raw).map_err(TokenizerError::Json)?;
        let merges = json
            .get_mut("merges")
            .and_then(|v| v.as_array_mut())
            .ok_or(TokenizerError::EmptyVocabulary)?;
        let first = merges[0]
            .as_array_mut()
            .ok_or(TokenizerError::EmptyVocabulary)?;
        // Replace merged output ID with token 0 (a different single byte token).
        first[3] = serde_json::Value::from(0u32);
        std::fs::write(
            &tok_path,
            serde_json::to_vec(&json).map_err(TokenizerError::Json)?,
        )
        .map_err(TokenizerError::Io)?;

        assert!(matches!(
            BpeTokenizer::from_bundle_json(&tok_path),
            Err(TokenizerError::InvalidMergeRule { .. })
        ));
        Ok(())
    }

    #[test]
    fn qwen4_ignore_merges_prefers_whole_piece_vocab_hit_and_roundtrips_bundle()
    -> Result<(), TokenizerError> {
        let b2u = build_gpt2_byte_to_unicode();
        let mut vocab: Vec<String> = b2u.iter().map(|ch| ch.to_string()).collect();
        // Token 256 is "hello" with NO merge rules producing it: ignore_merges=true must hit 256 directly.
        vocab.push("hello".to_owned());
        let tok_q4 = BpeTokenizer::from_parts_with_options(
            vocab.clone(),
            &[],
            None,
            None,
            None,
            None,
            true,
        )?;
        let tok_q35 = BpeTokenizer::from_parts(vocab, &[], None, None, None, None)?;
        assert_eq!(tok_q4.encode("hello", true), vec![256]);
        assert_eq!(tok_q35.encode("hello", true).len(), 5);

        let dir = tempfile::tempdir().map_err(TokenizerError::Io)?;
        let path = dir.path().join("qwen4_tok.json");
        tok_q4.write_bundle_json(&path)?;
        let reloaded = BpeTokenizer::from_bundle_json(&path)?;
        assert!(reloaded.ignore_merges());
        assert_eq!(reloaded.encode("hello", true), vec![256]);
        Ok(())
    }

    #[test]
    fn glm4_production_special_ids_eos_set_no_bos_and_no_byte_fallback()
    -> Result<(), Box<dyn std::error::Error>> {
        const ADDED: [&str; 36] = [
            "<|endoftext|>",
            "[MASK]",
            "[gMASK]",
            "[sMASK]",
            "<sop>",
            "<eop>",
            "<|system|>",
            "<|user|>",
            "<|assistant|>",
            "<|observation|>",
            "<|begin_of_image|>",
            "<|end_of_image|>",
            "<|begin_of_video|>",
            "<|end_of_video|>",
            "<|begin_of_audio|>",
            "<|end_of_audio|>",
            "<|begin_of_transcription|>",
            "<|end_of_transcription|>",
            "<|code_prefix|>",
            "<|code_middle|>",
            "<|code_suffix|>",
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
            "<tool_response>",
            "</tool_response>",
            "<arg_key>",
            "</arg_key>",
            "<arg_value>",
            "</arg_value>",
            "/nothink",
            "<|begin_of_box|>",
            "<|end_of_box|>",
            "<|image|>",
            "<|video|>",
        ];

        let b2u = build_gpt2_byte_to_unicode();
        let mut vocab: Vec<String> = Vec::with_capacity(154_880);
        let mut types: Vec<i32> = Vec::with_capacity(154_880);
        for ch in b2u {
            vocab.push(ch.to_string());
            types.push(TOKEN_TYPE_NORMAL);
        }
        // Token 256: whole pre-token `"Ġdirect"` with no merge rule (`ignore_merges` hit).
        vocab.push("\u{0120}direct".to_owned());
        types.push(TOKEN_TYPE_NORMAL);
        while vocab.len() < 154_820 {
            vocab.push(format!("tok_{}", vocab.len()));
            types.push(TOKEN_TYPE_NORMAL);
        }
        for (i, &tok_str) in ADDED.iter().enumerate() {
            vocab.push(tok_str.to_owned());
            let is_ctrl = i < 18 || (tok_str.starts_with("<|") && tok_str.ends_with("|>"));
            types.push(if is_ctrl {
                TOKEN_TYPE_CONTROL
            } else {
                TOKEN_TYPE_USER_DEFINED
            });
        }
        while vocab.len() < 154_880 {
            vocab.push(format!("[PAD{}]", vocab.len()));
            types.push(TOKEN_TYPE_UNUSED);
        }

        let dir = tempfile::tempdir()?;
        let gguf_path = dir.path().join("glm4_vocab.gguf");
        {
            use crate::gguf_writer::{GgufKv, write_gguf_file};
            let token_refs: Vec<&str> = vocab.iter().map(String::as_str).collect();
            let kvs = [
                GgufKv::Str("general.architecture", "glm5-next"),
                GgufKv::Str("tokenizer.ggml.model", "gpt2"),
                GgufKv::Str("tokenizer.ggml.pre", "glm4"),
                GgufKv::StrArray("tokenizer.ggml.tokens", &token_refs),
                GgufKv::I32Array("tokenizer.ggml.token_type", &types),
                GgufKv::StrArray("tokenizer.ggml.merges", &[]),
                GgufKv::U32("tokenizer.ggml.eos_token_id", 154_820),
                GgufKv::U32("tokenizer.ggml.padding_token_id", 154_820),
                GgufKv::U32("tokenizer.ggml.bos_token_id", 154_822),
                GgufKv::U32("tokenizer.ggml.eot_token_id", 154_827),
                GgufKv::U32("tokenizer.ggml.eom_token_id", 154_829),
            ];
            write_gguf_file(&gguf_path, &kvs, &[])?;
        }

        let mut gguf = GgufFile::open(&gguf_path)?;
        let tok = BpeTokenizer::from_gguf(&mut gguf)?;
        assert_eq!(tok.pre_tokenizer(), PreTokenizer::Glm4);
        assert!(tok.ignore_merges());
        assert_eq!(tok.bos_token_id(), None);
        assert_eq!(tok.eos_token_id(), Some(154_820));
        assert_eq!(tok.eos_token_ids(), &[154_820, 154_827, 154_829]);
        assert!(tok.is_eos_token(154_820));
        assert!(tok.is_eos_token(154_827));
        assert!(tok.is_eos_token(154_829));
        assert!(!tok.is_eos_token(154_822));
        assert_eq!(tok.encode(" direct", true), vec![256]);

        for (i, &tok_str) in ADDED.iter().enumerate() {
            let id = 154_820 + i as u32;
            let is_ctrl = i < 18 || (tok_str.starts_with("<|") && tok_str.ends_with("|>"));
            assert_eq!(tok.token_id(tok_str), Some(id));
            assert_eq!(tok.encode(tok_str, true), vec![id]);
            assert_eq!(tok.decode(&[id], false)?, tok_str);
            if is_ctrl {
                assert!(tok.is_special_token(id));
                assert!(!tok.is_user_defined_token(id));
                assert_eq!(tok.decode(&[id], true)?, "");
                assert_ne!(tok.encode(tok_str, false), vec![id]);
            } else {
                assert!(!tok.is_special_token(id));
                assert!(tok.is_user_defined_token(id));
                assert_eq!(tok.decode(&[id], true)?, tok_str);
                assert_eq!(tok.encode(tok_str, false), vec![id]);
            }
        }
        // `TOKEN_TYPE_UNUSED` (`[PAD154856]`..`[PAD154879]`) suppresses output regardless of `skip_special`.
        assert_eq!(tok.decode(&[154_856], false)?, "");
        assert_eq!(tok.decode(&[154_856], true)?, "");
        assert!(tok.decode_token_bytes(154_856, false)?.is_empty());
        assert!(tok.decode_token_bytes(154_856, true)?.is_empty());

        let bundle_path = dir.path().join("glm4_bundle.json");
        tok.write_bundle_json(&bundle_path)?;
        let reloaded = BpeTokenizer::from_bundle_json(&bundle_path)?;
        assert_eq!(reloaded.pre_tokenizer(), PreTokenizer::Glm4);
        assert_eq!(reloaded.bos_token_id(), None);
        assert_eq!(reloaded.eos_token_ids(), &[154_820, 154_827, 154_829]);
        for (i, &tok_str) in ADDED.iter().enumerate() {
            let id = 154_820 + i as u32;
            assert_eq!(reloaded.encode(tok_str, true), vec![id]);
            assert_eq!(reloaded.decode(&[id], false)?, tok_str);
        }

        // Byte-fallback (`TOKEN_TYPE_BYTE`) must be rejected.
        let mut bad_types = vec![TOKEN_TYPE_NORMAL; 257];
        bad_types[256] = TOKEN_TYPE_BYTE;
        let mut small_vocab: Vec<String> = b2u.iter().map(char::to_string).collect();
        small_vocab.push("<0x00>".to_owned());
        assert!(matches!(
            BpeTokenizer::from_parts_with_pre(
                small_vocab,
                &[],
                Some(&bad_types),
                PreTokenizer::Glm4,
                true,
                None,
                vec![],
                None,
            ),
            Err(TokenizerError::ByteFallbackNotSupported)
        ));
        Ok(())
    }
}
