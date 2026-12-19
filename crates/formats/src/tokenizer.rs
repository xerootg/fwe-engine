//! Pure-Rust GPT-2 byte-level BPE tokenizer for Qwen3.8 (`qwen35`) GGUF checkpoints.
//!
//! Zero external tokenizer/regex dependencies: loads vocabulary, merge ranks, and special
//! token metadata directly from a `GgufFile` under strict memory caps.

use std::collections::HashMap;
use std::fmt;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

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

/// GGUF `token_type` discriminants for special/control tokens.
const TOKEN_TYPE_NORMAL: i32 = 1;
const TOKEN_TYPE_CONTROL: i32 = 3;
const TOKEN_TYPE_USER_DEFINED: i32 = 4;

/// Pre-tokenization contract splitting plain UTF-8 text into byte-offset [`Range<usize>`] pieces
/// before byte-level BPE encoding.
///
/// Implementations are selected from GGUF `tokenizer.ggml.pre` metadata at load time.
pub trait PreTokenizer: fmt::Debug + Send + Sync {
    /// Canonical `tokenizer.ggml.pre` identifier for this splitter (for example `"qwen2"` or `"qwen4"`).
    fn id(&self) -> &'static str;

    /// Clears `out` and appends contiguous, non-empty UTF-8 byte ranges covering `text`.
    fn split(&self, text: &str, out: &mut Vec<Range<usize>>);
}

/// Zero-dependency pre-tokenizer matching the Qwen2 / Qwen3.8 and Qwen4 byte-level BPE split
/// patterns:
/// - Qwen2 / Qwen3.8 (`include_marks = false`):
///   `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
/// - Qwen4 (`include_marks = true`):
///   replaces `\p{L}` body/exclusion with `[\p{L}\p{M}]` and uses exact Unicode `L`/`M`/`N` tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen2Split {
    include_marks: bool,
}

impl Qwen2Split {
    /// Standard Qwen2 / Qwen3.8 pre-tokenizer (`include_marks = false`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            include_marks: false,
        }
    }

    /// Qwen4 pre-tokenizer (`include_marks = true`).
    #[must_use]
    pub const fn with_marks() -> Self {
        Self {
            include_marks: true,
        }
    }

    #[must_use]
    pub const fn include_marks(self) -> bool {
        self.include_marks
    }
}

impl Default for Qwen2Split {
    fn default() -> Self {
        Self::new()
    }
}

impl PreTokenizer for Qwen2Split {
    fn id(&self) -> &'static str {
        if self.include_marks { "qwen4" } else { "qwen2" }
    }

    fn split(&self, text: &str, out: &mut Vec<Range<usize>>) {
        out.clear();
        let mut offset = 0usize;
        while offset < text.len() {
            let len = next_qwen_pretoken_len(&text[offset..], self.include_marks);
            if len == 0 {
                break;
            }
            let next = offset + len;
            out.push(offset..next);
            offset = next;
        }
    }
}

/// Resolves a GGUF `tokenizer.ggml.pre` identifier into `(Arc<dyn PreTokenizer>, ignore_merges)`.
pub fn select_pre_tokenizer(
    pre_name: Option<&str>,
) -> Result<(Arc<dyn PreTokenizer>, bool), TokenizerError> {
    match pre_name {
        None | Some("qwen2" | "qwen35") => Ok((Arc::new(Qwen2Split::new()), false)),
        Some("qwen4") => Ok((Arc::new(Qwen2Split::with_marks()), true)),
        Some(other) => Err(TokenizerError::UnsupportedPreTokenizer(other.to_owned())),
    }
}

/// Byte-level BPE tokenizer loaded from a GGUF checkpoint.
#[derive(Debug, Clone)]
pub struct BpeTokenizer {
    vocab: Vec<String>,
    is_special: Vec<bool>,
    special_tokens: Vec<(String, u32)>,
    byte_to_id: [u32; 256],
    byte_to_unicode: [char; 256],
    pre_tokenizer: Arc<dyn PreTokenizer>,
    /// Direct lookup table populated when `ignore_merges == true` (`tokenizer.ggml.pre == "qwen4"`).
    direct_token_to_id: HashMap<String, u32>,
    ignore_merges: bool,
    merges: HashMap<(u32, u32), (u32, u32)>,
    unicode_to_byte: HashMap<char, u8>,
    bos_token_id: Option<u32>,
    eos_token_id: Option<u32>,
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
        let bos_token_id = opt_u32_meta_map(metadata, "tokenizer.ggml.bos_token_id");
        let eos_token_id = opt_u32_meta_map(metadata, "tokenizer.ggml.eos_token_id");
        let pad_token_id = opt_u32_meta_map(metadata, "tokenizer.ggml.padding_token_id");
        let pre_name = match metadata.get("tokenizer.ggml.pre") {
            None => None,
            Some(val) => Some(
                val.as_str()
                    .ok_or(TokenizerError::InvalidPreTokenizerMetadata)?,
            ),
        };
        let (pre_tokenizer, ignore_merges) = select_pre_tokenizer(pre_name)?;

        Self::from_parts_with_pre_tokenizer(
            vocab,
            merges_raw,
            token_types,
            bos_token_id,
            eos_token_id,
            pad_token_id,
            pre_tokenizer,
            ignore_merges,
        )
    }

    /// Atomically persists this tokenizer into a compact bundle JSON file (`tokenizer.json`)
    /// so subsequent startups skip GGUF string-array parsing.
    pub fn write_bundle_json(&self, path: &Path) -> Result<(), TokenizerError> {
        let mut special_ids: Vec<u32> = self
            .is_special
            .iter()
            .enumerate()
            .filter_map(|(i, &flag)| flag.then_some(i as u32))
            .collect();
        special_ids.sort_unstable();
        let mut merges: Vec<[u32; 4]> = self
            .merges
            .iter()
            .map(|(&(l, r), &(rank, merged))| [l, r, rank, merged])
            .collect();
        merges.sort_unstable_by_key(|m| m[2]);

        let dto = TokenizerBundleDto {
            vocab: &self.vocab,
            special_ids,
            merges,
            bos_token_id: self.bos_token_id,
            eos_token_id: self.eos_token_id,
            pad_token_id: self.pad_token_id,
            pre_tokenizer: self.pre_tokenizer.id(),
            ignore_merges: self.ignore_merges,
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
        if dto.vocab.len() > MAX_VOCAB_SIZE || dto.special_ids.len() > MAX_VOCAB_SIZE {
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

        let mut is_special = vec![false; vocab_len];
        let mut special_tokens = Vec::with_capacity(dto.special_ids.len().min(vocab_len));
        for id in dto.special_ids {
            let idx = id as usize;
            if idx >= vocab_len {
                return Err(TokenizerError::InvalidTokenId {
                    token_id: id,
                    vocab_size: vocab_len,
                });
            }
            if !is_special[idx] && !dto.vocab[idx].is_empty() {
                is_special[idx] = true;
                special_tokens.push((dto.vocab[idx].clone(), id));
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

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

        for opt_id in [dto.bos_token_id, dto.eos_token_id, dto.pad_token_id]
            .into_iter()
            .flatten()
        {
            if (opt_id as usize) >= vocab_len {
                return Err(TokenizerError::InvalidTokenId {
                    token_id: opt_id,
                    vocab_size: vocab_len,
                });
            }
        }

        let (pre_tokenizer, _) = select_pre_tokenizer(Some(dto.pre_tokenizer.as_str()))?;
        let direct_token_to_id = if dto.ignore_merges {
            let mut map = HashMap::with_capacity(vocab_len);
            for (idx, tok) in dto.vocab.iter().enumerate() {
                if !is_special[idx] {
                    map.entry(tok.clone()).or_insert(idx as u32);
                }
            }
            map
        } else {
            HashMap::new()
        };

        Ok(Self {
            vocab: dto.vocab,
            is_special,
            special_tokens,
            byte_to_id,
            byte_to_unicode,
            pre_tokenizer,
            direct_token_to_id,
            ignore_merges: dto.ignore_merges,
            merges,
            unicode_to_byte,
            bos_token_id: dto.bos_token_id,
            eos_token_id: dto.eos_token_id,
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
        let pre_tokenizer: Arc<dyn PreTokenizer> = if ignore_merges {
            Arc::new(Qwen2Split::with_marks())
        } else {
            Arc::new(Qwen2Split::new())
        };
        Self::from_parts_with_pre_tokenizer(
            vocab,
            merges_raw,
            token_types,
            bos_token_id,
            eos_token_id,
            pad_token_id,
            pre_tokenizer,
            ignore_merges,
        )
    }

    /// Constructs a tokenizer with an explicit [`PreTokenizer`] implementation and `ignore_merges`
    /// flag.
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts_with_pre_tokenizer(
        vocab: Vec<String>,
        merges_raw: &[String],
        token_types: Option<&[i32]>,
        bos_token_id: Option<u32>,
        eos_token_id: Option<u32>,
        pad_token_id: Option<u32>,
        pre_tokenizer: Arc<dyn PreTokenizer>,
        ignore_merges: bool,
    ) -> Result<Self, TokenizerError> {
        if vocab.is_empty() {
            return Err(TokenizerError::EmptyVocabulary);
        }
        if let Some(tt) = token_types
            && tt.len() != vocab.len()
        {
            return Err(TokenizerError::TokenTypeLengthMismatch {
                vocab_len: vocab.len(),
                token_types_len: tt.len(),
            });
        }

        let mut token_to_id: HashMap<&str, u32> = HashMap::with_capacity(vocab.len());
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

        let mut is_special = vec![false; vocab.len()];
        let mut special_tokens = Vec::new();
        if let Some(tt) = token_types {
            for (idx, &t) in tt.iter().enumerate() {
                if (t == TOKEN_TYPE_CONTROL || t == TOKEN_TYPE_USER_DEFINED)
                    && !vocab[idx].is_empty()
                {
                    is_special[idx] = true;
                    special_tokens.push((vocab[idx].clone(), idx as u32));
                }
            }
        }
        // Sort special tokens longest-first so greedy prefix matching prefers longest match.
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        let direct_token_to_id = if ignore_merges {
            let mut map = HashMap::with_capacity(vocab.len());
            for (idx, tok) in vocab.iter().enumerate() {
                if !is_special[idx] {
                    map.entry(tok.clone()).or_insert(idx as u32);
                }
            }
            map
        } else {
            HashMap::new()
        };

        Ok(Self {
            vocab,
            is_special,
            special_tokens,
            byte_to_id,
            byte_to_unicode,
            pre_tokenizer,
            direct_token_to_id,
            ignore_merges,
            merges,
            unicode_to_byte,
            bos_token_id,
            eos_token_id,
            pad_token_id,
        })
    }

    #[must_use]
    pub fn pre_tokenizer(&self) -> &dyn PreTokenizer {
        &*self.pre_tokenizer
    }

    #[must_use]
    pub fn pre_tokenizer_id(&self) -> &'static str {
        self.pre_tokenizer.id()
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

    #[must_use]
    pub const fn eos_token_id(&self) -> Option<u32> {
        self.eos_token_id
    }

    #[must_use]
    pub const fn pad_token_id(&self) -> Option<u32> {
        self.pad_token_id
    }

    /// Returns whether `token_id` is a control/user-defined special token.
    #[must_use]
    pub fn is_special_token(&self, token_id: u32) -> bool {
        self.is_special
            .get(token_id as usize)
            .copied()
            .unwrap_or(false)
    }

    /// Looks up the token ID for an exact vocabulary or special token string.
    #[must_use]
    pub fn token_id(&self, token: &str) -> Option<u32> {
        if let Some(&(_, id)) = self.special_tokens.iter().find(|(s, _)| s == token) {
            return Some(id);
        }
        self.vocab
            .iter()
            .position(|s| s == token)
            .and_then(|idx| u32::try_from(idx).ok())
    }

    /// Encodes `text` into token IDs, matching special tokens greedily before Qwen3.5
    /// pre-tokenization and byte-level BPE merging.
    #[must_use]
    pub fn encode(&self, text: &str, parse_special: bool) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut cursor = 0usize;
        let mut plain_start = 0usize;

        while cursor < text.len() {
            if parse_special && let Some((tok_len, tok_id)) = self.match_special_at(&text[cursor..])
            {
                if plain_start < cursor {
                    self.encode_plain(&text[plain_start..cursor], &mut out);
                }
                out.push(tok_id);
                cursor += tok_len;
                plain_start = cursor;
                continue;
            }
            let ch_len = text[cursor..].chars().next().map_or(1, char::len_utf8);
            cursor += ch_len;
        }
        if plain_start < text.len() {
            self.encode_plain(&text[plain_start..], &mut out);
        }
        out
    }

    /// Decodes a sequence of token IDs into UTF-8 text (losslessly recombining multi-byte UTF-8
    /// sequences split across adjacent byte-level BPE tokens).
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
            if self.is_special[idx] {
                if !pending_bytes.is_empty() {
                    out.push_str(&String::from_utf8_lossy(&pending_bytes));
                    pending_bytes.clear();
                }
                if !skip_special {
                    out.push_str(piece);
                }
            } else {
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
        if self.is_special[idx] {
            return Ok(if skip_special {
                Vec::new()
            } else {
                piece.as_bytes().to_vec()
            });
        }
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

    fn match_special_at(&self, tail: &str) -> Option<(usize, u32)> {
        let first = tail.as_bytes()[0];
        for (tok, id) in &self.special_tokens {
            if tok.as_bytes()[0] == first && tail.starts_with(tok.as_str()) {
                return Some((tok.len(), *id));
            }
        }
        None
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        let mut ranges: Vec<Range<usize>> = Vec::new();
        self.pre_tokenizer.split(text, &mut ranges);
        let mut ids: Vec<u32> = Vec::new();
        let mut next_ids: Vec<u32> = Vec::new();
        let mut direct_buf = String::new();
        for range in ranges {
            let Some(piece) = text.get(range) else {
                continue;
            };
            if piece.is_empty() {
                continue;
            }
            if self.ignore_merges {
                direct_buf.clear();
                for &b in piece.as_bytes() {
                    direct_buf.push(self.byte_to_unicode[usize::from(b)]);
                }
                if let Some(&tok_id) = self.direct_token_to_id.get(direct_buf.as_str()) {
                    out.push(tok_id);
                    continue;
                }
            }
            ids.clear();
            for &b in piece.as_bytes() {
                ids.push(self.byte_to_id[usize::from(b)]);
            }
            while ids.len() >= 2 {
                let mut best_rank = u32::MAX;
                let mut best_pair = (0u32, 0u32);
                let mut best_merged = 0u32;
                let mut found = false;
                for win in ids.windows(2) {
                    if let Some(&(rank, merged)) = self.merges.get(&(win[0], win[1]))
                        && rank < best_rank
                    {
                        best_rank = rank;
                        best_pair = (win[0], win[1]);
                        best_merged = merged;
                        found = true;
                    }
                }
                if !found {
                    break;
                }
                next_ids.clear();
                let mut i = 0usize;
                while i < ids.len() {
                    if i + 1 < ids.len() && ids[i] == best_pair.0 && ids[i + 1] == best_pair.1 {
                        next_ids.push(best_merged);
                        i += 2;
                    } else {
                        next_ids.push(ids[i]);
                        i += 1;
                    }
                }
                core::mem::swap(&mut ids, &mut next_ids);
            }
            out.extend_from_slice(&ids);
        }
    }
}

fn opt_u32_meta_map(metadata: &HashMap<String, GgufValue>, key: &str) -> Option<u32> {
    metadata
        .get(key)
        .and_then(GgufValue::as_u64)
        .and_then(|v| u32::try_from(v).ok())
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

fn is_letter(c: char, qwen4_mode: bool) -> bool {
    if qwen4_mode {
        is_unicode_letter(c)
    } else {
        c.is_alphabetic()
    }
}

fn is_word_body(c: char, qwen4_mode: bool) -> bool {
    if qwen4_mode {
        is_unicode_letter(c) || is_unicode_mark(c)
    } else {
        c.is_alphabetic()
    }
}

fn is_number(c: char, qwen4_mode: bool) -> bool {
    if qwen4_mode {
        is_unicode_number(c)
    } else {
        c.is_numeric()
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

fn next_qwen_pretoken_len(s: &str, include_marks: bool) -> usize {
    // Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if let Some(len) = match_contraction_len(s) {
        return len;
    }

    let mut chars = s.char_indices();
    let Some((_, first)) = chars.next() else {
        return 0;
    };

    // Branch 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ (or \p{L}+ when !include_marks)
    if is_word_body(first, include_marks) {
        let mut end = first.len_utf8();
        for (idx, c) in chars {
            if is_word_body(c, include_marks) {
                end = idx + c.len_utf8();
            } else {
                break;
            }
        }
        return end;
    }
    if !is_newline(first) && !is_letter(first, include_marks) && !is_number(first, include_marks) {
        let mut look = chars.clone();
        if let Some((second_idx, second)) = look.next()
            && is_word_body(second, include_marks)
        {
            let mut end = second_idx + second.len_utf8();
            for (idx, c) in look {
                if is_word_body(c, include_marks) {
                    end = idx + c.len_utf8();
                } else {
                    break;
                }
            }
            return end;
        }
    }

    // Branch 3: \p{N} (single digit)
    if is_number(first, include_marks) {
        return first.len_utf8();
    }

    // Branch 4:  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]* (or [^\s\p{L}\p{N}] when !include_marks)
    let punct_start = if first == ' ' {
        let mut look = chars.clone();
        match look.next() {
            Some((idx, c))
                if !c.is_whitespace()
                    && !is_word_body(c, include_marks)
                    && !is_number(c, include_marks) =>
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
            if !trailing_nl
                && !c.is_whitespace()
                && !is_word_body(c, include_marks)
                && !is_number(c, include_marks)
            {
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
    merges: Vec<[u32; 4]>,
    bos_token_id: Option<u32>,
    eos_token_id: Option<u32>,
    pad_token_id: Option<u32>,
    pre_tokenizer: &'static str,
    #[serde(skip_serializing_if = "core::ops::Not::not")]
    ignore_merges: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TokenizerBundleOwnedDto {
    vocab: Vec<String>,
    special_ids: Vec<u32>,
    merges: Vec<[u32; 4]>,
    bos_token_id: Option<u32>,
    eos_token_id: Option<u32>,
    pad_token_id: Option<u32>,
    pre_tokenizer: String,
    #[serde(default)]
    ignore_merges: bool,
}

/// Errors encountered while loading or using a GGUF or bundle BPE tokenizer.
#[derive(Debug)]
pub enum TokenizerError {
    Gguf(GgufError),
    BoundedIo(BoundedIoError),
    Io(std::io::Error),
    Json(serde_json::Error),
    EmptyVocabulary,
    /// `tokenizer.ggml.pre` metadata is present in GGUF but is not a UTF-8 string.
    InvalidPreTokenizerMetadata,
    /// `tokenizer.ggml.pre` names a pre-tokenizer without a registered [`PreTokenizer`] implementation.
    UnsupportedPreTokenizer(String),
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
            Self::InvalidPreTokenizerMetadata => {
                write!(f, "GGUF `tokenizer.ggml.pre` metadata must be a string")
            }
            Self::UnsupportedPreTokenizer(name) => {
                write!(f, "unsupported GGUF pre-tokenizer `{name}`")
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
    use crate::gguf_writer::{GgufKv, write_gguf};

    use super::*;

    struct PreTokenIter<'a> {
        text: &'a str,
        ranges: std::vec::IntoIter<Range<usize>>,
    }

    impl<'a> PreTokenIter<'a> {
        fn new(text: &'a str, include_marks: bool) -> Self {
            let splitter = if include_marks {
                Qwen2Split::with_marks()
            } else {
                Qwen2Split::new()
            };
            let mut ranges = Vec::new();
            splitter.split(text, &mut ranges);
            Self {
                text,
                ranges: ranges.into_iter(),
            }
        }
    }

    impl<'a> Iterator for PreTokenIter<'a> {
        type Item = &'a str;

        fn next(&mut self) -> Option<Self::Item> {
            self.ranges.next().map(|r| &self.text[r])
        }
    }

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
        let pieces: Vec<&str> = PreTokenIter::new("Hello, I'm 42!\n  next", false).collect();
        assert_eq!(
            pieces,
            vec!["Hello", ",", " I", "'m", " ", "4", "2", "!\n", " ", " next"]
        );
        // Qwen4 mode preserves combining marks (\p{M}) and uses exact Unicode \p{L} (splitting Nl `Ⅲ`).
        let q4_pieces: Vec<&str> = PreTokenIter::new("cafe\u{0301}! \u{2162}abc", true).collect();
        assert_eq!(q4_pieces, vec!["cafe\u{0301}", "!", " ", "\u{2162}", "abc"]);
        let q35_pieces: Vec<&str> = PreTokenIter::new("cafe\u{0301}!", false).collect();
        assert_eq!(q35_pieces, vec!["cafe", "\u{0301}!"]);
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
        assert_eq!(reloaded.pre_tokenizer_id(), "qwen4");
        assert_eq!(reloaded.encode("hello", true), vec![256]);
        Ok(())
    }

    #[test]
    fn pre_tokenizer_selection_honors_gguf_metadata_and_rejects_unknown_names()
    -> Result<(), Box<dyn std::error::Error>> {
        let b2u = build_gpt2_byte_to_unicode();
        let mut vocab: Vec<String> = b2u.iter().map(|ch| ch.to_string()).collect();
        vocab.push("hello".to_owned());
        let vocab_refs: Vec<&str> = vocab.iter().map(String::as_str).collect();
        let types = vec![TOKEN_TYPE_NORMAL; vocab.len()];
        let dir = tempfile::tempdir()?;

        let write_tok_gguf =
            |name: &str, pre_kv: Option<GgufKv<'_>>| -> Result<_, Box<dyn std::error::Error>> {
                let mut kvs = vec![
                    GgufKv::Str("general.architecture", "qwen35"),
                    GgufKv::StrArray("tokenizer.ggml.tokens", &vocab_refs),
                    GgufKv::StrArray("tokenizer.ggml.merges", &[]),
                    GgufKv::I32Array("tokenizer.ggml.token_type", &types),
                ];
                if let Some(kv) = pre_kv {
                    kvs.push(kv);
                }
                let path = dir.path().join(name);
                let mut f = std::fs::File::create(&path)?;
                write_gguf(&mut f, &kvs, &[])?;
                Ok(path)
            };

        // Omitted, `"qwen2"`, and `"qwen35"` select `Qwen2Split::new()` (`ignore_merges = false`).
        for (file, kv) in [
            ("none.gguf", None),
            (
                "qwen2.gguf",
                Some(GgufKv::Str("tokenizer.ggml.pre", "qwen2")),
            ),
            (
                "qwen35.gguf",
                Some(GgufKv::Str("tokenizer.ggml.pre", "qwen35")),
            ),
        ] {
            let path = write_tok_gguf(file, kv)?;
            let mut gguf = GgufFile::open(&path)?;
            let tok = BpeTokenizer::from_gguf(&mut gguf)?;
            assert_eq!(tok.pre_tokenizer_id(), "qwen2");
            assert!(!tok.ignore_merges());
            assert_eq!(tok.encode("hello", true).len(), 5);
        }

        // `"qwen4"` selects `Qwen2Split::with_marks()` (`ignore_merges = true`).
        let q4_path = write_tok_gguf(
            "qwen4.gguf",
            Some(GgufKv::Str("tokenizer.ggml.pre", "qwen4")),
        )?;
        let mut q4_gguf = GgufFile::open(&q4_path)?;
        let q4_tok = BpeTokenizer::from_gguf(&mut q4_gguf)?;
        assert_eq!(q4_tok.pre_tokenizer_id(), "qwen4");
        assert!(q4_tok.ignore_merges());
        assert_eq!(q4_tok.encode("hello", true), vec![256]);

        // Unknown string or non-string `tokenizer.ggml.pre` fails loudly instead of falling back.
        let bad_name_path = write_tok_gguf(
            "unknown.gguf",
            Some(GgufKv::Str("tokenizer.ggml.pre", "unregistered-pre")),
        )?;
        let mut bad_name_gguf = GgufFile::open(&bad_name_path)?;
        assert!(matches!(
            BpeTokenizer::from_gguf(&mut bad_name_gguf),
            Err(TokenizerError::UnsupportedPreTokenizer(ref n)) if n == "unregistered-pre"
        ));

        let bad_type_path =
            write_tok_gguf("badtype.gguf", Some(GgufKv::U32("tokenizer.ggml.pre", 7)))?;
        let mut bad_type_gguf = GgufFile::open(&bad_type_path)?;
        assert!(matches!(
            BpeTokenizer::from_gguf(&mut bad_type_gguf),
            Err(TokenizerError::InvalidPreTokenizerMetadata)
        ));

        // Custom `PreTokenizer` injected into `BpeTokenizer` controls split boundaries directly:
        // splitting per UTF-8 scalar prevents `"hello"` from merging across characters.
        #[derive(Debug)]
        struct PerCharSplit;
        impl PreTokenizer for PerCharSplit {
            fn id(&self) -> &'static str {
                "per-char"
            }
            fn split(&self, text: &str, out: &mut Vec<Range<usize>>) {
                out.clear();
                for (i, ch) in text.char_indices() {
                    out.push(i..i + ch.len_utf8());
                }
            }
        }

        let merged_tok = synthetic_tokenizer()?;
        assert_eq!(merged_tok.encode("hello", false), vec![260]);
        let mut char_vocab: Vec<String> = b2u.iter().map(|ch| ch.to_string()).collect();
        char_vocab.extend(["he", "hel", "hell", "hello"].map(str::to_owned));
        let merges = vec![
            "h e".to_owned(),
            "he l".to_owned(),
            "hel l".to_owned(),
            "hell o".to_owned(),
        ];
        let custom_tok = BpeTokenizer::from_parts_with_pre_tokenizer(
            char_vocab,
            &merges,
            None,
            None,
            None,
            None,
            Arc::new(PerCharSplit),
            false,
        )?;
        assert_eq!(custom_tok.pre_tokenizer_id(), "per-char");
        assert_eq!(custom_tok.encode("hello", false).len(), 5);
        Ok(())
    }
}
