//! Full runnable hardware-native model bundle packer and thread-safe aligned loader.
//!
//! Packs a complete Qwen3.8 GGUF checkpoint + tokenizer into a single directory containing:
//! - `model_bundle.json`: strict validated manifest (`ModelConfig` + tensor index aligned to `MODEL_BUNDLE_ALIGNMENT`)
//! - `tokenizer.json`: compact pre-parsed BPE vocabulary and integer merge rules
//! - `weights.bin`: contiguous tensor payloads aligned to `MODEL_BUNDLE_ALIGNMENT` (native `F32`, `IQ4_XS`,
//!   mixed GGML quant, or 2-bit CPTC 8-state trellis weights) for fast parallel loading.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, ErrorKind, Write};
#[cfg(not(unix))]
use std::io::{Read, Seek, SeekFrom};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
#[cfg(not(unix))]
use std::sync::Mutex;

use fwe_core::config::ModelConfig;
use fwe_core::cptc::{CptcError, cptc_row_bytes, quantize_cptc_row};
use fwe_core::ggml_quant::{QuantType, dequantize_row};
use fwe_core::quant::QuantError;
use fwe_core::tensor::WeightFormat;
use serde::{Deserialize, Serialize};

use crate::bundle::{BundleError, MAX_MANIFEST_BYTES, ModelConfigDto, validate_relative_blob_name};
use crate::gguf::{GgmlType, GgufError, GgufFile, ReadPattern, page_span};
use crate::io::{BoundedIoError, read_bounded, write_atomic};
use crate::tokenizer::{BpeTokenizer, TokenizerError};

/// Canonical model bundle schema identifier.
pub const MODEL_BUNDLE_MAGIC: &str = "fwe.model-bundle";

/// Alignment of every tensor inside `weights.bin`: 64 KiB, the largest base page size of the
/// supported Linux targets (aarch64 kernels built with 64 KiB pages). The reader uses positional
/// reads today; the alignment keeps every tensor offset a valid `mmap` and `O_DIRECT` offset on
/// every host, so a mapping loader needs no new file layout. It is a property of the file, not of
/// the running kernel. Padding costs at most 64 KiB per tensor.
pub const MODEL_BUNDLE_ALIGNMENT: u64 = 64 * 1024;

/// Default binary weight blob filename.
pub const DEFAULT_WEIGHTS_BLOB: &str = "weights.bin";

/// Default tokenizer filename inside a model bundle.
pub const DEFAULT_TOKENIZER_FILE: &str = "tokenizer.json";

/// Default manifest filename inside a model bundle.
pub const DEFAULT_BUNDLE_MANIFEST: &str = "model_bundle.json";

/// Streaming copy buffer size (4 MiB) for bounded-RAM packing.
const STREAM_CHUNK_BYTES: usize = 4 * 1024 * 1024;

/// Maximum combined source + destination staging buffer per CPTC row batch (32 MiB).
const CPTC_PACK_BATCH_BYTES: usize = 32 * 1024 * 1024;

/// Exclusive destination lock filename created for the duration of `pack_qwen35_model_bundle`.
const PACK_LOCK_FILE: &str = ".fwe-pack.lock";

struct PackLockGuard {
    path: PathBuf,
}

impl PackLockGuard {
    fn acquire(output_dir: &Path) -> Result<Self, ModelBundleError> {
        let path = output_dir.join(PACK_LOCK_FILE);
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(_) => Ok(Self { path }),
            Err(err) if err.kind() == ErrorKind::AlreadyExists => {
                Err(ModelBundleError::OutputAlreadyExists(path))
            }
            Err(err) => Err(ModelBundleError::Io(err)),
        }
    }
}

impl Drop for PackLockGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// On-disk storage encoding for one tensor inside a runnable model bundle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelTensorStorage {
    /// Dense little-endian `f32` values (1D norms, conv1d, ssm_a, dt_bias, or F32 matrices).
    F32,
    /// Native 136-byte `IQ4_XS` super-blocks.
    Iq4Xs,
    /// Native GGML quantized row payload (`Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, `IQ4_NL`, etc.).
    GgmlRaw { qtype: QuantType },
    /// 32-byte-AXI-aligned 2-bit CPTC 8-state Ungerboeck trellis rows.
    CptcTrellis,
}

impl ModelTensorStorage {
    /// Computes the exact expected payload byte length for a tensor with `dims`.
    pub fn expected_byte_len(self, dims: &[u64]) -> Result<u64, ModelBundleError> {
        match dims {
            [] => Err(ModelBundleError::InvalidTensorDims {
                tensor: "<unnamed>".to_owned(),
            }),
            [n] => {
                if self != Self::F32 {
                    return Err(ModelBundleError::InvalidTensorDims {
                        tensor: "<1d>".to_owned(),
                    });
                }
                n.checked_mul(4).ok_or(ModelBundleError::SizeOverflow)
            }
            [in_d, out_d] => {
                let cols = usize::try_from(*in_d).map_err(|_| ModelBundleError::SizeOverflow)?;
                let rows = usize::try_from(*out_d).map_err(|_| ModelBundleError::SizeOverflow)?;
                let row_bytes: u64 = match self {
                    Self::F32 => (cols as u64)
                        .checked_mul(4)
                        .ok_or(ModelBundleError::SizeOverflow)?,
                    Self::Iq4Xs => WeightFormat::CpuTiledIq4Xs
                        .row_bytes(cols)
                        .map_err(|_| ModelBundleError::SizeOverflow)?
                        as u64,
                    Self::GgmlRaw { qtype } => qtype
                        .row_bytes(cols)
                        .map_err(|_| ModelBundleError::SizeOverflow)?
                        as u64,
                    Self::CptcTrellis => cptc_row_bytes(cols)? as u64,
                };
                (rows as u64)
                    .checked_mul(row_bytes)
                    .ok_or(ModelBundleError::SizeOverflow)
            }
            _ => Err(ModelBundleError::InvalidTensorDims {
                tensor: "<rank>".to_owned(),
            }),
        }
    }
}

/// Validated metadata entry for one tensor in a runnable model bundle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelBundleTensor {
    name: String,
    storage: ModelTensorStorage,
    dims: Vec<u64>,
    blob_file: String,
    byte_offset: u64,
    byte_len: u64,
}

impl ModelBundleTensor {
    pub fn new(
        name: impl Into<String>,
        storage: ModelTensorStorage,
        dims: Vec<u64>,
        blob_file: impl Into<PathBuf>,
        byte_offset: u64,
        byte_len: u64,
    ) -> Result<Self, ModelBundleError> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(ModelBundleError::Bundle(BundleError::EmptyTensorName));
        }
        let blob_file = validate_relative_blob_name(&blob_file.into())?;
        if !byte_offset.is_multiple_of(MODEL_BUNDLE_ALIGNMENT) {
            return Err(ModelBundleError::Bundle(BundleError::MisalignedOffset {
                tensor: name,
                offset: byte_offset,
                required_alignment: MODEL_BUNDLE_ALIGNMENT,
            }));
        }
        if dims.is_empty() || dims.contains(&0) {
            return Err(ModelBundleError::InvalidTensorDims { tensor: name });
        }
        if matches!(
            storage,
            ModelTensorStorage::GgmlRaw {
                qtype: QuantType::F32 | QuantType::Iq4Xs
            }
        ) {
            return Err(ModelBundleError::InvalidTensorDims { tensor: name });
        }
        let expected_len =
            storage
                .expected_byte_len(&dims)
                .map_err(|_| ModelBundleError::InvalidTensorDims {
                    tensor: name.clone(),
                })?;
        if byte_len != expected_len {
            return Err(ModelBundleError::Bundle(BundleError::ByteLengthMismatch {
                tensor: name,
                expected: expected_len,
                actual: byte_len,
            }));
        }
        byte_offset
            .checked_add(byte_len)
            .ok_or(ModelBundleError::SizeOverflow)?;
        Ok(Self {
            name,
            storage,
            dims,
            blob_file,
            byte_offset,
            byte_len,
        })
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    pub const fn storage(&self) -> ModelTensorStorage {
        self.storage
    }

    #[must_use]
    pub fn dims(&self) -> &[u64] {
        &self.dims
    }

    #[must_use]
    pub fn blob_file(&self) -> &str {
        &self.blob_file
    }

    #[must_use]
    pub const fn byte_offset(&self) -> u64 {
        self.byte_offset
    }

    #[must_use]
    pub const fn byte_len(&self) -> u64 {
        self.byte_len
    }
}

/// The expert store a bundle carries beside its weights: the packed store file and, when the
/// bundle ships one, the bank snapshot a restarted engine warms up from. Both are bundle-
/// relative blob paths.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelBundleExpertStore {
    store_file: String,
    snapshot_file: Option<String>,
}

impl ModelBundleExpertStore {
    pub fn new(
        store_file: impl Into<PathBuf>,
        snapshot_file: Option<PathBuf>,
    ) -> Result<Self, ModelBundleError> {
        let store_file = validate_relative_blob_name(&store_file.into())?;
        let snapshot_file = snapshot_file
            .map(|path| validate_relative_blob_name(&path))
            .transpose()?;
        Ok(Self {
            store_file,
            snapshot_file,
        })
    }

    #[must_use]
    pub fn store_file(&self) -> &str {
        &self.store_file
    }

    #[must_use]
    pub fn snapshot_file(&self) -> Option<&str> {
        self.snapshot_file.as_deref()
    }
}

/// Validated manifest for a full runnable Qwen3.8 model bundle.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelBundleManifest {
    model_id: String,
    model_config: ModelConfig,
    tokenizer_file: String,
    tensors: Vec<ModelBundleTensor>,
    expert_store: Option<ModelBundleExpertStore>,
}

impl ModelBundleManifest {
    pub fn new(
        model_id: impl Into<String>,
        model_config: ModelConfig,
        tokenizer_file: impl Into<PathBuf>,
        tensors: Vec<ModelBundleTensor>,
    ) -> Result<Self, ModelBundleError> {
        let model_id = model_id.into();
        if model_id.trim().is_empty() {
            return Err(ModelBundleError::Bundle(BundleError::EmptyModelId));
        }
        let tokenizer_file = validate_relative_blob_name(&tokenizer_file.into())?;

        let mut seen: HashSet<&str> = HashSet::with_capacity(tensors.len());
        let mut per_blob: HashMap<&str, Vec<(u64, u64, &str)>> = HashMap::new();
        for t in &tensors {
            if !seen.insert(t.name.as_str()) {
                return Err(ModelBundleError::Bundle(BundleError::DuplicateSliceName(
                    t.name.clone(),
                )));
            }
            let end = t
                .byte_offset
                .checked_add(t.byte_len)
                .ok_or(ModelBundleError::SizeOverflow)?;
            per_blob.entry(t.blob_file.as_str()).or_default().push((
                t.byte_offset,
                end,
                t.name.as_str(),
            ));
        }
        for (blob, mut ranges) in per_blob {
            ranges.sort_unstable_by_key(|&(start, _, _)| start);
            for win in ranges.windows(2) {
                if win[1].0 < win[0].1 {
                    return Err(ModelBundleError::Bundle(
                        BundleError::OverlappingBlobSlices {
                            blob: PathBuf::from(blob),
                            first: win[0].2.to_owned(),
                            second: win[1].2.to_owned(),
                        },
                    ));
                }
            }
        }
        Ok(Self {
            model_id,
            model_config,
            tokenizer_file,
            tensors,
            expert_store: None,
        })
    }

    /// Attaches the bundle's expert store entry.
    #[must_use]
    pub fn with_expert_store(mut self, expert_store: ModelBundleExpertStore) -> Self {
        self.expert_store = Some(expert_store);
        self
    }

    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    #[must_use]
    pub const fn model_config(&self) -> &ModelConfig {
        &self.model_config
    }

    #[must_use]
    pub fn tokenizer_file(&self) -> &str {
        &self.tokenizer_file
    }

    #[must_use]
    pub fn tensors(&self) -> &[ModelBundleTensor] {
        &self.tensors
    }

    /// The bundle's expert store entry, or `None` when it ships none.
    #[must_use]
    pub const fn expert_store(&self) -> Option<&ModelBundleExpertStore> {
        self.expert_store.as_ref()
    }

    /// Atomically writes `model_bundle.json` via sibling `.tmp` + `sync_all` + `rename`.
    pub fn write_json(&self, path: &Path) -> Result<(), ModelBundleError> {
        let dto = ModelBundleManifestDto::from_domain(self);
        let payload = serde_json::to_vec_pretty(&dto).map_err(ModelBundleError::Json)?;
        write_atomic(path, &payload).map_err(ModelBundleError::Io)
    }

    /// Reads and strictly validates `model_bundle.json` under bounded I/O caps.
    pub fn read_json(path: &Path) -> Result<Self, ModelBundleError> {
        let bytes = read_bounded(path, MAX_MANIFEST_BYTES).map_err(ModelBundleError::BoundedIo)?;
        let dto: ModelBundleManifestDto =
            serde_json::from_slice(&bytes).map_err(ModelBundleError::Json)?;
        dto.into_domain()
    }
}

/// Thread-safe handle for reading aligned tensors from a runnable model bundle directory.
#[derive(Debug)]
pub struct ModelBundleReader {
    bundle_dir: PathBuf,
    manifest: ModelBundleManifest,
    index: HashMap<String, usize>,
    #[cfg(unix)]
    blobs: HashMap<String, (File, u64)>,
    #[cfg(not(unix))]
    blobs: HashMap<String, (Mutex<File>, u64)>,
}

impl ModelBundleReader {
    /// Opens `<bundle_dir>/model_bundle.json` and validates every referenced weight blob exists
    /// and covers all tensor byte ranges.
    pub fn open(bundle_dir: &Path) -> Result<Self, ModelBundleError> {
        let manifest_path = bundle_dir.join(DEFAULT_BUNDLE_MANIFEST);
        let manifest = ModelBundleManifest::read_json(&manifest_path)?;
        let mut index = HashMap::with_capacity(manifest.tensors.len());
        let mut blobs = HashMap::new();

        for (i, t) in manifest.tensors.iter().enumerate() {
            index.insert(t.name.clone(), i);
            if !blobs.contains_key(&t.blob_file) {
                let blob_path = bundle_dir.join(&t.blob_file);
                let file = File::open(&blob_path).map_err(ModelBundleError::Io)?;
                let len = file.metadata().map_err(ModelBundleError::Io)?.len();
                #[cfg(unix)]
                blobs.insert(t.blob_file.clone(), (file, len));
                #[cfg(not(unix))]
                blobs.insert(t.blob_file.clone(), (Mutex::new(file), len));
            }
            let file_len = blobs.get(&t.blob_file).map_or(0, |(_, len)| *len);
            let end = t
                .byte_offset
                .checked_add(t.byte_len)
                .ok_or(ModelBundleError::SizeOverflow)?;
            if end > file_len {
                return Err(ModelBundleError::Bundle(BundleError::BlobTooShort {
                    blob: PathBuf::from(&t.blob_file),
                    required_end: end,
                    actual_len: file_len,
                }));
            }
        }

        Ok(Self {
            bundle_dir: bundle_dir.to_path_buf(),
            manifest,
            index,
            blobs,
        })
    }

    #[must_use]
    pub const fn manifest(&self) -> &ModelBundleManifest {
        &self.manifest
    }

    #[must_use]
    pub const fn model_config(&self) -> &ModelConfig {
        &self.manifest.model_config
    }

    #[must_use]
    pub fn tensor(&self, name: &str) -> Option<&ModelBundleTensor> {
        self.index.get(name).map(|&i| &self.manifest.tensors[i])
    }

    /// Loads the pre-parsed BPE tokenizer from the bundle's `tokenizer.json`.
    pub fn load_tokenizer(&self) -> Result<BpeTokenizer, ModelBundleError> {
        let tok_path = self.bundle_dir.join(&self.manifest.tokenizer_file);
        BpeTokenizer::from_bundle_json(&tok_path).map_err(ModelBundleError::Tokenizer)
    }

    /// Reads one tensor's raw payload bytes into a newly allocated buffer, bounded by `max_bytes`.
    ///
    /// Thread-safe on Unix (`pread` via `FileExt::read_exact_at`) so callers can load multiple
    /// tensors in parallel across worker threads with zero seek contention.
    pub fn read_tensor_bytes(
        &self,
        name: &str,
        max_bytes: u64,
    ) -> Result<Vec<u8>, ModelBundleError> {
        let info = self
            .tensor(name)
            .ok_or_else(|| ModelBundleError::MissingTensor(name.to_owned()))?;
        if info.byte_len > max_bytes {
            return Err(ModelBundleError::Bundle(BundleError::SliceExceedsReadCap {
                tensor: info.name.clone(),
                byte_len: info.byte_len,
                limit: max_bytes,
            }));
        }
        let len = usize::try_from(info.byte_len).map_err(|_| ModelBundleError::SizeOverflow)?;
        let mut buf = vec![0u8; len];
        self.read_tensor_bytes_into(info, &mut buf)?;
        Ok(buf)
    }

    /// Reads `info`'s exact payload into caller-owned `dst` (thread-safe positional read).
    pub fn read_tensor_bytes_into(
        &self,
        info: &ModelBundleTensor,
        dst: &mut [u8],
    ) -> Result<(), ModelBundleError> {
        let expected =
            usize::try_from(info.byte_len).map_err(|_| ModelBundleError::SizeOverflow)?;
        if dst.len() != expected {
            return Err(ModelBundleError::Bundle(BundleError::ByteLengthMismatch {
                tensor: info.name.clone(),
                expected: info.byte_len,
                actual: dst.len() as u64,
            }));
        }
        let (blob, file_len) = self
            .blobs
            .get(&info.blob_file)
            .ok_or_else(|| ModelBundleError::MissingTensor(info.name.clone()))?;
        let end = info
            .byte_offset
            .checked_add(info.byte_len)
            .ok_or(ModelBundleError::SizeOverflow)?;
        if end > *file_len {
            return Err(ModelBundleError::Bundle(BundleError::BlobTooShort {
                blob: PathBuf::from(&info.blob_file),
                required_end: end,
                actual_len: *file_len,
            }));
        }
        #[cfg(unix)]
        {
            blob.read_exact_at(dst, info.byte_offset)
                .map_err(ModelBundleError::Io)?;
        }
        #[cfg(not(unix))]
        {
            let mut guard = blob.lock().map_err(|_| {
                ModelBundleError::Io(std::io::Error::other("bundle blob lock poisoned"))
            })?;
            guard
                .seek(SeekFrom::Start(info.byte_offset))
                .map_err(ModelBundleError::Io)?;
            guard.read_exact(dst).map_err(ModelBundleError::Io)?;
        }
        Ok(())
    }

    /// Reads `[rel_offset .. rel_offset + dst.len())` of `info`'s payload into `dst`
    /// (thread-safe positional read), validating the range against the tensor's byte
    /// length. Used by callers that sample a few windows of a large tensor instead of
    /// reading it whole.
    pub fn read_tensor_slice_bytes_into(
        &self,
        info: &ModelBundleTensor,
        rel_offset: u64,
        dst: &mut [u8],
    ) -> Result<(), ModelBundleError> {
        let rel_end = rel_offset
            .checked_add(dst.len() as u64)
            .ok_or(ModelBundleError::SizeOverflow)?;
        if rel_end > info.byte_len {
            return Err(ModelBundleError::Bundle(BundleError::SliceOutOfBounds {
                tensor: info.name.clone(),
                requested_end: rel_end,
                tensor_bytes: info.byte_len,
            }));
        }
        let (blob, file_len) = self
            .blobs
            .get(&info.blob_file)
            .ok_or_else(|| ModelBundleError::MissingTensor(info.name.clone()))?;
        let blob_end = info
            .byte_offset
            .checked_add(rel_end)
            .ok_or(ModelBundleError::SizeOverflow)?;
        if blob_end > *file_len {
            return Err(ModelBundleError::Bundle(BundleError::BlobTooShort {
                blob: PathBuf::from(&info.blob_file),
                required_end: blob_end,
                actual_len: *file_len,
            }));
        }
        let abs = info.byte_offset + rel_offset;
        #[cfg(unix)]
        {
            blob.read_exact_at(dst, abs).map_err(ModelBundleError::Io)?;
        }
        #[cfg(not(unix))]
        {
            let mut guard = blob.lock().map_err(|_| {
                ModelBundleError::Io(std::io::Error::other("bundle blob lock poisoned"))
            })?;
            guard
                .seek(SeekFrom::Start(abs))
                .map_err(ModelBundleError::Io)?;
            guard.read_exact(dst).map_err(ModelBundleError::Io)?;
        }
        Ok(())
    }

    /// Read-pattern advice for every weight blob of the bundle
    /// (`GgufFile::advise_read_pattern`): `Random` turns readahead off before a few sampling
    /// reads, `Normal` restores it. Advisory only, issued on Linux; never fails the caller.
    pub fn advise_read_pattern(&self, pattern: ReadPattern) {
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::io::AsRawFd;
            let flag = match pattern {
                ReadPattern::Random => libc::POSIX_FADV_RANDOM,
                ReadPattern::Normal => libc::POSIX_FADV_NORMAL,
            };
            for (blob, _) in self.blobs.values() {
                // SAFETY: `posix_fadvise` only reads its scalar arguments; the descriptor
                // belongs to the open `File` borrowed through `self` for the duration of the
                // call. The return value is deliberately ignored: the hint is advisory.
                unsafe {
                    libc::posix_fadvise(blob.as_raw_fd(), 0, 0, flag);
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = pattern;
        }
    }

    /// Tells the kernel that every page touching `[rel_offset .. rel_offset + len)` of
    /// `info`'s payload is not needed again (`posix_fadvise(POSIX_FADV_DONTNEED)` over the
    /// range widened outward to `page_bytes` boundaries, clamped to the blob), mirroring
    /// `GgufFile::advise_tensor_pages_dontneed`. Validated like a read; the hint is advisory
    /// and never fails the caller. `page_bytes` must be a power of two.
    pub fn advise_tensor_pages_dontneed(
        &self,
        info: &ModelBundleTensor,
        rel_offset: u64,
        len: u64,
        page_bytes: u64,
    ) -> Result<(), ModelBundleError> {
        let rel_end = rel_offset
            .checked_add(len)
            .ok_or(ModelBundleError::SizeOverflow)?;
        if rel_end > info.byte_len {
            return Err(ModelBundleError::Bundle(BundleError::SliceOutOfBounds {
                tensor: info.name.clone(),
                requested_end: rel_end,
                tensor_bytes: info.byte_len,
            }));
        }
        if len == 0 {
            return Ok(());
        }
        let (blob, file_len) = self
            .blobs
            .get(&info.blob_file)
            .ok_or_else(|| ModelBundleError::MissingTensor(info.name.clone()))?;
        let abs = info
            .byte_offset
            .checked_add(rel_offset)
            .ok_or(ModelBundleError::SizeOverflow)?;
        let (start, end) = page_span(abs, len, page_bytes, *file_len)
            .map_err(|_| ModelBundleError::SizeOverflow)?;
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::io::AsRawFd;
            let offset =
                libc::off_t::try_from(start).map_err(|_| ModelBundleError::SizeOverflow)?;
            let span =
                libc::off_t::try_from(end - start).map_err(|_| ModelBundleError::SizeOverflow)?;
            // SAFETY: as in `advise_read_pattern`.
            unsafe {
                libc::posix_fadvise(blob.as_raw_fd(), offset, span, libc::POSIX_FADV_DONTNEED);
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (blob, start, end);
        }
        Ok(())
    }

    /// Reads a 1D/2D `F32` tensor and validates its dimensions match `expected_dims`.
    pub fn read_tensor_f32(
        &self,
        name: &str,
        expected_dims: &[u64],
    ) -> Result<Vec<f32>, ModelBundleError> {
        let info = self
            .tensor(name)
            .ok_or_else(|| ModelBundleError::MissingTensor(name.to_owned()))?;
        if info.storage != ModelTensorStorage::F32 || info.dims != expected_dims {
            return Err(ModelBundleError::InvalidTensorDims {
                tensor: name.to_owned(),
            });
        }
        let raw = self.read_tensor_bytes(name, 256 * 1024 * 1024)?;
        let (chunks, rem) = raw.as_chunks::<4>();
        if !rem.is_empty() {
            return Err(ModelBundleError::InvalidTensorDims {
                tensor: name.to_owned(),
            });
        }
        let mut out = Vec::with_capacity(chunks.len());
        for &c in chunks {
            let val = f32::from_le_bytes(c);
            if !val.is_finite() {
                return Err(ModelBundleError::NonFiniteTensorValue {
                    tensor: name.to_owned(),
                });
            }
            out.push(val);
        }
        Ok(out)
    }
}

fn is_trunk_ffn_weight(name: &str, num_layers: usize) -> bool {
    let Some(rest) = name.strip_prefix("blk.") else {
        return false;
    };
    let Some((idx_str, suffix)) = rest.split_once('.') else {
        return false;
    };
    let Ok(idx) = idx_str.parse::<usize>() else {
        return false;
    };
    idx < num_layers
        && matches!(
            suffix,
            "ffn_gate.weight" | "ffn_up.weight" | "ffn_down.weight"
        )
}

fn align_writer(writer: &mut BufWriter<File>, cursor: &mut u64) -> Result<u64, ModelBundleError> {
    let rem = *cursor % MODEL_BUNDLE_ALIGNMENT;
    if rem != 0 {
        let pad = MODEL_BUNDLE_ALIGNMENT - rem;
        const ZEROS: [u8; 4096] = [0u8; 4096];
        let mut left = pad;
        while left > 0 {
            let n = left.min(ZEROS.len() as u64) as usize;
            writer
                .write_all(&ZEROS[..n])
                .map_err(ModelBundleError::Io)?;
            left -= n as u64;
        }
        *cursor = cursor
            .checked_add(pad)
            .ok_or(ModelBundleError::SizeOverflow)?;
    }
    Ok(*cursor)
}

/// Packs an entire Qwen3.8 GGUF checkpoint + tokenizer into a runnable model bundle aligned to
/// [`MODEL_BUNDLE_ALIGNMENT`].
///
/// When `cptc_ffn` is `true`, all trunk `ffn_{gate,up,down}.weight` matrices are encoded into the
/// 2-bit CPTC 8-state Ungerboeck trellis format in parallel across `num_threads` threads (2.07x
/// smaller than `IQ4_XS`). All other tensors are preserved bit-for-bit in their native formats.
pub fn pack_qwen35_model_bundle(
    gguf: &mut GgufFile,
    tokenizer: &BpeTokenizer,
    model_id: impl Into<String>,
    output_dir: &Path,
    cptc_ffn: bool,
    num_threads: usize,
) -> Result<ModelBundleManifest, ModelBundleError> {
    let model_id = model_id.into();
    if model_id.trim().is_empty() {
        return Err(ModelBundleError::Bundle(BundleError::EmptyModelId));
    }
    let config = gguf.extract_qwen35_config()?;
    let num_layers = config.num_layers();
    let workers = num_threads.max(1);

    // Collect every 1D and 2D tensor descriptor in file order before touching disk.
    let tensor_plan: Vec<(String, GgmlType, Vec<u64>, u64)> = gguf
        .tensors()
        .iter()
        .map(|t| {
            (
                t.name().to_owned(),
                t.ggml_type(),
                t.dims().to_vec(),
                t.byte_len(),
            )
        })
        .collect();

    fs::create_dir_all(output_dir).map_err(ModelBundleError::Io)?;
    let _pack_lock = PackLockGuard::acquire(output_dir)?;

    let final_blob = output_dir.join(DEFAULT_WEIGHTS_BLOB);
    let tmp_blob = output_dir.join(format!("{DEFAULT_WEIGHTS_BLOB}.tmp"));
    for existing in [
        DEFAULT_BUNDLE_MANIFEST,
        DEFAULT_TOKENIZER_FILE,
        DEFAULT_WEIGHTS_BLOB,
    ] {
        let path = output_dir.join(existing);
        match fs::symlink_metadata(&path) {
            Ok(_) => return Err(ModelBundleError::OutputAlreadyExists(path)),
            Err(err) if err.kind() == ErrorKind::NotFound => {}
            Err(err) => return Err(ModelBundleError::Io(err)),
        }
    }
    let file = match OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp_blob)
    {
        Ok(f) => f,
        Err(err) if err.kind() == ErrorKind::AlreadyExists => {
            return Err(ModelBundleError::OutputAlreadyExists(tmp_blob));
        }
        Err(err) => return Err(ModelBundleError::Io(err)),
    };
    let mut writer = BufWriter::with_capacity(STREAM_CHUNK_BYTES, file);
    let mut cursor: u64 = 0;
    let mut copy_buf = vec![0u8; STREAM_CHUNK_BYTES];
    let mut entries = Vec::with_capacity(tensor_plan.len());

    let pack_res = (|| -> Result<(), ModelBundleError> {
        for (name, gtype, dims, raw_byte_len) in tensor_plan {
            let offset = align_writer(&mut writer, &mut cursor)?;
            if dims.len() == 1 || name.ends_with("ssm_conv1d.weight") {
                let vals = gguf.read_tensor_f32(&name, &dims)?;
                let byte_len = (vals.len() as u64)
                    .checked_mul(4)
                    .ok_or(ModelBundleError::SizeOverflow)?;
                for &v in &vals {
                    if !v.is_finite() {
                        return Err(ModelBundleError::NonFiniteTensorValue {
                            tensor: name.clone(),
                        });
                    }
                    writer
                        .write_all(&v.to_le_bytes())
                        .map_err(ModelBundleError::Io)?;
                }
                cursor = cursor
                    .checked_add(byte_len)
                    .ok_or(ModelBundleError::SizeOverflow)?;
                entries.push(ModelBundleTensor::new(
                    name,
                    ModelTensorStorage::F32,
                    dims,
                    DEFAULT_WEIGHTS_BLOB,
                    offset,
                    byte_len,
                )?);
                continue;
            }
            match dims.as_slice() {
                [in_d, out_d] => {
                    let cols =
                        usize::try_from(*in_d).map_err(|_| ModelBundleError::SizeOverflow)?;
                    let rows =
                        usize::try_from(*out_d).map_err(|_| ModelBundleError::SizeOverflow)?;
                    let qtype = gtype.to_core_quant_type()?;
                    if cptc_ffn && is_trunk_ffn_weight(&name, num_layers) {
                        let src_rb = qtype
                            .row_bytes(cols)
                            .map_err(|_| ModelBundleError::SizeOverflow)?;
                        let dst_rb = cptc_row_bytes(cols)?;
                        let dst_total_u64 = (rows as u64)
                            .checked_mul(dst_rb as u64)
                            .ok_or(ModelBundleError::SizeOverflow)?;
                        let row_pair_bytes = src_rb
                            .checked_add(dst_rb)
                            .ok_or(ModelBundleError::SizeOverflow)?;
                        let f32_row_bytes =
                            cols.checked_mul(4).ok_or(ModelBundleError::SizeOverflow)?;
                        if row_pair_bytes == 0
                            || row_pair_bytes > CPTC_PACK_BATCH_BYTES
                            || f32_row_bytes > CPTC_PACK_BATCH_BYTES
                        {
                            return Err(ModelBundleError::SizeOverflow);
                        }
                        if rows == 0 {
                            return Err(ModelBundleError::InvalidTensorDims { tensor: name });
                        }
                        let batch_rows = (CPTC_PACK_BATCH_BYTES / row_pair_bytes).clamp(1, rows);
                        let mut src_batch = vec![0u8; batch_rows * src_rb];
                        let mut dst_batch = vec![0u8; batch_rows * dst_rb];

                        let mut batch_start = 0usize;
                        while batch_start < rows {
                            let take_batch = batch_rows.min(rows - batch_start);
                            let src_byte_off = (batch_start as u64)
                                .checked_mul(src_rb as u64)
                                .ok_or(ModelBundleError::SizeOverflow)?;
                            let src_slice = &mut src_batch[..take_batch * src_rb];
                            let dst_slice = &mut dst_batch[..take_batch * dst_rb];
                            gguf.read_tensor_slice(&name, src_byte_off, src_slice)?;

                            // Encode rows in parallel across `workers` threads via `std::thread::scope`.
                            let chunk_rows = take_batch.div_ceil(workers).max(1);
                            let src_ref: &[u8] = src_slice;
                            let encode_err: std::sync::Mutex<Option<ModelBundleError>> =
                                std::sync::Mutex::new(None);
                            std::thread::scope(|scope| {
                                let mut dst_rest = dst_slice;
                                let mut row_start = 0usize;
                                while row_start < take_batch {
                                    let take_rows = chunk_rows.min(take_batch - row_start);
                                    let (dst_chunk, next_rest) =
                                        dst_rest.split_at_mut(take_rows * dst_rb);
                                    dst_rest = next_rest;
                                    let src_chunk = &src_ref
                                        [row_start * src_rb..(row_start + take_rows) * src_rb];
                                    let err_ref = &encode_err;
                                    scope.spawn(move || {
                                        let mut f32_row = vec![0.0_f32; cols];
                                        for r in 0..take_rows {
                                            let sr = &src_chunk[r * src_rb..(r + 1) * src_rb];
                                            let dr = &mut dst_chunk[r * dst_rb..(r + 1) * dst_rb];
                                            if let Err(err) =
                                                dequantize_row(qtype, sr, &mut f32_row)
                                            {
                                                if let Ok(mut g) = err_ref.lock()
                                                    && g.is_none()
                                                {
                                                    *g = Some(ModelBundleError::Quant(err));
                                                }
                                                return;
                                            }
                                            if let Err(err) = quantize_cptc_row(&f32_row, dr) {
                                                if let Ok(mut g) = err_ref.lock()
                                                    && g.is_none()
                                                {
                                                    *g = Some(ModelBundleError::Cptc(err));
                                                }
                                                return;
                                            }
                                        }
                                    });
                                    row_start += take_rows;
                                }
                            });
                            if let Ok(mut g) = encode_err.lock()
                                && let Some(err) = g.take()
                            {
                                return Err(err);
                            }
                            writer
                                .write_all(&dst_batch[..take_batch * dst_rb])
                                .map_err(ModelBundleError::Io)?;
                            batch_start += take_batch;
                        }
                        let byte_len = dst_total_u64;
                        cursor = cursor
                            .checked_add(byte_len)
                            .ok_or(ModelBundleError::SizeOverflow)?;
                        entries.push(ModelBundleTensor::new(
                            name,
                            ModelTensorStorage::CptcTrellis,
                            dims,
                            DEFAULT_WEIGHTS_BLOB,
                            offset,
                            byte_len,
                        )?);
                    } else {
                        let storage = match qtype {
                            QuantType::F32 => ModelTensorStorage::F32,
                            QuantType::Iq4Xs => {
                                let row_bytes = WeightFormat::CpuTiledIq4Xs
                                    .row_bytes(cols)
                                    .map_err(|_| ModelBundleError::SizeOverflow)?
                                    as u64;
                                let expected = (rows as u64)
                                    .checked_mul(row_bytes)
                                    .ok_or(ModelBundleError::SizeOverflow)?;
                                if raw_byte_len != expected {
                                    return Err(ModelBundleError::InvalidTensorDims {
                                        tensor: name,
                                    });
                                }
                                ModelTensorStorage::Iq4Xs
                            }
                            other => ModelTensorStorage::GgmlRaw { qtype: other },
                        };
                        let mut rem = raw_byte_len;
                        let mut src_off = 0u64;
                        while rem > 0 {
                            let n = rem.min(copy_buf.len() as u64) as usize;
                            gguf.read_tensor_slice(&name, src_off, &mut copy_buf[..n])?;
                            writer
                                .write_all(&copy_buf[..n])
                                .map_err(ModelBundleError::Io)?;
                            src_off = src_off
                                .checked_add(n as u64)
                                .ok_or(ModelBundleError::SizeOverflow)?;
                            rem -= n as u64;
                        }
                        cursor = cursor
                            .checked_add(raw_byte_len)
                            .ok_or(ModelBundleError::SizeOverflow)?;
                        entries.push(ModelBundleTensor::new(
                            name,
                            storage,
                            dims,
                            DEFAULT_WEIGHTS_BLOB,
                            offset,
                            raw_byte_len,
                        )?);
                    }
                }
                _ => {
                    return Err(ModelBundleError::InvalidTensorDims { tensor: name });
                }
            }
        }
        writer.flush().map_err(ModelBundleError::Io)?;
        let inner = writer
            .into_inner()
            .map_err(|e| ModelBundleError::Io(e.into_error()))?;
        inner.sync_all().map_err(ModelBundleError::Io)?;
        Ok(())
    })();

    if let Err(err) = pack_res {
        let _ = fs::remove_file(&tmp_blob);
        return Err(err);
    }

    // Validate manifest and commit tokenizer before publishing `weights.bin` and `model_bundle.json`,
    // cleaning up newly written files on any failure so partial packs never leave gigabyte debris.
    let manifest = match ModelBundleManifest::new(model_id, config, DEFAULT_TOKENIZER_FILE, entries)
    {
        Ok(m) => m,
        Err(err) => {
            let _ = fs::remove_file(&tmp_blob);
            return Err(err);
        }
    };
    let tokenizer_path = output_dir.join(DEFAULT_TOKENIZER_FILE);
    if let Err(err) = tokenizer.write_bundle_json(&tokenizer_path) {
        let _ = fs::remove_file(&tmp_blob);
        return Err(err.into());
    }
    if let Err(err) = fs::rename(&tmp_blob, &final_blob) {
        let _ = fs::remove_file(&tmp_blob);
        let _ = fs::remove_file(&tokenizer_path);
        return Err(ModelBundleError::Io(err));
    }
    if let Err(err) = manifest.write_json(&output_dir.join(DEFAULT_BUNDLE_MANIFEST)) {
        let _ = fs::remove_file(&final_blob);
        let _ = fs::remove_file(&tokenizer_path);
        return Err(err);
    }
    Ok(manifest)
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ModelBundleManifestDto {
    magic: String,
    model_id: String,
    model_config: ModelConfigDto,
    tokenizer_file: String,
    tensors: Vec<ModelBundleTensorDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    expert_store: Option<ModelBundleExpertStoreDto>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ModelBundleExpertStoreDto {
    store_file: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    snapshot_file: Option<String>,
}

impl From<&ModelBundleExpertStore> for ModelBundleExpertStoreDto {
    fn from(expert_store: &ModelBundleExpertStore) -> Self {
        Self {
            store_file: expert_store.store_file.clone(),
            snapshot_file: expert_store.snapshot_file.clone(),
        }
    }
}

impl TryFrom<ModelBundleExpertStoreDto> for ModelBundleExpertStore {
    type Error = ModelBundleError;

    fn try_from(dto: ModelBundleExpertStoreDto) -> Result<Self, ModelBundleError> {
        Self::new(dto.store_file, dto.snapshot_file.map(PathBuf::from))
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ModelBundleTensorDto {
    name: String,
    storage: ModelTensorStorageDto,
    dims: Vec<u64>,
    blob_file: String,
    byte_offset: u64,
    byte_len: u64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum ModelTensorStorageDto {
    F32,
    Iq4Xs,
    GgmlRaw { qtype: QuantTypeDto },
    CptcTrellis,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum QuantTypeDto {
    F32,
    F16,
    Bf16,
    Q8_0,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Iq2Xs,
    Iq3Xxs,
    Iq3S,
    Iq4Nl,
    Iq4Xs,
}

impl From<QuantType> for QuantTypeDto {
    fn from(value: QuantType) -> Self {
        match value {
            QuantType::F32 => Self::F32,
            QuantType::F16 => Self::F16,
            QuantType::Bf16 => Self::Bf16,
            QuantType::Q8_0 => Self::Q8_0,
            QuantType::Q2K => Self::Q2K,
            QuantType::Q3K => Self::Q3K,
            QuantType::Q4K => Self::Q4K,
            QuantType::Q5K => Self::Q5K,
            QuantType::Q6K => Self::Q6K,
            QuantType::Iq2Xs => Self::Iq2Xs,
            QuantType::Iq3Xxs => Self::Iq3Xxs,
            QuantType::Iq3S => Self::Iq3S,
            QuantType::Iq4Nl => Self::Iq4Nl,
            QuantType::Iq4Xs => Self::Iq4Xs,
        }
    }
}

impl From<QuantTypeDto> for QuantType {
    fn from(value: QuantTypeDto) -> Self {
        match value {
            QuantTypeDto::F32 => Self::F32,
            QuantTypeDto::F16 => Self::F16,
            QuantTypeDto::Bf16 => Self::Bf16,
            QuantTypeDto::Q8_0 => Self::Q8_0,
            QuantTypeDto::Q2K => Self::Q2K,
            QuantTypeDto::Q3K => Self::Q3K,
            QuantTypeDto::Q4K => Self::Q4K,
            QuantTypeDto::Q5K => Self::Q5K,
            QuantTypeDto::Q6K => Self::Q6K,
            QuantTypeDto::Iq2Xs => Self::Iq2Xs,
            QuantTypeDto::Iq3Xxs => Self::Iq3Xxs,
            QuantTypeDto::Iq3S => Self::Iq3S,
            QuantTypeDto::Iq4Nl => Self::Iq4Nl,
            QuantTypeDto::Iq4Xs => Self::Iq4Xs,
        }
    }
}

impl From<ModelTensorStorage> for ModelTensorStorageDto {
    fn from(value: ModelTensorStorage) -> Self {
        match value {
            ModelTensorStorage::F32 => Self::F32,
            ModelTensorStorage::Iq4Xs => Self::Iq4Xs,
            ModelTensorStorage::GgmlRaw { qtype } => Self::GgmlRaw {
                qtype: qtype.into(),
            },
            ModelTensorStorage::CptcTrellis => Self::CptcTrellis,
        }
    }
}

impl From<ModelTensorStorageDto> for ModelTensorStorage {
    fn from(value: ModelTensorStorageDto) -> Self {
        match value {
            ModelTensorStorageDto::F32 => Self::F32,
            ModelTensorStorageDto::Iq4Xs => Self::Iq4Xs,
            ModelTensorStorageDto::GgmlRaw { qtype } => Self::GgmlRaw {
                qtype: qtype.into(),
            },
            ModelTensorStorageDto::CptcTrellis => Self::CptcTrellis,
        }
    }
}

impl ModelBundleManifestDto {
    fn from_domain(m: &ModelBundleManifest) -> Self {
        Self {
            magic: MODEL_BUNDLE_MAGIC.to_owned(),
            model_id: m.model_id.clone(),
            model_config: ModelConfigDto::from_domain(&m.model_config),
            tokenizer_file: m.tokenizer_file.clone(),
            tensors: m
                .tensors
                .iter()
                .map(|t| ModelBundleTensorDto {
                    name: t.name.clone(),
                    storage: t.storage.into(),
                    dims: t.dims.clone(),
                    blob_file: t.blob_file.clone(),
                    byte_offset: t.byte_offset,
                    byte_len: t.byte_len,
                })
                .collect(),
            expert_store: m.expert_store.as_ref().map(Into::into),
        }
    }

    fn into_domain(self) -> Result<ModelBundleManifest, ModelBundleError> {
        if self.magic != MODEL_BUNDLE_MAGIC {
            return Err(ModelBundleError::InvalidMagic(self.magic));
        }
        let cfg = self
            .model_config
            .into_domain()
            .map_err(|e| ModelBundleError::Bundle(BundleError::Config(e)))?;
        let mut tensors = Vec::with_capacity(self.tensors.len());
        for t in self.tensors {
            tensors.push(ModelBundleTensor::new(
                t.name,
                t.storage.into(),
                t.dims,
                t.blob_file,
                t.byte_offset,
                t.byte_len,
            )?);
        }
        let mut manifest =
            ModelBundleManifest::new(self.model_id, cfg, self.tokenizer_file, tensors)?;
        if let Some(expert_store) = self.expert_store {
            let expert_store = ModelBundleExpertStore::try_from(expert_store)?;
            manifest = manifest.with_expert_store(expert_store);
        }
        Ok(manifest)
    }
}

/// Errors encountered while packing or reading a runnable model bundle.
#[derive(Debug)]
pub enum ModelBundleError {
    InvalidMagic(String),
    InvalidTensorDims { tensor: String },
    NonFiniteTensorValue { tensor: String },
    MissingTensor(String),
    OutputAlreadyExists(PathBuf),
    SizeOverflow,
    Gguf(GgufError),
    Bundle(BundleError),
    Tokenizer(TokenizerError),
    Quant(QuantError),
    Cptc(CptcError),
    BoundedIo(BoundedIoError),
    Json(serde_json::Error),
    Io(std::io::Error),
}

impl From<QuantError> for ModelBundleError {
    fn from(value: QuantError) -> Self {
        Self::Quant(value)
    }
}

impl From<GgufError> for ModelBundleError {
    fn from(value: GgufError) -> Self {
        Self::Gguf(value)
    }
}

impl From<BundleError> for ModelBundleError {
    fn from(value: BundleError) -> Self {
        Self::Bundle(value)
    }
}

impl From<TokenizerError> for ModelBundleError {
    fn from(value: TokenizerError) -> Self {
        Self::Tokenizer(value)
    }
}

impl From<CptcError> for ModelBundleError {
    fn from(value: CptcError) -> Self {
        Self::Cptc(value)
    }
}

impl fmt::Display for ModelBundleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMagic(m) => write!(
                f,
                "invalid model bundle magic `{m}` (expected `{MODEL_BUNDLE_MAGIC}`)"
            ),
            Self::InvalidTensorDims { tensor } => {
                write!(
                    f,
                    "invalid dimensions or storage layout for tensor `{tensor}`"
                )
            }
            Self::NonFiniteTensorValue { tensor } => {
                write!(f, "non-finite f32 value encountered in tensor `{tensor}`")
            }
            Self::MissingTensor(name) => write!(f, "missing tensor `{name}` in model bundle"),
            Self::OutputAlreadyExists(path) => write!(
                f,
                "model bundle output already exists at `{}` (remove it or pack into a new directory)",
                path.display()
            ),
            Self::SizeOverflow => write!(f, "model bundle byte size overflow"),
            Self::Gguf(err) => write!(f, "GGUF error: {err}"),
            Self::Bundle(err) => write!(f, "bundle error: {err}"),
            Self::Tokenizer(err) => write!(f, "tokenizer error: {err}"),
            Self::Quant(err) => write!(f, "source dequantization error: {err}"),
            Self::Cptc(err) => write!(f, "CPTC error: {err}"),
            Self::BoundedIo(err) => write!(f, "bounded I/O error: {err}"),
            Self::Json(err) => write!(f, "JSON error: {err}"),
            Self::Io(err) => write!(f, "I/O error: {err}"),
        }
    }
}

impl std::error::Error for ModelBundleError {}

#[cfg(test)]
mod tests {
    use super::*;
    use fwe_core::config::{
        AttentionSpec, ConfigError, LayerKind, LinearAttentionSpec, MtpSpec, RopeSpec,
    };

    #[test]
    fn tensor_offsets_must_be_bundle_aligned() -> Result<(), ModelBundleError> {
        let tensor = |offset| {
            ModelBundleTensor::new(
                "t",
                ModelTensorStorage::F32,
                vec![4],
                DEFAULT_WEIGHTS_BLOB,
                offset,
                16,
            )
        };
        tensor(0)?;
        tensor(MODEL_BUNDLE_ALIGNMENT)?;
        assert!(matches!(
            tensor(4096),
            Err(ModelBundleError::Bundle(BundleError::MisalignedOffset {
                offset: 4096,
                ..
            }))
        ));
        Ok(())
    }

    fn mini_config() -> Result<ModelConfig, ConfigError> {
        let attention = AttentionSpec::new(4, 2, 64, true)?;
        let linear = LinearAttentionSpec::new(4, 2, 32, 4, 32)?;
        let rope = RopeSpec::new(1_000_000.0, 16, 64, true, [3, 3, 2])?;
        ModelConfig::new(
            256,
            512,
            1024,
            2048,
            1e-6,
            false,
            2,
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
        )
    }

    fn manifest() -> Result<ModelBundleManifest, ModelBundleError> {
        let tensor = ModelBundleTensor::new(
            "t",
            ModelTensorStorage::F32,
            vec![4],
            DEFAULT_WEIGHTS_BLOB,
            0,
            16,
        )?;
        let config =
            mini_config().map_err(|err| ModelBundleError::Bundle(BundleError::Config(err)))?;
        ModelBundleManifest::new("model", config, "tokenizer.json", vec![tensor])
    }

    #[test]
    fn the_expert_store_entry_round_trips_through_the_manifest_json()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("model_bundle.json");

        // Without an entry: written and read back unchanged, and no field in the JSON.
        let bare = manifest()?;
        assert_eq!(bare.expert_store(), None);
        bare.write_json(&path)?;
        let json = std::fs::read_to_string(&path)?;
        assert!(!json.contains("expert_store"), "{json}");
        assert_eq!(ModelBundleManifest::read_json(&path)?, bare);

        // With an entry: the store file and its snapshot survive the round trip.
        let with = bare.clone().with_expert_store(ModelBundleExpertStore::new(
            "experts.k3xs",
            Some("bank.k3sn".into()),
        )?);
        assert_eq!(
            with.expert_store().map(ModelBundleExpertStore::store_file),
            Some("experts.k3xs")
        );
        assert_eq!(
            with.expert_store()
                .and_then(ModelBundleExpertStore::snapshot_file),
            Some("bank.k3sn")
        );
        with.write_json(&path)?;
        assert!(std::fs::read_to_string(&path)?.contains("expert_store"));
        assert_eq!(ModelBundleManifest::read_json(&path)?, with);
        Ok(())
    }

    #[test]
    fn the_expert_store_entry_refuses_paths_outside_the_bundle()
    -> Result<(), Box<dyn std::error::Error>> {
        assert!(matches!(
            ModelBundleExpertStore::new("../outside.k3xs", None),
            Err(ModelBundleError::Bundle(BundleError::InvalidBlobPath(_)))
        ));
        assert!(matches!(
            ModelBundleExpertStore::new("/abs.k3xs", None),
            Err(ModelBundleError::Bundle(BundleError::InvalidBlobPath(_)))
        ));
        assert!(matches!(
            ModelBundleExpertStore::new("store.k3xs", Some("../outside.k3sn".into())),
            Err(ModelBundleError::Bundle(BundleError::InvalidBlobPath(_)))
        ));
        // A manifest read from JSON with such a path is refused too.
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("model_bundle.json");
        manifest()?.write_json(&path)?;
        let mut dto: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path)?)?;
        dto["expert_store"] = serde_json::json!({ "store_file": "../outside.k3xs" });
        std::fs::write(&path, serde_json::to_vec(&dto)?)?;
        assert!(matches!(
            ModelBundleManifest::read_json(&path),
            Err(ModelBundleError::Bundle(BundleError::InvalidBlobPath(_)))
        ));
        Ok(())
    }
}
