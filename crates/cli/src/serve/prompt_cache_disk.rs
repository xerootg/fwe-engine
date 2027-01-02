//! Disk tier of the prompt cache: one file per parked conversation, spilled to and restored
//! from a locked cache directory without holding the conversation's state in RAM.
//!
//! The tier parks entries the RAM cache cannot (or should not) keep: entries evicted from a
//! bounded RAM cache spill here instead of dropping, oversized or RAM-disabled entries write
//! straight here (large states streamed from the live engine slot with no full-state copy),
//! and a lookup that no RAM entry wins claims a disk file and streams its state back into the
//! slot. Files are written staged (`.tmp`), synced, page-cache-dropped, and atomically
//! renamed; the directory lock keeps exactly one server process using a directory, and a
//! startup `index()` deletes every file it cannot fully validate against the cache key.

use std::collections::VecDeque;
use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;

use fwe_formats::disk_cache_os::{DirLock, FsSpace, fs_space, release_file_page_cache};

use super::vision::{
    ImageSpan, image_spans_compatible_up_to, prefix_matches_with_spans, validate_image_spans,
};

/// `FWED` v2: magic of a disk prompt-cache file.
const MAGIC: [u8; 4] = *b"FWED";
/// Trailing magic proving the blobs were written whole.
const END_MAGIC: [u8; 4] = *b"PEND";
const VERSION: u32 = 2;
/// Header-field bounds rejecting a bad file before any large allocation or read.
const MAX_KEY_BYTES: usize = 65_536;
const MAX_TOKENS: u64 = 1 << 30;
const MAX_CHECKPOINTS: usize = 65_536;
const MAX_IMAGE_SPANS: usize = 65_536;
/// On-disk byte size of one image-span record (`start: u64, len: u64, digest: [u8; 32]`).
const IMAGE_SPAN_WIRE_BYTES: u64 = 8 + 8 + 32;
/// Hash digest length of the header and of every blob (`blake3`).
const DIGEST_LEN: u64 = 32;
/// Write buffering for the multi-hundred-MiB state blobs.
const WRITE_BUF_BYTES: usize = 1 << 20;
/// Upper bound on on-disk sequence numbers accepted at startup (`2^62`), reserving at
/// least `2^62 - 1` runtime allocations below [`MAX_ENTRY_SEQ`] after every restart.
const MAX_INDEXED_SEQ: u64 = 1_u64 << 62;
/// Upper bound on runtime-allocated sequence numbers (`2^63 - 1`), refusing further
/// allocations once reached rather than wrapping or colliding filenames.
const MAX_ENTRY_SEQ: u64 = (1_u64 << 63) - 1;

/// Configuration of the disk tier: the locked directory, its byte cap, the filesystem
/// free-space floor, the background writer's queue depth, the state size streamed direct
/// from the slot, and the model-compatibility key.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct DiskCacheSettings {
    pub(super) dir: PathBuf,
    /// Byte cap over the indexed entries (`0` = uncapped).
    pub(super) limit_bytes: u64,
    /// Percentage of filesystem capacity kept free (`0.0..=100.0`).
    pub(super) min_free_pct: f64,
    /// Entries the background writer may queue (`0` = write on the calling thread).
    pub(super) queue_max: usize,
    /// States of this size or more stream direct from the engine slot (`0` = all).
    pub(super) stream_min_bytes: u64,
}

/// A [`DiskCacheSettings`] plus the model-compatibility key every file must carry.
#[derive(Debug, Clone)]
pub(super) struct DiskCacheConfig {
    pub(super) settings: DiskCacheSettings,
    pub(super) key: String,
}

/// One serialized checkpoint blob: its token count and the compact engine-checkpoint bytes.
#[derive(Debug, Clone)]
pub(super) struct DiskCheckpointBlob {
    pub(super) token_count: usize,
    pub(super) bytes: Box<[u8]>,
}

/// A parked conversation fully serialized for the disk tier: its tokens, image spans, engine-state
/// stream, and checkpoints' compact streams. Every byte is already in memory, so the background
/// writer needs no engine access.
#[derive(Debug, Clone)]
pub(super) struct DiskSpillPayload {
    pub(super) tokens: Box<[u32]>,
    pub(super) image_spans: Box<[ImageSpan]>,
    pub(super) state_bytes: Box<[u8]>,
    pub(super) checkpoints: Box<[DiskCheckpointBlob]>,
}

/// Index metadata of one disk entry, rebuilt from the file's verified header.
#[derive(Debug, Clone)]
struct DiskEntryMeta {
    seq: u64,
    tokens: Box<[u32]>,
    image_spans: Box<[ImageSpan]>,
    /// Strictly ascending checkpoint token counts.
    checkpoint_lengths: Box<[usize]>,
    size_bytes: u64,
    path: PathBuf,
}

impl DiskEntryMeta {
    /// The longest strict-prefix match of `(prompt, prompt_spans)` against this entry when the
    /// restoring slot retains at most `max_checkpoints` newest checkpoints: the whole entry when
    /// the prompt continues it (leaving at least one prompt token to evaluate), otherwise the
    /// largest matching checkpoint among the `max_checkpoints` newest serialized checkpoints.
    fn reusable_for_prompt(
        &self,
        prompt: &[u32],
        prompt_spans: &[ImageSpan],
        max_checkpoints: usize,
    ) -> usize {
        if self.tokens.len() < prompt.len()
            && prefix_matches_with_spans(&self.tokens, &self.image_spans, prompt, prompt_spans)
        {
            self.tokens.len()
        } else {
            let keep_from = self
                .checkpoint_lengths
                .len()
                .saturating_sub(max_checkpoints);
            self.checkpoint_lengths[keep_from..]
                .iter()
                .rev()
                .find(|&&k| {
                    k < prompt.len()
                        && prompt.starts_with(&self.tokens[..k])
                        && image_spans_compatible_up_to(&self.image_spans, prompt_spans, k)
                })
                .copied()
                .unwrap_or(0)
        }
    }
}

/// The lock-guarded index of one disk cache.
#[derive(Debug)]
struct DiskCore {
    /// Oldest first (`seq` ascending).
    entries: VecDeque<DiskEntryMeta>,
    total_bytes: u64,
    /// The next unreserved sequence number; entry sequences start at `1`.
    seq_next: u64,
}

impl Default for DiskCore {
    fn default() -> Self {
        Self {
            entries: VecDeque::new(),
            total_bytes: 0,
            seq_next: 1,
        }
    }
}

impl DiskCore {
    /// Unlinks and forgets every entry the conversation `(tokens, spans)` extends (they are
    /// obsolete strict prefixes of it with matching image spans).
    fn erase_prefixes(&mut self, tokens: &[u32], spans: &[ImageSpan]) {
        let mut removed: Vec<PathBuf> = Vec::new();
        self.entries.retain(|entry| {
            if prefix_matches_with_spans(&entry.tokens, &entry.image_spans, tokens, spans) {
                removed.push(entry.path.clone());
                self.total_bytes = self.total_bytes.saturating_sub(entry.size_bytes);
                false
            } else {
                true
            }
        });
        for path in removed {
            let _ = fs::remove_file(path);
        }
    }
}

/// Deletes the oldest entry's file and forgets it.
fn evict_oldest(core: &mut DiskCore) {
    let Some(meta) = core.entries.pop_front() else {
        return;
    };
    core.total_bytes = core.total_bytes.saturating_sub(meta.size_bytes);
    eprintln!(
        "prompt cache disk: deleting {} ({} tokens)",
        meta.path.display(),
        meta.tokens.len()
    );
    let _ = fs::remove_file(meta.path);
}

/// The free-space source, injectable so eviction edge cases test deterministically.
type SpaceProbe = Arc<dyn Fn(&Path) -> io::Result<FsSpace> + Send + Sync>;

/// Everything the write path needs, shared with the background writer thread.
struct DiskShared {
    dir: PathBuf,
    key: String,
    limit_bytes: u64,
    min_free_pct: f64,
    space: SpaceProbe,
    core: Mutex<DiskCore>,
}

impl DiskShared {
    /// Frees capacity and filesystem space for an entry of `size_new` bytes: refuses an
    /// entry larger than the byte cap without evicting anything, otherwise evicts the
    /// oldest entries until the new entry fits the cap, then — once — until the free-space
    /// floor holds. Returns `false` when there is still no room.
    fn make_room(&self, size_new: u64) -> bool {
        self.make_room_older_than(size_new, u64::MAX)
    }

    /// [`Self::make_room`] for a newest-first reserved-sequence write: `seq_bound` is the
    /// sequence the incoming entry will carry, so indexed entries at or above it are
    /// NEWER than the incoming entry and must never be evicted — when they plus the new
    /// entry would not fit the byte cap, the write is refused outright instead of
    /// evicting them. `seq_bound == u64::MAX` (an ordinary oldest-first write) preserves
    /// [`Self::make_room`]'s behavior exactly.
    fn make_room_older_than(&self, size_new: u64, seq_bound: u64) -> bool {
        if self.limit_bytes > 0 {
            if size_new > self.limit_bytes {
                eprintln!(
                    "prompt cache disk: entry of {size_new} bytes is larger than the cap, not written"
                );
                return false;
            }
            let mut core = lock_core(self);
            if seq_bound < u64::MAX {
                let kept_newer_bytes: u64 = core
                    .entries
                    .iter()
                    .filter(|entry| entry.seq >= seq_bound)
                    .map(|entry| entry.size_bytes)
                    .fold(0, u64::saturating_add);
                if kept_newer_bytes.saturating_add(size_new) > self.limit_bytes {
                    eprintln!(
                        "prompt cache disk: keeping {kept_newer_bytes} newer bytes, an entry of {size_new} bytes does not fit the cap, not written"
                    );
                    return false;
                }
            }
            while core
                .entries
                .front()
                .is_some_and(|entry| entry.seq < seq_bound)
                && core.total_bytes.saturating_add(size_new) > self.limit_bytes
            {
                evict_oldest(&mut core);
            }
        }
        let Ok(space) = (self.space)(&self.dir) else {
            eprintln!(
                "prompt cache disk: cannot get free space of `{}`, skipping the floor check",
                self.dir.display()
            );
            return true;
        };
        let floor = space.capacity_bytes as f64 * (self.min_free_pct / 100.0);
        if space.available_bytes as f64 >= (size_new as f64 + floor) {
            return true;
        }
        // Free what the index sizes say is needed, once: some file systems show freed
        // space late.
        let need = size_new as f64 + floor - space.available_bytes as f64;
        {
            let mut core = lock_core(self);
            let mut freed = 0.0_f64;
            while core
                .entries
                .front()
                .is_some_and(|entry| entry.seq < seq_bound)
                && freed < need
            {
                freed += core.entries.front().map_or(0.0, |e| e.size_bytes as f64);
                evict_oldest(&mut core);
            }
        }
        let Ok(space) = (self.space)(&self.dir) else {
            eprintln!(
                "prompt cache disk: cannot re-check free space of `{}`, entry dropped",
                self.dir.display()
            );
            return false;
        };
        if (space.available_bytes as f64) < (size_new as f64 + floor) {
            eprintln!(
                "prompt cache disk: not enough free space for {size_new} bytes (free {}, min free {:.0}%), entry dropped",
                space.available_bytes, self.min_free_pct
            );
            return false;
        }
        true
    }

    /// Allocates the next sequence number (`None` once [`MAX_ENTRY_SEQ`] is passed, refusing
    /// reuse rather than wrapping or colliding filenames).
    fn next_seq(&self) -> Option<u64> {
        let mut core = lock_core(self);
        if core.seq_next > MAX_ENTRY_SEQ {
            return None;
        }
        let seq = core.seq_next;
        core.seq_next = seq + 1;
        Some(seq)
    }

    /// Writes one serialized entry file and returns its index metadata without inserting it
    /// yet (so the background writer can check whether `erase_prefixes` superseded the
    /// entry while it was writing). A failed write only logs and returns `None`.
    fn stage_and_publish(&self, payload: &DiskSpillPayload) -> Option<DiskEntryMeta> {
        {
            let core = lock_core(self);
            if core.entries.iter().any(|entry| {
                prefix_matches_with_spans(
                    &payload.tokens,
                    &payload.image_spans,
                    &entry.tokens,
                    &entry.image_spans,
                )
            }) {
                return None;
            }
        }
        let checkpoints: Vec<(usize, u64)> = payload
            .checkpoints
            .iter()
            .map(|ckpt| (ckpt.token_count, ckpt.bytes.len() as u64))
            .collect();
        let state_size = payload.state_bytes.len() as u64;
        let Some(expected) = expected_file_size(
            &self.key,
            &payload.tokens,
            &payload.image_spans,
            state_size,
            &checkpoints,
        ) else {
            eprintln!("prompt cache disk: entry exceeds the file-format bounds, dropped");
            return None;
        };
        if !self.make_room(expected) {
            return None;
        }
        let Some(seq) = self.next_seq() else {
            eprintln!("prompt cache disk: sequence space exhausted, entry dropped");
            return None;
        };
        self.stage_entry(payload, state_size, &checkpoints, seq)
    }

    /// Writes one serialized entry file at the given sequence number and returns its
    /// index metadata without inserting it yet (so the caller decides when the entry
    /// joins the index). A failed write only logs and returns `None`.
    fn stage_entry(
        &self,
        payload: &DiskSpillPayload,
        state_size: u64,
        checkpoints: &[(usize, u64)],
        seq: u64,
    ) -> Option<DiskEntryMeta> {
        let mut writer = match EntryFileWriter::create(
            &self.dir,
            seq,
            &self.key,
            &payload.tokens,
            &payload.image_spans,
            state_size,
            checkpoints,
        ) {
            Ok(writer) => writer,
            Err(err) => {
                eprintln!("prompt cache disk: write failed: {err}, entry dropped");
                return None;
            }
        };
        let written = (|| -> Result<(), String> {
            writer.write_blob(&payload.state_bytes)?;
            for ckpt in &payload.checkpoints {
                writer.write_blob(&ckpt.bytes)?;
            }
            writer.finish_body()
        })();
        if let Err(err) = written {
            eprintln!("prompt cache disk: write failed: {err}, entry dropped");
            return None;
        }
        match writer.publish() {
            Ok(meta) => Some(meta),
            Err(err) => {
                eprintln!("prompt cache disk: write failed: {err}, entry dropped");
                None
            }
        }
    }

    /// Allocates up to `count` ascending sequence numbers, stopping cleanly at the
    /// allocation ceiling rather than overflowing. The caller writes the newest entries
    /// at the highest allocated sequences first.
    fn reserve_seqs(&self, count: usize) -> Vec<u64> {
        let mut core = lock_core(self);
        let mut out = Vec::new();
        for _ in 0..count {
            if core.seq_next > MAX_ENTRY_SEQ {
                break;
            }
            let seq = core.seq_next;
            core.seq_next = seq + 1;
            out.push(seq);
        }
        out
    }

    /// Writes one serialized entry file and indexes it synchronously.
    fn write_file(&self, payload: &DiskSpillPayload) -> bool {
        let Some(meta) = self.stage_and_publish(payload) else {
            return false;
        };
        self.insert_entry(meta);
        true
    }

    /// Indexes a published entry, erasing the strict prefixes it supersedes.
    fn insert_entry(&self, meta: DiskEntryMeta) {
        let mut core = lock_core(self);
        core.erase_prefixes(&meta.tokens, &meta.image_spans);
        let pos = core.entries.partition_point(|entry| entry.seq < meta.seq);
        core.total_bytes = core.total_bytes.saturating_add(meta.size_bytes);
        core.entries.insert(pos, meta);
    }

    /// Removes and unlinks entry `seq` if it is still in the index (used when an in-flight
    /// background write was canceled by [`PromptCacheDisk::erase_prefixes`]).
    fn remove_seq(&self, seq: u64) {
        let mut core = lock_core(self);
        let Some(pos) = core.entries.iter().position(|entry| entry.seq == seq) else {
            return;
        };
        if let Some(meta) = core.entries.remove(pos) {
            core.total_bytes = core.total_bytes.saturating_sub(meta.size_bytes);
            drop(core);
            let _ = fs::remove_file(meta.path);
        }
    }

    /// Validates and indexes every entry file on startup: leftover staged files are
    /// deleted, files that do not fully verify against the cache key are deleted, the rest
    /// are indexed oldest-first and trimmed down to the byte cap. Returns the entry count.
    fn index_dir(&self) -> Result<usize, String> {
        let mut found: Vec<DiskEntryMeta> = Vec::new();
        let read_dir = fs::read_dir(&self.dir).map_err(|err| {
            format!(
                "prompt cache disk: cannot read `{}`: {err}",
                self.dir.display()
            )
        })?;
        let mut n_bad = 0usize;
        for entry in read_dir {
            let Ok(entry) = entry else { continue };
            if !entry.file_type().is_ok_and(|t| t.is_file()) {
                continue;
            }
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
                continue;
            };
            if parse_entry_name(name, ".tmp").is_some() {
                // A write that did not finish.
                let _ = fs::remove_file(&path);
                continue;
            }
            let Some(seq) = parse_entry_name(name, ".bin") else {
                continue;
            };
            let Ok(file_len) = entry.metadata().map(|meta| meta.len()) else {
                continue;
            };
            let Ok(mut file) = File::open(&path) else {
                continue;
            };
            match read_header(&mut file, &self.key, file_len) {
                Ok(header) => found.push(DiskEntryMeta {
                    seq,
                    tokens: header.tokens,
                    image_spans: header.image_spans,
                    checkpoint_lengths: header.checkpoint_lengths,
                    size_bytes: file_len,
                    path,
                }),
                Err(()) => {
                    eprintln!(
                        "prompt cache disk: deleting {} (other model, bad format or truncated)",
                        path.display()
                    );
                    let _ = fs::remove_file(&path);
                    n_bad += 1;
                }
            }
        }
        found.sort_by_key(|meta| meta.seq);
        let mut core = lock_core(self);
        for meta in found {
            if meta.seq > MAX_INDEXED_SEQ {
                eprintln!(
                    "prompt cache disk: deleting {} (sequence above startup ceiling)",
                    meta.path.display()
                );
                let _ = fs::remove_file(&meta.path);
                n_bad += 1;
                continue;
            }
            core.seq_next = core.seq_next.max(meta.seq + 1);
            core.total_bytes = core.total_bytes.saturating_add(meta.size_bytes);
            core.entries.push_back(meta);
        }
        while self.limit_bytes > 0
            && core.total_bytes > self.limit_bytes
            && !core.entries.is_empty()
        {
            evict_oldest(&mut core);
        }
        if n_bad > 0 {
            eprintln!("prompt cache disk: deleted {n_bad} bad files");
        }
        Ok(core.entries.len())
    }
}

fn lock_core(shared: &DiskShared) -> MutexGuard<'_, DiskCore> {
    shared
        .core
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Parses `pc-<16 lowercase hex>.<ext>` into its sequence number; `None` (including sequence
/// `0`) for any other name, which the index never touches.
fn parse_entry_name(name: &str, ext: &str) -> Option<u64> {
    let bytes = name.as_bytes();
    if bytes.len() != 3 + 16 + ext.len() || !bytes.starts_with(b"pc-") || !name.ends_with(ext) {
        return None;
    }
    let mut seq: u64 = 0;
    for byte in &bytes[3..19] {
        let digit = match byte {
            b'0'..=b'9' => u64::from(byte - b'0'),
            b'a'..=b'f' => u64::from(byte - b'a') + 10,
            _ => return None,
        };
        seq = (seq << 4) | digit;
    }
    (seq != 0).then_some(seq)
}

fn entry_name(dir: &Path, seq: u64, ext: &str) -> PathBuf {
    dir.join(format!("pc-{seq:016x}{ext}"))
}

/// Shared `FWED` v2 byte-layout sum for a validated checkpoint and image-span table: header
/// fields, header digest, state blob + digest, each checkpoint blob + digest, and `PEND`.
fn fwed_layout_size(
    key_len: usize,
    n_tokens: u64,
    state_size: u64,
    checkpoint_sizes: impl IntoIterator<Item = u64>,
    n_ckpts: usize,
    n_image_spans: usize,
) -> Option<u64> {
    if key_len > MAX_KEY_BYTES
        || n_tokens == 0
        || n_tokens > MAX_TOKENS
        || n_ckpts > MAX_CHECKPOINTS
        || n_image_spans > MAX_IMAGE_SPANS
        || state_size == 0
    {
        return None;
    }
    let header_body = (4_u64 + 4 + 4)
        .checked_add(u64::try_from(key_len).ok()?)?
        .checked_add(8 + 8 + 4 + 4)?
        .checked_add(u64::try_from(n_ckpts).ok()?.checked_mul(16)?)?
        .checked_add(
            u64::try_from(n_image_spans)
                .ok()?
                .checked_mul(IMAGE_SPAN_WIRE_BYTES)?,
        )?
        .checked_add(n_tokens.checked_mul(4)?)?;
    let mut size = header_body
        .checked_add(DIGEST_LEN)?
        .checked_add(state_size)?
        .checked_add(DIGEST_LEN)?;
    for ckpt_size in checkpoint_sizes {
        if ckpt_size == 0 {
            return None;
        }
        size = size.checked_add(ckpt_size)?.checked_add(DIGEST_LEN)?;
    }
    size.checked_add(4)
}

/// The file size a header with these fields asks for: the header bytes (through the header
/// hash) plus each blob and its digest plus the trailing magic, in checked arithmetic.
/// `None` when the fields exceed the format's bounds.
fn expected_file_size(
    key: &str,
    tokens: &[u32],
    image_spans: &[ImageSpan],
    state_size: u64,
    checkpoints: &[(usize, u64)],
) -> Option<u64> {
    let mut prev_count = 0usize;
    for &(count, size) in checkpoints {
        if count == 0 || count > tokens.len() || count <= prev_count || size == 0 {
            return None;
        }
        prev_count = count;
    }
    if validate_image_spans(image_spans, tokens.len()).is_err() {
        return None;
    }
    fwed_layout_size(
        key.len(),
        u64::try_from(tokens.len()).ok()?,
        state_size,
        checkpoints.iter().map(|&(_, size)| size),
        checkpoints.len(),
        image_spans.len(),
    )
}

/// A verified file header: everything the index and the restore need, derived from the file
/// itself and its exact size.
struct VerifiedHeader {
    tokens: Box<[u32]>,
    image_spans: Box<[ImageSpan]>,
    checkpoint_lengths: Box<[usize]>,
    checkpoint_sizes: Box<[u64]>,
    state_size: u64,
}

/// Reads and fully validates the header of `file` (whose length is `file_len`): magic,
/// version, cache key, field bounds, exact file size, image-span table, token array, and
/// header hash. The exact-size check bounds every read before any of them runs.
fn read_header(file: &mut File, key: &str, file_len: u64) -> Result<VerifiedHeader, ()> {
    let mut hasher = blake3::Hasher::new();
    let mut read_hashed = |buf: &mut [u8]| -> Result<(), ()> {
        file.read_exact(buf).map_err(|_| ())?;
        hasher.update(buf);
        Ok(())
    };
    let mut magic = [0_u8; 4];
    read_hashed(&mut magic)?;
    if magic != MAGIC {
        return Err(());
    }
    let mut version = [0_u8; 4];
    read_hashed(&mut version)?;
    if u32::from_le_bytes(version) != VERSION {
        return Err(());
    }
    let mut key_len_buf = [0_u8; 4];
    read_hashed(&mut key_len_buf)?;
    let key_len = u32::from_le_bytes(key_len_buf) as usize;
    if key_len > MAX_KEY_BYTES {
        return Err(());
    }
    let mut key_buf = vec![0_u8; key_len];
    read_hashed(&mut key_buf)?;
    if key_buf != key.as_bytes() {
        return Err(());
    }
    let mut counts = [0_u8; 8];
    read_hashed(&mut counts)?;
    let n_tokens = u64::from_le_bytes(counts);
    let mut state_buf = [0_u8; 8];
    read_hashed(&mut state_buf)?;
    let state_size = u64::from_le_bytes(state_buf);
    let mut n_ckpts_buf = [0_u8; 4];
    read_hashed(&mut n_ckpts_buf)?;
    let n_ckpts = u32::from_le_bytes(n_ckpts_buf) as usize;
    let mut n_spans_buf = [0_u8; 4];
    read_hashed(&mut n_spans_buf)?;
    let n_image_spans = u32::from_le_bytes(n_spans_buf) as usize;
    if n_tokens == 0
        || n_tokens > MAX_TOKENS
        || state_size == 0
        || n_ckpts > MAX_CHECKPOINTS
        || n_image_spans > MAX_IMAGE_SPANS
    {
        return Err(());
    }
    let min_possible_len = fwed_layout_size(
        key_len,
        n_tokens,
        state_size,
        std::iter::repeat_n(1_u64, n_ckpts),
        n_ckpts,
        n_image_spans,
    )
    .ok_or(())?;
    if file_len < min_possible_len {
        return Err(());
    }
    let mut checkpoint_lengths = Vec::with_capacity(n_ckpts);
    let mut checkpoint_sizes = Vec::with_capacity(n_ckpts);
    let mut prev_count = 0_u64;
    for _ in 0..n_ckpts {
        let mut count_buf = [0_u8; 8];
        read_hashed(&mut count_buf)?;
        let token_count = u64::from_le_bytes(count_buf);
        let mut size_buf = [0_u8; 8];
        read_hashed(&mut size_buf)?;
        let ckpt_size = u64::from_le_bytes(size_buf);
        if token_count == 0 || token_count > n_tokens || token_count <= prev_count || ckpt_size == 0
        {
            return Err(());
        }
        prev_count = token_count;
        checkpoint_lengths.push(usize::try_from(token_count).map_err(|_| ())?);
        checkpoint_sizes.push(ckpt_size);
    }
    let expected_size = fwed_layout_size(
        key_len,
        n_tokens,
        state_size,
        checkpoint_sizes.iter().copied(),
        n_ckpts,
        n_image_spans,
    )
    .ok_or(())?;
    if expected_size != file_len {
        return Err(());
    }
    let mut image_spans = Vec::with_capacity(n_image_spans);
    let mut prev_end = 0_u64;
    for _ in 0..n_image_spans {
        let mut start_buf = [0_u8; 8];
        read_hashed(&mut start_buf)?;
        let start_u64 = u64::from_le_bytes(start_buf);
        let mut len_buf = [0_u8; 8];
        read_hashed(&mut len_buf)?;
        let len_u64 = u64::from_le_bytes(len_buf);
        let mut digest = [0_u8; 32];
        read_hashed(&mut digest)?;
        if len_u64 == 0 {
            return Err(());
        }
        let end_u64 = start_u64.checked_add(len_u64).ok_or(())?;
        if end_u64 > n_tokens || start_u64 < prev_end {
            return Err(());
        }
        prev_end = end_u64;
        image_spans.push(ImageSpan {
            start: usize::try_from(start_u64).map_err(|_| ())?,
            len: usize::try_from(len_u64).map_err(|_| ())?,
            digest,
        });
    }
    let tokens_byte_len = n_tokens.checked_mul(4).ok_or(())?;
    let mut token_bytes = vec![0_u8; tokens_byte_len as usize];
    read_hashed(&mut token_bytes)?;
    let tokens: Vec<u32> = token_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|quartet| u32::from_le_bytes(*quartet))
        .collect();
    // The header hash covers everything read so far; the stored digest itself is not hashed.
    let digest = hasher.finalize();
    let mut stored = [0_u8; DIGEST_LEN as usize];
    file.read_exact(&mut stored).map_err(|_| ())?;
    if stored.as_slice() != digest.as_bytes() {
        return Err(());
    }
    Ok(VerifiedHeader {
        tokens: tokens.into_boxed_slice(),
        image_spans: image_spans.into_boxed_slice(),
        checkpoint_lengths: checkpoint_lengths.into_boxed_slice(),
        checkpoint_sizes: checkpoint_sizes.into_boxed_slice(),
        state_size,
    })
}

/// Incremental writer of one entry file: the blake3-hashed header, then one hashed blob at
/// a time, then the trailing magic. Dropping an unpublished writer removes its staged file.
struct EntryFileWriter {
    inner: BufWriter<File>,
    hasher: blake3::Hasher,
    expected_blobs: VecDeque<u64>,
    current_blob: Option<(u64, u64)>,
    blob_error: Option<String>,
    tmp_path: PathBuf,
    entry: PendingEntry,
    published: bool,
}

/// Everything [`EntryFileWriter`] knows about the entry it is writing, reused for the index
/// metadata once the file is published.
struct PendingEntry {
    dir: PathBuf,
    seq: u64,
    tokens: Box<[u32]>,
    image_spans: Box<[ImageSpan]>,
    checkpoint_lengths: Box<[usize]>,
    expected_size: u64,
}

impl EntryFileWriter {
    /// Opens the staged file and writes the hashed header plus the header hash.
    fn create(
        dir: &Path,
        seq: u64,
        key: &str,
        tokens: &[u32],
        image_spans: &[ImageSpan],
        state_size: u64,
        checkpoints: &[(usize, u64)],
    ) -> Result<Self, String> {
        let expected_size = expected_file_size(key, tokens, image_spans, state_size, checkpoints)
            .ok_or_else(|| "entry exceeds the file-format bounds".to_owned())?;
        let tmp_path = entry_name(dir, seq, ".tmp");
        let mut open_opts = std::fs::OpenOptions::new();
        open_opts.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            open_opts.mode(0o600);
        }
        let file = open_opts
            .open(&tmp_path)
            .map_err(|err| format!("cannot stage `{}`: {err}", tmp_path.display()))?;
        let expected_blobs: VecDeque<u64> = std::iter::once(state_size)
            .chain(checkpoints.iter().map(|&(_, size)| size))
            .collect();
        let mut writer = Self {
            inner: BufWriter::with_capacity(WRITE_BUF_BYTES, file),
            hasher: blake3::Hasher::new(),
            expected_blobs,
            current_blob: None,
            blob_error: None,
            tmp_path,
            entry: PendingEntry {
                dir: dir.to_path_buf(),
                seq,
                tokens: tokens.to_vec().into_boxed_slice(),
                image_spans: image_spans.to_vec().into_boxed_slice(),
                checkpoint_lengths: checkpoints
                    .iter()
                    .map(|&(count, _)| count)
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
                expected_size,
            },
            published: false,
        };
        if let Err(err) = write_header(
            &mut writer,
            key,
            tokens,
            image_spans,
            state_size,
            checkpoints,
        ) {
            writer.abort();
            return Err(err);
        }
        Ok(writer)
    }

    fn write_hashed(&mut self, bytes: &[u8]) -> Result<(), String> {
        self.hasher.update(bytes);
        self.inner
            .write_all(bytes)
            .map_err(|err| format!("entry write failed: {err}"))
    }

    /// Opens the next blob: every byte written through the returned writer is counted
    /// against the header-declared blob size and hashed for [`Self::end_blob`]'s digest.
    fn blob_sink(&mut self) -> HashingTeeWriter<'_> {
        if self.current_blob.is_some() {
            self.blob_error = Some("previous blob was not closed before opening the next".into());
        } else if let Some(expected_len) = self.expected_blobs.pop_front() {
            self.hasher = blake3::Hasher::new();
            self.current_blob = Some((expected_len, 0));
        } else {
            self.blob_error = Some("more blobs opened than declared in the header".into());
        }
        HashingTeeWriter { entry: self }
    }

    /// Writes one whole blob from memory and closes it with its digest.
    fn write_blob(&mut self, bytes: &[u8]) -> Result<(), String> {
        self.blob_sink()
            .write_all(bytes)
            .map_err(|err| err.to_string())?;
        self.end_blob()
    }

    /// Closes the open blob after verifying its exact byte count, appending its 32-byte
    /// digest.
    fn end_blob(&mut self) -> Result<(), String> {
        if let Some(err) = self.blob_error.take() {
            return Err(err);
        }
        let Some((expected, written)) = self.current_blob.take() else {
            return Err("no open blob to close".to_owned());
        };
        if written != expected {
            return Err(format!(
                "blob byte count mismatch: wrote {written} bytes, header declared {expected}"
            ));
        }
        let digest = self.hasher.finalize();
        self.inner
            .write_all(digest.as_bytes())
            .map_err(|err| format!("blob digest write failed: {err}"))
    }

    /// Writes the trailing magic, flushes, and syncs the staged file to the device so the
    /// rename cannot become visible before its data.
    fn finish_body(&mut self) -> Result<(), String> {
        if let Some(err) = self.blob_error.take() {
            return Err(err);
        }
        if self.current_blob.is_some() {
            return Err("entry finished with an open blob".to_owned());
        }
        if !self.expected_blobs.is_empty() {
            return Err(format!(
                "entry finished with {} declared blob(s) unwritten",
                self.expected_blobs.len()
            ));
        }
        self.inner
            .write_all(&END_MAGIC)
            .map_err(|err| format!("entry end write failed: {err}"))?;
        self.inner
            .flush()
            .map_err(|err| format!("entry flush failed: {err}"))?;
        self.inner
            .get_ref()
            .sync_all()
            .map_err(|err| format!("entry sync failed: {err}"))
    }

    /// Releases the staged file's page cache, renames it to its final name, and checks the
    /// published size against what the header asked for. Returns the entry's index metadata.
    fn publish(mut self) -> Result<DiskEntryMeta, String> {
        if self.blob_error.is_some()
            || self.current_blob.is_some()
            || !self.expected_blobs.is_empty()
        {
            return Err("entry published with incomplete blobs".to_owned());
        }
        release_file_page_cache(self.inner.get_ref());
        let path = entry_name(&self.entry.dir, self.entry.seq, ".bin");
        fs::rename(&self.tmp_path, &path)
            .map_err(|err| format!("cannot publish `{}`: {err}", path.display()))?;
        sync_parent_dir(&self.entry.dir);
        let size = fs::metadata(&path)
            .map(|meta| meta.len())
            .map_err(|err| format!("cannot size `{}`: {err}", path.display()))?;
        if size != self.entry.expected_size {
            let _ = fs::remove_file(&path);
            return Err(format!(
                "`{}` holds {size} bytes, the header asked for {}",
                path.display(),
                self.entry.expected_size
            ));
        }
        self.published = true;
        Ok(DiskEntryMeta {
            seq: self.entry.seq,
            tokens: std::mem::take(&mut self.entry.tokens),
            image_spans: std::mem::take(&mut self.entry.image_spans),
            checkpoint_lengths: std::mem::take(&mut self.entry.checkpoint_lengths),
            size_bytes: size,
            path,
        })
    }

    fn abort(&mut self) {
        let _ = fs::remove_file(&self.tmp_path);
    }
}

impl Drop for EntryFileWriter {
    fn drop(&mut self) {
        if !self.published {
            let _ = fs::remove_file(&self.tmp_path);
        }
    }
}

/// Best-effort parent-directory sync so an atomic rename is durable across crashes.
fn sync_parent_dir(dir: &Path) {
    #[cfg(unix)]
    if let Ok(handle) = File::open(dir) {
        let _ = handle.sync_all();
    }
    #[cfg(not(unix))]
    let _ = dir;
}

/// Writes the hashed header (magic, version, key, counts, checkpoint table, image spans,
/// tokens) and the header hash digest that closes it.
fn write_header(
    writer: &mut EntryFileWriter,
    key: &str,
    tokens: &[u32],
    image_spans: &[ImageSpan],
    state_size: u64,
    checkpoints: &[(usize, u64)],
) -> Result<(), String> {
    writer.write_hashed(&MAGIC)?;
    writer.write_hashed(&VERSION.to_le_bytes())?;
    let key_len = u32::try_from(key.len()).map_err(|_| "key length overflow")?;
    writer.write_hashed(&key_len.to_le_bytes())?;
    writer.write_hashed(key.as_bytes())?;
    let n_tokens = u64::try_from(tokens.len()).map_err(|_| "token count overflow")?;
    writer.write_hashed(&n_tokens.to_le_bytes())?;
    writer.write_hashed(&state_size.to_le_bytes())?;
    let n_ckpts = u32::try_from(checkpoints.len()).map_err(|_| "checkpoint count overflow")?;
    writer.write_hashed(&n_ckpts.to_le_bytes())?;
    let n_spans = u32::try_from(image_spans.len()).map_err(|_| "image span count overflow")?;
    writer.write_hashed(&n_spans.to_le_bytes())?;
    for &(token_count, ckpt_size) in checkpoints {
        writer.write_hashed(
            &u64::try_from(token_count)
                .map_err(|_| "checkpoint token count overflow")?
                .to_le_bytes(),
        )?;
        writer.write_hashed(&ckpt_size.to_le_bytes())?;
    }
    for span in image_spans {
        writer.write_hashed(
            &u64::try_from(span.start)
                .map_err(|_| "image span start overflow")?
                .to_le_bytes(),
        )?;
        writer.write_hashed(
            &u64::try_from(span.len)
                .map_err(|_| "image span len overflow")?
                .to_le_bytes(),
        )?;
        writer.write_hashed(&span.digest)?;
    }
    for token in tokens {
        writer.write_hashed(&token.to_le_bytes())?;
    }
    let digest = writer.hasher.finalize();
    writer
        .inner
        .write_all(digest.as_bytes())
        .map_err(|err| format!("header digest write failed: {err}"))
}

/// The hashing writer a streamed blob flows through: every byte is hashed for the blob's
/// digest while it is written out to the staged file.
pub(super) struct HashingTeeWriter<'a> {
    entry: &'a mut EntryFileWriter,
}

impl Write for HashingTeeWriter<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if let Some(err) = self.entry.blob_error.as_ref() {
            return Err(io::Error::other(err.clone()));
        }
        let Some((expected, written)) = self.entry.current_blob.as_mut() else {
            return Err(io::Error::other("blob writer is not open"));
        };
        let next_written = written
            .checked_add(buf.len() as u64)
            .filter(|&total| total <= *expected)
            .ok_or_else(|| {
                io::Error::other(format!(
                    "blob write exceeds header-declared {expected} bytes"
                ))
            })?;
        self.entry.write_hashed(buf).map_err(io::Error::other)?;
        if let Some((_, written_ref)) = self.entry.current_blob.as_mut() {
            *written_ref = next_written;
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// A hashing wrapper proving a restore consumed exactly the bytes the header described.
struct HashingReader<R> {
    hasher: blake3::Hasher,
    inner: R,
}

impl<R: Read> Read for HashingReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.hasher.update(&buf[..n]);
        Ok(n)
    }
}

/// A claimed disk entry: removed from the index (its bytes stop counting immediately, so
/// the writer can neither evict it nor re-index it) and unlinked on disk while its open
/// file stays readable. The header is re-verified from the open file, and the restore
/// streams its blobs without a full-state copy in RAM.
pub(super) struct ClaimedEntry {
    file: File,
    path: PathBuf,
    tokens: Box<[u32]>,
    image_spans: Box<[ImageSpan]>,
    checkpoint_lengths: Box<[usize]>,
    checkpoint_sizes: Box<[u64]>,
    state_size: u64,
}

impl ClaimedEntry {
    /// The claimed conversation's committed tokens.
    pub(super) fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// The claimed conversation's committed image spans.
    pub(super) fn image_spans(&self) -> &[ImageSpan] {
        &self.image_spans
    }

    /// The claimed conversation's checkpoint token counts, strictly ascending.
    pub(super) fn checkpoint_lengths(&self) -> &[usize] {
        &self.checkpoint_lengths
    }

    /// Streams the state blob through `sink` (passing it a bounded hashing reader and
    /// returning the sink's value), then verifies the blob was consumed whole and matches
    /// its stored digest.
    pub(super) fn read_state<S>(
        &mut self,
        sink: &mut dyn FnMut(&mut dyn Read) -> Result<S, String>,
    ) -> Result<S, String> {
        self.read_blob(self.state_size, sink)
    }

    /// Streams checkpoint `idx`'s blob through `sink` with the same verification.
    pub(super) fn read_checkpoint<S>(
        &mut self,
        idx: usize,
        sink: &mut dyn FnMut(&mut dyn Read) -> Result<S, String>,
    ) -> Result<S, String> {
        let size = *self
            .checkpoint_sizes
            .get(idx)
            .ok_or_else(|| format!("checkpoint {idx} out of range"))?;
        self.read_blob(size, sink)
    }

    fn read_blob<S>(
        &mut self,
        size: u64,
        sink: &mut dyn FnMut(&mut dyn Read) -> Result<S, String>,
    ) -> Result<S, String> {
        let mut take = {
            let hashing = HashingReader {
                hasher: blake3::Hasher::new(),
                inner: &mut self.file,
            };
            hashing.take(size)
        };
        let out = sink(&mut take)?;
        if take.limit() != 0 {
            return Err("blob ended before the header's byte count".to_owned());
        }
        let digest = take.get_ref().hasher.finalize();
        drop(take);
        let mut stored = [0_u8; DIGEST_LEN as usize];
        self.file
            .read_exact(&mut stored)
            .map_err(|err| format!("blob digest read failed: {err}"))?;
        if stored.as_slice() != digest.as_bytes() {
            return Err("blob digest mismatch".to_owned());
        }
        Ok(out)
    }

    /// Verifies the trailing end magic and end-of-file, then drops the file's pages from
    /// the page cache.
    pub(super) fn finish(&mut self) -> Result<(), String> {
        let mut magic = [0_u8; 4];
        self.file
            .read_exact(&mut magic)
            .map_err(|err| format!("end magic read failed: {err}"))?;
        if magic != END_MAGIC {
            return Err("trailing magic mismatch".to_owned());
        }
        let mut eof = [0_u8; 1];
        match self.file.read(&mut eof) {
            Ok(0) => {}
            Ok(_) => return Err("trailing bytes after the end magic".to_owned()),
            Err(err) => return Err(format!("end-of-file check failed: {err}")),
        }
        release_file_page_cache(&self.file);
        Ok(())
    }
}

impl Drop for ClaimedEntry {
    fn drop(&mut self) {
        // The path was already unlinked at claim time; a leftover means that unlink
        // failed and this is the retry.
        let _ = fs::remove_file(&self.path);
    }
}

/// Tokens and image spans of the spill payload currently being written to disk.
#[derive(Debug)]
struct InFlightEntry {
    tokens: Box<[u32]>,
    image_spans: Box<[ImageSpan]>,
}

/// The spill queue shared with the background writer thread.
#[derive(Debug, Default)]
struct WriteQueue {
    pending: VecDeque<DiskSpillPayload>,
    in_flight: Option<InFlightEntry>,
    cancel_in_flight: bool,
    stop: bool,
}

struct QueueShared {
    queue: Mutex<WriteQueue>,
    cv: Condvar,
    #[cfg(test)]
    pre_write_delay_ms: std::sync::atomic::AtomicU64,
}

fn lock_queue(queue: &QueueShared) -> MutexGuard<'_, WriteQueue> {
    queue
        .queue
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// The disk tier of the prompt cache. Holding one keeps the directory lock; dropping it
/// stops the background writer and waits for its current write.
pub(super) struct PromptCacheDisk {
    shared: Arc<DiskShared>,
    queue_max: usize,
    stream_min_bytes: u64,
    _lock: DirLock,
    queue: Arc<QueueShared>,
    writer: Option<JoinHandle<()>>,
}

impl PromptCacheDisk {
    /// Opens the disk tier on `config`: takes the directory lock (returning `None`, with a
    /// warning, when another process holds it), then indexes the directory and deletes
    /// every file it cannot fully validate. The writer thread starts only when entries may
    /// queue (`queue_max > 0`).
    pub(super) fn open(config: DiskCacheConfig) -> Result<Option<Self>, String> {
        Self::open_with_space(config, Arc::new(fs_space))
    }

    #[cfg(test)]
    pub(super) fn open_with_space_for_test(
        config: DiskCacheConfig,
        space: SpaceProbe,
    ) -> Result<Option<Self>, String> {
        Self::open_with_space(config, space)
    }

    fn open_with_space(config: DiskCacheConfig, space: SpaceProbe) -> Result<Option<Self>, String> {
        let DiskCacheConfig {
            settings:
                DiskCacheSettings {
                    dir,
                    limit_bytes,
                    min_free_pct,
                    queue_max,
                    stream_min_bytes,
                },
            key,
        } = config;
        let lock = match DirLock::try_acquire(&dir) {
            Ok(Some(lock)) => lock,
            Ok(None) => {
                eprintln!(
                    "prompt cache disk: directory is locked by another process; disabling disk tier"
                );
                return Ok(None);
            }
            Err(err) => {
                return Err(format!(
                    "prompt cache disk: cannot lock `{}`: {err}",
                    dir.display()
                ));
            }
        };
        let shared = Arc::new(DiskShared {
            dir,
            key,
            limit_bytes,
            min_free_pct,
            space,
            core: Mutex::new(DiskCore::default()),
        });
        let n_entries = shared.index_dir()?;
        let queue = Arc::new(QueueShared {
            queue: Mutex::new(WriteQueue::default()),
            cv: Condvar::new(),
            #[cfg(test)]
            pre_write_delay_ms: std::sync::atomic::AtomicU64::new(0),
        });
        let writer = if queue_max > 0 {
            Some(
                std::thread::Builder::new()
                    .name("fwe-prompt-cache-disk".into())
                    .spawn({
                        let shared = Arc::clone(&shared);
                        let queue = Arc::clone(&queue);
                        move || writer_loop(shared, queue)
                    })
                    .map_err(|err| format!("prompt cache disk: writer thread: {err}"))?,
            )
        } else {
            None
        };
        eprintln!(
            "prompt cache disk: dir = {}, cap = {limit_bytes} bytes, min free = {min_free_pct:.0}%, \
             queue = {queue_max}, stream from {stream_min_bytes} bytes, {n_entries} entries indexed",
            shared.dir.display()
        );
        Ok(Some(Self {
            shared,
            queue_max,
            stream_min_bytes,
            _lock: lock,
            queue,
            writer,
        }))
    }

    /// The state size at or above which a disk write streams direct from the engine slot.
    pub(super) fn stream_min_bytes(&self) -> u64 {
        self.stream_min_bytes
    }

    /// Whether any disk entry already starts with `(tokens, spans)` (a new entry would be a
    /// strict prefix of it with matching image spans, so parking it adds nothing).
    pub(super) fn has_prompt(&self, tokens: &[u32], spans: &[ImageSpan]) -> bool {
        let core = lock_core(&self.shared);
        core.entries.iter().any(|entry| {
            prefix_matches_with_spans(tokens, spans, &entry.tokens, &entry.image_spans)
        })
    }

    /// Drops queued, in-flight, and indexed disk entries the conversation `(tokens, spans)`
    /// extends.
    pub(super) fn erase_prefixes(&self, tokens: &[u32], spans: &[ImageSpan]) {
        {
            let mut queue = lock_queue(&self.queue);
            let before = queue.pending.len();
            queue.pending.retain(|payload| {
                !prefix_matches_with_spans(&payload.tokens, &payload.image_spans, tokens, spans)
            });
            if queue.in_flight.as_ref().is_some_and(|in_flight| {
                prefix_matches_with_spans(&in_flight.tokens, &in_flight.image_spans, tokens, spans)
            }) {
                queue.cancel_in_flight = true;
            }
            if queue.pending.len() != before {
                drop(queue);
                self.queue.cv.notify_all();
            }
        }
        lock_core(&self.shared).erase_prefixes(tokens, spans);
    }

    /// The best disk entry for `(prompt, prompt_spans)` that beats the running best
    /// `(best_reusable, best_f_keep)` left by the slot and the RAM tier, under the same selection
    /// rule the RAM cache applies: the entry fits the slot's context, only the `max_checkpoints`
    /// newest serialized checkpoints are usable on restore, at least a quarter of the entry
    /// is kept, and it wins strictly on reusable token count while tying or beating keep
    /// fraction.
    pub(super) fn find_better(
        &self,
        prompt: &[u32],
        prompt_spans: &[ImageSpan],
        slot_n_ctx: usize,
        max_checkpoints: usize,
        best_reusable: usize,
        best_f_keep: f32,
    ) -> Option<u64> {
        let core = lock_core(&self.shared);
        let mut best_reusable = best_reusable;
        let mut best_f_keep = best_f_keep;
        let mut best_seq = None;
        for entry in &core.entries {
            if entry.tokens.len() > slot_n_ctx {
                continue;
            }
            let reusable = entry.reusable_for_prompt(prompt, prompt_spans, max_checkpoints);
            if reusable == 0 {
                continue;
            }
            let f_keep = reusable as f32 / entry.tokens.len() as f32;
            if f_keep < 0.25 {
                continue;
            }
            if f_keep >= best_f_keep && reusable > best_reusable {
                best_reusable = reusable;
                best_f_keep = f_keep;
                best_seq = Some(entry.seq);
            }
        }
        best_seq
    }

    /// Finds and claims the best disk entry for `(prompt, prompt_spans)` that beats
    /// `(best_reusable, best_f_keep)`. If the top candidate's file vanished or fails header
    /// verification on open, `claim` drops it from the index and removes the file, and the loop
    /// advances to the next best disk entry rather than giving up early.
    pub(super) fn claim_better(
        &self,
        prompt: &[u32],
        prompt_spans: &[ImageSpan],
        slot_n_ctx: usize,
        max_checkpoints: usize,
        best_reusable: usize,
        best_f_keep: f32,
    ) -> Option<ClaimedEntry> {
        while let Some(seq) = self.find_better(
            prompt,
            prompt_spans,
            slot_n_ctx,
            max_checkpoints,
            best_reusable,
            best_f_keep,
        ) {
            if let Some(claimed) = self.claim(seq) {
                return Some(claimed);
            }
        }
        None
    }

    /// Claims the entry `seq`: out of the index, unlinked on disk (after the open, so the
    /// data stays alive through the file handle), and returned as a claimed entry whose
    /// file the restore streams from. `None` when the entry is gone or its file no longer
    /// verifies.
    pub(super) fn claim(&self, seq: u64) -> Option<ClaimedEntry> {
        let mut core = lock_core(&self.shared);
        let idx = core.entries.iter().position(|entry| entry.seq == seq)?;
        let meta = core.entries.remove(idx)?;
        core.total_bytes = core.total_bytes.saturating_sub(meta.size_bytes);
        drop(core);
        let mut file = match File::open(&meta.path) {
            Ok(file) => file,
            Err(err) => {
                eprintln!(
                    "prompt cache disk: cannot open `{}`: {err}",
                    meta.path.display()
                );
                let _ = fs::remove_file(&meta.path);
                return None;
            }
        };
        let _ = fs::remove_file(&meta.path);
        let file_len = file.metadata().map(|meta| meta.len()).ok()?;
        match read_header(&mut file, &self.shared.key, file_len) {
            Ok(header) => Some(ClaimedEntry {
                file,
                path: meta.path,
                tokens: header.tokens,
                image_spans: header.image_spans,
                checkpoint_lengths: header.checkpoint_lengths,
                checkpoint_sizes: header.checkpoint_sizes,
                state_size: header.state_size,
            }),
            Err(()) => {
                eprintln!(
                    "prompt cache disk: `{}` no longer verifies, entry dropped",
                    meta.path.display()
                );
                let _ = fs::remove_file(&meta.path);
                None
            }
        }
    }

    /// Begins a synchronous direct write from the calling thread: waits for the background
    /// writer, refuses an entry already on disk or without room, and returns the lease the
    /// caller streams the state and checkpoints through. Dropping an unfinished lease
    /// removes the staged file.
    pub(super) fn begin_stream(
        &self,
        tokens: &[u32],
        image_spans: &[ImageSpan],
        state_size: u64,
        checkpoints: &[(usize, u64)],
    ) -> Result<Option<StreamLease>, String> {
        self.drain();
        {
            let core = lock_core(&self.shared);
            if core.entries.iter().any(|entry| {
                prefix_matches_with_spans(tokens, image_spans, &entry.tokens, &entry.image_spans)
            }) {
                return Ok(None);
            }
        }
        let expected = expected_file_size(
            &self.shared.key,
            tokens,
            image_spans,
            state_size,
            checkpoints,
        )
        .ok_or_else(|| "entry exceeds the file-format bounds".to_owned())?;
        if !self.shared.make_room(expected) {
            return Ok(None);
        }
        let Some(seq) = self.shared.next_seq() else {
            eprintln!("prompt cache disk: sequence space exhausted, entry dropped");
            return Ok(None);
        };
        let writer = EntryFileWriter::create(
            &self.shared.dir,
            seq,
            &self.shared.key,
            tokens,
            image_spans,
            state_size,
            checkpoints,
        )?;
        Ok(Some(StreamLease {
            writer,
            shared: Arc::clone(&self.shared),
        }))
    }

    /// Allocates up to `count` ascending sequence numbers for a shutdown flush, stopping
    /// cleanly at the allocation ceiling. The caller writes the newest entries at the
    /// highest allocated sequences first, so the disk index stays oldest-first by age.
    pub(super) fn reserve_seqs(&self, count: usize) -> Vec<u64> {
        self.shared.reserve_seqs(count)
    }

    /// Writes one fully serialized payload synchronously at the pre-reserved sequence
    /// number `seq`, making room by evicting only entries OLDER than `seq` (entries at or
    /// above it are newer flushes that must survive a tight byte cap or free-space floor).
    /// Refuses an entry already covered by an indexed entry. Returns `false` when the
    /// entry was not written.
    pub(super) fn write_reserved_seq(&self, payload: &DiskSpillPayload, seq: u64) -> bool {
        {
            let core = lock_core(&self.shared);
            if core.entries.iter().any(|entry| {
                prefix_matches_with_spans(
                    &payload.tokens,
                    &payload.image_spans,
                    &entry.tokens,
                    &entry.image_spans,
                )
            }) {
                return false;
            }
        }
        let checkpoints: Vec<(usize, u64)> = payload
            .checkpoints
            .iter()
            .map(|ckpt| (ckpt.token_count, ckpt.bytes.len() as u64))
            .collect();
        let state_size = payload.state_bytes.len() as u64;
        let Some(expected) = expected_file_size(
            &self.shared.key,
            &payload.tokens,
            &payload.image_spans,
            state_size,
            &checkpoints,
        ) else {
            eprintln!("prompt cache disk: entry exceeds the file-format bounds, dropped");
            return false;
        };
        if !self.shared.make_room_older_than(expected, seq) {
            return false;
        }
        let Some(meta) = self
            .shared
            .stage_entry(payload, state_size, &checkpoints, seq)
        else {
            return false;
        };
        self.shared.insert_entry(meta);
        true
    }

    /// Spills a fully serialized payload: queued for the background writer when one runs
    /// (blocking while its queue is full), written synchronously on the calling thread
    /// otherwise.
    pub(super) fn spill(&self, payload: DiskSpillPayload) {
        if self.queue_max == 0 {
            self.drain();
            self.shared.write_file(&payload);
            return;
        }
        let mut queue = lock_queue(&self.queue);
        while !queue.stop && queue.pending.len() >= self.queue_max {
            queue = self
                .queue
                .cv
                .wait(queue)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        if queue.stop {
            return;
        }
        queue.pending.push_back(payload);
        drop(queue);
        self.queue.cv.notify_all();
    }

    /// Waits until every queued and in-flight write is finished and indexed.
    pub(super) fn drain(&self) {
        let mut queue = lock_queue(&self.queue);
        while !(queue.pending.is_empty() && queue.in_flight.is_none()) {
            queue = self
                .queue
                .cv
                .wait(queue)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }

    /// Indexed entry count (test view).
    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        lock_core(&self.shared).entries.len()
    }

    /// Total indexed bytes (test view).
    #[cfg(test)]
    pub(super) fn total_bytes(&self) -> u64 {
        lock_core(&self.shared).total_bytes
    }

    /// The next unreserved sequence number (test view).
    #[cfg(test)]
    pub(super) fn seq_next(&self) -> u64 {
        lock_core(&self.shared).seq_next
    }

    /// Sets `seq_next` directly (test hook for sequence-ceiling exhaustion).
    #[cfg(test)]
    pub(super) fn set_seq_next_for_test(&self, seq: u64) {
        lock_core(&self.shared).seq_next = seq;
    }

    /// Delays each background writer write before it reserves its sequence number, so
    /// tests can deterministically exercise ordering between queued background spills
    /// and reserved shutdown-flush writes.
    #[cfg(test)]
    pub(super) fn set_pre_write_delay_for_test(&self, delay: std::time::Duration) {
        let ms = u64::try_from(delay.as_millis()).unwrap_or(u64::MAX);
        self.queue
            .pre_write_delay_ms
            .store(ms, std::sync::atomic::Ordering::Release);
    }

    /// Overrides the free-space source (test hook for deterministic eviction cases; the
    /// cache must be synchronous, `queue_max == 0`, so no writer thread shares it).
    #[cfg(test)]
    pub(super) fn set_space_probe_for_test(&mut self, probe: SpaceProbe) -> Result<(), String> {
        let shared = Arc::get_mut(&mut self.shared).ok_or_else(|| {
            "the writer thread shares the disk cache; use queue_max = 0".to_owned()
        })?;
        shared.space = probe;
        Ok(())
    }
}

impl Drop for PromptCacheDisk {
    fn drop(&mut self) {
        {
            let mut queue = lock_queue(&self.queue);
            queue.stop = true;
        }
        self.queue.cv.notify_all();
        if let Some(writer) = self.writer.take() {
            let _ = writer.join();
        }
    }
}

/// The streaming write [`PromptCacheDisk::begin_stream`] hands out: the caller runs the
/// engine's state (and each checkpoint) through [`StreamLease::blob_sink`] and closes each
/// blob with [`StreamLease::end_blob`], then publishes with [`StreamLease::finish`].
/// Dropping an unfinished lease removes its staged file (the writer's own drop).
pub(super) struct StreamLease {
    writer: EntryFileWriter,
    shared: Arc<DiskShared>,
}

impl StreamLease {
    /// Opens the next blob and returns the hashing writer its bytes flow through.
    pub(super) fn blob_sink(&mut self) -> HashingTeeWriter<'_> {
        self.writer.blob_sink()
    }

    /// Closes the open blob with its 32-byte digest.
    pub(super) fn end_blob(&mut self) -> Result<(), String> {
        self.writer.end_blob()
    }

    /// Publishes the streamed entry: trailing magic, sync, page-cache release, atomic
    /// rename, and index insertion. On any failure the staged (or renamed) file is removed
    /// and the entry is dropped.
    pub(super) fn finish(self) -> Result<(), String> {
        let Self { mut writer, shared } = self;
        writer.finish_body()?;
        let meta = writer.publish()?;
        shared.insert_entry(meta);
        Ok(())
    }
}

/// Ensures [`PromptCacheDisk::drain`] and [`PromptCacheDisk::spill`] never block forever
/// even if the background writer thread exits abnormally.
struct WriterThreadGuard<'a> {
    queue: &'a QueueShared,
}

impl Drop for WriterThreadGuard<'_> {
    fn drop(&mut self) {
        let mut guard = lock_queue(self.queue);
        guard.in_flight = None;
        guard.cancel_in_flight = false;
        guard.stop = true;
        guard.pending.clear();
        drop(guard);
        self.queue.cv.notify_all();
    }
}

/// Clears `in_flight` on scope exit and wakes waiting [`PromptCacheDisk::drain`] callers.
struct InFlightWriteGuard<'a> {
    queue: &'a QueueShared,
    cleared: bool,
}

impl<'a> InFlightWriteGuard<'a> {
    fn new(queue: &'a QueueShared) -> Self {
        Self {
            queue,
            cleared: false,
        }
    }

    fn clear(mut self) {
        self.cleared = true;
        let mut guard = lock_queue(self.queue);
        guard.in_flight = None;
        guard.cancel_in_flight = false;
        drop(guard);
        self.queue.cv.notify_all();
    }
}

impl Drop for InFlightWriteGuard<'_> {
    fn drop(&mut self) {
        if !self.cleared {
            let mut guard = lock_queue(self.queue);
            guard.in_flight = None;
            guard.cancel_in_flight = false;
            drop(guard);
            self.queue.cv.notify_all();
        }
    }
}

/// Drains the spill queue one entry at a time, freeing each entry's buffers before taking
/// the next, until the cache is dropped.
fn writer_loop(shared: Arc<DiskShared>, queue: Arc<QueueShared>) {
    let _thread_guard = WriterThreadGuard { queue: &queue };
    loop {
        let payload = {
            let mut guard = lock_queue(&queue);
            while !guard.stop && guard.pending.is_empty() {
                guard = queue
                    .cv
                    .wait(guard)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
            }
            match guard.pending.pop_front() {
                Some(payload) => {
                    guard.in_flight = Some(InFlightEntry {
                        tokens: payload.tokens.clone(),
                        image_spans: payload.image_spans.clone(),
                    });
                    guard.cancel_in_flight = false;
                    drop(guard);
                    queue.cv.notify_all();
                    payload
                }
                None => return,
            }
        };
        let in_flight = InFlightWriteGuard::new(&queue);
        #[cfg(test)]
        {
            let ms = queue
                .pre_write_delay_ms
                .load(std::sync::atomic::Ordering::Acquire);
            if ms > 0 {
                std::thread::sleep(std::time::Duration::from_millis(ms));
            }
        }
        let inserted_seq = shared.stage_and_publish(&payload).map(|meta| {
            let seq = meta.seq;
            shared.insert_entry(meta);
            seq
        });
        // Remove any entry canceled during `stage_and_publish` BEFORE clearing `in_flight`,
        // so `drain()` never observes a superseded entry still in the index.
        let canceled_now = lock_queue(&queue).cancel_in_flight;
        if canceled_now && let Some(seq) = inserted_seq {
            shared.remove_seq(seq);
        }
        in_flight.clear();
    }
}

#[cfg(test)]
mod tests;
