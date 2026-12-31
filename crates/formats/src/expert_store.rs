//! K3XS v1 expert store: every routed expert's gate, up and down rows in one 4 KiB-aligned
//! record, so an engine streaming experts from disk reads one contiguous record per selected
//! expert instead of three slices of three tensors far apart.
//!
//! Layout (little-endian, every offset absolute in the store file), byte-compatible with the
//! stores the reference repacker writes and the llama.cpp fork reads:
//!
//! - header, 64 bytes at 0: magic `K3XS`, `u32` version 1, `u32` layer count, `u32` experts per
//!   layer, `u32` alignment 4096, `u32` index entry size 64, `u64` index offset 4096, `u64`
//!   records offset, 24 reserved zero bytes;
//! - index at 4096: one 64-byte entry per MoE layer in ascending layer order: `u32` layer,
//!   `u32` gate, up and down ggml type ids, `u64` gate, up and down bytes per expert, `u64`
//!   record size (the three parts rounded up to 4096), `u64` offset of expert 0's record,
//!   8 reserved zero bytes;
//! - records from the records offset (the index end rounded up to 4096): expert `e` of a layer
//!   at `base + e * record_size`, gate bytes then up then down exactly as the GGUF stores them,
//!   then zeros. Layers follow each other without gaps. A gateless layer stores gate type 0 and
//!   size 0.
//!
//! Limit: the reference tools also accept ggml types 34, 35 and 39 (TQ1_0, TQ2_0, MXFP4).
//! [`GgmlType`] does not know them, so a GGUF or store using them is refused here with
//! "unknown ggml type" rather than packed.
//!
//! [`StoreLayout::plan`] derives the layout from a GGUF; [`write_store`] packs it;
//! [`ExpertStore::open`] parses and validates a store; [`verify_store`] proves a store equals
//! the GGUF it claims to hold. [`StoreLayout::read_from`] validates any open store file,
//! [`StoreLayout::from_head`] a head read under the caller's own rules (a direct-I/O descriptor
//! reads whole blocks only), and [`StoreLayout::record`] says where one record sits.

use std::collections::BTreeMap;
use std::fmt;
use std::fs::File;
use std::io::Write;
use std::num::NonZeroU32;
use std::path::Path;

use fwe_core::expert_bank::{BankSnapshot, GroupSnapshot, SnapshotEntry};

use crate::gguf::{GgmlType, GgufError, ShardedGgufFile};
use crate::io::{BoundedIoError, read_bounded, write_atomic};

/// Store file magic (`K3XS` row-major GGML expert store).
pub const STORE_MAGIC: [u8; 4] = *b"K3XS";
/// FPGA 4-row-interleaved burst `IQ4_XS` expert store file magic (`FBXS`).
pub const FPGA_BURST_STORE_MAGIC: [u8; 4] = *b"FBXS";
/// The one store version this crate reads and writes.
pub const STORE_VERSION: u32 = 1;
/// Record and section alignment.
pub const STORE_ALIGN: u64 = 4096;
/// Header size in bytes.
pub const STORE_HEADER_BYTES: usize = 64;
/// Index entry size in bytes.
pub const STORE_ENTRY_BYTES: usize = 64;
/// Offset of the index.
const INDEX_OFFSET: u64 = STORE_ALIGN;
/// Most MoE layers a store may index (bounds the index read of an untrusted file).
const MAX_STORE_LAYERS: u32 = 4096;

/// Bank snapshot file magic (`K3SN`).
pub const SNAPSHOT_MAGIC: [u8; 4] = *b"K3SN";
/// The one snapshot version this crate reads and writes.
pub const SNAPSHOT_VERSION: u32 = 1;
/// Snapshot header size in bytes: magic, version, store size, experts, layers, groups.
pub const SNAPSHOT_HEADER_BYTES: usize = 28;
/// Bytes of one snapshot entry: the signed key and the use count.
const SNAPSHOT_ENTRY_BYTES: usize = 6;
/// Bytes of one snapshot group header: layer count, record size, entry count.
const SNAPSHOT_GROUP_HEADER_BYTES: usize = 16;
/// Most bytes a snapshot file may weigh (bounds the read of an untrusted file).
pub const MAX_SNAPSHOT_BYTES: u64 = 64 * 1024 * 1024;

/// One of the three matrices in an expert record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StorePart {
    ggml_type: GgmlType,
    bytes: u64,
}

impl StorePart {
    #[must_use]
    pub const fn ggml_type(&self) -> GgmlType {
        self.ggml_type
    }

    /// Encoded bytes of this matrix for one expert.
    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }
}

/// Which matrix of an expert record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertMatrix {
    Gate,
    Up,
    Down,
}

impl ExpertMatrix {
    const ALL: [Self; 3] = [Self::Gate, Self::Up, Self::Down];

    const fn tensor_suffix(self) -> &'static str {
        match self {
            Self::Gate => "gate",
            Self::Up => "up",
            Self::Down => "down",
        }
    }
}

impl fmt::Display for ExpertMatrix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.tensor_suffix())
    }
}

/// Record layout of one MoE layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoreLayer {
    layer: u32,
    gate: Option<StorePart>,
    up: StorePart,
    down: StorePart,
    record_size: u64,
    base_offset: u64,
}

impl StoreLayer {
    /// Model layer index (`blk.N`).
    #[must_use]
    pub const fn layer(&self) -> u32 {
        self.layer
    }

    /// The part for `matrix`, or `None` for the gate of a gateless layer.
    #[must_use]
    pub const fn part(&self, matrix: ExpertMatrix) -> Option<StorePart> {
        match matrix {
            ExpertMatrix::Gate => self.gate,
            ExpertMatrix::Up => Some(self.up),
            ExpertMatrix::Down => Some(self.down),
        }
    }

    /// Bytes of one record: the three parts rounded up to [`STORE_ALIGN`].
    #[must_use]
    pub const fn record_size(&self) -> u64 {
        self.record_size
    }

    /// Offset of expert 0's record.
    #[must_use]
    pub const fn base_offset(&self) -> u64 {
        self.base_offset
    }

    /// Bytes of the three parts without padding.
    #[must_use]
    pub fn payload_bytes(&self) -> u64 {
        self.gate.map_or(0, |g| g.bytes) + self.up.bytes + self.down.bytes
    }

    /// Byte range of `matrix` inside a record, or `None` for an absent gate.
    #[must_use]
    pub fn part_range(&self, matrix: ExpertMatrix) -> Option<std::ops::Range<u64>> {
        let gate = self.gate.map_or(0, |g| g.bytes);
        match matrix {
            ExpertMatrix::Gate => self.gate.map(|g| 0..g.bytes),
            ExpertMatrix::Up => Some(gate..gate + self.up.bytes),
            ExpertMatrix::Down => {
                Some(gate + self.up.bytes..gate + self.up.bytes + self.down.bytes)
            }
        }
    }

    pub fn tensor_name(&self, matrix: ExpertMatrix) -> String {
        format!(
            "blk.{}.ffn_{}_exps.weight",
            self.layer,
            matrix.tensor_suffix()
        )
    }

    fn encode(&self, out: &mut [u8]) {
        let gate = self.gate.map_or((0, 0), |g| (g.ggml_type.raw(), g.bytes));
        out[0..4].copy_from_slice(&self.layer.to_le_bytes());
        out[4..8].copy_from_slice(&gate.0.to_le_bytes());
        out[8..12].copy_from_slice(&self.up.ggml_type.raw().to_le_bytes());
        out[12..16].copy_from_slice(&self.down.ggml_type.raw().to_le_bytes());
        out[16..24].copy_from_slice(&gate.1.to_le_bytes());
        out[24..32].copy_from_slice(&self.up.bytes.to_le_bytes());
        out[32..40].copy_from_slice(&self.down.bytes.to_le_bytes());
        out[40..48].copy_from_slice(&self.record_size.to_le_bytes());
        out[48..56].copy_from_slice(&self.base_offset.to_le_bytes());
        out[56..64].fill(0);
    }

    fn decode(entry: &[u8]) -> Result<Self, StoreError> {
        let u32_at = |at: usize| {
            u32::from_le_bytes([entry[at], entry[at + 1], entry[at + 2], entry[at + 3]])
        };
        let u64_at = |at: usize| {
            let mut b = [0u8; 8];
            b.copy_from_slice(&entry[at..at + 8]);
            u64::from_le_bytes(b)
        };
        let layer = u32_at(0);
        let part = |ty: u32, bytes: u64| -> Result<StorePart, StoreError> {
            let ggml_type = GgmlType::from_u32(ty).map_err(|_| StoreError::BadEntry {
                layer,
                reason: "unknown ggml type",
            })?;
            Ok(StorePart { ggml_type, bytes })
        };
        let (gate_ty, gate_bytes) = (u32_at(4), u64_at(16));
        let gate = match (gate_ty, gate_bytes) {
            (0, 0) => None,
            (_, 0) => {
                return Err(StoreError::BadEntry {
                    layer,
                    reason: "gate type set with zero gate bytes",
                });
            }
            (ty, bytes) => Some(part(ty, bytes)?),
        };
        if entry[56..64].iter().any(|&b| b != 0) {
            return Err(StoreError::BadEntry {
                layer,
                reason: "reserved bytes are not zero",
            });
        }
        let up = part(u32_at(8), u64_at(24))?;
        let down = part(u32_at(12), u64_at(32))?;
        // `payload_bytes` and `part_range` add the part sizes unchecked; every layer is built
        // either by `plan` (checked there) or here, so this is the one place a file can make
        // the sum overflow.
        if gate
            .map_or(0, |g| g.bytes)
            .checked_add(up.bytes)
            .and_then(|b| b.checked_add(down.bytes))
            .is_none()
        {
            return Err(StoreError::BadEntry {
                layer,
                reason: "part sizes overflow",
            });
        }
        Ok(Self {
            layer,
            gate,
            up,
            down,
            record_size: u64_at(40),
            base_offset: u64_at(48),
        })
    }
}

/// An expert tensor found in a GGUF: type, expert count (`ne2`) and total bytes.
type FoundTensor = (GgmlType, u64, u64);

/// The whole store layout: experts per layer, every layer's records, and where they sit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoreLayout {
    n_expert: u32,
    layers: Vec<StoreLayer>,
    records_offset: u64,
    total_bytes: u64,
}

impl StoreLayout {
    /// Derives the layout of the store holding every `blk.N.ffn_{gate,up,down}_exps.weight`
    /// of `gguf`.
    pub fn plan(gguf: &ShardedGgufFile) -> Result<Self, StoreError> {
        let mut found: BTreeMap<u32, [Option<FoundTensor>; 3]> = BTreeMap::new();
        for info in gguf.tensors() {
            let Some((layer, matrix)) = parse_expert_tensor_name(info.name())? else {
                continue;
            };
            let dims = info.dims();
            if dims.len() != 3 {
                return Err(StoreError::BadExpertTensor {
                    tensor: info.name().to_owned(),
                    reason: "expert tensors have three dimensions",
                });
            }
            let slot = &mut found.entry(layer).or_default()[matrix as usize];
            *slot = Some((info.ggml_type(), dims[2], info.byte_len()));
        }
        if found.is_empty() {
            return Err(StoreError::NoExperts);
        }
        let mut n_expert_all: Option<u64> = None;
        let mut planned = Vec::with_capacity(found.len());
        for (layer, parts) in found {
            let [gate, up, down] = parts;
            let (Some(up), Some(down)) = (up, down) else {
                return Err(StoreError::IncompleteLayer { layer });
            };
            let n_expert = up.1;
            for p in [gate, Some(up), Some(down)].into_iter().flatten() {
                if p.1 != n_expert {
                    return Err(StoreError::ExpertCountMismatch { layer });
                }
            }
            if *n_expert_all.get_or_insert(n_expert) != n_expert {
                return Err(StoreError::ExpertCountMismatch { layer });
            }
            let per_expert = |(ggml_type, _, total): (GgmlType, u64, u64)| {
                if total % n_expert != 0 {
                    return Err(StoreError::ExpertCountMismatch { layer });
                }
                Ok(StorePart {
                    ggml_type,
                    bytes: total / n_expert,
                })
            };
            planned.push((
                layer,
                gate.map(per_expert).transpose()?,
                per_expert(up)?,
                per_expert(down)?,
            ));
        }
        let n_expert = n_expert_all.ok_or(StoreError::NoExperts)?;
        let n_expert = u32::try_from(n_expert).map_err(|_| StoreError::SizeOverflow)?;
        if n_expert == 0 {
            return Err(StoreError::NoExperts);
        }
        let n_layers = u64::try_from(planned.len()).map_err(|_| StoreError::SizeOverflow)?;
        let index_end = n_layers
            .checked_mul(STORE_ENTRY_BYTES as u64)
            .and_then(|b| b.checked_add(INDEX_OFFSET))
            .ok_or(StoreError::SizeOverflow)?;
        let records_offset = round_up(index_end)?;
        let mut cursor = records_offset;
        let mut layers = Vec::with_capacity(planned.len());
        for (layer, gate, up, down) in planned {
            let payload = gate
                .map_or(0, |g| g.bytes)
                .checked_add(up.bytes)
                .and_then(|b| b.checked_add(down.bytes))
                .ok_or(StoreError::SizeOverflow)?;
            let record_size = round_up(payload)?;
            layers.push(StoreLayer {
                layer,
                gate,
                up,
                down,
                record_size,
                base_offset: cursor,
            });
            cursor = record_size
                .checked_mul(u64::from(n_expert))
                .and_then(|b| b.checked_add(cursor))
                .ok_or(StoreError::SizeOverflow)?;
        }
        Ok(Self {
            n_expert,
            layers,
            records_offset,
            total_bytes: cursor,
        })
    }

    /// Experts per layer.
    #[must_use]
    pub const fn n_expert(&self) -> u32 {
        self.n_expert
    }

    /// MoE layers in ascending layer order.
    #[must_use]
    pub fn layers(&self) -> &[StoreLayer] {
        &self.layers
    }

    /// The layout of model layer `layer`, if it has experts.
    #[must_use]
    pub fn layer(&self, layer: u32) -> Option<&StoreLayer> {
        self.layers
            .binary_search_by_key(&layer, StoreLayer::layer)
            .ok()
            .map(|i| &self.layers[i])
    }

    /// Offset of the first record.
    #[must_use]
    pub const fn records_offset(&self) -> u64 {
        self.records_offset
    }

    /// Size of the whole store file.
    #[must_use]
    pub const fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// Whether an open descriptor with `capacity_bytes` (exact file size for a regular file, or
    /// seekable partition capacity when `allow_trailing_capacity` is `true` on a block device)
    /// matches this layout's [`Self::total_bytes`].
    #[must_use]
    pub const fn capacity_matches(
        &self,
        capacity_bytes: u64,
        allow_trailing_capacity: bool,
    ) -> bool {
        Self::bytes_fit_capacity(self.total_bytes, capacity_bytes, allow_trailing_capacity)
    }

    const fn bytes_fit_capacity(
        total_bytes: u64,
        capacity_bytes: u64,
        allow_trailing_capacity: bool,
    ) -> bool {
        if allow_trailing_capacity {
            total_bytes <= capacity_bytes
        } else {
            total_bytes == capacity_bytes
        }
    }

    /// Reads and validates the head of the open store `file` against its length (or partition
    /// capacity when `file` is a block device). `file` must allow a read of any length at any
    /// offset, so not a direct-I/O descriptor.
    pub fn read_from(file: &File) -> Result<Self, StoreError> {
        Self::read_from_with_magic(file, STORE_MAGIC)
    }

    /// Reads and validates the head of `file` against `expected_magic` (`K3XS` or `FBXS`).
    pub fn read_from_with_magic(file: &File, expected_magic: [u8; 4]) -> Result<Self, StoreError> {
        let (file_len, is_block_device) = store_file_capacity(file).map_err(StoreError::Io)?;
        let mut header = [0u8; STORE_HEADER_BYTES];
        read_exact_at(file, &mut header, 0)?;
        let mut head = vec![0u8; Self::head_len_with_magic(&header, expected_magic)?];
        read_exact_at(file, &mut head, 0)?;
        Self::from_head_with_magic(&head, expected_magic, file_len, is_block_device)
    }

    /// Length of a store's head, from its first [`STORE_HEADER_BYTES`] bytes: the offset the
    /// records start at. Bounded by the layer limit, so a reader can allocate for it.
    pub fn head_len(header: &[u8]) -> Result<usize, StoreError> {
        Self::head_len_with_magic(header, STORE_MAGIC)
    }

    /// Length of a store's head expecting `expected_magic` (`K3XS` or `FBXS`).
    pub fn head_len_with_magic(
        header: &[u8],
        expected_magic: [u8; 4],
    ) -> Result<usize, StoreError> {
        let header = header
            .get(..STORE_HEADER_BYTES)
            .ok_or(StoreError::BadHeader("head is shorter than the header"))?;
        usize::try_from(parse_header_with_magic(header, expected_magic)?.records_offset)
            .map_err(|_| StoreError::SizeOverflow)
    }

    /// Validates the head of a store against a regular file of `file_len` bytes: `head` holds the
    /// bytes from `0` up to the records offset, exactly. The header and the index are parsed
    /// and checked against the length; everything else in the head must be the zeros the
    /// packer writes, so a head that passes is byte-identical to a fresh pack of its layout.
    pub fn from_head(head: &[u8], file_len: u64) -> Result<Self, StoreError> {
        Self::from_head_for_capacity(head, file_len, false)
    }

    /// Validates `head` against `capacity_bytes`, allowing trailing partition space when
    /// `allow_trailing_capacity` is `true` (e.g. a raw GPT block partition holding a K3XS store).
    pub fn from_head_for_capacity(
        head: &[u8],
        capacity_bytes: u64,
        allow_trailing_capacity: bool,
    ) -> Result<Self, StoreError> {
        Self::from_head_with_magic(head, STORE_MAGIC, capacity_bytes, allow_trailing_capacity)
    }

    /// Validates `head` expecting `expected_magic` (`K3XS` or `FBXS`) against `capacity_bytes`.
    pub fn from_head_with_magic(
        head: &[u8],
        expected_magic: [u8; 4],
        capacity_bytes: u64,
        allow_trailing_capacity: bool,
    ) -> Result<Self, StoreError> {
        let head_len = Self::head_len_with_magic(head, expected_magic)?;
        if head.len() != head_len {
            return Err(StoreError::BadHeader(
                "head is not the header, the index and their padding",
            ));
        }
        let header = &head[..STORE_HEADER_BYTES];
        let n_layers = parse_header_with_magic(header, expected_magic)?.n_layers;
        let index = &head
            [INDEX_OFFSET as usize..INDEX_OFFSET as usize + n_layers as usize * STORE_ENTRY_BYTES];
        let layout = Self::decode_with_magic(
            header,
            expected_magic,
            index,
            capacity_bytes,
            allow_trailing_capacity,
        )?;
        if layout.encode_head_with_magic(expected_magic)? != head {
            return Err(StoreError::BadHeader(
                "padding before the index or the records is not zero",
            ));
        }
        Ok(layout)
    }

    /// Where expert `expert`'s whole record (payload and padding) of MoE layer `layer` sits in
    /// the store file.
    pub fn record(&self, layer: u32, expert: u32) -> Result<StoreRecord, StoreError> {
        let bad = || StoreError::BadRequest { layer, expert };
        let layer = self.layer(layer).ok_or_else(bad)?;
        if expert >= self.n_expert {
            return Err(bad());
        }
        let offset = layer
            .record_size
            .checked_mul(u64::from(expert))
            .and_then(|b| b.checked_add(layer.base_offset))
            .ok_or(StoreError::SizeOverflow)?;
        Ok(StoreRecord {
            offset,
            bytes: layer.record_size,
        })
    }

    /// Header and index, zero-padded to the records offset.
    fn encode_head(&self) -> Result<Vec<u8>, StoreError> {
        self.encode_head_with_magic(STORE_MAGIC)
    }

    /// Header and index with `magic` (`K3XS` or `FBXS`), zero-padded to the records offset.
    pub fn encode_head_with_magic(&self, magic: [u8; 4]) -> Result<Vec<u8>, StoreError> {
        let len = usize::try_from(self.records_offset).map_err(|_| StoreError::SizeOverflow)?;
        let mut head = vec![0u8; len];
        let n_layers = u32::try_from(self.layers.len()).map_err(|_| StoreError::SizeOverflow)?;
        head[0..4].copy_from_slice(&magic);
        head[4..8].copy_from_slice(&STORE_VERSION.to_le_bytes());
        head[8..12].copy_from_slice(&n_layers.to_le_bytes());
        head[12..16].copy_from_slice(&self.n_expert.to_le_bytes());
        head[16..20].copy_from_slice(&(STORE_ALIGN as u32).to_le_bytes());
        head[20..24].copy_from_slice(&(STORE_ENTRY_BYTES as u32).to_le_bytes());
        head[24..32].copy_from_slice(&INDEX_OFFSET.to_le_bytes());
        head[32..40].copy_from_slice(&self.records_offset.to_le_bytes());
        for (i, layer) in self.layers.iter().enumerate() {
            let at = INDEX_OFFSET as usize + i * STORE_ENTRY_BYTES;
            layer.encode(&mut head[at..at + STORE_ENTRY_BYTES]);
        }
        Ok(head)
    }

    /// Parses and validates a header plus index read from a store of `file_len` bytes.
    fn decode_with_magic(
        header: &[u8],
        expected_magic: [u8; 4],
        index: &[u8],
        file_len: u64,
        allow_trailing_capacity: bool,
    ) -> Result<Self, StoreError> {
        let h = parse_header_with_magic(header, expected_magic)?;
        let mut layers = Vec::with_capacity(h.n_layers as usize);
        for entry in index.as_chunks::<STORE_ENTRY_BYTES>().0 {
            layers.push(StoreLayer::decode(entry)?);
        }
        if layers.len() != h.n_layers as usize {
            return Err(StoreError::BadHeader("index shorter than the layer count"));
        }
        let mut cursor = h.records_offset;
        let mut previous: Option<u32> = None;
        for layer in &layers {
            let bad = |reason| StoreError::BadEntry {
                layer: layer.layer,
                reason,
            };
            if previous.is_some_and(|p| p >= layer.layer) {
                return Err(bad("layers are not in ascending order"));
            }
            previous = Some(layer.layer);
            if layer.up.bytes == 0 || layer.down.bytes == 0 {
                return Err(bad("empty up or down part"));
            }
            if layer.record_size != round_up(layer.payload_bytes())? {
                return Err(bad("record size is not the parts rounded up to 4096"));
            }
            if layer.base_offset != cursor {
                return Err(bad("record block does not follow the previous layer"));
            }
            cursor = layer
                .record_size
                .checked_mul(u64::from(h.n_expert))
                .and_then(|b| b.checked_add(cursor))
                .ok_or(StoreError::SizeOverflow)?;
        }
        if !Self::bytes_fit_capacity(cursor, file_len, allow_trailing_capacity) {
            return Err(StoreError::BadHeader(
                "file length does not match the index",
            ));
        }
        Ok(Self {
            n_expert: h.n_expert,
            layers,
            records_offset: h.records_offset,
            total_bytes: cursor,
        })
    }
}

/// Returns `(byte_capacity, is_block_device)` for an open store file or raw block partition.
pub fn store_file_capacity(file: &File) -> Result<(u64, bool), std::io::Error> {
    let meta = file.metadata()?;
    #[cfg(unix)]
    {
        use std::io::{Seek, SeekFrom};
        use std::os::unix::fs::FileTypeExt;
        if meta.file_type().is_block_device() {
            let mut f = file;
            let cap = f.seek(SeekFrom::End(0))?;
            f.seek(SeekFrom::Start(0))?;
            return Ok((cap, true));
        }
    }
    Ok((meta.len(), false))
}

struct Header {
    n_layers: u32,
    n_expert: u32,
    records_offset: u64,
}

fn parse_header_with_magic(header: &[u8], expected_magic: [u8; 4]) -> Result<Header, StoreError> {
    if header.len() != STORE_HEADER_BYTES || header[0..4] != expected_magic {
        return Err(StoreError::BadHeader(if expected_magic == STORE_MAGIC {
            "not a K3XS expert store"
        } else {
            "not an FBXS FPGA burst expert store"
        }));
    }
    let u32_at = |at: usize| {
        u32::from_le_bytes([header[at], header[at + 1], header[at + 2], header[at + 3]])
    };
    let u64_at = |at: usize| {
        let mut b = [0u8; 8];
        b.copy_from_slice(&header[at..at + 8]);
        u64::from_le_bytes(b)
    };
    if u32_at(4) != STORE_VERSION {
        return Err(StoreError::BadHeader("unsupported store version"));
    }
    if u64::from(u32_at(16)) != STORE_ALIGN {
        return Err(StoreError::BadHeader("alignment is not 4096"));
    }
    if u32_at(20) as usize != STORE_ENTRY_BYTES {
        return Err(StoreError::BadHeader("index entry size is not 64"));
    }
    if u64_at(24) != INDEX_OFFSET {
        return Err(StoreError::BadHeader("index does not start at 4096"));
    }
    if header[40..64].iter().any(|&b| b != 0) {
        return Err(StoreError::BadHeader("reserved bytes are not zero"));
    }
    let n_layers = u32_at(8);
    let n_expert = u32_at(12);
    if n_layers == 0 || n_layers > MAX_STORE_LAYERS || n_expert == 0 {
        return Err(StoreError::BadHeader("layer or expert count out of range"));
    }
    // The records follow the index. Checked here, where the layer count is already bounded,
    // because the records offset is also the length a reader allocates for the head.
    let index_end = INDEX_OFFSET + u64::from(n_layers) * STORE_ENTRY_BYTES as u64;
    if u64_at(32) != round_up(index_end)? {
        return Err(StoreError::BadHeader(
            "records do not start after the index",
        ));
    }
    Ok(Header {
        n_layers,
        n_expert,
        records_offset: u64_at(32),
    })
}

/// Packs every expert of `gguf` into `out` following `layout` (from [`StoreLayout::plan`] on
/// the same file). Writes the store sequentially, one record at a time.
pub fn write_store(
    gguf: &ShardedGgufFile,
    layout: &StoreLayout,
    out: &mut impl Write,
) -> Result<(), StoreError> {
    out.write_all(&layout.encode_head()?)
        .map_err(StoreError::Io)?;
    let mut record = Vec::new();
    for layer in &layout.layers {
        let size = usize::try_from(layer.record_size).map_err(|_| StoreError::SizeOverflow)?;
        record.clear();
        record.resize(size, 0);
        for expert in 0..u64::from(layout.n_expert) {
            read_gguf_record(gguf, layer, expert, &mut record)?;
            out.write_all(&record).map_err(StoreError::Io)?;
        }
    }
    out.flush().map_err(StoreError::Io)
}

/// Packs the experts of `gguf` into a new store file (or blank raw block partition) at `path`
/// and syncs it to disk. Refuses to replace an existing regular file or an already-populated
/// `K3XS` block partition, and removes a partial regular file when packing fails.
pub fn write_store_file(
    gguf: &ShardedGgufFile,
    layout: &StoreLayout,
    path: &Path,
) -> Result<(), StoreError> {
    #[cfg(unix)]
    let is_block = {
        use std::os::unix::fs::FileTypeExt;
        std::fs::metadata(path)
            .map(|m| m.file_type().is_block_device())
            .unwrap_or(false)
    };
    #[cfg(not(unix))]
    let is_block = false;

    let file = if is_block {
        let f = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .map_err(StoreError::Io)?;
        let (cap, _) = store_file_capacity(&f).map_err(StoreError::Io)?;
        if cap < layout.total_bytes() {
            return Err(StoreError::Io(std::io::Error::new(
                std::io::ErrorKind::StorageFull,
                format!(
                    "block device capacity ({cap} B) is smaller than store ({} B)",
                    layout.total_bytes()
                ),
            )));
        }
        let mut magic = [0u8; 4];
        read_exact_at(&f, &mut magic, 0)?;
        if magic == STORE_MAGIC || magic == FPGA_BURST_STORE_MAGIC {
            return Err(StoreError::Io(std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                "block partition already begins with expert store magic",
            )));
        }
        f
    } else {
        File::create_new(path).map_err(StoreError::Io)?
    };
    let packed = (|| {
        let mut out = std::io::BufWriter::with_capacity(8 * 1024 * 1024, file);
        write_store(gguf, layout, &mut out)?;
        let file = out
            .into_inner()
            .map_err(|e| StoreError::Io(e.into_error()))?;
        file.sync_all().map_err(StoreError::Io)
    })();
    if packed.is_err() && !is_block {
        // Best effort: the packing error is the one worth reporting.
        let _ = std::fs::remove_file(path);
    }
    packed
}

/// Fills the payload of expert `expert`'s record from the GGUF; the padding is left untouched.
fn read_gguf_record(
    gguf: &ShardedGgufFile,
    layer: &StoreLayer,
    expert: u64,
    record: &mut [u8],
) -> Result<(), StoreError> {
    for matrix in ExpertMatrix::ALL {
        let (Some(part), Some(range)) = (layer.part(matrix), layer.part_range(matrix)) else {
            continue;
        };
        let start = usize::try_from(range.start).map_err(|_| StoreError::SizeOverflow)?;
        let end = usize::try_from(range.end).map_err(|_| StoreError::SizeOverflow)?;
        let src_offset = part
            .bytes
            .checked_mul(expert)
            .ok_or(StoreError::SizeOverflow)?;
        gguf.read_tensor_slice_at(
            &layer.tensor_name(matrix),
            src_offset,
            &mut record[start..end],
        )
        .map_err(StoreError::Gguf)?;
    }
    Ok(())
}

/// One expert's whole record in a store file: payload and padding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StoreRecord {
    offset: u64,
    bytes: u64,
}

impl StoreRecord {
    /// Byte offset of the record in the store file.
    #[must_use]
    pub const fn offset(self) -> u64 {
        self.offset
    }

    /// Length of the record: the layer's record size.
    #[must_use]
    pub const fn bytes(self) -> u64 {
        self.bytes
    }
}

/// An open, validated K3XS v1 store.
#[derive(Debug)]
pub struct ExpertStore {
    file: File,
    layout: StoreLayout,
}

impl ExpertStore {
    /// Opens `path` and validates its header and index against the file length.
    pub fn open(path: &Path) -> Result<Self, StoreError> {
        let file = File::open(path).map_err(StoreError::Io)?;
        let layout = StoreLayout::read_from(&file)?;
        Ok(Self { file, layout })
    }

    #[must_use]
    pub const fn layout(&self) -> &StoreLayout {
        &self.layout
    }

    /// Reads expert `expert`'s whole record (payload and padding) of MoE layer `layer` into
    /// `dst`, which must be exactly the layer's record size.
    pub fn read_record(&self, layer: u32, expert: u32, dst: &mut [u8]) -> Result<(), StoreError> {
        let record = self.layout.record(layer, expert)?;
        if dst.len() as u64 != record.bytes {
            return Err(StoreError::BadRequest { layer, expert });
        }
        read_exact_at(&self.file, dst, record.offset)
    }
}

fn read_exact_at(file: &File, dst: &mut [u8], offset: u64) -> Result<(), StoreError> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(dst, offset).map_err(StoreError::Io)
    }
    #[cfg(not(unix))]
    {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = file;
        f.seek(SeekFrom::Start(offset)).map_err(StoreError::Io)?;
        f.read_exact(dst).map_err(StoreError::Io)
    }
}

/// Which experts [`verify_store`] compares byte for byte.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertSample {
    /// Every expert of every layer.
    All,
    /// `n` experts per layer spread evenly from expert 0 to the last expert.
    PerLayer(NonZeroU32),
    /// One expert of every MoE layer, `layer * 2654435761 mod experts per layer`: spread over
    /// the experts, and the same on every run.
    OnePerLayer,
}

impl ExpertSample {
    fn experts(self, layer: u32, n_expert: u32) -> Vec<u32> {
        match self {
            Self::OnePerLayer => vec![layer.wrapping_mul(2654435761) % n_expert],
            Self::All => (0..n_expert).collect(),
            Self::PerLayer(n) if n.get() >= n_expert => (0..n_expert).collect(),
            Self::PerLayer(n) if n.get() == 1 => vec![0],
            Self::PerLayer(n) => {
                let n = n.get();
                let last = u64::from(n_expert - 1);
                let steps = u64::from(n - 1);
                (0..u64::from(n))
                    .filter_map(|i| u32::try_from(i * last / steps).ok())
                    .collect()
            }
        }
    }
}

/// What [`verify_store`] checked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VerifyReport {
    pub layers: usize,
    pub records: u64,
    pub bytes: u64,
}

/// Proves `store` holds the experts of `gguf`: its layout must equal the plan for `gguf`
/// exactly, and every sampled record must equal the GGUF's bytes with zero padding.
pub fn verify_store(
    store: &ExpertStore,
    gguf: &ShardedGgufFile,
    sample: ExpertSample,
) -> Result<VerifyReport, StoreError> {
    let expected = StoreLayout::plan(gguf)?;
    first_layout_difference(&expected, store.layout())?;
    let mut report = VerifyReport {
        layers: expected.layers.len(),
        records: 0,
        bytes: 0,
    };
    let mut want = Vec::new();
    let mut got = Vec::new();
    for (layer, expert) in sampled(&expected, sample) {
        let size = usize::try_from(layer.record_size).map_err(|_| StoreError::SizeOverflow)?;
        want.clear();
        want.resize(size, 0);
        got.resize(size, 0);
        read_gguf_record(gguf, layer, u64::from(expert), &mut want)?;
        store.read_record(layer.layer, expert, &mut got)?;
        if let Some(at) = want.iter().zip(&got).position(|(a, b)| a != b) {
            let at = u64::try_from(at).map_err(|_| StoreError::SizeOverflow)?;
            let place = ExpertMatrix::ALL
                .into_iter()
                .find(|&m| layer.part_range(m).is_some_and(|r| r.contains(&at)))
                .map_or_else(|| "padding".to_owned(), |m| m.to_string());
            return Err(StoreError::RecordMismatch {
                layer: layer.layer,
                expert,
                place,
                byte: at,
            });
        }
        report.records += 1;
        report.bytes += layer.record_size;
    }
    Ok(report)
}

/// The records of `layout` that `sample` names, each with its layer.
pub fn sampled<'a>(
    layout: &'a StoreLayout,
    sample: ExpertSample,
) -> impl Iterator<Item = (&'a StoreLayer, u32)> + 'a {
    layout.layers().iter().flat_map(move |layer| {
        sample
            .experts(layer.layer, layout.n_expert)
            .into_iter()
            .map(move |expert| (layer, expert))
    })
}

/// After a check read the records `sample` names of `gguf` ([`verify_store`]), tells the kernel
/// that the pages they came from are not needed again, so they leave the page cache: a run that
/// reads its experts from the store keeps none of the GGUF's expert pages in memory.
pub fn release_gguf_pages(
    store: &ExpertStore,
    gguf: &ShardedGgufFile,
    sample: ExpertSample,
) -> Result<(), StoreError> {
    for (layer, expert) in sampled(store.layout(), sample) {
        for matrix in ExpertMatrix::ALL {
            let Some(part) = layer.part(matrix) else {
                continue;
            };
            let at = part
                .bytes
                .checked_mul(u64::from(expert))
                .ok_or(StoreError::SizeOverflow)?;
            gguf.advise_tensor_slice_dontneed(&layer.tensor_name(matrix), at, part.bytes)
                .map_err(StoreError::Gguf)?;
        }
    }
    Ok(())
}

pub fn first_layout_difference(
    expected: &StoreLayout,
    actual: &StoreLayout,
) -> Result<(), StoreError> {
    let differ = |what: String| Err(StoreError::LayoutMismatch(what));
    if expected.n_expert != actual.n_expert {
        return differ(format!(
            "experts per layer: GGUF {}, store {}",
            expected.n_expert, actual.n_expert
        ));
    }
    if expected.layers.len() != actual.layers.len() {
        return differ(format!(
            "MoE layers: GGUF {}, store {}",
            expected.layers.len(),
            actual.layers.len()
        ));
    }
    for (e, a) in expected.layers.iter().zip(&actual.layers) {
        if e != a {
            return differ(format!("layer {}: GGUF {e:?}, store {a:?}", e.layer));
        }
    }
    if expected != actual {
        return differ("records offset or total size".to_owned());
    }
    Ok(())
}

/// Parses `blk.N.ffn_{gate,up,down}_exps.weight`. Other names are `Ok(None)`; an expert tensor
/// whose layer number is not a canonical `u32` is an error, because the packer rebuilds the
/// tensor name from the number and would otherwise miss the tensor or skip a layer.
fn parse_expert_tensor_name(name: &str) -> Result<Option<(u32, ExpertMatrix)>, StoreError> {
    let Some((layer, rest)) = name
        .strip_prefix("blk.")
        .and_then(|rest| rest.split_once('.'))
    else {
        return Ok(None);
    };
    let Some(matrix) = rest
        .strip_prefix("ffn_")
        .and_then(|m| m.strip_suffix("_exps.weight"))
        .and_then(|m| {
            ExpertMatrix::ALL
                .into_iter()
                .find(|x| x.tensor_suffix() == m)
        })
    else {
        return Ok(None);
    };
    match layer.parse::<u32>() {
        Ok(number) if number.to_string() == layer => Ok(Some((number, matrix))),
        _ => Err(StoreError::BadExpertTensor {
            tensor: name.to_owned(),
            reason: "layer number is not a canonical u32",
        }),
    }
}

fn round_up(value: u64) -> Result<u64, StoreError> {
    value
        .checked_next_multiple_of(STORE_ALIGN)
        .ok_or(StoreError::SizeOverflow)
}

/// Expert store failures.
#[derive(Debug)]
pub enum StoreError {
    Io(std::io::Error),
    Gguf(GgufError),
    NoExperts,
    BadExpertTensor {
        tensor: String,
        reason: &'static str,
    },
    IncompleteLayer {
        layer: u32,
    },
    ExpertCountMismatch {
        layer: u32,
    },
    BadHeader(&'static str),
    BadEntry {
        layer: u32,
        reason: &'static str,
    },
    BadRequest {
        layer: u32,
        expert: u32,
    },
    LayoutMismatch(String),
    RecordMismatch {
        layer: u32,
        expert: u32,
        place: String,
        byte: u64,
    },
    SizeOverflow,
}

impl fmt::Display for StoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "expert store I/O: {err}"),
            Self::Gguf(err) => write!(f, "GGUF: {err}"),
            Self::NoExperts => f.write_str("no ffn_{gate,up,down}_exps tensors found"),
            Self::BadExpertTensor { tensor, reason } => write!(f, "{tensor}: {reason}"),
            Self::IncompleteLayer { layer } => {
                write!(f, "layer {layer}: expert up or down tensor missing")
            }
            Self::ExpertCountMismatch { layer } => {
                write!(f, "layer {layer}: expert counts or sizes do not agree")
            }
            Self::BadHeader(reason) => write!(f, "bad expert store header: {reason}"),
            Self::BadEntry { layer, reason } => {
                write!(
                    f,
                    "bad expert store index entry for layer {layer}: {reason}"
                )
            }
            Self::BadRequest { layer, expert } => {
                write!(
                    f,
                    "no record for layer {layer} expert {expert} of that size"
                )
            }
            Self::LayoutMismatch(what) => write!(f, "store layout differs from the GGUF: {what}"),
            Self::RecordMismatch {
                layer,
                expert,
                place,
                byte,
            } => write!(
                f,
                "layer {layer} expert {expert}: first difference at record byte {byte} ({place})"
            ),
            Self::SizeOverflow => f.write_str("expert store size overflow"),
        }
    }
}

impl std::error::Error for StoreError {}

/// The bank snapshot wire format (`K3SN`): which experts a bank held resident when it was
/// saved, their recency and use counts, so a restarted engine reads the same records back
/// from the store instead of starting cold. Byte-compatible with the reference fork's
/// snapshot files.
///
/// Layout (little-endian):
///
/// - header, [`SNAPSHOT_HEADER_BYTES`] bytes at 0: magic `K3SN`, `u32` version, `u64` store
///   size, `u32` experts per layer, `u32` layer count, `u32` group count;
/// - per group, `n_groups` times: `u32` layer count, `u64` record size, `u32` entry count,
///   then `n_entries` × (`i32` key, `u16` uses) in recency order, least recent first. A key
///   is the global logical key `model_layer * n_expert + expert`.
///
/// [`decode_snapshot`] checks every count against the bytes remaining before it reserves
/// anything, so a crafted count in a short buffer is refused without allocating for it, and
/// rejects trailing bytes. [`encode_snapshot`] writes exactly what [`decode_snapshot`] reads
/// back.
///
/// [`write_snapshot_file`] publishes a snapshot atomically (sibling temp file, `sync_all`,
/// `rename`); [`read_snapshot_file`] reads one back under [`MAX_SNAPSHOT_BYTES`].
///
/// Snapshot failures.
#[derive(Debug)]
pub enum SnapshotError {
    /// The file does not begin with `K3SN`.
    BadMagic,
    /// The file names a snapshot version this crate does not read.
    UnsupportedVersion(u32),
    /// The file ends in the middle of the header, a group header or an entry.
    Truncated,
    /// The file holds bytes after the last entry.
    TrailingBytes(usize),
    /// A count or size does not fit the wire format.
    SizeOverflow,
    /// Reading the file back broke a bounded-I/O rule.
    BoundedIo(BoundedIoError),
    /// An operating-system call failed.
    Io(std::io::Error),
}

impl fmt::Display for SnapshotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadMagic => f.write_str("not a K3SN bank snapshot"),
            Self::UnsupportedVersion(version) => {
                write!(f, "unsupported bank snapshot version {version}")
            }
            Self::Truncated => f.write_str("bank snapshot ends in the middle of a field"),
            Self::TrailingBytes(extra) => {
                write!(f, "bank snapshot holds {extra} bytes after its last entry")
            }
            Self::SizeOverflow => f.write_str("bank snapshot size overflow"),
            Self::BoundedIo(err) => write!(f, "{err}"),
            Self::Io(err) => write!(f, "bank snapshot I/O: {err}"),
        }
    }
}

impl std::error::Error for SnapshotError {}

/// Encodes `snapshot` into the `K3SN` wire format.
pub fn encode_snapshot(snapshot: &BankSnapshot) -> Result<Vec<u8>, SnapshotError> {
    let n_groups =
        u32::try_from(snapshot.groups().len()).map_err(|_| SnapshotError::SizeOverflow)?;
    let mut out = Vec::new();
    out.extend_from_slice(&SNAPSHOT_MAGIC);
    out.extend_from_slice(&SNAPSHOT_VERSION.to_le_bytes());
    out.extend_from_slice(&snapshot.store_bytes().to_le_bytes());
    out.extend_from_slice(&snapshot.n_expert().to_le_bytes());
    out.extend_from_slice(&snapshot.n_layer().to_le_bytes());
    out.extend_from_slice(&n_groups.to_le_bytes());
    for group in snapshot.groups() {
        let n_entries =
            u32::try_from(group.entries().len()).map_err(|_| SnapshotError::SizeOverflow)?;
        out.extend_from_slice(&group.n_layers().to_le_bytes());
        out.extend_from_slice(&group.record_bytes().to_le_bytes());
        out.extend_from_slice(&n_entries.to_le_bytes());
        for entry in group.entries() {
            out.extend_from_slice(&entry.key().to_le_bytes());
            out.extend_from_slice(&entry.uses().to_le_bytes());
        }
    }
    Ok(out)
}

/// Decodes a `K3SN` snapshot. Every count is checked against the bytes remaining before
/// `Vec::with_capacity` reserves for it, so a crafted count in a short buffer fails the bounds
/// check as [`SnapshotError::Truncated`], and bytes after the last entry are refused.
pub fn decode_snapshot(bytes: &[u8]) -> Result<BankSnapshot, SnapshotError> {
    if bytes.len() < SNAPSHOT_HEADER_BYTES {
        return Err(SnapshotError::Truncated);
    }
    let header = &bytes[..SNAPSHOT_HEADER_BYTES];
    if header[0..4] != SNAPSHOT_MAGIC {
        return Err(SnapshotError::BadMagic);
    }
    let u32_at = |at: usize| {
        u32::from_le_bytes([header[at], header[at + 1], header[at + 2], header[at + 3]])
    };
    let mut eight = [0u8; 8];
    eight.copy_from_slice(&header[8..16]);
    let store_bytes = u64::from_le_bytes(eight);
    let version = u32_at(4);
    if version != SNAPSHOT_VERSION {
        return Err(SnapshotError::UnsupportedVersion(version));
    }
    let n_expert = u32_at(16);
    let n_layer = u32_at(20);
    let n_groups = u32_at(24);
    let mut pos = SNAPSHOT_HEADER_BYTES;
    // Every group needs at least its 16-byte header, so a crafted group count in a short
    // buffer is refused before anything is reserved.
    if u64::from(n_groups)
        * u64::try_from(SNAPSHOT_GROUP_HEADER_BYTES).map_err(|_| SnapshotError::SizeOverflow)?
        > u64::try_from(bytes.len() - pos).map_err(|_| SnapshotError::SizeOverflow)?
    {
        return Err(SnapshotError::Truncated);
    }
    let mut groups = Vec::with_capacity(n_groups as usize);
    for _ in 0..n_groups {
        let rest = &bytes[pos..];
        if rest.len() < SNAPSHOT_GROUP_HEADER_BYTES {
            return Err(SnapshotError::Truncated);
        }
        let group_header = &rest[..SNAPSHOT_GROUP_HEADER_BYTES];
        pos += SNAPSHOT_GROUP_HEADER_BYTES;
        let u32_at = |at: usize| {
            u32::from_le_bytes([
                group_header[at],
                group_header[at + 1],
                group_header[at + 2],
                group_header[at + 3],
            ])
        };
        let n_layers = u32_at(0);
        let mut eight = [0u8; 8];
        eight.copy_from_slice(&group_header[4..12]);
        let record_bytes = u64::from_le_bytes(eight);
        let n_entries = u32_at(12);
        // Every entry needs its 6 bytes; refuse a crafted count before reserving for it.
        if u64::from(n_entries)
            * u64::try_from(SNAPSHOT_ENTRY_BYTES).map_err(|_| SnapshotError::SizeOverflow)?
            > u64::try_from(bytes.len() - pos).map_err(|_| SnapshotError::SizeOverflow)?
        {
            return Err(SnapshotError::Truncated);
        }
        let mut entries = Vec::with_capacity(n_entries as usize);
        for _ in 0..n_entries {
            let rest = &bytes[pos..];
            if rest.len() < SNAPSHOT_ENTRY_BYTES {
                return Err(SnapshotError::Truncated);
            }
            let key = i32::from_le_bytes([rest[0], rest[1], rest[2], rest[3]]);
            let uses = u16::from_le_bytes([rest[4], rest[5]]);
            pos += SNAPSHOT_ENTRY_BYTES;
            entries.push(SnapshotEntry::new(key, uses));
        }
        groups.push(GroupSnapshot::new(n_layers, record_bytes, entries));
    }
    if pos != bytes.len() {
        return Err(SnapshotError::TrailingBytes(bytes.len() - pos));
    }
    Ok(BankSnapshot::new(store_bytes, n_expert, n_layer, groups))
}

/// Encodes `snapshot` and publishes it at `path` atomically. Returns the byte count written.
pub fn write_snapshot_file(path: &Path, snapshot: &BankSnapshot) -> Result<usize, SnapshotError> {
    let bytes = encode_snapshot(snapshot)?;
    write_atomic(path, &bytes).map_err(SnapshotError::Io)?;
    Ok(bytes.len())
}

/// Reads the snapshot at `path` under [`MAX_SNAPSHOT_BYTES`] and decodes it.
pub fn read_snapshot_file(path: &Path) -> Result<BankSnapshot, SnapshotError> {
    let bytes = read_bounded(path, MAX_SNAPSHOT_BYTES).map_err(SnapshotError::BoundedIo)?;
    decode_snapshot(&bytes)
}
