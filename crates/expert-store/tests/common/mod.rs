//! Stores for the tests: a GGUF of routed experts, packed with the existing packer. Every
//! test binary takes the part of it it needs.

#![allow(dead_code)]

use std::num::NonZeroUsize;
use std::path::Path;

use fwe_core::expert_bank::{EvictionPolicy, Routing};
use fwe_expert_store::aligned::page_size;
use fwe_expert_store::bank::StoreBank;
use fwe_expert_store::error::Error;
use fwe_expert_store::file::{IoMode, StoreFile};
use fwe_expert_store::region::MemoryLock;
use fwe_formats::expert_store::{StoreLayer, StoreLayout, write_store_file};
use fwe_formats::gguf::{GgmlType, ShardedGgufFile};
use fwe_formats::gguf_writer::{GgufKv, GgufTensorData, write_gguf_file};

pub type TestResult = Result<(), Box<dyn std::error::Error>>;

/// Elements on a row of every expert matrix; a Q8_0 row of this length is 272 bytes.
const ROW_ELEMENTS: u64 = 256;

/// Rows per expert per matrix for a record of 4096 bytes (three parts of 1360 bytes).
pub const RECORD_4K_ROWS: u32 = 5;
/// Rows per expert per matrix for a record of 8192 bytes (three parts of 2720 bytes).
pub const RECORD_8K_ROWS: u32 = 10;

/// One MoE layer of a test store.
#[derive(Debug, Clone, Copy)]
pub struct LayerSpec {
    pub layer: u32,
    /// Rows of 256 elements per expert per matrix.
    pub rows: u32,
}

/// A packed store: its file and the layout it was packed with.
#[derive(Debug)]
pub struct PackedStore {
    pub path: std::path::PathBuf,
    pub layout: StoreLayout,
    pub n_expert: u32,
}

/// Packs a store of `n_expert` experts a layer for `layers`, from a GGUF written next to it.
/// Every byte of the GGUF comes from a generator seeded by layer and matrix, so a record read
/// into the wrong place never compares equal to another.
pub fn pack(
    dir: &Path,
    layers: &[LayerSpec],
    n_expert: u32,
) -> Result<PackedStore, Box<dyn std::error::Error>> {
    let mut names = Vec::with_capacity(layers.len() * 3);
    let mut dims = Vec::with_capacity(layers.len() * 3);
    let mut payloads = Vec::with_capacity(layers.len() * 3);
    for spec in layers {
        for (matrix, part) in ["gate", "up", "down"].iter().enumerate() {
            let shape = [ROW_ELEMENTS, u64::from(spec.rows), u64::from(n_expert)];
            let len = usize::try_from(GgmlType::Q8_0.tensor_byte_len(&shape)?)?;
            let mut state = (u64::from(spec.layer) << 3 | u64::try_from(matrix)?)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                | 1;
            let mut payload = Vec::with_capacity(len);
            for _ in 0..len {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                payload.push(u8::try_from(state >> 56)?);
            }
            names.push(format!("blk.{}.ffn_{part}_exps.weight", spec.layer));
            dims.push(shape);
            payloads.push(payload);
        }
    }
    let tensors: Vec<GgufTensorData<'_>> = names
        .iter()
        .zip(&dims)
        .zip(&payloads)
        .map(|((name, dims), payload)| GgufTensorData {
            name: name.as_str(),
            dims,
            ggml_type: GgmlType::Q8_0,
            payload,
        })
        .collect();
    let gguf_path = dir.join("experts.gguf");
    write_gguf_file(
        &gguf_path,
        &[GgufKv::Str("general.architecture", "experts")],
        &tensors,
    )?;
    let gguf = ShardedGgufFile::open(&gguf_path)?;
    let layout = StoreLayout::plan(&gguf)?;
    let path = dir.join("experts.k3xs");
    write_store_file(&gguf, &layout, &path)?;
    Ok(PackedStore {
        path,
        layout,
        n_expert,
    })
}

/// The I/O modes the tests read a store through: the page cache always, and direct I/O when
/// the system serves it for this store. When it does not, that is printed and the direct path
/// is skipped.
pub fn modes(path: &Path) -> Result<Vec<IoMode>, Box<dyn std::error::Error>> {
    let mut modes = vec![IoMode::Buffered];
    match StoreFile::open(path, IoMode::Direct) {
        Ok(_) => modes.push(IoMode::Direct),
        Err(Error::DirectIoRefused {
            record_bytes,
            source,
        }) => {
            let records = record_bytes.map_or_else(String::new, |bytes| {
                format!(" records of {bytes} bytes at a time,")
            });
            println!(
                "skipped: the system refuses direct I/O for this store,{records} so: {source}"
            );
        }
        Err(err) => return Err(err.into()),
    }
    Ok(modes)
}

/// A bank over `layout`, sized by `budget`, on this system's page size, reading with two
/// threads, whose layers are the store's.
pub fn bank(
    layout: &StoreLayout,
    budget: u64,
    n_used: u32,
    policy: EvictionPolicy,
) -> Result<StoreBank, Box<dyn std::error::Error>> {
    let top = layout
        .layers()
        .last()
        .map(StoreLayer::layer)
        .ok_or("a store without layers")?;
    let routing = Routing::new(
        top.checked_add(1).ok_or("a layer count overflow")?,
        layout.n_expert(),
        n_used,
    )?;
    let page = u64::try_from(page_size()?.bytes())?;
    let threads = NonZeroUsize::new(2).ok_or("two threads")?;
    Ok(StoreBank::open(
        layout,
        routing,
        budget,
        page,
        policy,
        MemoryLock::Unlocked,
        threads,
    )?)
}

/// Whether slot `slot` of `layer` holds exactly the file's record of `expert`.
pub fn slot_equals_file(
    bank: &StoreBank,
    reference: &fwe_formats::expert_store::ExpertStore,
    layer: u32,
    expert: u32,
    slot: u32,
    scratch: &mut Vec<u8>,
) -> Result<bool, Box<dyn std::error::Error>> {
    scratch.resize(
        usize::try_from(bank.layout().record(layer, expert)?.bytes())?,
        0,
    );
    reference.read_record(layer, expert, scratch)?;
    Ok(bank.record(layer, slot)? == Some(scratch.as_slice()))
}
