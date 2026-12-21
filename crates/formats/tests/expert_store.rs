//! K3XS v1 expert store: packing a tiny two-shard GGUF reproduces the reference repacker's
//! store byte for byte, and a packed store reads back and verifies against its GGUF.

use std::num::NonZeroU32;
use std::path::{Path, PathBuf};

use fwe_formats::expert_store::{
    ExpertMatrix, ExpertSample, ExpertStore, StoreError, StoreLayout, release_gguf_pages, sampled,
    verify_store, write_store_file,
};
use fwe_formats::gguf::{GgmlType, ShardedGgufFile};
use fwe_formats::gguf_writer::{GgufKv, GgufTensorData, write_gguf_file};

type TestResult = Result<(), Box<dyn std::error::Error>>;

/// The store `tools/repack-experts.py` (kimi-k3-spark) writes for [`write_fixture`]'s GGUF.
const REFERENCE_STORE: &[u8] = include_bytes!("data/tiny.k3xs");

/// Deterministic payload bytes for a tensor.
fn payload(seed: u32, len: u64) -> Vec<u8> {
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            (state >> 16) as u8
        })
        .collect()
}

struct Tensor {
    name: &'static str,
    dims: &'static [u64],
    ggml_type: GgmlType,
}

/// Writes a two-shard GGUF to `dir` and returns the first shard. Three MoE layers (1, 3, 12)
/// with three experts each, mixed quant types, a record larger than one page, a gateless layer
/// (12, written before layer 3 so the index must sort numerically), a layer split across shards
/// (1), and dense tensors the store must skip.
fn write_fixture(dir: &Path) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let shards: [&[Tensor]; 2] = [
        &[
            Tensor {
                name: "token_embd.weight",
                dims: &[32, 8],
                ggml_type: GgmlType::F32,
            },
            Tensor {
                name: "blk.0.ffn_gate.weight",
                dims: &[32, 4],
                ggml_type: GgmlType::Bf16,
            },
            Tensor {
                name: "blk.1.ffn_gate_exps.weight",
                dims: &[256, 3, 3],
                ggml_type: GgmlType::Q4K,
            },
            Tensor {
                name: "blk.1.ffn_up_exps.weight",
                dims: &[256, 3, 3],
                ggml_type: GgmlType::Q4K,
            },
        ],
        &[
            Tensor {
                name: "blk.12.ffn_up_exps.weight",
                dims: &[256, 2, 3],
                ggml_type: GgmlType::Iq4Xs,
            },
            Tensor {
                name: "blk.12.ffn_down_exps.weight",
                dims: &[64, 3, 3],
                ggml_type: GgmlType::Q8_0,
            },
            Tensor {
                name: "blk.1.ffn_down_exps.weight",
                dims: &[256, 2, 3],
                ggml_type: GgmlType::Q6K,
            },
            Tensor {
                name: "blk.3.ffn_gate_exps.weight",
                dims: &[64, 5, 3],
                ggml_type: GgmlType::Q8_0,
            },
            Tensor {
                name: "blk.3.ffn_up_exps.weight",
                dims: &[1024, 4, 3],
                ggml_type: GgmlType::Q8_0,
            },
            Tensor {
                name: "blk.3.ffn_down_exps.weight",
                dims: &[32, 7, 3],
                ggml_type: GgmlType::Bf16,
            },
            Tensor {
                name: "output_norm.weight",
                dims: &[32],
                ggml_type: GgmlType::F32,
            },
        ],
    ];
    let mut first = None;
    let mut seed = 1u32;
    for (no, tensors) in shards.iter().enumerate() {
        let payloads = tensors
            .iter()
            .map(|t| {
                seed += 1;
                Ok(payload(seed, t.ggml_type.tensor_byte_len(t.dims)?))
            })
            .collect::<Result<Vec<_>, fwe_formats::gguf::GgufError>>()?;
        let data: Vec<GgufTensorData<'_>> = tensors
            .iter()
            .zip(&payloads)
            .map(|(t, p)| GgufTensorData {
                name: t.name,
                dims: t.dims,
                ggml_type: t.ggml_type,
                payload: p,
            })
            .collect();
        let path = dir.join(format!("tiny-{:05}-of-00002.gguf", no + 1));
        write_gguf_file(
            &path,
            &[
                GgufKv::Str("general.architecture", "tiny"),
                GgufKv::U32("split.no", u32::try_from(no)?),
                GgufKv::U32("split.count", 2),
            ],
            &data,
        )?;
        first.get_or_insert(path);
    }
    Ok(first.ok_or("no shard written")?)
}

#[test]
fn packing_reproduces_the_reference_store() -> TestResult {
    let dir = tempfile::tempdir()?;
    let gguf = ShardedGgufFile::open(&write_fixture(dir.path())?)?;
    let layout = StoreLayout::plan(&gguf)?;
    let store_path = dir.path().join("tiny.k3xs");
    write_store_file(&gguf, &layout, &store_path)?;
    let packed = std::fs::read(&store_path)?;
    assert_eq!(packed.len(), REFERENCE_STORE.len());
    assert!(
        packed == REFERENCE_STORE,
        "packed store differs from the reference"
    );
    Ok(())
}

#[test]
fn a_packed_store_reads_back_and_verifies() -> TestResult {
    let dir = tempfile::tempdir()?;
    let gguf = ShardedGgufFile::open(&write_fixture(dir.path())?)?;
    let layout = StoreLayout::plan(&gguf)?;
    let store_path = dir.path().join("tiny.k3xs");
    write_store_file(&gguf, &layout, &store_path)?;
    assert!(
        matches!(
            write_store_file(&gguf, &layout, &store_path),
            Err(StoreError::Io(ref e)) if e.kind() == std::io::ErrorKind::AlreadyExists
        ),
        "packing never replaces an existing file"
    );
    let store = ExpertStore::open(&store_path)?;
    assert_eq!(store.layout(), &layout);
    assert_eq!(layout.n_expert(), 3);
    let layers: Vec<u32> = layout.layers().iter().map(|l| l.layer()).collect();
    assert_eq!(layers, [1, 3, 12]);
    let gateless = layout.layer(12).ok_or("layer 12")?;
    assert_eq!(gateless.part(ExpertMatrix::Gate), None);
    let big = layout.layer(3).ok_or("layer 3")?;
    assert_eq!(
        big.record_size(),
        8192,
        "a record past one page rounds up to two"
    );

    let report = verify_store(&store, &gguf, ExpertSample::All)?;
    assert_eq!(report.layers, 3);
    assert_eq!(report.records, 9);

    // Expert 2's up rows of layer 3 sit at its record offset plus the gate bytes.
    let up = big.part_range(ExpertMatrix::Up).ok_or("up range")?;
    let mut record = vec![0u8; usize::try_from(big.record_size())?];
    store.read_record(3, 2, &mut record)?;
    assert!(matches!(
        store.read_record(2, 0, &mut record),
        Err(StoreError::BadRequest { layer: 2, .. })
    ));
    assert!(matches!(
        store.read_record(3, 3, &mut record),
        Err(StoreError::BadRequest {
            layer: 3,
            expert: 3
        })
    ));
    assert!(matches!(
        store.read_record(3, 0, &mut record[..4096]),
        Err(StoreError::BadRequest { layer: 3, .. })
    ));
    let mut want = vec![0u8; usize::try_from(up.end - up.start)?];
    gguf.read_tensor_slice_at(
        "blk.3.ffn_up_exps.weight",
        2 * (up.end - up.start),
        &mut want,
    )?;
    assert!(record[usize::try_from(up.start)?..usize::try_from(up.end)?] == want[..]);
    Ok(())
}

#[test]
fn verify_names_the_first_corrupt_byte() -> TestResult {
    let dir = tempfile::tempdir()?;
    let gguf = ShardedGgufFile::open(&write_fixture(dir.path())?)?;
    let layout = StoreLayout::plan(&gguf)?;
    let store_path = dir.path().join("tiny.k3xs");
    write_store_file(&gguf, &layout, &store_path)?;
    let layer = layout.layer(3).ok_or("layer 3")?;
    let down = layer.part_range(ExpertMatrix::Down).ok_or("down range")?;

    let mut bytes = std::fs::read(&store_path)?;
    let at = layer.base_offset() + layer.record_size() + down.start + 5;
    bytes[usize::try_from(at)?] ^= 0x40;
    std::fs::write(&store_path, &bytes)?;
    let store = ExpertStore::open(&store_path)?;
    match verify_store(&store, &gguf, ExpertSample::All) {
        Err(StoreError::RecordMismatch {
            layer: 3,
            expert: 1,
            place,
            byte,
        }) => {
            assert_eq!(place, "down");
            assert_eq!(byte, down.start + 5);
        }
        other => return Err(format!("expected a record mismatch, got {other:?}").into()),
    }
    // Sampling only experts 0 and 2 skips the corrupt record.
    let report = verify_store(
        &store,
        &gguf,
        ExpertSample::PerLayer(NonZeroU32::new(2).ok_or("two")?),
    )?;
    assert_eq!(report.records, 6);

    // A non-zero padding byte is corruption too.
    bytes[usize::try_from(at)?] ^= 0x40;
    let pad = layer.base_offset() + layer.payload_bytes();
    bytes[usize::try_from(pad)?] = 1;
    std::fs::write(&store_path, &bytes)?;
    let store = ExpertStore::open(&store_path)?;
    match verify_store(&store, &gguf, ExpertSample::PerLayer(NonZeroU32::MIN)) {
        Err(StoreError::RecordMismatch { place, .. }) => assert_eq!(place, "padding"),
        other => return Err(format!("expected a padding mismatch, got {other:?}").into()),
    }
    Ok(())
}

#[test]
fn one_record_of_every_layer_is_compared_by_a_fixed_rule() -> TestResult {
    let dir = tempfile::tempdir()?;
    let gguf = ShardedGgufFile::open(&write_fixture(dir.path())?)?;
    let layout = StoreLayout::plan(&gguf)?;
    let store_path = dir.path().join("tiny.k3xs");
    write_store_file(&gguf, &layout, &store_path)?;
    // With three experts a layer, the rule names expert 1 of layer 1 and expert 2 of layers 3
    // and 12: the product wraps at 2^32 before the remainder is taken.
    let named: Vec<(u32, u32)> = sampled(&layout, ExpertSample::OnePerLayer)
        .map(|(layer, expert)| (layer.layer(), expert))
        .collect();
    assert_eq!(named, [(1, 1), (3, 2), (12, 2)]);
    let first = layout.layer(1).ok_or("layer 1")?;
    let of = |expert: u64| first.base_offset() + first.record_size() * expert + 7;

    // A changed byte in a record the rule names is refused, naming the layer and the expert.
    let mut bytes = std::fs::read(&store_path)?;
    let named_at = usize::try_from(of(1))?;
    bytes[named_at] ^= 0x01;
    std::fs::write(&store_path, &bytes)?;
    let store = ExpertStore::open(&store_path)?;
    match verify_store(&store, &gguf, ExpertSample::OnePerLayer) {
        Err(StoreError::RecordMismatch {
            layer: 1,
            expert: 1,
            ..
        }) => {}
        other => return Err(format!("expected a record mismatch, got {other:?}").into()),
    }

    // A changed byte in a record the rule does not name passes the sample, which is why
    // nothing but the whole store's check proves every record; the sample's pages of the GGUF
    // are told to be not needed either way.
    bytes[named_at] ^= 0x01;
    let other_at = usize::try_from(of(2))?;
    bytes[other_at] ^= 0x01;
    std::fs::write(&store_path, &bytes)?;
    let store = ExpertStore::open(&store_path)?;
    let report = verify_store(&store, &gguf, ExpertSample::OnePerLayer)?;
    assert_eq!(report.records, 3);
    release_gguf_pages(&store, &gguf, ExpertSample::OnePerLayer)?;
    assert!(matches!(
        verify_store(&store, &gguf, ExpertSample::All),
        Err(StoreError::RecordMismatch {
            layer: 1,
            expert: 2,
            ..
        })
    ));
    Ok(())
}

#[test]
fn open_rejects_a_damaged_header_or_index() -> TestResult {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("bad.k3xs");
    let damage = |at: usize, value: u8| -> Result<StoreError, Box<dyn std::error::Error>> {
        let mut bytes = REFERENCE_STORE.to_vec();
        bytes[at] = value;
        std::fs::write(&path, &bytes)?;
        ExpertStore::open(&path)
            .err()
            .ok_or_else(|| format!("byte {at} = {value} was accepted").into())
    };
    assert!(
        matches!(damage(0, b'X')?, StoreError::BadHeader(_)),
        "magic"
    );
    assert!(matches!(damage(4, 2)?, StoreError::BadHeader(_)), "version");
    assert!(
        matches!(damage(16, 1)?, StoreError::BadHeader(_)),
        "alignment"
    );
    // Layer 1's record size (index entry 0, byte 40) no longer matches its parts.
    assert!(matches!(
        damage(4096 + 41, 0x30)?,
        StoreError::BadEntry { layer: 1, .. }
    ));
    // Layer 3's base offset (entry 1, byte 48) no longer follows layer 1's records.
    assert!(matches!(
        damage(4096 + 64 + 49, 0x77)?,
        StoreError::BadEntry { layer: 3, .. }
    ));

    let patch = |at: usize, value: &[u8]| -> Result<StoreError, Box<dyn std::error::Error>> {
        let mut bytes = REFERENCE_STORE.to_vec();
        bytes[at..at + value.len()].copy_from_slice(value);
        std::fs::write(&path, &bytes)?;
        ExpertStore::open(&path)
            .err()
            .ok_or_else(|| format!("bytes at {at} = {value:?} were accepted").into())
    };
    // Layer 12's up size (entry 2, byte 24) at u64::MAX: the part sizes no longer add up.
    assert!(matches!(
        patch(4096 + 128 + 24, &u64::MAX.to_le_bytes())?,
        StoreError::BadEntry {
            layer: 12,
            reason: "part sizes overflow"
        }
    ));
    // Layer 12 is gateless; a gate type with zero gate bytes (entry 2, byte 4) is malformed.
    assert!(matches!(
        patch(4096 + 128 + 4, &[8])?,
        StoreError::BadEntry { layer: 12, .. }
    ));
    // Junk between the header and the index, or between the index and the records.
    assert!(matches!(patch(100, &[1])?, StoreError::BadHeader(_)));
    assert!(matches!(
        patch(4096 + 3 * 64 + 5, &[1])?,
        StoreError::BadHeader(_)
    ));
    // A records offset that does not follow the index: refused from the header alone, before
    // a reader allocates for the head.
    assert!(matches!(
        patch(32, &4096u64.to_le_bytes())?,
        StoreError::BadHeader(_)
    ));

    let mut short = REFERENCE_STORE.to_vec();
    short.truncate(short.len() - 4096);
    std::fs::write(&path, &short)?;
    assert!(matches!(
        ExpertStore::open(&path),
        Err(StoreError::BadHeader(_))
    ));
    Ok(())
}

/// Plans the store of a single-file GGUF holding `tensors`.
fn plan_of(
    tensors: &[Tensor],
) -> Result<Result<StoreLayout, StoreError>, Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let payloads = tensors
        .iter()
        .map(|t| Ok(payload(7, t.ggml_type.tensor_byte_len(t.dims)?)))
        .collect::<Result<Vec<_>, fwe_formats::gguf::GgufError>>()?;
    let data: Vec<GgufTensorData<'_>> = tensors
        .iter()
        .zip(&payloads)
        .map(|(t, p)| GgufTensorData {
            name: t.name,
            dims: t.dims,
            ggml_type: t.ggml_type,
            payload: p,
        })
        .collect();
    let path = dir.path().join("one.gguf");
    write_gguf_file(&path, &[GgufKv::Str("general.architecture", "tiny")], &data)?;
    Ok(StoreLayout::plan(&ShardedGgufFile::open(&path)?))
}

const fn q8(name: &'static str, dims: &'static [u64]) -> Tensor {
    Tensor {
        name,
        dims,
        ggml_type: GgmlType::Q8_0,
    }
}

#[test]
fn plan_rejects_what_it_cannot_pack() -> TestResult {
    let expect = |tensors: &[Tensor], what: &str, ok: fn(&StoreError) -> bool| -> TestResult {
        match plan_of(tensors)? {
            Err(err) if ok(&err) => Ok(()),
            other => Err(format!("{what}: got {other:?}").into()),
        }
    };
    expect(
        &[
            q8("blk.2.ffn_gate_exps.weight", &[32, 2, 3]),
            q8("blk.2.ffn_up_exps.weight", &[32, 2, 3]),
        ],
        "no down",
        |e| matches!(e, StoreError::IncompleteLayer { layer: 2 }),
    )?;
    expect(
        &[q8("blk.2.ffn_gate_exps.weight", &[32, 2, 3])],
        "gate only",
        |e| matches!(e, StoreError::IncompleteLayer { layer: 2 }),
    )?;
    expect(
        &[
            q8("blk.2.ffn_up_exps.weight", &[32, 2, 3]),
            q8("blk.2.ffn_down_exps.weight", &[32, 2, 4]),
        ],
        "expert counts inside a layer",
        |e| matches!(e, StoreError::ExpertCountMismatch { layer: 2 }),
    )?;
    expect(
        &[
            q8("blk.2.ffn_up_exps.weight", &[32, 2, 3]),
            q8("blk.2.ffn_down_exps.weight", &[32, 2, 3]),
            q8("blk.4.ffn_up_exps.weight", &[32, 2, 4]),
            q8("blk.4.ffn_down_exps.weight", &[32, 2, 4]),
        ],
        "expert counts across layers",
        |e| matches!(e, StoreError::ExpertCountMismatch { layer: 4 }),
    )?;
    expect(
        &[q8("blk.2.ffn_up_exps.weight", &[32, 6])],
        "two-dimensional expert tensor",
        |e| matches!(e, StoreError::BadExpertTensor { .. }),
    )?;
    for name in [
        "blk.07.ffn_up_exps.weight",
        "blk.4294967296.ffn_up_exps.weight",
        "blk.x.ffn_up_exps.weight",
    ] {
        let tensors = [q8(name, &[32, 2, 3])];
        match plan_of(&tensors)? {
            Err(StoreError::BadExpertTensor { tensor, .. }) => assert_eq!(tensor, name),
            other => return Err(format!("{name}: got {other:?}").into()),
        }
    }
    expect(&[q8("blk.2.ffn_up.weight", &[32, 2])], "no experts", |e| {
        matches!(e, StoreError::NoExperts)
    })?;
    Ok(())
}

/// Writes the fixture GGUF to the system temp directory so the reference repacker can be run on
/// it: `repack-experts.py --gguf <dir>/tiny-00001-of-00002.gguf --out tests/data/tiny.k3xs`.
#[test]
#[ignore = "writes the fixture GGUF for the reference repacker"]
fn write_reference_inputs() -> TestResult {
    let dir = std::env::temp_dir().join("fwe-expert-store-fixture");
    std::fs::create_dir_all(&dir)?;
    println!("{}", write_fixture(&dir)?.display());
    Ok(())
}
