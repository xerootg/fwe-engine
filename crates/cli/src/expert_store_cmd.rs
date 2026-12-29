//! `fwe pack-experts`, `fwe inspect-store`, `fwe verify-store`, `fwe pack-fpga-experts`,
//! and `fwe verify-fpga-store`: the `K3XS` (row-major GGML) and `FBXS` (4-row-interleaved
//! FPGA `IQ4_XS` burst) v1 expert stores.

use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::num::NonZeroU32;
use std::path::Path;

use fwe_backend_fpga::{
    FPGA_ROWS_PER_GROUP, burst_weight_byte_len, repack_iq4_xs_burst_4row, unpack_iq4_xs_burst_4row,
};
use fwe_core::quant::{IQ4_XS_BLOCK_BYTES, Iq4XsBlock, QK_K};
use fwe_formats::expert_store::{
    ExpertMatrix, ExpertSample, ExpertStore, FPGA_BURST_STORE_MAGIC, STORE_MAGIC, StoreError,
    StoreLayer, StoreLayout, VerifyReport, first_layout_difference, sampled, store_file_capacity,
    verify_store, write_store_file,
};
use fwe_formats::gguf::{GgmlType, ShardedGgufFile};

/// Packs every routed expert of a (split) GGUF into a new `K3XS` store.
pub(crate) fn cmd_pack_experts(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let [gguf, out] = args else {
        return Err("usage: fwe pack-experts <first-shard.gguf> <out.k3xs>".into());
    };
    let out = Path::new(out);
    let gguf = ShardedGgufFile::open(Path::new(gguf))?;
    let layout = StoreLayout::plan(&gguf)?;
    print_layout("K3XS", &layout);
    match write_store_file(&gguf, &layout, out) {
        Err(StoreError::Io(err)) if err.kind() == std::io::ErrorKind::AlreadyExists => {
            return Err(format!("{} already exists; refusing to overwrite", out.display()).into());
        }
        other => other?,
    }
    println!("wrote {} ({} bytes)", out.display(), layout.total_bytes());
    Ok(())
}

/// Packs every `IQ4_XS` routed expert of a (split) GGUF into an `FBXS` 4-row-interleaved FPGA
/// burst store file or blank raw block partition (e.g. `/dev/disk/by-partlabel/fwe-fpga-burst`).
pub(crate) fn cmd_pack_fpga_experts(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let [gguf, out] = args else {
        return Err("usage: fwe pack-fpga-experts <first-shard.gguf> <out.fbxs>".into());
    };
    let out = Path::new(out);
    let gguf = ShardedGgufFile::open(Path::new(gguf))?;
    let layout = StoreLayout::plan(&gguf)?;
    print_layout("FBXS", &layout);
    match write_fpga_burst_store_file(&gguf, &layout, out) {
        Err(StoreError::Io(err)) if err.kind() == std::io::ErrorKind::AlreadyExists => {
            return Err(format!("{} already exists; refusing to overwrite", out.display()).into());
        }
        other => other?,
    }
    println!("wrote {} ({} bytes)", out.display(), layout.total_bytes());
    Ok(())
}

/// Prints a store's header and index after validating them (`K3XS` or `FBXS`).
pub(crate) fn cmd_inspect_store(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let [path] = args else {
        return Err("usage: fwe inspect-store <store.k3xs|store.fbxs>".into());
    };
    let file = File::open(Path::new(path))?;
    let mut magic = [0u8; 4];
    read_at_exact(&file, &mut magic, 0)?;
    if magic == FPGA_BURST_STORE_MAGIC {
        let layout = StoreLayout::read_from_with_magic(&file, FPGA_BURST_STORE_MAGIC)?;
        print_layout("FBXS", &layout);
    } else {
        let store = ExpertStore::open(Path::new(path))?;
        print_layout("K3XS", store.layout());
    }
    Ok(())
}

/// Checks a `K3XS` store against its GGUF: the layout exactly, then record bytes.
pub(crate) fn cmd_verify_store(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let usage = "usage: fwe verify-store <store.k3xs> <first-shard.gguf> [--per-layer N]";
    let (store, gguf, sample) = parse_verify_args(args, usage)?;
    let store = ExpertStore::open(Path::new(store))?;
    let gguf = ShardedGgufFile::open(Path::new(gguf))?;
    let report = verify_store(&store, &gguf, sample)?;
    println!(
        "verify-store OK: layout equals the GGUF plan; {} records in {} layers byte-equal ({} bytes)",
        report.records, report.layers, report.bytes
    );
    Ok(())
}

/// Checks an `FBXS` 4-row-interleaved FPGA burst store against its GGUF by unpacking every
/// sampled burst record via [`unpack_iq4_xs_burst_4row`] and comparing byte-for-byte with the GGUF.
pub(crate) fn cmd_verify_fpga_store(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let usage = "usage: fwe verify-fpga-store <store.fbxs> <first-shard.gguf> [--per-layer N]";
    let (store_path, gguf_path, sample) = parse_verify_args(args, usage)?;
    let gguf = ShardedGgufFile::open(Path::new(gguf_path))?;
    let report = verify_fpga_burst_store(Path::new(store_path), &gguf, sample)?;
    println!(
        "verify-fpga-store OK: layout equals the GGUF plan; {} burst records in {} layers unpacked byte-equal ({} bytes)",
        report.records, report.layers, report.bytes
    );
    Ok(())
}

fn parse_verify_args<'a>(
    args: &'a [String],
    usage: &str,
) -> Result<(&'a str, &'a str, ExpertSample), Box<dyn std::error::Error>> {
    match args {
        [store, gguf] => Ok((store, gguf, ExpertSample::All)),
        [store, gguf, flag, n] if flag == "--per-layer" => match n.parse::<NonZeroU32>() {
            Ok(n) => Ok((store, gguf, ExpertSample::PerLayer(n))),
            Err(_) => Err(format!("--per-layer takes a count of at least 1\n{usage}").into()),
        },
        _ => Err(usage.into()),
    }
}

#[derive(Debug, Clone, Copy)]
struct MatrixBurstGeometry {
    nb: usize,
    rows: usize,
    byte_len: usize,
}

fn resolve_matrix_burst_geometry(
    gguf: &ShardedGgufFile,
    layer: &StoreLayer,
    matrix: ExpertMatrix,
    n_expert: u32,
) -> Result<Option<MatrixBurstGeometry>, StoreError> {
    let Some(part) = layer.part(matrix) else {
        return Ok(None);
    };
    let name = layer.tensor_name(matrix);
    if part.ggml_type() != GgmlType::Iq4Xs {
        return Err(StoreError::BadExpertTensor {
            tensor: name,
            reason: "FBXS FPGA burst store requires IQ4_XS expert tensors",
        });
    }
    let info = gguf
        .tensor(&name)
        .ok_or_else(|| StoreError::BadExpertTensor {
            tensor: name.clone(),
            reason: "expert tensor missing from GGUF",
        })?;
    let dims = info.dims();
    if dims.len() != 3 || dims[2] != u64::from(n_expert) {
        return Err(StoreError::BadExpertTensor {
            tensor: name,
            reason: "expert tensor must be 3D [in_dim, out_dim, n_expert]",
        });
    }
    let in_dim = usize::try_from(dims[0]).map_err(|_| StoreError::SizeOverflow)?;
    let rows = usize::try_from(dims[1]).map_err(|_| StoreError::SizeOverflow)?;
    if in_dim == 0
        || !in_dim.is_multiple_of(QK_K)
        || rows == 0
        || !rows.is_multiple_of(FPGA_ROWS_PER_GROUP)
    {
        return Err(StoreError::BadExpertTensor {
            tensor: name,
            reason: "expert dims must be multiples of 256 (in_dim) and 4 (rows)",
        });
    }
    let nb = in_dim / QK_K;
    let byte_len = burst_weight_byte_len(nb, rows).map_err(|_| StoreError::BadExpertTensor {
        tensor: name.clone(),
        reason: "expert super-block count exceeds FPGA_MAX_SUPER_BLOCKS",
    })?;
    if byte_len as u64 != part.bytes() {
        return Err(StoreError::BadExpertTensor {
            tensor: name,
            reason: "IQ4_XS byte length does not match 3D tensor dimensions",
        });
    }
    Ok(Some(MatrixBurstGeometry { nb, rows, byte_len }))
}

/// Writes an `FBXS` 4-row-interleaved FPGA burst store to a new regular file or blank raw block
/// partition, refusing to overwrite an existing regular file or an already-populated `K3XS`/`FBXS`
/// block partition.
pub(crate) fn write_fpga_burst_store_file(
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
        let f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .map_err(StoreError::Io)?;
        let (cap, _) = store_file_capacity(&f).map_err(StoreError::Io)?;
        if cap < layout.total_bytes() {
            return Err(StoreError::Io(std::io::Error::new(
                std::io::ErrorKind::StorageFull,
                format!(
                    "block device capacity ({cap} B) is smaller than FBXS store ({} B)",
                    layout.total_bytes()
                ),
            )));
        }
        let mut magic = [0u8; 4];
        read_at_exact(&f, &mut magic, 0)?;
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
        let mut out = BufWriter::with_capacity(8 * 1024 * 1024, file);
        write_fpga_burst_store(gguf, layout, &mut out)?;
        let file = out
            .into_inner()
            .map_err(|e| StoreError::Io(e.into_error()))?;
        file.sync_all().map_err(StoreError::Io)
    })();
    if packed.is_err() && !is_block {
        let _ = std::fs::remove_file(path);
    }
    packed
}

pub(crate) fn write_fpga_burst_store(
    gguf: &ShardedGgufFile,
    layout: &StoreLayout,
    out: &mut impl Write,
) -> Result<(), StoreError> {
    out.write_all(&layout.encode_head_with_magic(FPGA_BURST_STORE_MAGIC)?)
        .map_err(StoreError::Io)?;

    let mut raw_buf: Vec<u8> = Vec::new();
    let mut blocks_buf: Vec<Iq4XsBlock> = Vec::new();
    let mut record: Vec<u8> = Vec::new();

    for layer in layout.layers() {
        let geoms = [
            (
                ExpertMatrix::Gate,
                resolve_matrix_burst_geometry(gguf, layer, ExpertMatrix::Gate, layout.n_expert())?,
            ),
            (
                ExpertMatrix::Up,
                resolve_matrix_burst_geometry(gguf, layer, ExpertMatrix::Up, layout.n_expert())?,
            ),
            (
                ExpertMatrix::Down,
                resolve_matrix_burst_geometry(gguf, layer, ExpertMatrix::Down, layout.n_expert())?,
            ),
        ];
        let rec_size =
            usize::try_from(layer.record_size()).map_err(|_| StoreError::SizeOverflow)?;
        record.clear();
        record.resize(rec_size, 0);

        for expert in 0..u64::from(layout.n_expert()) {
            record.fill(0);
            for (matrix, geom_opt) in geoms {
                let (Some(geom), Some(range)) = (geom_opt, layer.part_range(matrix)) else {
                    continue;
                };
                let start = usize::try_from(range.start).map_err(|_| StoreError::SizeOverflow)?;
                let end = usize::try_from(range.end).map_err(|_| StoreError::SizeOverflow)?;
                raw_buf.resize(geom.byte_len, 0);
                let src_off = (geom.byte_len as u64)
                    .checked_mul(expert)
                    .ok_or(StoreError::SizeOverflow)?;
                gguf.read_tensor_slice_at(&layer.tensor_name(matrix), src_off, &mut raw_buf)
                    .map_err(StoreError::Gguf)?;

                blocks_buf.clear();
                blocks_buf.reserve(geom.rows * geom.nb);
                for chunk in raw_buf.as_chunks::<IQ4_XS_BLOCK_BYTES>().0 {
                    blocks_buf.push(Iq4XsBlock::from_array(chunk));
                }
                repack_iq4_xs_burst_4row(&blocks_buf, geom.nb, geom.rows, &mut record[start..end])
                    .map_err(|_| StoreError::BadExpertTensor {
                        tensor: layer.tensor_name(matrix),
                        reason: "failed to repack IQ4_XS expert into 4-row burst order",
                    })?;
            }
            out.write_all(&record).map_err(StoreError::Io)?;
        }
    }
    out.flush().map_err(StoreError::Io)
}

pub(crate) fn verify_fpga_burst_store(
    store_path: &Path,
    gguf: &ShardedGgufFile,
    sample: ExpertSample,
) -> Result<VerifyReport, StoreError> {
    let expected = StoreLayout::plan(gguf)?;
    let file = File::open(store_path).map_err(StoreError::Io)?;
    let actual = StoreLayout::read_from_with_magic(&file, FPGA_BURST_STORE_MAGIC)?;
    first_layout_difference(&expected, &actual)?;

    let mut report = VerifyReport {
        layers: expected.layers().len(),
        records: 0,
        bytes: 0,
    };
    let mut got_record: Vec<u8> = Vec::new();
    let mut want_part: Vec<u8> = Vec::new();
    let mut unpacked_part: Vec<u8> = Vec::new();

    for (layer, expert) in sampled(&expected, sample) {
        let rec = actual.record(layer.layer(), expert)?;
        let rec_size = usize::try_from(rec.bytes()).map_err(|_| StoreError::SizeOverflow)?;
        got_record.resize(rec_size, 0);
        read_at_exact(&file, &mut got_record, rec.offset())?;

        for matrix in [ExpertMatrix::Gate, ExpertMatrix::Up, ExpertMatrix::Down] {
            let (Some(geom), Some(range)) = (
                resolve_matrix_burst_geometry(gguf, layer, matrix, expected.n_expert())?,
                layer.part_range(matrix),
            ) else {
                continue;
            };
            let start = usize::try_from(range.start).map_err(|_| StoreError::SizeOverflow)?;
            let end = usize::try_from(range.end).map_err(|_| StoreError::SizeOverflow)?;

            let unpacked_blocks =
                unpack_iq4_xs_burst_4row(&got_record[start..end], geom.nb, geom.rows).map_err(
                    |_| StoreError::RecordMismatch {
                        layer: layer.layer(),
                        expert,
                        place: matrix.to_string(),
                        byte: range.start,
                    },
                )?;
            unpacked_part.clear();
            unpacked_part.reserve(geom.byte_len);
            for blk in unpacked_blocks {
                unpacked_part.extend_from_slice(&blk.to_le_bytes());
            }

            want_part.resize(geom.byte_len, 0);
            let src_off = (geom.byte_len as u64)
                .checked_mul(u64::from(expert))
                .ok_or(StoreError::SizeOverflow)?;
            gguf.read_tensor_slice_at(&layer.tensor_name(matrix), src_off, &mut want_part)
                .map_err(StoreError::Gguf)?;

            if let Some(diff_off) = want_part
                .iter()
                .zip(&unpacked_part)
                .position(|(a, b)| a != b)
            {
                return Err(StoreError::RecordMismatch {
                    layer: layer.layer(),
                    expert,
                    place: matrix.to_string(),
                    byte: range.start + diff_off as u64,
                });
            }
        }

        let payload_end =
            usize::try_from(layer.payload_bytes()).map_err(|_| StoreError::SizeOverflow)?;
        if let Some(pad_off) = got_record[payload_end..].iter().position(|&b| b != 0) {
            return Err(StoreError::RecordMismatch {
                layer: layer.layer(),
                expert,
                place: "padding".to_owned(),
                byte: (payload_end + pad_off) as u64,
            });
        }
        report.records += 1;
        report.bytes += rec.bytes();
    }
    Ok(report)
}

fn read_at_exact(file: &File, dst: &mut [u8], offset: u64) -> Result<(), StoreError> {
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

fn print_layout(magic_label: &str, layout: &StoreLayout) {
    println!(
        "{magic_label} v1: {} MoE layers x {} experts, records from {}, {} bytes",
        layout.layers().len(),
        layout.n_expert(),
        layout.records_offset(),
        layout.total_bytes()
    );
    for layer in layout.layers() {
        let part = |m| {
            layer.part(m).map_or_else(
                || "none".to_owned(),
                |p| format!("{:?} {} B", p.ggml_type(), p.bytes()),
            )
        };
        println!(
            "  blk.{}: gate {}, up {}, down {} -> record {} B at {}",
            layer.layer(),
            part(ExpertMatrix::Gate),
            part(ExpertMatrix::Up),
            part(ExpertMatrix::Down),
            layer.record_size(),
            layer.base_offset()
        );
    }
}
