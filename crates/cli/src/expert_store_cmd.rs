//! `fwe pack-experts`, `fwe inspect-store` and `fwe verify-store`: the K3XS v1 expert store.

use std::num::NonZeroU32;
use std::path::Path;

use fwe_formats::expert_store::{
    ExpertMatrix, ExpertSample, ExpertStore, StoreError, StoreLayout, verify_store,
    write_store_file,
};
use fwe_formats::gguf::ShardedGgufFile;

/// Packs every routed expert of a (split) GGUF into a new store.
pub(crate) fn cmd_pack_experts(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let [gguf, out] = args else {
        return Err("usage: fwe pack-experts <first-shard.gguf> <out.k3xs>".into());
    };
    let out = Path::new(out);
    let gguf = ShardedGgufFile::open(Path::new(gguf))?;
    let layout = StoreLayout::plan(&gguf)?;
    print_layout(&layout);
    match write_store_file(&gguf, &layout, out) {
        Err(StoreError::Io(err)) if err.kind() == std::io::ErrorKind::AlreadyExists => {
            return Err(format!("{} already exists; refusing to overwrite", out.display()).into());
        }
        other => other?,
    }
    println!("wrote {} ({} bytes)", out.display(), layout.total_bytes());
    Ok(())
}

/// Prints a store's header and index after validating them.
pub(crate) fn cmd_inspect_store(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let [path] = args else {
        return Err("usage: fwe inspect-store <store.k3xs>".into());
    };
    let store = ExpertStore::open(Path::new(path))?;
    print_layout(store.layout());
    Ok(())
}

/// Checks a store against its GGUF: the layout exactly, then record bytes.
pub(crate) fn cmd_verify_store(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let usage = "usage: fwe verify-store <store.k3xs> <first-shard.gguf> [--per-layer N]";
    let (store, gguf, sample) = match args {
        [store, gguf] => (store, gguf, ExpertSample::All),
        [store, gguf, flag, n] if flag == "--per-layer" => match n.parse::<NonZeroU32>() {
            Ok(n) => (store, gguf, ExpertSample::PerLayer(n)),
            Err(_) => {
                return Err(format!("--per-layer takes a count of at least 1\n{usage}").into());
            }
        },
        _ => return Err(usage.into()),
    };
    let store = ExpertStore::open(Path::new(store))?;
    let gguf = ShardedGgufFile::open(Path::new(gguf))?;
    let report = verify_store(&store, &gguf, sample)?;
    println!(
        "verify-store OK: layout equals the GGUF plan; {} records in {} layers byte-equal ({} bytes)",
        report.records, report.layers, report.bytes
    );
    Ok(())
}

fn print_layout(layout: &StoreLayout) {
    println!(
        "K3XS v1: {} MoE layers x {} experts, records from {}, {} bytes",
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
