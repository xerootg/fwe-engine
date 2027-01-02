//! `PromptCacheDisk` unit tests: file-format round trips, startup index hygiene, byte-cap
//! and free-space-floor eviction, lock contention, and the find-better selection rule.

use super::*;
use std::collections::VecDeque;
use std::io::Result as IoResult;
use std::sync::Mutex;

fn settings(dir: &Path, limit_bytes: u64, queue_max: usize) -> DiskCacheSettings {
    DiskCacheSettings {
        dir: dir.to_path_buf(),
        limit_bytes,
        min_free_pct: 0.0,
        queue_max,
        stream_min_bytes: 0,
    }
}

fn floor_settings(dir: &Path, min_free_pct: f64) -> DiskCacheSettings {
    DiskCacheSettings {
        min_free_pct,
        ..settings(dir, 0, 0)
    }
}

fn config(dir: &Path, key: &str) -> DiskCacheConfig {
    DiskCacheConfig {
        settings: settings(dir, 0, 0),
        key: key.to_owned(),
    }
}

fn payload(tokens: &[u32], state_len: usize, ckpt_counts: &[usize]) -> DiskSpillPayload {
    payload_with_spans(tokens, &[], state_len, ckpt_counts)
}

fn payload_with_spans(
    tokens: &[u32],
    image_spans: &[ImageSpan],
    state_len: usize,
    ckpt_counts: &[usize],
) -> DiskSpillPayload {
    DiskSpillPayload {
        tokens: tokens.to_vec().into_boxed_slice(),
        image_spans: image_spans.to_vec().into_boxed_slice(),
        state_bytes: vec![0xAB_u8; state_len].into_boxed_slice(),
        checkpoints: ckpt_counts
            .iter()
            .map(|&count| DiskCheckpointBlob {
                token_count: count,
                bytes: vec![0xCD_u8; 4].into_boxed_slice(),
            })
            .collect(),
    }
}

fn collect(reader: &mut dyn Read) -> Result<Vec<u8>, String> {
    let mut buf = Vec::new();
    reader
        .read_to_end(&mut buf)
        .map_err(|err| format!("read failed: {err}"))?;
    Ok(buf)
}

fn disk_files(dir: &Path, ext: &str) -> Result<Vec<std::path::PathBuf>, std::io::Error> {
    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|entry| {
            let path = entry.ok()?.path();
            let name = path.file_name()?.to_str()?.to_owned();
            parse_entry_name(&name, ext).map(|_| path)
        })
        .collect();
    files.sort();
    Ok(files)
}

#[test]
fn parse_entry_name_accepts_only_lower_hex_pc_files() {
    assert_eq!(parse_entry_name("pc-0000000000000001.bin", ".bin"), Some(1));
    assert_eq!(
        parse_entry_name("pc-00000000000000ff.bin", ".bin"),
        Some(0xff)
    );
    assert_eq!(parse_entry_name("pc-0000000000000000.bin", ".bin"), None);
    assert_eq!(parse_entry_name("pc-00000000000000FF.bin", ".bin"), None);
    assert_eq!(
        parse_entry_name("pc-00000000000000ff.tmp", ".tmp"),
        Some(0xff)
    );
    assert_eq!(parse_entry_name("pc-00000000000000ff.bin", ".tmp"), None);
    assert_eq!(parse_entry_name("pc-xyz.bin", ".bin"), None);
    assert_eq!(parse_entry_name("notes.txt", ".bin"), None);
    assert_eq!(parse_entry_name(".lock", ".bin"), None);
}

#[test]
fn spill_round_trips_through_claim() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let disk = PromptCacheDisk::open(config(dir.path(), "model-key"))?.ok_or("locked")?;
    let tokens: Vec<u32> = vec![7, 8, 9, 10];
    disk.spill(payload(&tokens, 64, &[2, 3]));
    disk.drain();
    assert_eq!(disk.len(), 1);
    assert_eq!(disk.seq_next(), 2);
    let bin_files = disk_files(dir.path(), ".bin")?;
    assert_eq!(bin_files.len(), 1);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&bin_files[0])?.permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "published entry file must have 0600 mode");
    }
    assert!(disk_files(dir.path(), ".tmp")?.is_empty());

    let mut claimed = disk.claim(1).ok_or("claim")?;
    assert_eq!(claimed.tokens(), &tokens[..]);
    assert_eq!(claimed.checkpoint_lengths(), &[2, 3]);
    let state = claimed.read_state(&mut collect)?;
    assert_eq!(state.len(), 64);
    assert!(state.iter().all(|&b| b == 0xAB));
    assert_eq!(claimed.read_checkpoint(0, &mut collect)?, vec![0xCD_u8; 4]);
    assert_eq!(claimed.read_checkpoint(1, &mut collect)?, vec![0xCD_u8; 4]);
    claimed.finish()?;
    drop(claimed);
    assert_eq!(disk.len(), 0, "the claimed entry left the index");
    assert!(
        disk_files(dir.path(), ".bin")?.is_empty(),
        "the claimed file is unlinked"
    );
    Ok(())
}

#[test]
fn index_deletes_invalid_files_and_keeps_unrelated_ones() -> Result<(), Box<dyn std::error::Error>>
{
    let dir = tempfile::tempdir()?;
    // A valid entry, so the cache holds exactly one usable file before the seeding.
    let good = PromptCacheDisk::open(config(dir.path(), "model-key"))?.ok_or("locked")?;
    good.spill(payload(&[1, 2, 3], 32, &[]));
    good.drain();
    drop(good);

    // A foreign-format file ("LPCD", version 4).
    let foreign = dir.path().join("pc-00000000000000ff.bin");
    std::fs::write(
        &foreign,
        0x4443504c_u32
            .to_le_bytes()
            .into_iter()
            .chain(4_u32.to_le_bytes())
            .collect::<Vec<u8>>(),
    )?;
    // Valid-header files above the `MAX_INDEXED_SEQ` (`2^62`) startup ceiling — including
    // `MAX_INDEXED_SEQ + 1`, `MAX_ENTRY_SEQ` (`2^63 - 1`), `u64::MAX - 1`, and `u64::MAX`
    // — must be deleted on startup so they neither overflow `seq_next` nor leave fewer
    // than `2^62 - 1` allocatable sequence numbers after a restart.
    let over_index_seq_path = {
        let mut writer = EntryFileWriter::create(
            dir.path(),
            MAX_INDEXED_SEQ + 1,
            "model-key",
            &[15, 16],
            &[],
            8,
            &[],
        )?;
        writer.write_blob(&[0_u8; 8])?;
        writer.finish_body()?;
        writer.publish()?;
        entry_name(dir.path(), MAX_INDEXED_SEQ + 1, ".bin")
    };
    let alloc_ceil_seq_path = {
        let mut writer = EntryFileWriter::create(
            dir.path(),
            MAX_ENTRY_SEQ,
            "model-key",
            &[17, 18],
            &[],
            8,
            &[],
        )?;
        writer.write_blob(&[0_u8; 8])?;
        writer.finish_body()?;
        writer.publish()?;
        entry_name(dir.path(), MAX_ENTRY_SEQ, ".bin")
    };
    let max_seq_path = {
        let mut writer =
            EntryFileWriter::create(dir.path(), u64::MAX, "model-key", &[11, 12], &[], 8, &[])?;
        writer.write_blob(&[0_u8; 8])?;
        writer.finish_body()?;
        writer.publish()?;
        entry_name(dir.path(), u64::MAX, ".bin")
    };
    let penult_seq_path = {
        let mut writer = EntryFileWriter::create(
            dir.path(),
            u64::MAX - 1,
            "model-key",
            &[13, 14],
            &[],
            8,
            &[],
        )?;
        writer.write_blob(&[0_u8; 8])?;
        writer.finish_body()?;
        writer.publish()?;
        entry_name(dir.path(), u64::MAX - 1, ".bin")
    };
    // A file written with another cache key (by hand, so no other cache may open here).
    let other = {
        let mut writer =
            EntryFileWriter::create(dir.path(), 2, "another-model", &[5, 6], &[], 8, &[])?;
        writer.write_blob(&[0_u8; 8])?;
        writer.finish_body()?;
        writer.publish()?;
        entry_name(dir.path(), 2, ".bin")
    };
    // A truncated file.
    let truncated = entry_name(dir.path(), 3, ".bin");
    {
        let mut writer = EntryFileWriter::create(dir.path(), 3, "model-key", &[7], &[], 8, &[])?;
        writer.write_blob(&[0_u8; 8])?;
        writer.finish_body()?;
        writer.publish()?;
    }
    let full_len = std::fs::metadata(&truncated)?.len();
    let file = std::fs::OpenOptions::new().write(true).open(&truncated)?;
    file.set_len(full_len - 8)?;
    drop(file);
    // An unfinished write.
    std::fs::write(entry_name(dir.path(), 4, ".tmp"), b"junk")?;
    // An unrelated file the index must never touch.
    std::fs::write(dir.path().join("notes.txt"), b"keep me")?;

    let disk = PromptCacheDisk::open(config(dir.path(), "model-key"))?.ok_or("locked")?;
    assert_eq!(disk.len(), 1, "only the valid entry indexes");
    assert_eq!(
        disk.seq_next(),
        2,
        "above-ceiling sequence files did not advance or stall seq_next"
    );
    assert!(!foreign.exists(), "the foreign-format file is deleted");
    assert!(
        !over_index_seq_path.exists(),
        "the MAX_INDEXED_SEQ + 1 sequence file is deleted"
    );
    assert!(
        !alloc_ceil_seq_path.exists(),
        "the MAX_ENTRY_SEQ sequence file is deleted on startup so writes still have headroom"
    );
    assert!(
        !max_seq_path.exists(),
        "the u64::MAX sequence file is deleted"
    );
    assert!(
        !penult_seq_path.exists(),
        "the u64::MAX - 1 sequence file is deleted"
    );
    assert!(!other.exists(), "the other-key file is deleted");
    assert!(!truncated.exists(), "the truncated file is deleted");
    assert!(
        !entry_name(dir.path(), 4, ".tmp").exists(),
        "the leftover staged file is deleted"
    );
    assert!(
        dir.path().join("notes.txt").is_file(),
        "unrelated files stay"
    );
    // Subsequent writes succeed normally after above-ceiling files were cleaned, and
    // pushing `seq_next` past `MAX_ENTRY_SEQ` drops writes cleanly instead of wrapping.
    disk.spill(payload(&[21, 22], 16, &[]));
    disk.drain();
    assert_eq!(disk.len(), 2);
    disk.set_seq_next_for_test(MAX_ENTRY_SEQ + 1);
    disk.spill(payload(&[31, 32], 16, &[]));
    disk.drain();
    assert!(disk.begin_stream(&[41, 42], &[], 16, &[])?.is_none());
    assert_eq!(
        disk.len(),
        2,
        "exhausted sequence space refuses new writes rather than wrapping"
    );

    // An entry at exactly `MAX_INDEXED_SEQ` (`2^62`) IS accepted at startup and leaves
    // runtime headroom (`seq_next == MAX_INDEXED_SEQ + 1 <= MAX_ENTRY_SEQ`) for new writes.
    let edge_dir = tempfile::tempdir()?;
    {
        let mut writer = EntryFileWriter::create(
            edge_dir.path(),
            MAX_INDEXED_SEQ,
            "model-key",
            &[51, 52],
            &[],
            8,
            &[],
        )?;
        writer.write_blob(&[0_u8; 8])?;
        writer.finish_body()?;
        writer.publish()?;
    }
    let edge_disk = PromptCacheDisk::open(config(edge_dir.path(), "model-key"))?.ok_or("locked")?;
    assert_eq!(
        edge_disk.len(),
        1,
        "MAX_INDEXED_SEQ itself indexes cleanly on startup"
    );
    assert_eq!(edge_disk.seq_next(), MAX_INDEXED_SEQ + 1);
    edge_disk.spill(payload(&[61, 62], 16, &[]));
    edge_disk.drain();
    assert_eq!(
        edge_disk.len(),
        2,
        "new writes succeed above MAX_INDEXED_SEQ"
    );
    Ok(())
}

#[test]
fn byte_cap_evicts_oldest_and_skips_an_oversize_entry() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let size = |tokens: &[u32], state: usize| -> u64 {
        expected_file_size("model-key", tokens, &[], state as u64, &[]).unwrap_or(0)
    };
    let a_tokens = [1_u32];
    let b_tokens = [2_u32];
    let c_tokens = [3_u32];
    let a_size = size(&a_tokens, 32);
    let b_size = size(&b_tokens, 32);
    let c_size = size(&c_tokens, 100);
    let cap = a_size + b_size + c_size - 1;

    let disk = PromptCacheDisk::open(DiskCacheConfig {
        settings: settings(dir.path(), cap, 0),
        key: "model-key".to_owned(),
    })?
    .ok_or("locked")?;
    disk.spill(payload(&a_tokens, 32, &[]));
    disk.drain();
    disk.spill(payload(&b_tokens, 32, &[]));
    disk.drain();
    assert_eq!(disk.len(), 2);
    assert_eq!(disk.total_bytes(), a_size + b_size);

    // C fits the cap only after the oldest entry (A) is evicted.
    disk.spill(payload(&c_tokens, 100, &[]));
    disk.drain();
    assert_eq!(disk.len(), 2);
    assert_eq!(disk.total_bytes(), b_size + c_size);
    assert!(
        !entry_name(dir.path(), 1, ".bin").exists(),
        "oldest deleted first"
    );
    assert!(entry_name(dir.path(), 2, ".bin").is_file());
    assert!(entry_name(dir.path(), 3, ".bin").is_file());

    // Exact cap equality: an entry whose size equals `limit_bytes` fits, and two entries
    // whose sum equals `limit_bytes` both stay without evicting the older one.
    let exact_one_dir = tempfile::tempdir()?;
    let exact_one = PromptCacheDisk::open(DiskCacheConfig {
        settings: settings(exact_one_dir.path(), a_size, 0),
        key: "model-key".to_owned(),
    })?
    .ok_or("locked")?;
    exact_one.spill(payload(&a_tokens, 32, &[]));
    exact_one.drain();
    assert_eq!(exact_one.len(), 1, "entry equal to cap fits");

    let exact_two_dir = tempfile::tempdir()?;
    let exact_two = PromptCacheDisk::open(DiskCacheConfig {
        settings: settings(exact_two_dir.path(), a_size + b_size, 0),
        key: "model-key".to_owned(),
    })?
    .ok_or("locked")?;
    exact_two.spill(payload(&a_tokens, 32, &[]));
    exact_two.spill(payload(&b_tokens, 32, &[]));
    exact_two.drain();
    assert_eq!(exact_two.len(), 2, "sum equal to cap keeps both entries");
    assert_eq!(exact_two.total_bytes(), a_size + b_size);

    Ok(())
}

#[test]
fn an_entry_larger_than_the_cap_is_skipped_without_evicting()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let cap = 500;
    let oversized = PromptCacheDisk::open(DiskCacheConfig {
        settings: settings(dir.path(), cap, 0),
        key: "model-key".to_owned(),
    })?
    .ok_or("locked")?;
    oversized.spill(payload(&[1], 32, &[]));
    oversized.drain();
    let before = oversized.total_bytes();
    oversized.spill(payload(&[2], (cap as usize).saturating_add(64), &[]));
    oversized.drain();
    assert_eq!(
        oversized.total_bytes(),
        before,
        "the oversize entry is skipped, not evicted into"
    );
    assert_eq!(oversized.len(), 1);
    Ok(())
}

#[test]
fn lowering_the_cap_on_restart_trims_the_oldest() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let size = |tokens: &[u32], state: usize| -> u64 {
        expected_file_size("model-key", tokens, &[], state as u64, &[]).unwrap_or(0)
    };
    let one = size(&[1_u32], 32);
    {
        let disk = PromptCacheDisk::open(config(dir.path(), "model-key"))?.ok_or("locked")?;
        disk.spill(payload(&[1], 32, &[]));
        disk.spill(payload(&[2], 32, &[]));
        disk.drain();
        assert_eq!(disk.total_bytes(), one * 2);
    }
    let trimmed = PromptCacheDisk::open(DiskCacheConfig {
        settings: settings(dir.path(), one, 0),
        key: "model-key".to_owned(),
    })?
    .ok_or("locked")?;
    assert_eq!(trimmed.len(), 1, "the oldest entry is trimmed on index");
    assert_eq!(trimmed.total_bytes(), one);
    assert!(entry_name(dir.path(), 2, ".bin").is_file());
    assert!(!entry_name(dir.path(), 1, ".bin").exists());
    Ok(())
}

/// A free-space probe replaying queued answers, falling back to `plenty`.
type SpaceAnswers = Arc<Mutex<VecDeque<FsSpace>>>;
type TestSpaceProbe = Arc<dyn Fn(&Path) -> IoResult<FsSpace> + Send + Sync>;

fn space_probe(answers: SpaceAnswers) -> TestSpaceProbe {
    Arc::new(move |_dir| {
        let mut queue = answers
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        Ok(queue.pop_front().unwrap_or(FsSpace {
            capacity_bytes: 1 << 30,
            available_bytes: 1 << 30,
        }))
    })
}

#[test]
fn free_space_floor_evicts_oldest_until_room() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let size = |tokens: &[u32], state: usize| -> u64 {
        expected_file_size("model-key", tokens, &[], state as u64, &[]).unwrap_or(0)
    };
    let a_size = size(&[1_u32], 4096);
    let b_size = size(&[2_u32], 4096);
    let c_size = size(&[3_u32], 4096);

    let mut disk = PromptCacheDisk::open(DiskCacheConfig {
        settings: floor_settings(dir.path(), 50.0),
        key: "model-key".to_owned(),
    })?
    .ok_or("locked")?;
    disk.set_space_probe_for_test(space_probe(Arc::new(Mutex::new(VecDeque::new()))))?;
    disk.spill(payload(&[1], 4096, &[]));
    disk.spill(payload(&[2], 4096, &[]));
    disk.drain();
    assert_eq!(disk.len(), 2);

    // The floor now needs more room than the filesystem offers: A is evicted, and the
    // re-check (after the eviction freed A's bytes) sees enough space.
    let answers: SpaceAnswers = Arc::new(Mutex::new(
        vec![
            FsSpace {
                capacity_bytes: 10_000,
                available_bytes: a_size + b_size,
            },
            FsSpace {
                capacity_bytes: 10_000,
                available_bytes: a_size + b_size + c_size + 1_000,
            },
        ]
        .into(),
    ));
    disk.set_space_probe_for_test(space_probe(answers))?;
    disk.spill(payload(&[3], 4096, &[]));
    disk.drain();
    assert_eq!(
        disk.len(),
        2,
        "the oldest entry was evicted for the free-space floor"
    );
    assert!(!entry_name(dir.path(), 1, ".bin").exists());
    assert!(entry_name(dir.path(), 2, ".bin").is_file());
    assert!(entry_name(dir.path(), 3, ".bin").is_file());

    // Still below the floor after evicting everything: the entry is dropped.
    let answers: SpaceAnswers = Arc::new(Mutex::new(
        vec![
            FsSpace {
                capacity_bytes: 10_000,
                available_bytes: c_size,
            },
            FsSpace {
                capacity_bytes: 10_000,
                available_bytes: 0,
            },
        ]
        .into(),
    ));
    disk.set_space_probe_for_test(space_probe(answers))?;
    disk.spill(payload(&[4], 4096, &[]));
    disk.drain();
    assert_eq!(
        disk.len(),
        0,
        "the eviction swept every entry trying to make room"
    );
    assert!(
        !entry_name(dir.path(), 4, ".bin").exists(),
        "the dropped entry wrote no file"
    );
    assert!(disk_files(dir.path(), ".tmp")?.is_empty());
    Ok(())
}

#[test]
fn a_hundred_percent_floor_drops_every_entry() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let cache = PromptCacheDisk::open(DiskCacheConfig {
        settings: DiskCacheSettings {
            min_free_pct: 100.0,
            ..settings(dir.path(), 0, 0)
        },
        key: "model-key".to_owned(),
    })?
    .ok_or("locked")?;
    cache.spill(payload(&[1, 2], 64, &[]));
    cache.drain();
    assert_eq!(cache.len(), 0, "no file system is ever 100% free");
    assert!(disk_files(dir.path(), ".bin")?.is_empty());
    assert!(disk_files(dir.path(), ".tmp")?.is_empty());
    Ok(())
}

#[test]
fn a_locked_directory_disables_a_second_cache_without_deleting_files()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let first = PromptCacheDisk::open(config(dir.path(), "model-key"))?.ok_or("locked")?;
    first.spill(payload(&[1, 2], 32, &[]));
    first.drain();
    let second = PromptCacheDisk::open(config(dir.path(), "model-key"))?;
    assert!(
        second.is_none(),
        "the second cache on a locked directory is disabled"
    );
    assert_eq!(first.len(), 1, "the lock holder's entries survive");
    assert_eq!(disk_files(dir.path(), ".bin")?.len(), 1);
    Ok(())
}

#[test]
fn the_background_writer_indexes_queued_spills_in_sequence_order()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let disk = PromptCacheDisk::open(DiskCacheConfig {
        settings: settings(dir.path(), 0, 2),
        key: "model-key".to_owned(),
    })?
    .ok_or("locked")?;
    disk.spill(payload(&[1], 32, &[]));
    disk.spill(payload(&[2], 32, &[]));
    disk.spill(payload(&[3], 32, &[]));
    disk.drain();
    assert_eq!(disk.len(), 3);
    assert_eq!(disk.seq_next(), 4);
    assert_eq!(disk_files(dir.path(), ".bin")?.len(), 3);
    Ok(())
}

#[test]
fn find_better_applies_the_slot_selection_rule() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let disk = PromptCacheDisk::open(config(dir.path(), "model-key"))?.ok_or("locked")?;
    disk.spill(payload(&[10, 11, 12], 32, &[]));
    disk.spill(payload(&[50, 51], 32, &[]));
    disk.drain();
    // An unrelated prompt matches nothing.
    assert_eq!(disk.find_better(&[90, 91, 92], &[], 4096, 4, 0, -1.0), None);
    // A prompt equal to the entry reuses nothing (one token must remain).
    assert_eq!(disk.find_better(&[10, 11, 12], &[], 4096, 4, 0, -1.0), None);
    // A continuing prompt matches, and a running best it does not beat hides it.
    assert_eq!(
        disk.find_better(&[10, 11, 12, 99], &[], 4096, 4, 0, -1.0),
        Some(1)
    );
    assert_eq!(
        disk.find_better(&[10, 11, 12, 99], &[], 4096, 4, 3, 1.0),
        None,
        "the slot's whole-prefix state beats the tied entry"
    );
    // Tied `f_keep == 1.0` with strictly MORE reusable tokens (`3 > 2`) DOES upgrade!
    assert_eq!(
        disk.find_better(&[10, 11, 12, 99], &[], 4096, 4, 2, 1.0),
        Some(1),
        "equal f_keep (1.0 >= 1.0) with larger reusable count (3 > 2) upgrades"
    );
    // An entry the slot could never hold is skipped.
    assert_eq!(
        disk.find_better(&[10, 11, 12, 99], &[], 2, 4, 0, -1.0),
        None
    );
    Ok(())
}

#[test]
fn erase_prefixes_unlinks_superseded_files() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let disk = PromptCacheDisk::open(config(dir.path(), "model-key"))?.ok_or("locked")?;
    disk.spill(payload(&[1, 2], 32, &[]));
    disk.spill(payload(&[1, 2, 3, 4], 32, &[]));
    disk.spill(payload(&[9, 9], 32, &[]));
    disk.drain();
    disk.erase_prefixes(&[1, 2, 3, 4, 5], &[]);
    assert_eq!(
        disk.len(),
        1,
        "every entry the conversation extends is erased"
    );
    assert!(!entry_name(dir.path(), 1, ".bin").exists());
    assert!(!entry_name(dir.path(), 2, ".bin").exists());
    assert!(entry_name(dir.path(), 3, ".bin").is_file());
    Ok(())
}

#[test]
fn a_corrupted_state_blob_fails_its_restore_read() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let disk = PromptCacheDisk::open(config(dir.path(), "model-key"))?.ok_or("locked")?;
    disk.spill(payload(&[1, 2, 3], 64, &[1]));
    disk.drain();
    let path = entry_name(dir.path(), 1, ".bin");
    // Flip one byte inside the state blob (past the header body, its hash, and 8 state
    // bytes).
    let key_len = "model-key".len();
    let header_body = (4 + 4 + 4 + key_len + 8 + 8 + 4 + 4 + 16 + 3 * 4) as u64;
    let flip_at = header_body + DIGEST_LEN + 8;
    let mut bytes = std::fs::read(&path)?;
    bytes[flip_at as usize] ^= 0x5A;
    std::fs::write(&path, bytes)?;

    let mut claimed = disk.claim(1).ok_or("claim")?;
    let err = claimed
        .read_state(&mut collect)
        .err()
        .ok_or("the corrupt state must fail its digest")?;
    drop(claimed);
    assert!(
        err.contains("digest mismatch") || err.contains("byte count"),
        "the failure names the blob: {err}"
    );
    assert!(!path.exists(), "the bad file is gone");
    assert_eq!(disk.len(), 0);
    Ok(())
}

#[test]
fn a_corrupted_header_makes_the_claim_refuse_and_delete() -> Result<(), Box<dyn std::error::Error>>
{
    let dir = tempfile::tempdir()?;
    let disk = PromptCacheDisk::open(config(dir.path(), "model-key"))?.ok_or("locked")?;
    disk.spill(payload(&[1, 2, 3], 64, &[]));
    disk.drain();
    let path = entry_name(dir.path(), 1, ".bin");
    let mut bytes = std::fs::read(&path)?;
    bytes[0] ^= 0x5A;
    std::fs::write(&path, bytes)?;
    assert!(
        disk.claim(1).is_none(),
        "a corrupt header refuses the claim"
    );
    assert!(!path.exists(), "the bad file is deleted");
    assert_eq!(disk.len(), 0);
    Ok(())
}

#[test]
fn a_stream_lease_writes_and_indexes() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let disk = PromptCacheDisk::open(config(dir.path(), "model-key"))?.ok_or("locked")?;
    let tokens: Vec<u32> = vec![4, 5, 6];
    let mut lease = disk
        .begin_stream(&tokens, &[], 48, &[(2, 4), (3, 4)])?
        .ok_or("lease")?;
    {
        let state = vec![0x11_u8; 48];
        let mut sink = lease.blob_sink();
        sink.write_all(&state).map_err(|e| e.to_string())?;
    }
    lease.end_blob()?;
    {
        let mut sink = lease.blob_sink();
        sink.write_all(&[0x22_u8; 4]).map_err(|e| e.to_string())?;
    }
    lease.end_blob()?;
    {
        let mut sink = lease.blob_sink();
        sink.write_all(&[0x33_u8; 4]).map_err(|e| e.to_string())?;
    }
    lease.end_blob()?;
    lease.finish()?;
    assert_eq!(disk.len(), 1);
    let mut claimed = disk.claim(1).ok_or("claim")?;
    assert_eq!(claimed.checkpoint_lengths(), &[2, 3]);
    let state = claimed.read_state(&mut collect)?;
    assert_eq!(state, vec![0x11_u8; 48]);
    assert_eq!(claimed.read_checkpoint(0, &mut collect)?, vec![0x22_u8; 4]);
    assert_eq!(claimed.read_checkpoint(1, &mut collect)?, vec![0x33_u8; 4]);
    claimed.finish()?;
    Ok(())
}

#[test]
fn dropping_an_unfinished_stream_lease_removes_its_staged_file()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let disk = PromptCacheDisk::open(config(dir.path(), "model-key"))?.ok_or("locked")?;
    let lease = disk.begin_stream(&[1, 2], &[], 16, &[])?;
    drop(lease);
    assert!(
        disk_files(dir.path(), ".tmp")?.is_empty(),
        "the stage is cleaned"
    );
    assert!(disk_files(dir.path(), ".bin")?.is_empty());
    assert_eq!(disk.len(), 0);
    Ok(())
}

#[test]
fn an_entry_already_on_disk_is_not_written_twice() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let disk = PromptCacheDisk::open(config(dir.path(), "model-key"))?.ok_or("locked")?;
    disk.spill(payload(&[1, 2, 3], 32, &[]));
    disk.drain();
    disk.spill(payload(&[1, 2, 3], 32, &[]));
    disk.drain();
    disk.spill(payload(&[1], 32, &[]));
    disk.drain();
    assert_eq!(
        disk.len(),
        1,
        "a strict prefix of an indexed entry is skipped"
    );
    Ok(())
}

#[test]
fn writer_and_format_bounds_reject_mismatched_blobs_and_headers()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let disk = PromptCacheDisk::open(config(dir.path(), "model-key"))?.ok_or("locked")?;

    // Header validation bounds: empty tokens, zero state size, oversize key, and invalid
    // checkpoint counts (zero, zero size, past token len, duplicate, descending).
    assert!(expected_file_size("k", &[], &[], 16, &[]).is_none());
    assert!(expected_file_size("k", &[1], &[], 0, &[]).is_none());
    assert!(expected_file_size(&"k".repeat(MAX_KEY_BYTES + 1), &[1], &[], 16, &[]).is_none());
    assert!(expected_file_size("k", &[1, 2], &[], 16, &[(0, 4)]).is_none());
    assert!(expected_file_size("k", &[1, 2], &[], 16, &[(1, 0)]).is_none());
    assert!(expected_file_size("k", &[1, 2], &[], 16, &[(3, 4)]).is_none());
    assert!(expected_file_size("k", &[1, 2, 3], &[], 16, &[(2, 4), (2, 4)]).is_none());
    assert!(expected_file_size("k", &[1, 2, 3], &[], 16, &[(3, 4), (2, 4)]).is_none());
    assert_eq!(
        expected_file_size("k", &[1, 2, 3], &[], 16, &[(2, 4), (3, 4)]),
        Some(4 + 4 + 4 + 1 + 8 + 8 + 4 + 4 + 32 + 12 + 32 + 16 + 32 + 4 + 32 + 4 + 32 + 4)
    );

    // Short blob write is rejected at `end_blob` and removes its `.tmp` file.
    {
        let mut lease = disk.begin_stream(&[1, 2], &[], 16, &[])?.ok_or("lease")?;
        {
            let mut sink = lease.blob_sink();
            sink.write_all(&[0xAA_u8; 15])?;
        }
        assert!(lease.end_blob().is_err(), "short blob write must fail");
    }
    // Oversized blob write is rejected inside `write` and removes its `.tmp` file.
    {
        let mut lease = disk.begin_stream(&[1, 2], &[], 16, &[])?.ok_or("lease")?;
        let mut sink = lease.blob_sink();
        assert!(
            sink.write_all(&[0xBB_u8; 17]).is_err(),
            "blob exceeding declared header size must fail"
        );
    }
    // Unwritten declared checkpoint blob is rejected at `finish` and removes `.tmp`.
    {
        let mut lease = disk
            .begin_stream(&[1, 2], &[], 16, &[(1, 4)])?
            .ok_or("lease")?;
        {
            let mut sink = lease.blob_sink();
            sink.write_all(&[0xCC_u8; 16])?;
        }
        lease.end_blob()?;
        assert!(
            lease.finish().is_err(),
            "missing declared checkpoint blob must fail finish"
        );
    }
    assert!(disk_files(dir.path(), ".tmp")?.is_empty());
    assert!(disk_files(dir.path(), ".bin")?.is_empty());
    assert_eq!(disk.len(), 0);
    Ok(())
}

#[test]
fn find_better_claim_better_floor_errors_and_queue_erasure_cover_edges()
-> Result<(), Box<dyn std::error::Error>> {
    // 1. Quarter-kept checkpoint boundary (0.24 rejected, 0.25 accepted), exact slot_n_ctx,
    //    lower f_keep losing despite higher reusable count, and oldest-first tie-breaking.
    let dir = tempfile::tempdir()?;
    let disk = PromptCacheDisk::open(config(dir.path(), "model-key"))?.ok_or("locked")?;
    let hundred: Vec<u32> = (0..100).collect();
    disk.spill(payload(&hundred, 32, &[24, 25, 60]));
    disk.drain();
    let p24: Vec<u32> = hundred[..24].iter().copied().chain([999]).collect();
    let p25: Vec<u32> = hundred[..25].iter().copied().chain([999]).collect();
    let p60: Vec<u32> = hundred[..60].iter().copied().chain([999]).collect();
    assert_eq!(
        disk.find_better(&p24, &[], 4096, 8, 0, -1.0),
        None,
        "0.24 < 0.25"
    );
    assert_eq!(
        disk.find_better(&p25, &[], 100, 8, 0, -1.0),
        Some(1),
        "exact slot_n_ctx fits"
    );
    assert_eq!(
        disk.find_better(&p25, &[], 99, 8, 0, -1.0),
        None,
        "one below entry len skipped"
    );
    assert_eq!(
        disk.find_better(&p60, &[], 4096, 8, 4, 1.0),
        None,
        "f_keep 0.60 loses to whole-prefix f_keep 1.0 even with 60 > 4 reusable tokens"
    );

    // Oldest-first tie break + `claim_better` skipping a header-corrupt higher-scoring file.
    let tie_dir = tempfile::tempdir()?;
    let tie_disk = PromptCacheDisk::open(config(tie_dir.path(), "model-key"))?.ok_or("locked")?;
    tie_disk.spill(payload(&[1, 2, 3, 70], 32, &[3]));
    tie_disk.spill(payload(&[1, 2, 3, 80], 32, &[3]));
    tie_disk.spill(payload(&[1, 2, 3, 9, 10], 32, &[]));
    tie_disk.drain();
    assert_eq!(
        tie_disk.find_better(&[1, 2, 3, 4], &[], 4096, 8, 0, -1.0),
        Some(1),
        "ties on reusable and f_keep keep the older entry"
    );
    // Corrupt seq 3's header (`[1, 2, 3, 9, 10]`, which scores 5/5 = 1.0 for `[1, 2, 3, 9, 10, 11]`):
    // `claim_better` deletes seq 3 and falls back to seq 1 (checkpoint 3/4 = 0.75).
    let seq3_path = entry_name(tie_dir.path(), 3, ".bin");
    let mut seq3_bytes = std::fs::read(&seq3_path)?;
    seq3_bytes[0] ^= 0xFF;
    std::fs::write(&seq3_path, seq3_bytes)?;
    let fallback = tie_disk
        .claim_better(&[1, 2, 3, 9, 10, 11], &[], 4096, 8, 0, -1.0)
        .ok_or("claim_better must skip corrupt seq 3 and claim seq 1")?;
    assert_eq!(fallback.tokens(), &[1, 2, 3, 70]);
    assert!(
        !seq3_path.exists(),
        "corrupt seq 3 unlinked on failed claim"
    );

    // 2. Free-space probe: exact equality passes; initial probe error skips floor check;
    //    re-check probe error after needing eviction drops the entry.
    let floor_dir = tempfile::tempdir()?;
    let one_size = expected_file_size("model-key", &[1], &[], 64, &[]).ok_or("size")?;
    let mut floor_disk = PromptCacheDisk::open(DiskCacheConfig {
        settings: floor_settings(floor_dir.path(), 20.0),
        key: "model-key".to_owned(),
    })?
    .ok_or("locked")?;
    // Initial probe error skips the floor check and writes the entry.
    floor_disk.set_space_probe_for_test(Arc::new(|_| {
        Err(std::io::Error::other("statvfs unavailable"))
    }))?;
    floor_disk.spill(payload(&[1], 64, &[]));
    floor_disk.drain();
    assert_eq!(floor_disk.len(), 1);
    // Exact boundary: capacity 1000, floor 20% = 200, available = one_size + 200 -> fits without evicting!
    floor_disk.set_space_probe_for_test(Arc::new(move |_| {
        Ok(FsSpace {
            capacity_bytes: 1_000,
            available_bytes: one_size + 200,
        })
    }))?;
    floor_disk.spill(payload(&[2], 64, &[]));
    floor_disk.drain();
    assert_eq!(
        floor_disk.len(),
        2,
        "exact available == size_new + floor fits without evicting"
    );
    // Re-check error after eviction drops the entry cleanly.
    let calls = Arc::new(Mutex::new(0usize));
    floor_disk.set_space_probe_for_test({
        let calls = Arc::clone(&calls);
        Arc::new(move |_| {
            let mut n = calls.lock().unwrap_or_else(|p| p.into_inner());
            *n += 1;
            if *n == 1 {
                Ok(FsSpace {
                    capacity_bytes: 1_000,
                    available_bytes: 0,
                })
            } else {
                Err(std::io::Error::other("re-check failed"))
            }
        })
    })?;
    floor_disk.spill(payload(&[3], 64, &[]));
    floor_disk.drain();
    assert_eq!(floor_disk.len(), 0, "failed re-check drops the new entry");

    // 3. `erase_prefixes` prunes pending queue items too.
    let q_dir = tempfile::tempdir()?;
    let q_disk = PromptCacheDisk::open(DiskCacheConfig {
        settings: settings(q_dir.path(), 0, 8),
        key: "model-key".to_owned(),
    })?
    .ok_or("locked")?;
    {
        // Hold the queue lock via a direct push simulation: enqueue `[1, 2]`, then immediately
        // call `erase_prefixes(&[1, 2, 3])` and `drain()` — whether erased in-queue or post-write,
        // `[1, 2]` must be absent after `drain()`.
        let mut guard = lock_queue(&q_disk.queue);
        guard.pending.push_back(payload(&[1, 2], 32, &[]));
        guard.pending.push_back(payload(&[9, 9], 32, &[]));
    }
    q_disk.erase_prefixes(&[1, 2, 3], &[]);
    q_disk.queue.cv.notify_all();
    q_disk.drain();
    assert_eq!(q_disk.len(), 1);
    assert!(q_disk.has_prompt(&[9, 9], &[]));
    assert!(!q_disk.has_prompt(&[1, 2], &[]));
    Ok(())
}

#[test]
fn header_digest_duplicate_checkpoints_end_magic_and_publish_erasure_are_enforced()
-> Result<(), Box<dyn std::error::Error>> {
    // 1. Flipping a bit inside the header's token array (keeping file size, magic, version,
    //    key, counts, and checkpoint table intact) MUST fail header blake3 verification on
    //    both `claim()` and `PromptCacheDisk::open()`.
    let dir = tempfile::tempdir()?;
    let key = "model-key";
    let disk = PromptCacheDisk::open(config(dir.path(), key))?.ok_or("locked")?;
    disk.spill(payload(&[10, 20, 30, 40], 32, &[]));
    disk.drain();
    let seq1_path = entry_name(dir.path(), 1, ".bin");
    let token_byte_offset = 4 + 4 + 4 + key.len() + 8 + 8 + 4 + 4 + 2 * 4; // inside token `30`
    let mut tampered_tokens = std::fs::read(&seq1_path)?;
    tampered_tokens[token_byte_offset] ^= 0x01;
    std::fs::write(&seq1_path, &tampered_tokens)?;
    assert!(
        disk.claim(1).is_none(),
        "token bit-flip must fail header blake3 check on claim"
    );
    assert!(!seq1_path.exists(), "forged-token file unlinked on claim");
    drop(disk);

    std::fs::write(&seq1_path, &tampered_tokens)?;
    let reopened = PromptCacheDisk::open(config(dir.path(), key))?.ok_or("locked")?;
    assert_eq!(
        reopened.len(),
        0,
        "token bit-flip must fail header blake3 check on startup index"
    );
    assert!(!seq1_path.exists(), "forged-token file deleted on index");
    drop(reopened);

    // 2. A crafted `FWED` v1 file with duplicate checkpoint `token_count` (`[2, 2]`), valid
    //    exact file size, and valid header + blob blake3 digests MUST be rejected by
    //    `read_header`'s strictly ascending checkpoint rule.
    let dup_path = entry_name(dir.path(), 2, ".bin");
    {
        let mut raw_header = Vec::new();
        raw_header.extend_from_slice(&MAGIC);
        raw_header.extend_from_slice(&VERSION.to_le_bytes());
        raw_header.extend_from_slice(&(u32::try_from(key.len())?).to_le_bytes());
        raw_header.extend_from_slice(key.as_bytes());
        raw_header.extend_from_slice(&4_u64.to_le_bytes()); // n_tokens = 4
        raw_header.extend_from_slice(&16_u64.to_le_bytes()); // state_size = 16
        raw_header.extend_from_slice(&2_u32.to_le_bytes()); // n_ckpts = 2
        raw_header.extend_from_slice(&0_u32.to_le_bytes()); // n_image_spans = 0
        for dup_count in [2_u64, 2_u64] {
            raw_header.extend_from_slice(&dup_count.to_le_bytes());
            raw_header.extend_from_slice(&4_u64.to_le_bytes());
        }
        for tok in [1_u32, 2, 3, 4] {
            raw_header.extend_from_slice(&tok.to_le_bytes());
        }
        let hdr_digest = blake3::hash(&raw_header);
        let state_blob = [0xAA_u8; 16];
        let ckpt_blob = [0xCC_u8; 4];
        let mut file_bytes = raw_header;
        file_bytes.extend_from_slice(hdr_digest.as_bytes());
        file_bytes.extend_from_slice(&state_blob);
        file_bytes.extend_from_slice(blake3::hash(&state_blob).as_bytes());
        for _ in 0..2 {
            file_bytes.extend_from_slice(&ckpt_blob);
            file_bytes.extend_from_slice(blake3::hash(&ckpt_blob).as_bytes());
        }
        file_bytes.extend_from_slice(&END_MAGIC);
        std::fs::write(&dup_path, file_bytes)?;
    }
    let reopened = PromptCacheDisk::open(config(dir.path(), key))?.ok_or("locked")?;
    assert_eq!(
        reopened.len(),
        0,
        "duplicate checkpoint token_count in crafted file must be rejected"
    );
    assert!(!dup_path.exists());

    // 3. Corrupting the trailing `PEND` magic makes `ClaimedEntry::finish()` fail.
    reopened.spill(payload(&[1, 2, 3], 32, &[]));
    reopened.drain();
    let pend_path = entry_name(dir.path(), 1, ".bin");
    let mut pend_bytes = std::fs::read(&pend_path)?;
    let last_idx = pend_bytes.len() - 1;
    pend_bytes[last_idx] ^= 0xFF;
    std::fs::write(&pend_path, pend_bytes)?;
    let mut claimed = reopened.claim(1).ok_or("claim valid header")?;
    let _ = claimed.read_state(&mut collect)?;
    let pend_err = claimed
        .finish()
        .err()
        .ok_or("corrupt PEND must fail ClaimedEntry::finish")?;
    assert!(
        pend_err.contains("trailing magic mismatch"),
        "expected trailing magic mismatch, got: {pend_err}"
    );
    drop(claimed);

    // 4. Publishing a longer entry erases its superseded shorter prefix on both `spill`
    //    and `StreamLease::finish`, and `claim()` unlinks a vanished/unopenable file path.
    reopened.spill(payload(&[1, 2], 32, &[]));
    reopened.drain();
    let short_spill_seq = reopened.seq_next() - 1;
    assert!(entry_name(dir.path(), short_spill_seq, ".bin").is_file());
    reopened.spill(payload(&[1, 2, 3, 4], 32, &[]));
    reopened.drain();
    assert_eq!(
        reopened.len(),
        1,
        "longer spill erased shorter indexed prefix"
    );
    assert!(!entry_name(dir.path(), short_spill_seq, ".bin").exists());

    let mut s1 = reopened
        .begin_stream(&[50, 51], &[], 16, &[])?
        .ok_or("s1")?;
    s1.blob_sink().write_all(&[0x11_u8; 16])?;
    s1.end_blob()?;
    s1.finish()?;
    let short_stream_seq = reopened.seq_next() - 1;
    let mut s2 = reopened
        .begin_stream(&[50, 51, 52, 53], &[], 16, &[])?
        .ok_or("s2")?;
    s2.blob_sink().write_all(&[0x22_u8; 16])?;
    s2.end_blob()?;
    s2.finish()?;
    assert_eq!(
        reopened.len(),
        2,
        "longer streamed entry erased shorter streamed prefix"
    );
    assert!(!entry_name(dir.path(), short_stream_seq, ".bin").exists());

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        // Make the surviving entry unreadable (0000) when running unprivileged so
        // `File::open` fails inside `claim()` and verify `claim()` still unlinks it.
        let latest_seq = reopened.seq_next() - 1;
        let latest_path = entry_name(dir.path(), latest_seq, ".bin");
        std::fs::set_permissions(&latest_path, std::fs::Permissions::from_mode(0o000))?;
        if std::fs::File::open(&latest_path).is_err() {
            assert!(reopened.claim(latest_seq).is_none());
            assert!(
                !latest_path.exists(),
                "unopenable entry file unlinked when removed from index"
            );
        } else {
            std::fs::set_permissions(&latest_path, std::fs::Permissions::from_mode(0o600))?;
        }
    }
    Ok(())
}

#[test]
fn checkpoint_cap_strict_prefix_floor_boundaries_and_writer_queue_bounds_hold()
-> Result<(), Box<dyn std::error::Error>> {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc;
    use std::time::Duration;

    // 1. Checkpoint strict-prefix (`k < prompt.len()`) and `max_checkpoints` cap:
    //    - Entry `[1, 2, 3, 4, 90, 91]` with checkpoint `[4]` MUST NOT match prompt
    //      `[1, 2, 3, 4]` (zero tokens left to evaluate).
    //    - Entry `[1, 2, 3, 4, 5, 6, 7, 8]` with checkpoints `[3, 6]`: diverging prompt
    //      `[1, 2, 3, 99]` matches checkpoint `3` when `max_checkpoints >= 2`, but NOT when
    //      `max_checkpoints == 1` (only newest checkpoint `6` survives on restore) or `0`
    //      (checkpoints disabled, where whole-entry continuation still matches).
    let ckpt_dir = tempfile::tempdir()?;
    let ckpt_disk = PromptCacheDisk::open(config(ckpt_dir.path(), "model-key"))?.ok_or("locked")?;
    ckpt_disk.spill(payload(&[1, 2, 3, 4, 90, 91], 32, &[4]));
    ckpt_disk.drain();
    assert_eq!(
        ckpt_disk.find_better(&[1, 2, 3, 4], &[], 4096, 4, 0, -1.0),
        None,
        "checkpoint equal to prompt length leaves zero tokens to evaluate and must be skipped"
    );
    assert_eq!(
        ckpt_disk.find_better(&[1, 2, 3, 4, 99], &[], 4096, 4, 0, -1.0),
        Some(1)
    );

    let cap_dir = tempfile::tempdir()?;
    let cap_disk = PromptCacheDisk::open(config(cap_dir.path(), "model-key"))?.ok_or("locked")?;
    cap_disk.spill(payload(&[1, 2, 3, 4, 5, 6, 7, 8], 32, &[3, 6]));
    cap_disk.drain();
    assert_eq!(
        cap_disk.find_better(&[1, 2, 3, 99], &[], 4096, 2, 0, -1.0),
        Some(1),
        "max_checkpoints = 2 keeps older checkpoint 3"
    );
    assert_eq!(
        cap_disk.find_better(&[1, 2, 3, 99], &[], 4096, 1, 0, -1.0),
        None,
        "max_checkpoints = 1 keeps only newest checkpoint 6, skipping older checkpoint 3"
    );
    assert_eq!(
        cap_disk.find_better(&[1, 2, 3, 4, 5, 6, 99], &[], 4096, 0, 0, -1.0),
        None,
        "max_checkpoints = 0 ignores checkpoint-only matches"
    );
    assert_eq!(
        cap_disk.find_better(&[1, 2, 3, 4, 5, 6, 7, 8, 99], &[], 4096, 0, 0, -1.0),
        Some(1),
        "max_checkpoints = 0 still matches whole-entry continuations"
    );

    // 2. Exact free-space eviction (`freed < need`) and re-check (`<`) boundaries:
    //    `capacity = 10_000`, `min_free_pct = 20.0` -> `floor = 2_000`.
    //    With two entries of size `s` indexed, a third entry of size `s` seeing
    //    `available = 2_000` needs `need = s`, so evicting ONE entry (`freed == s == need`)
    //    MUST stop without evicting entry 2, and a re-check seeing `available = 2_000 + s`
    //    (`== size_new + floor`) MUST pass.
    let floor_dir = tempfile::tempdir()?;
    let s = expected_file_size("model-key", &[1], &[], 64, &[]).ok_or("s")?;
    let mut floor_disk = PromptCacheDisk::open(DiskCacheConfig {
        settings: floor_settings(floor_dir.path(), 20.0),
        key: "model-key".to_owned(),
    })?
    .ok_or("locked")?;
    floor_disk.set_space_probe_for_test(space_probe(Arc::new(Mutex::new(VecDeque::new()))))?;
    floor_disk.spill(payload(&[1], 64, &[]));
    floor_disk.spill(payload(&[2], 64, &[]));
    floor_disk.drain();
    assert_eq!(floor_disk.len(), 2);

    floor_disk.set_space_probe_for_test(space_probe(Arc::new(Mutex::new(
        vec![
            FsSpace {
                capacity_bytes: 10_000,
                available_bytes: 2_000,
            },
            FsSpace {
                capacity_bytes: 10_000,
                available_bytes: 2_000 + s,
            },
        ]
        .into(),
    ))))?;
    floor_disk.spill(payload(&[3], 64, &[]));
    floor_disk.drain();
    assert_eq!(
        floor_disk.len(),
        2,
        "evicting seq 1 satisfied freed == need without evicting seq 2, and exact re-check passed"
    );
    assert!(!entry_name(floor_dir.path(), 1, ".bin").exists());
    assert!(entry_name(floor_dir.path(), 2, ".bin").is_file());
    assert!(entry_name(floor_dir.path(), 3, ".bin").is_file());

    // 3. In-flight `erase_prefixes` cancellation, exact `queue_max = 1` backpressure, and
    //    `begin_stream` draining an in-flight background write first.
    let (entered_tx, entered_rx) = mpsc::channel::<()>();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let release_rx = Arc::new(Mutex::new(release_rx));
    let pause_calls = Arc::new(Mutex::new(0usize));
    let q_dir = tempfile::tempdir()?;
    let q_disk = Arc::new(
        PromptCacheDisk::open_with_space_for_test(
            DiskCacheConfig {
                settings: settings(q_dir.path(), 0, 1),
                key: "model-key".to_owned(),
            },
            {
                let pause_calls = Arc::clone(&pause_calls);
                let release_rx = Arc::clone(&release_rx);
                Arc::new(move |_| {
                    let nth = {
                        let mut n = pause_calls.lock().unwrap_or_else(|p| p.into_inner());
                        *n += 1;
                        *n
                    };
                    if nth <= 18 {
                        let _ = entered_tx.send(());
                        let _ = release_rx
                            .lock()
                            .unwrap_or_else(|p| p.into_inner())
                            .recv_timeout(Duration::from_secs(5));
                    }
                    Ok(FsSpace {
                        capacity_bytes: 1 << 30,
                        available_bytes: 1 << 30,
                    })
                })
            },
        )?
        .ok_or("locked")?,
    );

    // (a) In-flight writes (`nth == 1..=16`) superseded by `erase_prefixes` while paused:
    //     `remove_seq` runs before `in_flight.clear()` wakes `drain()`, so `len() == 0`
    //     holds immediately after `drain()` on every iteration.
    for round in 0..16_u32 {
        q_disk.spill(payload(&[100 + round, 2], 32, &[]));
        entered_rx.recv_timeout(Duration::from_secs(5))?;
        q_disk.erase_prefixes(&[100 + round, 2, 3], &[]);
        release_tx.send(())?;
        q_disk.drain();
        assert_eq!(
            q_disk.len(),
            0,
            "round {round}: in-flight background write superseded by erase_prefixes must be unlinked before drain() returns"
        );
    }
    assert!(disk_files(q_dir.path(), ".bin")?.is_empty());

    // (b) `queue_max = 1`: while `[10]` is paused in-flight (`nth == 17`), `[20]` fills the
    //     1-slot queue immediately, and `[30]` blocks until `[10]` is released.
    q_disk.spill(payload(&[10], 32, &[]));
    entered_rx.recv_timeout(Duration::from_secs(5))?;
    q_disk.spill(payload(&[20], 32, &[]));
    let third_returned = Arc::new(AtomicBool::new(false));
    let third_thread = std::thread::spawn({
        let q_disk = Arc::clone(&q_disk);
        let third_returned = Arc::clone(&third_returned);
        move || {
            q_disk.spill(payload(&[30], 32, &[]));
            third_returned.store(true, Ordering::Release);
        }
    });
    std::thread::sleep(Duration::from_millis(40));
    assert!(
        !third_returned.load(Ordering::Acquire),
        "third spill must block while queue_max == 1 is full"
    );
    // Release `[10]` (`nth == 17`) and `[20]` (`nth == 18`); `[30]` (`nth == 19`) runs unpaused.
    release_tx.send(())?;
    entered_rx.recv_timeout(Duration::from_secs(5))?;
    release_tx.send(())?;
    third_thread
        .join()
        .map_err(|_| "third spill thread panicked")?;
    q_disk.drain();
    assert_eq!(q_disk.len(), 3);

    // (c) `begin_stream` drains an in-flight background write before checking `entries`:
    let (s_enter_tx, s_enter_rx) = mpsc::channel::<()>();
    let (s_rel_tx, s_rel_rx) = mpsc::channel::<()>();
    let s_rel_rx = Arc::new(Mutex::new(s_rel_rx));
    let s_first = Arc::new(AtomicBool::new(true));
    let s_dir = tempfile::tempdir()?;
    let s_disk = PromptCacheDisk::open_with_space_for_test(
        DiskCacheConfig {
            settings: settings(s_dir.path(), 0, 1),
            key: "model-key".to_owned(),
        },
        Arc::new(move |_| {
            if s_first.swap(false, Ordering::AcqRel) {
                let _ = s_enter_tx.send(());
                let _ = s_rel_rx
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .recv_timeout(Duration::from_secs(5));
            }
            Ok(FsSpace {
                capacity_bytes: 1 << 30,
                available_bytes: 1 << 30,
            })
        }),
    )?
    .ok_or("locked")?;
    s_disk.spill(payload(&[7, 8, 9], 32, &[]));
    s_enter_rx.recv_timeout(Duration::from_secs(5))?;
    let releaser = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(30));
        let _ = s_rel_tx.send(());
    });
    let stream_lease = s_disk.begin_stream(&[7, 8], &[], 32, &[])?;
    releaser.join().map_err(|_| "releaser panicked")?;
    assert!(
        stream_lease.is_none(),
        "begin_stream must drain the in-flight [7, 8, 9] write first and skip prefix [7, 8]"
    );
    assert_eq!(s_disk.len(), 1);
    Ok(())
}

#[test]
fn reserve_seqs_clamps_cleanly_at_the_allocation_ceiling() -> Result<(), Box<dyn std::error::Error>>
{
    let dir = tempfile::tempdir()?;
    let disk = PromptCacheDisk::open(config(dir.path(), "model-key"))?.ok_or("locked")?;
    disk.set_seq_next_for_test(MAX_ENTRY_SEQ - 2);
    let seqs = disk.reserve_seqs(5);
    assert_eq!(
        seqs,
        vec![MAX_ENTRY_SEQ - 2, MAX_ENTRY_SEQ - 1, MAX_ENTRY_SEQ],
        "the allocation stops at the ceiling without overflowing"
    );
    assert_eq!(disk.seq_next(), MAX_ENTRY_SEQ + 1);
    assert!(
        disk.reserve_seqs(1).is_empty(),
        "past the ceiling nothing is allocated"
    );
    Ok(())
}

/// A newest-first shutdown flush at pre-reserved sequences never evicts an
/// already-flushed newer entry: under a tight byte cap the oldest entry makes room and
/// the flush that does not fit is refused outright instead of evicting a newer one.
#[test]
fn write_reserved_seq_keeps_newer_entries_under_the_byte_cap()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let size = |tokens: &[u32], state: usize| -> u64 {
        expected_file_size("model-key", tokens, &[], state as u64, &[]).unwrap_or(0)
    };
    let entry_size = size(&[1_u32], 4096);
    // The cap fits exactly two entries: the old one X plus one of the incoming flushes,
    // so the last flush cannot fit without evicting a newer one.
    let cap = 2 * entry_size;

    let disk = PromptCacheDisk::open(DiskCacheConfig {
        settings: settings(dir.path(), cap, 0),
        key: "model-key".to_owned(),
    })?
    .ok_or("locked")?;
    disk.spill(payload(&[9], 4096, &[]));
    disk.drain();
    assert_eq!(disk.len(), 1, "the old entry X sits at sequence 1");

    // RAM entries [A, B, C] reserve sequences 2, 3, 4 and flush newest-first: C first.
    let seqs = disk.reserve_seqs(3);
    assert_eq!(seqs, vec![2, 3, 4]);
    let a = payload(&[1], 4096, &[]);
    let b = payload(&[2], 4096, &[]);
    let c = payload(&[3], 4096, &[]);
    assert!(
        disk.write_reserved_seq(&c, 4),
        "C fits with X and B's budget"
    );
    assert!(disk.write_reserved_seq(&b, 3), "B fits, evicting the old X");
    assert!(
        !disk.write_reserved_seq(&a, 2),
        "A does not fit without evicting the newer B or C, so it is refused"
    );
    disk.drain();
    assert_eq!(disk.len(), 2, "X was evicted and only B and C remain");
    assert!(
        !entry_name(dir.path(), 1, ".bin").exists(),
        "X's file is gone"
    );
    let claimed_c = disk.claim(4).ok_or("C's entry")?;
    assert_eq!(claimed_c.tokens(), &[3], "C sits at the highest sequence");
    drop(claimed_c);
    let claimed_b = disk.claim(3).ok_or("B's entry")?;
    assert_eq!(claimed_b.tokens(), &[2], "B sits at the middle sequence");
    drop(claimed_b);
    Ok(())
}

/// The same newest-first rule under the filesystem free-space floor: once the floor
/// runs out, the remaining flushes are refused instead of evicting the newer entries
/// already written.
#[test]
fn write_reserved_seq_keeps_newer_entries_under_the_free_space_floor()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;

    let mut disk = PromptCacheDisk::open(DiskCacheConfig {
        settings: floor_settings(dir.path(), 50.0),
        key: "model-key".to_owned(),
    })?
    .ok_or("locked")?;
    disk.set_space_probe_for_test(space_probe(Arc::new(Mutex::new(VecDeque::new()))))?;
    // Three RAM entries flush newest-first at reserved sequences 1, 2, 3.
    let seqs = disk.reserve_seqs(3);
    assert_eq!(seqs, vec![1, 2, 3]);
    let a = payload(&[1], 4096, &[]);
    let b = payload(&[2], 4096, &[]);
    let c = payload(&[3], 4096, &[]);
    // With capacity 10_000 and a 50% floor, the write of C sees 9_500 free (enough for
    // the entry plus the floor); the writes of B and A then see 4_000 free on both the
    // check and the re-check — not enough — and are refused without evicting C.
    let low = FsSpace {
        capacity_bytes: 10_000,
        available_bytes: 4_000,
    };
    let answers: SpaceAnswers = Arc::new(Mutex::new(
        vec![
            FsSpace {
                capacity_bytes: 10_000,
                available_bytes: 9_500,
            },
            low,
            low,
            low,
            low,
        ]
        .into(),
    ));
    disk.set_space_probe_for_test(space_probe(answers))?;
    assert!(
        disk.write_reserved_seq(&c, 3),
        "C fits within the floor budget"
    );
    assert!(
        !disk.write_reserved_seq(&b, 2),
        "B is refused rather than evicting the newer C"
    );
    assert!(
        !disk.write_reserved_seq(&a, 1),
        "A is refused rather than evicting the newer C"
    );
    disk.drain();
    assert_eq!(disk.len(), 1, "only the newest flush survives");
    let claimed = disk.claim(3).ok_or("C's entry")?;
    assert_eq!(claimed.tokens(), &[3]);
    drop(claimed);
    Ok(())
}

/// When an older small entry X already fits alongside an already-flushed newer entry C,
/// a middle entry B that cannot fit alongside C is refused outright without pointlessly
/// evicting X; and an entry whose tokens are already a prefix of an already-flushed
/// newer entry is skipped without writing a redundant duplicate.
#[test]
fn write_reserved_seq_preserves_older_entries_when_new_entry_cannot_fit_and_skips_covered_prefixes()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let small_size = expected_file_size("model-key", &[9], &[], 64, &[]).ok_or("small size")?;
    let big_size = expected_file_size("model-key", &[3, 4], &[], 4096, &[]).ok_or("big size")?;
    let cap = small_size + big_size;

    let disk = PromptCacheDisk::open(DiskCacheConfig {
        settings: settings(dir.path(), cap, 0),
        key: "model-key".to_owned(),
    })?
    .ok_or("locked")?;
    disk.spill(payload(&[9], 64, &[]));
    disk.drain();
    assert_eq!(disk.len(), 1, "small entry X sits at sequence 1");

    let seqs = disk.reserve_seqs(3);
    assert_eq!(seqs, vec![2, 3, 4]);
    let c = payload(&[3, 4], 4096, &[]);
    let b = payload(&[2, 5], 4096, &[]);
    let a_prefix = payload(&[3], 64, &[]);
    assert!(
        disk.write_reserved_seq(&c, 4),
        "newest entry C fits alongside small entry X"
    );
    assert!(
        !disk.write_reserved_seq(&b, 3),
        "B plus C exceeds cap, so B is refused before evicting X"
    );
    assert!(
        entry_name(dir.path(), 1, ".bin").is_file(),
        "small older entry X was preserved when B could not fit alongside C anyway"
    );
    assert!(
        !disk.write_reserved_seq(&a_prefix, 2),
        "prefix already covered by C is skipped without writing"
    );
    assert_eq!(disk.len(), 2, "X and C remain indexed");
    Ok(())
}

#[test]
fn fwed_v2_persists_validates_and_isolates_image_spans_on_disk()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let key = "vision-disk-key";
    let span_a = [ImageSpan {
        start: 2,
        len: 4,
        digest: [0x1A; 32],
    }];
    let span_b = [ImageSpan {
        start: 2,
        len: 4,
        digest: [0x2B; 32],
    }];
    let tokens = [1_u32, 2, 154_854, 154_854, 154_854, 154_854, 7, 8];

    // Write both Image A and Image B with identical u32 tokens; both must coexist on disk and
    // survive restart indexing.
    {
        let disk = PromptCacheDisk::open(config(dir.path(), key))?.ok_or("locked")?;
        disk.spill(payload_with_spans(&tokens, &span_a, 32, &[2]));
        disk.spill(payload_with_spans(&tokens, &span_b, 32, &[2]));
        disk.drain();
        assert_eq!(disk.len(), 2);
    }

    let reopened = PromptCacheDisk::open(config(dir.path(), key))?.ok_or("locked")?;
    assert_eq!(reopened.len(), 2);
    let follow_up = [1_u32, 2, 154_854, 154_854, 154_854, 154_854, 7, 8, 9];
    // Image B prompt must claim seq 2 (Image B), NOT seq 1 (Image A).
    assert_eq!(
        reopened.find_better(&follow_up, &span_b, 4096, 4, 0, -1.0),
        Some(2)
    );
    let mut claimed_b = reopened.claim(2).ok_or("claim B")?;
    assert_eq!(claimed_b.image_spans(), &span_b);
    let _ = claimed_b.read_state(&mut collect)?;
    let _ = claimed_b.read_checkpoint(0, &mut collect)?;
    claimed_b.finish()?;

    // With only Image A left on disk, an Image B prompt can only match the checkpoint at token 2
    // (before the image starts), never the 8-token entry past Image A!
    assert_eq!(
        reopened.find_better(&follow_up, &span_b, 4096, 4, 2, 0.25),
        None,
        "slot already holding 2 tokens is not beaten by Image A's 2-token pre-image checkpoint"
    );
    assert_eq!(
        reopened.find_better(&follow_up, &span_a, 4096, 4, 2, 0.25),
        Some(1),
        "Image A follow-up still reuses all 8 tokens of Image A"
    );

    // Crafted corrupt image spans in FWED v2 headers (overlapping, zero-length, and
    // out-of-bounds past `n_tokens`) must all be rejected and unlinked on open.
    let write_raw_v2_with_spans =
        |seq: u64, raw_spans: &[(u64, u64, u8)]| -> Result<PathBuf, Box<dyn std::error::Error>> {
            let path = entry_name(dir.path(), seq, ".bin");
            let mut raw_header = Vec::new();
            raw_header.extend_from_slice(&MAGIC);
            raw_header.extend_from_slice(&VERSION.to_le_bytes());
            raw_header.extend_from_slice(&(u32::try_from(key.len())?).to_le_bytes());
            raw_header.extend_from_slice(key.as_bytes());
            raw_header.extend_from_slice(&8_u64.to_le_bytes()); // n_tokens = 8
            raw_header.extend_from_slice(&16_u64.to_le_bytes()); // state_size = 16
            raw_header.extend_from_slice(&0_u32.to_le_bytes()); // n_ckpts = 0
            raw_header.extend_from_slice(&(u32::try_from(raw_spans.len())?).to_le_bytes());
            for &(start, len, tag) in raw_spans {
                raw_header.extend_from_slice(&start.to_le_bytes());
                raw_header.extend_from_slice(&len.to_le_bytes());
                raw_header.extend_from_slice(&[tag; 32]);
            }
            for tok in tokens {
                raw_header.extend_from_slice(&tok.to_le_bytes());
            }
            let hdr_digest = blake3::hash(&raw_header);
            let state_blob = [0xAA_u8; 16];
            let mut file_bytes = raw_header;
            file_bytes.extend_from_slice(hdr_digest.as_bytes());
            file_bytes.extend_from_slice(&state_blob);
            file_bytes.extend_from_slice(blake3::hash(&state_blob).as_bytes());
            file_bytes.extend_from_slice(&END_MAGIC);
            std::fs::write(&path, file_bytes)?;
            Ok(path)
        };

    let bad_overlap = write_raw_v2_with_spans(9, &[(1, 4, 0xAA), (3, 2, 0xBB)])?;
    let bad_zero_len = write_raw_v2_with_spans(10, &[(2, 0, 0xCC)])?;
    let bad_oob = write_raw_v2_with_spans(11, &[(6, 4, 0xDD)])?;
    drop(reopened);
    let checked = PromptCacheDisk::open(config(dir.path(), key))?.ok_or("locked")?;
    assert!(
        !bad_overlap.exists(),
        "overlapping spans rejected and unlinked"
    );
    assert!(
        !bad_zero_len.exists(),
        "zero-length span rejected and unlinked"
    );
    assert!(
        !bad_oob.exists(),
        "out-of-bounds span rejected and unlinked"
    );
    assert_eq!(checked.len(), 1);

    // Write-side validation rejects zero-length, out-of-bounds, and overlapping spans.
    let invalid_zero = [ImageSpan {
        start: 2,
        len: 0,
        digest: [0x33; 32],
    }];
    let invalid_oob = [ImageSpan {
        start: 6,
        len: 4,
        digest: [0x44; 32],
    }];
    let invalid_overlap = [
        ImageSpan {
            start: 1,
            len: 4,
            digest: [0x55; 32],
        },
        ImageSpan {
            start: 3,
            len: 2,
            digest: [0x66; 32],
        },
    ];
    for bad_spans in [&invalid_zero[..], &invalid_oob[..], &invalid_overlap[..]] {
        assert_eq!(expected_file_size(key, &tokens, bad_spans, 16, &[]), None);
        assert!(checked.begin_stream(&tokens, bad_spans, 16, &[]).is_err());
    }

    // `begin_stream` deduplicates identical `(tokens, image_spans)` but admits identical
    // `tokens` when `image_spans` differ.
    assert!(checked.begin_stream(&tokens, &span_a, 16, &[])?.is_none());
    let lease_b = checked.begin_stream(&tokens, &span_b, 16, &[])?;
    assert!(
        lease_b.is_some(),
        "begin_stream must not deduplicate distinct image spans sharing identical tokens"
    );
    drop(lease_b);

    // Checkpoint selection skips post-image checkpoints whose image span mismatches and falls
    // back to an earlier pre-image checkpoint.
    let meta = DiskEntryMeta {
        seq: 42,
        tokens: tokens.to_vec().into_boxed_slice(),
        image_spans: span_a.to_vec().into_boxed_slice(),
        checkpoint_lengths: vec![2, 6].into_boxed_slice(),
        size_bytes: 128,
        path: entry_name(dir.path(), 42, ".bin"),
    };
    assert_eq!(meta.reusable_for_prompt(&follow_up, &span_a, 4), 8);
    assert_eq!(
        meta.reusable_for_prompt(&follow_up, &span_b, 4),
        2,
        "mismatched image span must skip post-image checkpoint 6 and select pre-image checkpoint 2"
    );

    // Confirm the same checkpoint filtering through `PromptCacheDisk::find_better`.
    let ckpt_dir = tempfile::tempdir()?;
    let ckpt_disk = PromptCacheDisk::open(config(ckpt_dir.path(), key))?.ok_or("locked")?;
    ckpt_disk.spill(payload_with_spans(&tokens, &span_a, 32, &[2, 6]));
    ckpt_disk.drain();
    assert_eq!(
        ckpt_disk.find_better(&follow_up, &span_b, 4096, 4, 2, 0.25),
        None,
        "post-image checkpoint 6 must not beat a slot already holding 2 pre-image tokens"
    );
    assert_eq!(
        ckpt_disk.find_better(&follow_up, &span_b, 4096, 4, 1, 0.125),
        Some(1),
        "pre-image checkpoint 2 still beats a slot holding only 1 token"
    );
    Ok(())
}
