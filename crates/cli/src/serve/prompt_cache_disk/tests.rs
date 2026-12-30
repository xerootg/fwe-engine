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
    DiskSpillPayload {
        tokens: tokens.to_vec().into_boxed_slice(),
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
    assert_eq!(disk_files(dir.path(), ".bin")?.len(), 1);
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

    // A legacy-format file ("LPCD", version 4).
    let legacy = dir.path().join("pc-00000000000000ff.bin");
    std::fs::write(
        &legacy,
        0x4443504c_u32
            .to_le_bytes()
            .into_iter()
            .chain(4_u32.to_le_bytes())
            .collect::<Vec<u8>>(),
    )?;
    // A file written with another cache key (by hand, so no other cache may open here).
    let other = {
        let mut writer = EntryFileWriter::create(dir.path(), 2, "another-model", &[5, 6], 8, &[])?;
        writer.write_blob(&[0_u8; 8])?;
        writer.finish_body()?;
        writer.publish()?;
        entry_name(dir.path(), 2, ".bin")
    };
    // A truncated file.
    let truncated = entry_name(dir.path(), 3, ".bin");
    {
        let mut writer = EntryFileWriter::create(dir.path(), 3, "model-key", &[7], 8, &[])?;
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
    assert!(!legacy.exists(), "the legacy file is deleted");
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
    let _ = disk;
    Ok(())
}

#[test]
fn byte_cap_evicts_oldest_and_skips_an_oversize_entry() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let size = |tokens: &[u32], state: usize| -> u64 {
        expected_file_size("model-key", tokens, state as u64, &[]).unwrap_or(0)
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
        expected_file_size("model-key", tokens, state as u64, &[]).unwrap_or(0)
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
        expected_file_size("model-key", tokens, state as u64, &[]).unwrap_or(0)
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
    // A reserved sequence keeps the age order: the newest entry takes the highest seq.
    let first = disk.reserve_seq(2);
    disk.write_reserved(payload(&[9], 32, &[]), first + 1);
    disk.write_reserved(payload(&[8], 32, &[]), first);
    disk.drain();
    assert_eq!(disk.len(), 5);
    assert_eq!(disk.seq_next(), first + 2);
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
    assert_eq!(disk.find_better(&[90, 91, 92], 4096, 0, -1.0), None);
    // A prompt equal to the entry reuses nothing (one token must remain).
    assert_eq!(disk.find_better(&[10, 11, 12], 4096, 0, -1.0), None);
    // A continuing prompt matches, and a running best it does not beat hides it.
    assert_eq!(disk.find_better(&[10, 11, 12, 99], 4096, 0, -1.0), Some(1));
    assert_eq!(
        disk.find_better(&[10, 11, 12, 99], 4096, 3, 1.0),
        None,
        "the slot's whole-prefix state beats the tied entry"
    );
    // An entry the slot could never hold is skipped.
    assert_eq!(disk.find_better(&[10, 11, 12, 99], 2, 0, -1.0), None);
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
    disk.erase_prefixes(&[1, 2, 3, 4, 5]);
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
    let header_body = (4 + 4 + 4 + key_len + 8 + 8 + 4 + 16 + 3 * 4) as u64;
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
        .begin_stream(&tokens, 48, &[(2, 4), (3, 4)])?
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
    let lease = disk.begin_stream(&[1, 2], 16, &[])?;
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
    assert!(expected_file_size("k", &[], 16, &[]).is_none());
    assert!(expected_file_size("k", &[1], 0, &[]).is_none());
    assert!(expected_file_size(&"k".repeat(MAX_KEY_BYTES + 1), &[1], 16, &[]).is_none());
    assert!(expected_file_size("k", &[1, 2], 16, &[(0, 4)]).is_none());
    assert!(expected_file_size("k", &[1, 2], 16, &[(1, 0)]).is_none());
    assert!(expected_file_size("k", &[1, 2], 16, &[(3, 4)]).is_none());
    assert!(expected_file_size("k", &[1, 2, 3], 16, &[(2, 4), (2, 4)]).is_none());
    assert!(expected_file_size("k", &[1, 2, 3], 16, &[(3, 4), (2, 4)]).is_none());
    assert_eq!(
        expected_file_size("k", &[1, 2, 3], 16, &[(2, 4), (3, 4)]),
        Some(4 + 4 + 4 + 1 + 8 + 8 + 4 + 32 + 12 + 32 + 16 + 32 + 4 + 32 + 4 + 32 + 4)
    );

    // Short blob write is rejected at `end_blob` and removes its `.tmp` file.
    {
        let mut lease = disk.begin_stream(&[1, 2], 16, &[])?.ok_or("lease")?;
        {
            let mut sink = lease.blob_sink();
            sink.write_all(&[0xAA_u8; 15])?;
        }
        assert!(lease.end_blob().is_err(), "short blob write must fail");
    }
    // Oversized blob write is rejected inside `write` and removes its `.tmp` file.
    {
        let mut lease = disk.begin_stream(&[1, 2], 16, &[])?.ok_or("lease")?;
        let mut sink = lease.blob_sink();
        assert!(
            sink.write_all(&[0xBB_u8; 17]).is_err(),
            "blob exceeding declared header size must fail"
        );
    }
    // Unwritten declared checkpoint blob is rejected at `finish` and removes `.tmp`.
    {
        let mut lease = disk.begin_stream(&[1, 2], 16, &[(1, 4)])?.ok_or("lease")?;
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
    assert_eq!(disk.find_better(&p24, 4096, 0, -1.0), None, "0.24 < 0.25");
    assert_eq!(
        disk.find_better(&p25, 100, 0, -1.0),
        Some(1),
        "exact slot_n_ctx fits"
    );
    assert_eq!(
        disk.find_better(&p25, 99, 0, -1.0),
        None,
        "one below entry len skipped"
    );
    assert_eq!(
        disk.find_better(&p60, 4096, 4, 1.0),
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
        tie_disk.find_better(&[1, 2, 3, 4], 4096, 0, -1.0),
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
        .claim_better(&[1, 2, 3, 9, 10, 11], 4096, 0, -1.0)
        .ok_or("claim_better must skip corrupt seq 3 and claim seq 1")?;
    assert_eq!(fallback.tokens(), &[1, 2, 3, 70]);
    assert!(
        !seq3_path.exists(),
        "corrupt seq 3 unlinked on failed claim"
    );

    // 2. Free-space probe: exact equality passes; initial probe error skips floor check;
    //    re-check probe error after needing eviction drops the entry.
    let floor_dir = tempfile::tempdir()?;
    let one_size = expected_file_size("model-key", &[1], 64, &[]).ok_or("size")?;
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
    q_disk.erase_prefixes(&[1, 2, 3]);
    q_disk.queue.cv.notify_all();
    q_disk.drain();
    assert_eq!(q_disk.len(), 1);
    assert!(q_disk.has_prompt(&[9, 9]));
    assert!(!q_disk.has_prompt(&[1, 2]));
    Ok(())
}
