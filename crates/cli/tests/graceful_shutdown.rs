//! End-to-end graceful shutdown: real `fwe serve` subprocesses stopped by `SIGTERM` and
//! `SIGINT`, flushing their conversations to the disk prompt cache so a restarted server
//! restores them and continues bit-for-bit.

use std::io::{BufRead, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

use fwe_formats::signal_os::{ShutdownSignalKind, send_shutdown_signal};
use serde_json::Value;

type TestResult = Result<(), Box<dyn std::error::Error>>;

const API_KEY: &str = "test-secret";
/// Generous model-load headroom; the tiny fixture loads in seconds.
const LOAD_LIMIT: Duration = Duration::from_secs(60);
/// A container stop window is 30 s; a graceful exit must land well inside it.
const EXIT_LIMIT: Duration = Duration::from_secs(15);

/// Kills and reaps a spawned server on drop, so a failing test never leaks processes.
struct ChildGuard(Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

struct Server {
    guard: ChildGuard,
    addr: SocketAddr,
    /// Keeps the stderr drainer alive; the drainer prevents the child from blocking on
    /// a full stderr pipe.
    _stderr_lines: Receiver<String>,
}

impl Server {
    fn id(&self) -> u32 {
        self.guard.0.id()
    }

    /// Waits for the process to exit and returns its exit code, failing at `limit`.
    fn wait_exit(&mut self, limit: Duration) -> Result<Option<i32>, Box<dyn std::error::Error>> {
        let deadline = Instant::now() + limit;
        loop {
            match self.guard.0.try_wait()? {
                Some(status) => return Ok(status.code()),
                None => {
                    if Instant::now() > deadline {
                        return Err("the server did not exit in time".into());
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
            }
        }
    }
}

fn write_fixture(dir: &Path) -> Result<std::path::PathBuf, Box<dyn std::error::Error>> {
    let path = dir.join("tiny-glm5.gguf");
    std::fs::write(&path, fwe_glm5_fixture::tiny_glm5_gguf()?)?;
    Ok(path)
}

/// Spawns `fwe serve` on an ephemeral port, parses the bound address from its stderr
/// listening line (no port race), and waits for `/health` to answer `200`.
fn spawn_server(gguf: &Path, cache_dir: &Path) -> Result<Server, Box<dyn std::error::Error>> {
    spawn_server_with_alias(gguf, cache_dir, "tiny-glm5")
}

fn spawn_server_with_alias(
    gguf: &Path,
    cache_dir: &Path,
    alias: &str,
) -> Result<Server, Box<dyn std::error::Error>> {
    spawn_server_extra(gguf, cache_dir, alias, &[])
}

/// Spawns a server with extra arguments appended and an optional disk prompt cache.
fn spawn_server_extra(
    gguf: &Path,
    cache_dir: &Path,
    alias: &str,
    extra: &[&str],
) -> Result<Server, Box<dyn std::error::Error>> {
    spawn_server_opts(gguf, Some(cache_dir), "64", alias, extra)
}

/// Spawns a server with `--cache-ram 0` and no `--cache-disk` directory.
fn spawn_server_without_disk_cache(
    gguf: &Path,
    alias: &str,
    extra: &[&str],
) -> Result<Server, Box<dyn std::error::Error>> {
    spawn_server_opts(gguf, None, "0", alias, extra)
}

fn spawn_server_opts(
    gguf: &Path,
    cache_dir: Option<&Path>,
    cache_ram_mib: &str,
    alias: &str,
    extra: &[&str],
) -> Result<Server, Box<dyn std::error::Error>> {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_fwe"));
    cmd.arg("serve").arg(gguf).args([
        "--host",
        "127.0.0.1",
        "--port",
        "0",
        "--alias",
        alias,
        "--threads",
        "2",
        "--max-seq-len",
        "512",
        "--parallel",
        "1",
        "--cache-ram",
        cache_ram_mib,
        "--shutdown-timeout-ms",
        "15000",
    ]);
    if let Some(cache_dir) = cache_dir {
        cmd.arg("--cache-disk").arg(cache_dir);
    }
    let mut child = cmd
        .args(["--api-key", API_KEY])
        .args(extra)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()?;
    let stderr = child.stderr.take().ok_or("the child has no stderr pipe")?;
    let (line_tx, line_rx) = mpsc::channel::<String>();
    std::thread::spawn(move || {
        for line in std::io::BufReader::new(stderr).lines() {
            match line {
                Ok(line) => {
                    if line_tx.send(line).is_err() {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    });
    let deadline = Instant::now() + LOAD_LIMIT;
    let addr = loop {
        match line_rx.recv_timeout(Duration::from_millis(200)) {
            Ok(line) => {
                if let Some(bound) = line.strip_prefix("fwe serve listening on http://") {
                    break bound.parse::<SocketAddr>()?;
                }
            }
            Err(RecvTimeoutError::Timeout) => {
                if Instant::now() > deadline {
                    return Err("the server never printed its listening address".into());
                }
            }
            Err(RecvTimeoutError::Disconnected) => {
                return Err("the server exited before listening".into());
            }
        }
    };
    wait_healthy(addr)?;
    Ok(Server {
        guard: ChildGuard(child),
        addr,
        _stderr_lines: line_rx,
    })
}

fn request(addr: SocketAddr, request: &str) -> Result<String, Box<dyn std::error::Error>> {
    let mut stream = TcpStream::connect(addr)?;
    stream.set_read_timeout(Some(Duration::from_secs(120)))?;
    stream.write_all(request.as_bytes())?;
    let mut response = String::new();
    stream.read_to_string(&mut response)?;
    Ok(response)
}

fn get(addr: SocketAddr, path: &str) -> Result<String, Box<dyn std::error::Error>> {
    request(
        addr,
        &format!(
            "GET {path} HTTP/1.1\r\nHost: localhost\r\n\
             Authorization: Bearer {API_KEY}\r\nConnection: close\r\n\r\n"
        ),
    )
}

fn post(addr: SocketAddr, path: &str, body: &str) -> Result<String, Box<dyn std::error::Error>> {
    request(
        addr,
        &format!(
            "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n\
             Authorization: Bearer {API_KEY}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        ),
    )
}

fn status_of(response: &str) -> Result<u16, Box<dyn std::error::Error>> {
    response
        .split(' ')
        .nth(1)
        .ok_or("no status line")?
        .parse::<u16>()
        .map_err(Into::into)
}

fn body_of(response: &str) -> Result<&str, Box<dyn std::error::Error>> {
    response
        .split_once("\r\n\r\n")
        .map(|(_, body)| body)
        .ok_or("no header terminator".into())
}

fn completion_body(prompt: &str, max_tokens: u32) -> String {
    serde_json::json!({
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 1,
    })
    .to_string()
}

/// Sends one completion and returns its generated text and `timings` object.
fn complete(
    addr: SocketAddr,
    prompt: &str,
    max_tokens: u32,
) -> Result<(String, Value), Box<dyn std::error::Error>> {
    let response = post(
        addr,
        "/v1/completions",
        &completion_body(prompt, max_tokens),
    )?;
    let status = status_of(&response)?;
    assert_eq!(status, 200, "{response}");
    let parsed: Value = serde_json::from_str(body_of(&response)?)?;
    let text = parsed["choices"][0]["text"]
        .as_str()
        .ok_or("no completion text")?
        .to_owned();
    Ok((text, parsed["timings"].clone()))
}

/// Counts the flushed `pc-*.bin` entries in a cache directory.
fn flushed_entries(cache_dir: &Path) -> Result<usize, Box<dyn std::error::Error>> {
    let mut count = 0usize;
    for entry in std::fs::read_dir(cache_dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        if name.starts_with("pc-") && name.ends_with(".bin") {
            count += 1;
        }
    }
    Ok(count)
}

fn wait_healthy(addr: SocketAddr) -> Result<(), Box<dyn std::error::Error>> {
    let deadline = Instant::now() + LOAD_LIMIT;
    loop {
        let healthy = get(addr, "/health")
            .is_ok_and(|response| status_of(&response).is_ok_and(|status| status == 200));
        if healthy {
            return Ok(());
        }
        if Instant::now() > deadline {
            return Err("the server never became healthy".into());
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

#[test]
fn sigterm_and_sigint_shut_down_cleanly_and_flush_the_disk_cache() -> TestResult {
    let tmp = tempfile::tempdir()?;
    let gguf = write_fixture(tmp.path())?;
    let cache_dir = tmp.path().join("cache");

    // First server: two distinct prompts on --parallel 1, so the first conversation is
    // displaced into the RAM cache and the second sits idle in slot 0 — neither on disk.
    // Prompt 1 generates 1 token (so zero generated tokens are fed back and its resident
    // sequence equals `prompt1`'s tokens, exercising whole-state `FWES` restore on an
    // extending prompt after restart), while Prompt 2 generates 4 tokens (exercising
    // checkpoint-prefix `FWEC` restore on restart).
    let mut server = spawn_server(&gguf, &cache_dir)?;
    let prompt1 = "Write a haiku about mountains.";
    let prompt2 = "Name three primary colors.";
    let (_answer1, timings1) = complete(server.addr, prompt1, 1)?;
    let (answer2, timings2) = complete(server.addr, prompt2, 4)?;
    assert_eq!(flushed_entries(&cache_dir)?, 0, "nothing flushed yet");

    // SIGTERM: a graceful exit with code 0, well inside a container stop window.
    let started = Instant::now();
    send_shutdown_signal(server.id(), ShutdownSignalKind::Terminate)?;
    assert_eq!(
        server.wait_exit(EXIT_LIMIT)?,
        Some(0),
        "SIGTERM exits cleanly"
    );
    assert!(
        started.elapsed() < EXIT_LIMIT,
        "the graceful exit is prompt: {:?}",
        started.elapsed()
    );
    assert_eq!(
        flushed_entries(&cache_dir)?,
        2,
        "both conversations flushed to the disk tier"
    );

    let reused1 = timings1["prompt_n"].as_u64().ok_or("prompt_n")?;
    let reused2 = timings2["prompt_n"].as_u64().ok_or("prompt_n")?;
    assert!(reused1 > 0 && reused2 > 0);
    let continuation1 = format!("{prompt1} Now add a second verse.");
    let continuation2 = format!("{prompt2}{answer2}");

    // Second server on the same cache directory: `continuation1` restores the whole
    // flushed `FWES` state of Prompt 1, `continuation2` restores Prompt 2's turn-end
    // `FWEC` checkpoint, and both generate the exact same text as a cold single-server run.
    let mut server = spawn_server(&gguf, &cache_dir)?;
    let (text1, timings) = complete(server.addr, &continuation1, 8)?;
    assert_eq!(
        timings["cache_n"].as_u64().ok_or("cache_n")?,
        reused1,
        "the first conversation restored its whole flushed state"
    );
    let (text2, timings) = complete(server.addr, &continuation2, 8)?;
    assert_eq!(
        timings["cache_n"].as_u64().ok_or("cache_n")?,
        reused2,
        "the second conversation restored from its flushed entry"
    );

    // The cold reference: a third server with an empty cache directory (and a large
    // alias so an unread SSE stream fills socket + channel buffers well before the
    // generation cap, keeping an active request mid-drain on any CPU speed).
    let reference_dir = tmp.path().join("reference-cache");
    let padded_alias = "m".repeat(16_384);
    let mut reference = spawn_server_with_alias(&gguf, &reference_dir, &padded_alias)?;
    let (cold1, _) = complete(reference.addr, &continuation1, 8)?;
    let (cold2, _) = complete(reference.addr, &continuation2, 8)?;
    assert_eq!(text1, cold1, "the restored continuation is bit-identical");
    assert_eq!(text2, cold2, "the restored continuation is bit-identical");

    // SIGINT is just as graceful.
    let started = Instant::now();
    send_shutdown_signal(server.id(), ShutdownSignalKind::Interrupt)?;
    assert_eq!(
        server.wait_exit(EXIT_LIMIT)?,
        Some(0),
        "SIGINT exits cleanly"
    );
    assert!(started.elapsed() < EXIT_LIMIT);

    // While an active request is draining (held open by a grammar that forbids early EOS
    // and an unread SSE socket that backpressures the stream well inside the 15 s drain
    // budget), the first SIGINT enters graceful drain (`/health` -> 503 draining) and a
    // second SIGINT force-exits immediately with `130` (`128 + SIGINT`).
    let grammar = format!(
        "root ::= {}",
        std::iter::repeat_n("\"a\"", 360)
            .collect::<Vec<_>>()
            .join(" ")
    );
    let stream_body = serde_json::json!({
        "prompt": "Hold drain",
        "max_tokens": 350,
        "stream": true,
        "temperature": 0.0,
        "seed": 1,
        "grammar": grammar,
    })
    .to_string();
    let mut held_stream = TcpStream::connect(reference.addr)?;
    held_stream.set_read_timeout(Some(Duration::from_secs(30)))?;
    write!(
        held_stream,
        "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n\
         Authorization: Bearer {API_KEY}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{stream_body}",
        stream_body.len()
    )?;
    let mut status_buf = [0_u8; 15];
    held_stream.read_exact(&mut status_buf)?;
    assert_eq!(&status_buf, b"HTTP/1.1 200 OK");

    send_shutdown_signal(reference.id(), ShutdownSignalKind::Interrupt)?;
    let drain_deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let resp = get(reference.addr, "/health")?;
        if status_of(&resp)? == 503 {
            assert_eq!(body_of(&resp)?, r#"{"status":"draining"}"#);
            break;
        }
        if Instant::now() > drain_deadline {
            return Err("reference server never entered 503 draining on first SIGINT".into());
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(
        reference.guard.0.try_wait()?.is_none(),
        "first SIGINT must drain rather than terminate while the active stream is held"
    );

    let force_started = Instant::now();
    send_shutdown_signal(reference.id(), ShutdownSignalKind::Interrupt)?;
    assert_eq!(
        reference.wait_exit(Duration::from_secs(3))?,
        Some(130),
        "second SIGINT during drain must force-exit immediately with 130"
    );
    assert!(
        force_started.elapsed() < Duration::from_secs(3),
        "second SIGINT exited promptly instead of waiting out the 15 s drain budget"
    );
    drop(held_stream);
    Ok(())
}

/// Parses the `SigCgt` caught-signal bitmask from `/proc/<pid>/status`. Bit `sig - 1`
/// is set once the child has installed an explicit `sigaction` handler for `sig`.
#[cfg(target_os = "linux")]
fn caught_signal_mask(pid: u32) -> Result<u64, Box<dyn std::error::Error>> {
    let status = std::fs::read_to_string(format!("/proc/{pid}/status"))?;
    for line in status.lines() {
        if let Some(hex) = line.strip_prefix("SigCgt:") {
            return Ok(u64::from_str_radix(hex.trim(), 16)?);
        }
    }
    Err("missing SigCgt field in /proc/<pid>/status".into())
}

/// While `fwe serve` is still opening/loading the checkpoint (blocked on a FIFO after
/// `arm_process_shutdown` installed its `SIGINT` and `SIGTERM` handlers), the very first
/// `SIGTERM` or `SIGINT` exits immediately with `128 + sig` (`143` / `130`) instead of
/// latching or waiting for the load to finish.
#[test]
#[cfg(target_os = "linux")]
fn startup_signals_during_checkpoint_open_exit_immediately() -> TestResult {
    let tmp = tempfile::tempdir()?;
    let fifo = tmp.path().join("blocking-checkpoint.gguf");
    let mkfifo_status = Command::new("mkfifo").arg(&fifo).status()?;
    assert!(mkfifo_status.success(), "mkfifo failed: {mkfifo_status}");

    // Linux `SigCgt` bit `sig - 1`: SIGINT (2) -> `1 << 1`, SIGTERM (15) -> `1 << 14`.
    let both_caught = (1_u64 << 1) | (1_u64 << 14);
    for (kind, expected_code) in [
        (ShutdownSignalKind::Terminate, 143),
        (ShutdownSignalKind::Interrupt, 130),
    ] {
        let mut guard = ChildGuard(
            Command::new(env!("CARGO_BIN_EXE_fwe"))
                .arg("serve")
                .arg(&fifo)
                .args(["--host", "127.0.0.1", "--port", "0", "--api-key", API_KEY])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()?,
        );
        let pid = guard.0.id();
        let install_deadline = Instant::now() + Duration::from_secs(5);
        loop {
            if let Some(status) = guard.0.try_wait()? {
                return Err(format!("server exited unexpectedly before signal: {status:?}").into());
            }
            if (caught_signal_mask(pid)? & both_caught) == both_caught {
                break;
            }
            if Instant::now() > install_deadline {
                return Err("server never installed SIGINT/SIGTERM handlers during startup".into());
            }
            std::thread::sleep(Duration::from_millis(5));
        }

        let started = Instant::now();
        send_shutdown_signal(pid, kind)?;
        let wait_deadline = Instant::now() + Duration::from_secs(3);
        let exit_code = loop {
            if let Some(status) = guard.0.try_wait()? {
                break status.code();
            }
            if Instant::now() > wait_deadline {
                return Err(
                    format!("startup {kind:?} was swallowed instead of exiting at once").into(),
                );
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        assert_eq!(
            exit_code,
            Some(expected_code),
            "first {kind:?} during model load must exit immediately with {expected_code}"
        );
        assert!(started.elapsed() < Duration::from_secs(3));
    }
    Ok(())
}

/// Fetches `/metrics` and returns the float value of one series.
fn metric_value(addr: SocketAddr, name: &str) -> Result<Option<f64>, Box<dyn std::error::Error>> {
    let body = get(addr, "/metrics")?;
    let body = body_of(&body)?;
    Ok(body.lines().find_map(|line| {
        line.strip_prefix(name)
            .and_then(|rest| rest.trim().parse::<f64>().ok())
    }))
}

/// The store files `fwe serve` needs beside the GGUF: the expert store packed from it.
fn write_store(dir: &Path, gguf: &Path) -> Result<std::path::PathBuf, Box<dyn std::error::Error>> {
    use fwe_formats::expert_store::{StoreLayout, write_store_file};
    use fwe_formats::gguf::ShardedGgufFile;
    let open = ShardedGgufFile::open(gguf)?;
    let path = dir.join("tiny.k3xs");
    write_store_file(&open, &StoreLayout::plan(&open)?, &path)?;
    Ok(path)
}

/// The expert store's cache snapshot survives a graceful shutdown, the restarted server
/// scrapes warm from its first `/metrics`, and the restored bank answers the same prompt
/// reading nothing from the store.
#[test]
fn shutdown_writes_the_expert_snapshot_and_the_restart_restores_it_warm() -> TestResult {
    let tmp = tempfile::tempdir()?;
    let gguf = write_fixture(tmp.path())?;
    let store = write_store(tmp.path(), &gguf)?;
    let snap = tmp.path().join("bank.k3sn");
    let snap_text = snap.to_string_lossy().into_owned();
    let store_text = store.to_string_lossy().into_owned();
    let extra = [
        "--expert-store",
        store_text.as_str(),
        "--expert-bank-records",
        "144",
        "--expert-snapshot",
        snap_text.as_str(),
        "--metrics",
    ];
    let prompt = "Name three primary colors.";

    // First server (no `--cache-disk`, `--cache-ram 0`): one completion moves the live
    // `/metrics` counters above the startup seed, then SIGTERM writes the snapshot and exits.
    let mut server = spawn_server_without_disk_cache(&gguf, "tiny-glm5", &extra)?;
    assert_eq!(
        metric_value(server.addr, "fwe_expert_store_lookups_total")?,
        Some(0.0),
        "startup seed starts at zero lookups"
    );
    let (answer, _) = complete(server.addr, prompt, 4)?;
    let cold_lookups = metric_value(server.addr, "fwe_expert_store_lookups_total")?
        .ok_or("no cold lookups series")?;
    let cold_reads = metric_value(server.addr, "fwe_expert_store_records_read_total")?
        .ok_or("no cold records-read series")?;
    let cold_resident = metric_value(server.addr, "fwe_expert_store_bank_resident_records")?
        .ok_or("no cold resident series")?;
    assert!(
        cold_lookups > 0.0 && cold_reads > 0.0 && cold_resident > 0.0,
        "live /metrics refreshed after cold completion: lookups={cold_lookups} reads={cold_reads} resident={cold_resident}"
    );
    send_shutdown_signal(server.id(), ShutdownSignalKind::Terminate)?;
    assert_eq!(
        server.wait_exit(EXIT_LIMIT)?,
        Some(0),
        "SIGTERM exits cleanly"
    );
    assert!(
        snap.exists(),
        "the shutdown wrote the snapshot without --cache-disk"
    );
    let saved = std::fs::read(&snap)?;
    assert_eq!(&saved[0..4], b"K3SN", "a valid K3SN snapshot is on disk");
    drop(server);

    // Second server on the same snapshot (still without `--cache-disk`): an immediate scrape
    // reports the restored bank before any request ran, with zero lookups so far.
    let mut server = spawn_server_without_disk_cache(&gguf, "tiny-glm5", &extra)?;
    let restored = metric_value(
        server.addr,
        "fwe_expert_store_snapshot_restored_records_total",
    )?
    .ok_or("no restored-records series")?;
    assert!(restored > 0.0, "the restart restored warm: {restored}");
    let resident = metric_value(server.addr, "fwe_expert_store_bank_resident_records")?
        .ok_or("no resident series")?;
    assert_eq!(
        resident, restored,
        "the restored records are resident: {resident} vs {restored}"
    );
    assert_eq!(
        metric_value(server.addr, "fwe_expert_store_lookups_total")?,
        Some(0.0),
        "no lookups before the warm request"
    );

    // The same prompt again: identical completion text, every lookup hits warm, and the bank
    // reads zero records from disk.
    let (again, _) = complete(server.addr, prompt, 4)?;
    assert_eq!(again, answer, "the warm restart is bit-identical");
    let warm_lookups = metric_value(server.addr, "fwe_expert_store_lookups_total")?
        .ok_or("no warm lookups series")?;
    let warm_hits =
        metric_value(server.addr, "fwe_expert_store_hits_total")?.ok_or("no warm hits series")?;
    let reads = metric_value(server.addr, "fwe_expert_store_records_read_total")?
        .ok_or("no records-read series")?;
    assert_eq!(
        warm_lookups, cold_lookups,
        "warm request refreshed /metrics lookups: {warm_lookups}"
    );
    assert_eq!(
        warm_hits, warm_lookups,
        "every warm lookup hit the restored bank: {warm_hits} / {warm_lookups}"
    );
    assert_eq!(reads, 0.0, "every expert was resident: {reads}");

    send_shutdown_signal(server.id(), ShutdownSignalKind::Terminate)?;
    assert_eq!(server.wait_exit(EXIT_LIMIT)?, Some(0));
    Ok(())
}
