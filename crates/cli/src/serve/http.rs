//! Bounded HTTP/1.1 request parsing, authentication and response writing.

use std::fmt;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::Path;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

use super::READ_TIMEOUT;
use super::sched::{ClassPriority, ClientClasses};
use super::slot::TimingsOut;

const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_CHUNK_LINE_BYTES: usize = 8 * 1024;
/// Default maximum HTTP request body size (`16 MiB`) for text-only servers.
pub(super) const DEFAULT_MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
/// Expanded maximum HTTP request body size (`64 MiB`) allowed only when `--mmproj` vision is active.
pub(super) const VISION_MAX_BODY_BYTES: usize = 64 * 1024 * 1024;
const MAX_STATIC_FILE_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug)]
pub(super) struct HttpRequest {
    method: String,
    path: String,
    #[cfg(test)]
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl HttpRequest {
    #[cfg(test)]
    pub(super) fn from_test_headers(headers: Vec<(String, String)>) -> Self {
        Self {
            method: "GET".to_owned(),
            path: "/props".to_owned(),
            headers,
            body: Vec::new(),
        }
    }

    pub(super) fn method(&self) -> &str {
        &self.method
    }

    pub(super) fn path(&self) -> &str {
        &self.path
    }

    pub(super) fn body(&self) -> &[u8] {
        &self.body
    }

    #[cfg(test)]
    pub(super) fn header(&self, lower_name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k == lower_name)
            .map(|(_, v)| v.as_str())
    }
}

/// `Read` adapter over `TcpStream` that enforces a single cumulative deadline across every
/// underlying `read()` syscall, preventing slowloris trickle attacks inside headers or bodies.
struct DeadlineReader<'a> {
    stream: &'a mut TcpStream,
    deadline: Instant,
}

impl<'a> DeadlineReader<'a> {
    fn new(stream: &'a mut TcpStream, deadline: Instant) -> Self {
        Self { stream, deadline }
    }

    fn inner_stream_mut(&mut self) -> &mut TcpStream {
        self.stream
    }
}

impl Read for DeadlineReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let now = Instant::now();
        if now >= self.deadline {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "HTTP request read deadline exceeded",
            ));
        }
        let _ = self.stream.set_read_timeout(Some(self.deadline - now));
        self.stream.read(buf)
    }
}

fn map_read_err(err: &io::Error, context: &str) -> (u16, &'static str, String) {
    if err.kind() == io::ErrorKind::TimedOut || err.kind() == io::ErrorKind::WouldBlock {
        (408, "Request Timeout", "HTTP request read timed out".into())
    } else {
        (400, "Bad Request", format!("{context}: {err}"))
    }
}

/// Reads a single `\n`-terminated line without ever buffering more than `max_bytes` bytes.
fn read_line_bounded<R: BufRead>(
    reader: &mut R,
    max_bytes: usize,
    overflow_status: (u16, &'static str, &'static str),
) -> Result<Option<Vec<u8>>, (u16, &'static str, String)> {
    let mut line = Vec::new();
    loop {
        let buf = reader
            .fill_buf()
            .map_err(|err| map_read_err(&err, "HTTP read error"))?;
        if buf.is_empty() {
            if line.is_empty() {
                return Ok(None);
            }
            return Err((400, "Bad Request", "unexpected EOF in HTTP framing".into()));
        }
        if let Some(nl_pos) = buf.iter().position(|&b| b == b'\n') {
            let take = nl_pos + 1;
            if line.len().saturating_add(take) > max_bytes {
                return Err((
                    overflow_status.0,
                    overflow_status.1,
                    overflow_status.2.into(),
                ));
            }
            line.extend_from_slice(&buf[..take]);
            reader.consume(take);
            return Ok(Some(line));
        }
        let avail = buf.len();
        if line.len().saturating_add(avail) > max_bytes {
            return Err((
                overflow_status.0,
                overflow_status.1,
                overflow_status.2.into(),
            ));
        }
        line.extend_from_slice(buf);
        reader.consume(avail);
    }
}

fn is_valid_header_name(name: &str) -> bool {
    !name.is_empty()
        && name.bytes().all(|b| {
            b.is_ascii_alphanumeric()
                || matches!(
                    b,
                    b'!' | b'#'
                        | b'$'
                        | b'%'
                        | b'&'
                        | b'\''
                        | b'*'
                        | b'+'
                        | b'-'
                        | b'.'
                        | b'^'
                        | b'_'
                        | b'`'
                        | b'|'
                        | b'~'
                )
        })
}

/// Parsed HTTP/1.x request line and headers waiting on caller authorization and route
/// validation before any request body bytes are allocated or read.
pub(super) struct HttpRequestHead<'a> {
    method: String,
    path: String,
    version_is_1_1: bool,
    headers: Vec<(String, String)>,
    content_length: Option<usize>,
    is_chunked: bool,
    expect_continue: bool,
    reader: BufReader<DeadlineReader<'a>>,
}

impl HttpRequestHead<'_> {
    pub(super) fn method(&self) -> &str {
        &self.method
    }

    pub(super) fn path(&self) -> &str {
        &self.path
    }

    pub(super) fn header(&self, lower_name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k == lower_name)
            .map(|(_, v)| v.as_str())
    }

    /// Reads the request body under `max_body_bytes` (sending `100 Continue` only after the
    /// caller has authorized the request and `Content-Length` is within bounds).
    pub(super) fn read_body(
        mut self,
        max_body_bytes: usize,
    ) -> Result<HttpRequest, (u16, &'static str, String)> {
        if let Some(len) = self.content_length
            && len > max_body_bytes
        {
            return Err((
                413,
                "Payload Too Large",
                format!("request body exceeds {max_body_bytes} byte cap"),
            ));
        }

        if self.expect_continue && self.version_is_1_1 {
            let sock = self.reader.get_mut().inner_stream_mut();
            let _ = sock.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
            let _ = sock.flush();
        }

        let body = if self.is_chunked {
            read_chunked_body(&mut self.reader, max_body_bytes)?
        } else if let Some(len) = self.content_length {
            let mut buf = vec![0u8; len];
            self.reader
                .read_exact(&mut buf)
                .map_err(|err| map_read_err(&err, "incomplete HTTP request body"))?;
            buf
        } else {
            Vec::new()
        };

        Ok(HttpRequest {
            method: self.method,
            path: self.path,
            #[cfg(test)]
            headers: self.headers,
            body,
        })
    }
}

pub(super) fn read_http_request_head(
    stream: &mut TcpStream,
) -> Result<Option<HttpRequestHead<'_>>, (u16, &'static str, String)> {
    let deadline = Instant::now() + READ_TIMEOUT;
    let mut reader = BufReader::new(DeadlineReader::new(stream, deadline));
    let mut raw_lines: Vec<String> = Vec::new();
    let mut total_hdr = 0usize;

    loop {
        let remaining = MAX_HEADER_BYTES.saturating_sub(total_hdr);
        if remaining == 0 {
            return Err((
                431,
                "Request Header Fields Too Large",
                "HTTP headers exceed 64 KiB cap".into(),
            ));
        }
        let Some(raw) = read_line_bounded(
            &mut reader,
            remaining,
            (
                431,
                "Request Header Fields Too Large",
                "HTTP headers exceed 64 KiB cap",
            ),
        )?
        else {
            if raw_lines.is_empty() {
                return Ok(None);
            }
            return Err((400, "Bad Request", "unexpected EOF in HTTP headers".into()));
        };
        total_hdr = total_hdr.saturating_add(raw.len());
        let line_str = String::from_utf8(raw)
            .map_err(|_| (400, "Bad Request", "non-UTF-8 HTTP headers".into()))?;
        let stripped = line_str
            .strip_suffix("\r\n")
            .or_else(|| line_str.strip_suffix('\n'))
            .unwrap_or(&line_str);
        if stripped.contains('\r') {
            return Err((400, "Bad Request", "bare CR inside HTTP header line".into()));
        }
        if stripped.is_empty() {
            break;
        }
        raw_lines.push(stripped.to_owned());
    }

    let mut lines = raw_lines.into_iter();
    let req_line = lines
        .next()
        .ok_or_else(|| (400, "Bad Request", "empty HTTP request line".to_owned()))?;
    let mut parts = req_line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| (400, "Bad Request", "missing HTTP method".to_owned()))?
        .to_owned();
    let path = parts
        .next()
        .ok_or_else(|| (400, "Bad Request", "missing HTTP path".to_owned()))?
        .to_owned();
    let version = parts
        .next()
        .ok_or_else(|| (400, "Bad Request", "missing HTTP version".to_owned()))?;
    if parts.next().is_some() || (version != "HTTP/1.1" && version != "HTTP/1.0") {
        return Err((400, "Bad Request", "invalid HTTP request line".into()));
    }
    let version_is_1_1 = version == "HTTP/1.1";

    let mut headers = Vec::new();
    let mut content_length: Option<usize> = None;
    let mut transfer_encoding: Option<String> = None;
    let mut expect_continue = false;

    for hline in lines {
        let Some((raw_name, raw_val)) = hline.split_once(':') else {
            return Err((400, "Bad Request", "malformed HTTP header line".into()));
        };
        if !is_valid_header_name(raw_name) {
            return Err((400, "Bad Request", "invalid HTTP header name".into()));
        }
        let lower_name = raw_name.to_ascii_lowercase();
        let val = raw_val.trim().to_owned();
        match lower_name.as_str() {
            "content-length" => {
                if content_length.is_some() {
                    return Err((400, "Bad Request", "duplicate Content-Length header".into()));
                }
                if val.is_empty() || !val.bytes().all(|b| b.is_ascii_digit()) {
                    return Err((400, "Bad Request", "invalid Content-Length header".into()));
                }
                let parsed: usize = val
                    .parse()
                    .map_err(|_| (400, "Bad Request", "Content-Length overflow".into()))?;
                content_length = Some(parsed);
            }
            "transfer-encoding" => {
                if transfer_encoding.is_some() {
                    return Err((
                        400,
                        "Bad Request",
                        "duplicate Transfer-Encoding header".into(),
                    ));
                }
                transfer_encoding = Some(val.to_ascii_lowercase());
            }
            "expect" if val.eq_ignore_ascii_case("100-continue") => {
                expect_continue = true;
            }
            _ => {}
        }
        headers.push((lower_name, val));
    }

    if transfer_encoding.is_some() && content_length.is_some() {
        return Err((
            400,
            "Bad Request",
            "conflicting Transfer-Encoding and Content-Length headers".into(),
        ));
    }

    let is_chunked = match transfer_encoding.as_deref() {
        None => false,
        Some("chunked") => true,
        Some(_) => {
            return Err((
                501,
                "Not Implemented",
                "unsupported Transfer-Encoding (only `chunked` is supported)".into(),
            ));
        }
    };

    Ok(Some(HttpRequestHead {
        method,
        path,
        version_is_1_1,
        headers,
        content_length,
        is_chunked,
        expect_continue,
        reader,
    }))
}

#[cfg(test)]
pub(super) fn read_http_request(
    stream: &mut TcpStream,
    max_body_bytes: usize,
) -> Result<Option<HttpRequest>, (u16, &'static str, String)> {
    match read_http_request_head(stream)? {
        Some(head) => head.read_body(max_body_bytes).map(Some),
        None => Ok(None),
    }
}

fn read_chunked_body<R: BufRead>(
    reader: &mut R,
    max_body_bytes: usize,
) -> Result<Vec<u8>, (u16, &'static str, String)> {
    let mut out = Vec::new();
    loop {
        let Some(raw_size) = read_line_bounded(
            reader,
            MAX_CHUNK_LINE_BYTES,
            (400, "Bad Request", "chunk size line exceeds 8 KiB cap"),
        )?
        else {
            return Err((400, "Bad Request", "unexpected EOF in chunked body".into()));
        };
        if !raw_size.ends_with(b"\r\n") {
            return Err((
                400,
                "Bad Request",
                "chunk size line must be terminated by CRLF".into(),
            ));
        }
        let size_str = std::str::from_utf8(&raw_size[..raw_size.len() - 2])
            .map_err(|_| (400, "Bad Request", "non-UTF-8 chunk size line".into()))?;
        let hex = size_str.split(';').next().unwrap_or("").trim();
        if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err((400, "Bad Request", "invalid chunk size".into()));
        }
        let chunk_len = usize::from_str_radix(hex, 16)
            .map_err(|_| (400, "Bad Request", "chunk size overflow".into()))?;
        if chunk_len == 0 {
            let mut trailer_bytes = 0usize;
            loop {
                let remaining = MAX_HEADER_BYTES.saturating_sub(trailer_bytes);
                if remaining == 0 {
                    return Err((
                        431,
                        "Request Header Fields Too Large",
                        "chunked trailers exceed 64 KiB cap".into(),
                    ));
                }
                let Some(trailer) = read_line_bounded(
                    reader,
                    remaining,
                    (
                        431,
                        "Request Header Fields Too Large",
                        "chunked trailers exceed 64 KiB cap",
                    ),
                )?
                else {
                    return Err((
                        400,
                        "Bad Request",
                        "unexpected EOF in chunked trailers".into(),
                    ));
                };
                if !trailer.ends_with(b"\r\n") {
                    return Err((
                        400,
                        "Bad Request",
                        "chunked trailer must be terminated by CRLF".into(),
                    ));
                }
                trailer_bytes = trailer_bytes.saturating_add(trailer.len());
                if trailer == b"\r\n" {
                    break;
                }
            }
            break;
        }
        let next_total = out.len().saturating_add(chunk_len);
        if next_total > max_body_bytes {
            return Err((
                413,
                "Payload Too Large",
                format!("chunked request body exceeds {max_body_bytes} byte cap"),
            ));
        }
        let start = out.len();
        out.resize(next_total, 0);
        reader
            .read_exact(&mut out[start..])
            .map_err(|err| map_read_err(&err, "incomplete chunk payload"))?;
        let mut crlf = [0u8; 2];
        reader
            .read_exact(&mut crlf)
            .map_err(|err| map_read_err(&err, "missing CRLF after chunk"))?;
        if crlf != *b"\r\n" {
            return Err((
                400,
                "Bad Request",
                "invalid chunk terminator (expected CRLF)".into(),
            ));
        }
    }
    Ok(out)
}

/// Multi-key authentication and client-class priority policy for `fwe serve`.
///
/// When no keys and no client classes are configured, authentication is off and every request
/// runs at priority `0`. Otherwise every configured API key — plus every key declared in
/// [`ClientClasses`] — is accepted, compared in constant time across the full key list without
/// early exit so neither key lengths nor table positions leak through timing, and mapped to its
/// [`ClassPriority`] (`0` for accepted keys not listed in [`ClientClasses`]).
#[derive(Clone, Default)]
pub(super) struct AuthPolicy {
    entries: Vec<(Box<[u8]>, ClassPriority)>,
    classes: ClientClasses,
}

impl fmt::Debug for AuthPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AuthPolicy")
            .field("key_count", &self.entries.len())
            .field("classes_enabled", &self.classes.enabled())
            .field("classes_top", &self.classes.top())
            .finish()
    }
}

impl AuthPolicy {
    /// Unauthenticated policy: every request is admitted at priority `0`.
    #[cfg(test)]
    pub(super) fn open() -> Self {
        Self::default()
    }

    /// Single-key policy without client classes (infallible test helper for valid static keys).
    #[cfg(test)]
    pub(super) fn from_test_key(key: &str) -> Self {
        Self {
            entries: vec![(key.as_bytes().to_vec().into_boxed_slice(), 0)],
            classes: ClientClasses::default(),
        }
    }

    /// Builds a validated policy from explicit API keys and optional [`ClientClasses`].
    ///
    /// Every key in `classes` is merged into the accepted key set automatically (matching the
    /// reference server's `LLAMA_CLIENT_CLASSES` loader), deduplicated in deterministic order.
    pub(super) fn new(keys: Vec<String>, classes: ClientClasses) -> Result<Self, String> {
        let mut entries: Vec<(Box<[u8]>, ClassPriority)> = Vec::new();
        let mut push_unique = |raw: &str| -> Result<(), String> {
            if raw.is_empty() {
                return Err("API key must not be empty".to_owned());
            }
            if raw.bytes().any(|b| matches!(b, b'\0' | b'\r' | b'\n')) {
                return Err("API key must not contain control characters".to_owned());
            }
            let bytes = raw.as_bytes();
            if entries
                .iter()
                .any(|(existing, _)| existing.as_ref() == bytes)
            {
                return Ok(());
            }
            let prio = classes.priority(Some(raw));
            entries.push((bytes.to_vec().into_boxed_slice(), prio));
            Ok(())
        };
        for key in &keys {
            push_unique(key)?;
        }
        for key in classes.keys() {
            push_unique(key)?;
        }
        Ok(Self { entries, classes })
    }

    pub(super) fn is_enabled(&self) -> bool {
        !self.entries.is_empty()
    }

    pub(super) fn key_count(&self) -> usize {
        self.entries.len()
    }

    pub(super) fn classes(&self) -> &ClientClasses {
        &self.classes
    }

    /// Authenticates parsed request headers before any request body is read.
    pub(super) fn authenticate_head(
        &self,
        head: &HttpRequestHead<'_>,
    ) -> Result<ClassPriority, ()> {
        self.authenticate_headers(|name| head.header(name))
    }

    /// Authenticates `req` and returns its [`ClassPriority`], or `Err(())` when unauthorized.
    #[cfg(test)]
    pub(super) fn authenticate(&self, req: &HttpRequest) -> Result<ClassPriority, ()> {
        self.authenticate_headers(|name| req.header(name))
    }

    fn authenticate_headers<'a>(
        &self,
        header: impl Fn(&str) -> Option<&'a str>,
    ) -> Result<ClassPriority, ()> {
        if self.entries.is_empty() {
            return Ok(0);
        }
        if let Some(auth) = header("authorization")
            && let Some((scheme, token)) = auth.split_once(' ')
            && scheme.eq_ignore_ascii_case("bearer")
        {
            return self.match_candidate(token.trim().as_bytes());
        }
        if let Some(key) = header("x-api-key") {
            return self.match_candidate(key.trim().as_bytes());
        }
        Err(())
    }

    fn match_candidate(&self, candidate: &[u8]) -> Result<ClassPriority, ()> {
        let mut any_match = 0usize;
        let mut matched_prio = 0i32;
        for (expected, prio) in &self.entries {
            let eq = usize::from(constant_time_eq(candidate, expected));
            let mask = (0usize.wrapping_sub(eq)) as i32;
            any_match |= eq;
            matched_prio |= (*prio) & mask;
        }
        if core::hint::black_box(any_match) != 0 {
            Ok(matched_prio)
        } else {
            Err(())
        }
    }
}

/// Constant-time secret comparison whose loop trip count depends solely on `expected.len()`.
fn constant_time_eq(candidate: &[u8], expected: &[u8]) -> bool {
    let mut diff = candidate.len() ^ expected.len();
    for (i, &exp_byte) in expected.iter().enumerate() {
        let cand_byte = if candidate.is_empty() {
            0u8
        } else {
            candidate[i % candidate.len()]
        };
        diff |= core::hint::black_box(usize::from(cand_byte ^ exp_byte));
    }
    core::hint::black_box(diff) == 0
}

fn percent_decode_path(raw: &str) -> Result<String, &'static str> {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return Err("truncated percent escape");
            }
            let hi = (bytes[i + 1] as char)
                .to_digit(16)
                .ok_or("invalid percent escape")?;
            let lo = (bytes[i + 2] as char)
                .to_digit(16)
                .ok_or("invalid percent escape")?;
            let val = ((hi << 4) | lo) as u8;
            if val == 0 {
                return Err("null byte in path");
            }
            out.push(val);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).map_err(|_| "non-UTF-8 path")
}

pub(super) fn serve_static_file(
    static_root: &Path,
    route: &str,
    head_only: bool,
    stream: &mut TcpStream,
) {
    let Ok(decoded) = percent_decode_path(route) else {
        let _ = write_plain_response(stream, 400, "Bad Request", "invalid path");
        return;
    };
    let rel = decoded.trim_start_matches('/');
    if rel.contains('\0') || rel.contains('\\') || rel.split('/').any(|seg| seg == "..") {
        let _ = write_plain_response(stream, 400, "Bad Request", "invalid path");
        return;
    }
    let candidate = if rel.is_empty() {
        static_root.join("index.html")
    } else {
        static_root.join(rel)
    };
    let target = match fs::canonicalize(&candidate) {
        Ok(p) if p.starts_with(static_root) && p.is_file() => p,
        _ => match fs::canonicalize(static_root.join("index.html")) {
            Ok(idx) if idx.starts_with(static_root) && idx.is_file() && !rel.contains('.') => idx,
            _ => {
                let _ = write_plain_response(stream, 404, "Not Found", "not found");
                return;
            }
        },
    };
    let Ok(file) = File::open(&target) else {
        let _ = write_plain_response(stream, 404, "Not Found", "not found");
        return;
    };
    let Ok(meta) = file.metadata() else {
        let _ = write_plain_response(stream, 404, "Not Found", "not found");
        return;
    };
    if !meta.is_file() {
        let _ = write_plain_response(stream, 404, "Not Found", "not found");
        return;
    }
    if meta.len() > MAX_STATIC_FILE_BYTES as u64 {
        let _ = write_plain_response(stream, 413, "Payload Too Large", "static asset too large");
        return;
    }
    let mut bytes = Vec::with_capacity((meta.len() as usize).min(MAX_STATIC_FILE_BYTES));
    if file
        .take((MAX_STATIC_FILE_BYTES + 1) as u64)
        .read_to_end(&mut bytes)
        .is_err()
    {
        let _ = write_plain_response(stream, 500, "Internal Server Error", "read error");
        return;
    }
    if bytes.len() > MAX_STATIC_FILE_BYTES {
        let _ = write_plain_response(stream, 413, "Payload Too Large", "static asset too large");
        return;
    }
    let mime = match target.extension().and_then(|e| e.to_str()) {
        Some("html") => "text/html; charset=utf-8",
        Some("js" | "mjs") => "application/javascript; charset=utf-8",
        Some("css") => "text/css; charset=utf-8",
        Some("json") => "application/json; charset=utf-8",
        Some("svg") => "image/svg+xml",
        Some("png") => "image/png",
        Some("ico") => "image/x-icon",
        Some("woff2") => "font/woff2",
        Some("wasm") => "application/wasm",
        _ => "application/octet-stream",
    };
    let _ = write_bytes_response(stream, 200, "OK", mime, &bytes, head_only);
}

pub(super) fn write_empty_cors(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
) -> io::Result<()> {
    let resp = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Methods: GET, POST, HEAD, OPTIONS\r\n\
         Access-Control-Allow-Headers: Content-Type, Authorization, X-API-Key, Anthropic-Version, Anthropic-Beta\r\n\
         Content-Length: 0\r\n\
         Connection: close\r\n\r\n"
    );
    stream.write_all(resp.as_bytes())?;
    stream.flush()
}

fn write_plain_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    body: &str,
) -> io::Result<()> {
    write_bytes_response(
        stream,
        status,
        reason,
        "text/plain; charset=utf-8",
        body.as_bytes(),
        false,
    )
}

pub(super) fn write_bytes_response(
    stream: &mut impl Write,
    status: u16,
    reason: &str,
    content_type: &str,
    body: &[u8],
    head_only: bool,
) -> io::Result<()> {
    write_bytes_response_with_headers(stream, status, reason, content_type, body, head_only, &[])
}

/// [`write_bytes_response`] with extra response headers (name, value) after the standard ones.
pub(super) fn write_bytes_response_with_headers(
    stream: &mut impl Write,
    status: u16,
    reason: &str,
    content_type: &str,
    body: &[u8],
    head_only: bool,
    extra_headers: &[(&str, String)],
) -> io::Result<()> {
    let mut header = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: {content_type}\r\n\
         X-Content-Type-Options: nosniff\r\n\
         Access-Control-Allow-Origin: *\r\n"
    );
    for (name, value) in extra_headers {
        header.push_str(&format!("{name}: {value}\r\n"));
    }
    header.push_str(&format!(
        "Content-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    ));
    stream.write_all(header.as_bytes())?;
    if !head_only {
        stream.write_all(body)?;
    }
    stream.flush()
}

pub(super) fn write_serializable_json_response<T: serde::Serialize>(
    stream: &mut impl Write,
    status: u16,
    reason: &str,
    body: &T,
) -> io::Result<()> {
    let payload =
        serde_json::to_vec(body).map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
    write_bytes_response(stream, status, reason, "application/json", &payload, false)
}

pub(super) fn write_json_response(
    stream: &mut impl Write,
    status: u16,
    reason: &str,
    body: &Value,
) -> io::Result<()> {
    write_serializable_json_response(stream, status, reason, body)
}

pub(super) fn write_sse_headers(stream: &mut TcpStream) -> io::Result<()> {
    let header = "HTTP/1.1 200 OK\r\n\
        Content-Type: text/event-stream\r\n\
        Cache-Control: no-cache\r\n\
        X-Content-Type-Options: nosniff\r\n\
        Access-Control-Allow-Origin: *\r\n\
        Connection: close\r\n\r\n";
    stream.write_all(header.as_bytes())?;
    stream.flush()
}

pub(super) fn write_sse_chunk(
    stream: &mut TcpStream,
    id: &str,
    created: u64,
    model: &str,
    delta: Value,
    finish_reason: Option<&str>,
    timings: Option<&TimingsOut>,
) -> io::Result<()> {
    let mut payload = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": finish_reason,
        }],
    });
    if let Some(timings) = timings {
        payload["timings"] = json!(timings);
    }
    write_sse_json(stream, &payload)
}

pub(super) fn write_sse_json(stream: &mut TcpStream, payload: &Value) -> io::Result<()> {
    let line = serde_json::to_string(payload)
        .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
    stream.write_all(b"data: ")?;
    stream.write_all(line.as_bytes())?;
    stream.write_all(b"\n\n")?;
    stream.flush()
}

pub(super) fn write_anthropic_sse_event(
    stream: &mut TcpStream,
    event: &str,
    payload: &Value,
) -> io::Result<()> {
    let line = serde_json::to_string(payload)
        .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
    stream.write_all(b"event: ")?;
    stream.write_all(event.as_bytes())?;
    stream.write_all(b"\ndata: ")?;
    stream.write_all(line.as_bytes())?;
    stream.write_all(b"\n\n")?;
    stream.flush()
}

pub(super) fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    #[test]
    fn constant_time_eq_and_multi_key_class_auth_behave_strictly()
    -> Result<(), Box<dyn std::error::Error>> {
        assert!(constant_time_eq(b"secret123", b"secret123"));
        assert!(!constant_time_eq(b"secret123", b"secret124"));
        assert!(!constant_time_eq(b"secret123", b"secret12"));
        assert!(!constant_time_eq(b"", b"secret123"));

        let classes = ClientClasses::parse("class-top-key 10 top\nclass-neg-key -3 low\n")?;
        let policy = AuthPolicy::new(vec!["shared-key".to_owned()], classes)?;
        assert!(policy.is_enabled());
        assert_eq!(policy.key_count(), 3);
        let dbg = format!("{policy:?}");
        assert!(!dbg.contains("shared-key"), "{dbg}");
        assert!(!dbg.contains("class-top-key"), "{dbg}");

        let bearer_req = |token: &str| HttpRequest {
            method: "POST".into(),
            path: "/v1/chat/completions".into(),
            headers: vec![("authorization".into(), format!("BEARER {token}"))],
            body: Vec::new(),
        };
        let x_api_req = |token: &str| HttpRequest {
            method: "POST".into(),
            path: "/v1/messages".into(),
            headers: vec![("x-api-key".into(), token.to_owned())],
            body: Vec::new(),
        };

        assert_eq!(
            AuthPolicy::open().authenticate(&bearer_req("anything")),
            Ok(0)
        );
        assert_eq!(policy.authenticate(&bearer_req("shared-key")), Ok(0));
        assert_eq!(policy.authenticate(&bearer_req("class-top-key")), Ok(10));
        assert_eq!(policy.authenticate(&x_api_req("class-neg-key")), Ok(-3));
        assert_eq!(policy.authenticate(&bearer_req("wrong")), Err(()));
        // Strict prefixes and extra-suffix extensions of configured keys must be rejected.
        assert_eq!(policy.authenticate(&bearer_req("shared-ke")), Err(()));
        assert_eq!(
            policy.authenticate(&bearer_req("shared-key-extra")),
            Err(())
        );
        assert_eq!(policy.authenticate(&bearer_req("class-top-ke")), Err(()));
        assert_eq!(policy.authenticate(&bearer_req("class-top-key!")), Err(()));
        assert_eq!(policy.authenticate(&x_api_req("class-neg-ke")), Err(()));
        assert_eq!(
            policy.authenticate(&x_api_req("class-neg-key-extra")),
            Err(())
        );

        // An invalid `Authorization: Bearer` header must not fall back to `X-Api-Key`.
        let conflicting = HttpRequest {
            method: "POST".into(),
            path: "/v1/messages".into(),
            headers: vec![
                ("authorization".into(), "Bearer wrong".into()),
                ("x-api-key".into(), "class-top-key".into()),
            ],
            body: Vec::new(),
        };
        assert_eq!(policy.authenticate(&conflicting), Err(()));

        let no_auth = HttpRequest {
            method: "GET".into(),
            path: "/v1/models".into(),
            headers: Vec::new(),
            body: Vec::new(),
        };
        assert_eq!(policy.authenticate(&no_auth), Err(()));
        assert!(AuthPolicy::new(vec!["".to_owned()], ClientClasses::default()).is_err());
        assert!(AuthPolicy::new(vec!["bad\nkey".to_owned()], ClientClasses::default()).is_err());
        Ok(())
    }

    #[test]
    fn read_chunked_body_enforces_strict_crlf_hex_and_line_caps() {
        let raw = b"5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n";
        let mut cursor = io::Cursor::new(&raw[..]);
        let decoded = read_chunked_body(&mut cursor, DEFAULT_MAX_BODY_BYTES);
        assert!(matches!(decoded, Ok(ref b) if b == b"hello world"));

        // Reject leading `+` in hex size, invalid trailing bytes, and LF-only framing.
        for bad in [
            &b"+5\r\nhello\r\n0\r\n\r\n"[..],
            &b"5\r\nhelloXX0\r\n\r\n"[..],
            &b"5\nhello\n0\n\n"[..],
            &b"ZZ\r\n"[..],
        ] {
            let mut c = io::Cursor::new(bad);
            assert!(read_chunked_body(&mut c, DEFAULT_MAX_BODY_BYTES).is_err());
        }

        // Bounded line reader rejects oversized line without reading unbounded input.
        let huge = vec![b'A'; MAX_CHUNK_LINE_BYTES + 128];
        let mut c_huge = io::Cursor::new(&huge[..]);
        assert!(read_chunked_body(&mut c_huge, DEFAULT_MAX_BODY_BYTES).is_err());
    }

    #[test]
    fn read_http_request_rejects_smuggling_and_parses_valid_post()
    -> Result<(), Box<dyn std::error::Error>> {
        let send_and_parse =
            |raw: &'static [u8]| -> Result<Option<HttpRequest>, (u16, &'static str, String)> {
                let Ok(listener) = TcpListener::bind("127.0.0.1:0") else {
                    return Err((500, "Internal Server Error", "bind failed".into()));
                };
                let Ok(addr) = listener.local_addr() else {
                    return Err((500, "Internal Server Error", "local_addr failed".into()));
                };
                let handle = std::thread::spawn(move || {
                    if let Ok(mut client) = TcpStream::connect(addr) {
                        let _ = client.write_all(raw);
                        let _ = client.flush();
                    }
                });
                let res = match listener.accept() {
                    Ok((mut srv, _)) => read_http_request(&mut srv, DEFAULT_MAX_BODY_BYTES),
                    Err(e) => Err((500, "Internal Server Error", e.to_string())),
                };
                let _ = handle.join();
                res
            };

        // Valid POST.
        let ok = send_and_parse(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer abc\r\nContent-Length: 17\r\n\r\n{\"hello\":\"world\"}",
        )
        .map_err(|(_, _, m)| m)?
        .ok_or("expected request")?;
        assert_eq!(ok.method, "POST");
        assert_eq!(ok.body, br#"{"hello":"world"}"#);

        // Reject duplicate Content-Length (CL-CL smuggling).
        assert!(
            send_and_parse(
                b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 2\r\nContent-Length: 2\r\n\r\n{}",
            )
            .is_err()
        );
        // Reject simultaneous Transfer-Encoding + Content-Length (CL-TE smuggling).
        assert!(
            send_and_parse(
                b"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\nContent-Length: 2\r\n\r\n0\r\n\r\n",
            )
            .is_err()
        );
        // Reject space before colon in header name.
        assert!(send_and_parse(b"GET /health HTTP/1.1\r\nHost : localhost\r\n\r\n").is_err());
        // Reject unsupported transfer coding.
        assert!(matches!(
            send_and_parse(
                b"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: gzip, chunked\r\n\r\n",
            ),
            Err((501, _, _))
        ));
        Ok(())
    }

    #[test]
    fn percent_decode_handles_valid_and_rejects_null_or_truncated() {
        assert_eq!(
            percent_decode_path("/my%20file.js").ok().as_deref(),
            Some("/my file.js")
        );
        assert!(percent_decode_path("/bad%00path").is_err());
        assert!(percent_decode_path("/trunc%2").is_err());
    }
}
