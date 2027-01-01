#![forbid(unsafe_code)]
//! Safe PTX `.entry` parameter analysis and ABI-checked kernel argument packing.
//!
//! CUDA C++ compiled by NVRTC lowers every 64-bit pointer and 64-bit integer kernel parameter to
//! `.param .u64 <entry>_param_<i>` in PTX (with `.ptr` added on `compute_120+`), while
//! `cuFuncGetParamInfo` reports only `(offset, size)` byte ranges. To enforce
//! [`fwe_core::backend::DevicePtr::is_read_only`] and prevent scalar-vs-pointer type confusion in
//! safe [`fwe_core::backend::Launch::launch`], this module parses the PTX `.entry` declarations and
//! tracks parameter provenance across the `.entry` body to classify each parameter as read-only
//! pointer, writable pointer, scalar, dead 8-byte slot, or by-value aggregate before packing launch
//! bytes.

use std::collections::HashMap;

use fwe_core::backend::{BackendError, KernelArg};

/// Maximum kernel parameter count supported by `CudaBackend` (`cuFuncGetParamInfo` bound).
pub const MAX_CUDA_KERNEL_PARAMS: usize = 256;

/// Architectural CUDA kernel parameter constant-bank ceiling (`sm_70+`: 32,764 bytes).
pub const MAX_CUDA_PARAM_BANK_BYTES: usize = 32_764;

/// Parameter access and kind inferred from a compiled PTX `.entry`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CudaParamKind {
    /// Device pointer dereferenced in global/generic memory (or explicitly declared `.ptr`).
    ///
    /// When `writable` is `true`, the kernel may store, atomically update, or reduce through this
    /// pointer (or passes it to a non-inlined `.func` call, or comes from a bodyless `.entry`
    /// prototype), so read-only registered [`fwe_core::backend::DevicePtr`] handles are rejected.
    Pointer { writable: bool },
    /// By-value scalar integer or floating-point parameter (`4` or `8` bytes).
    Scalar,
    /// Dead-code-eliminated 8-byte `.u64`/`.s64`/`.b64` parameter with zero reads in the `.entry`
    /// body and no `.ptr` qualifier (never read by the GPU hardware).
    Unused8Byte,
    /// By-value aggregate or vector parameter (`.b8 name[N]`, `.v2`, `.v4`, `.v8`) unsupported by
    /// scalar [`KernelArg`] variants.
    Aggregate,
}

/// Validated byte layout and access kind for one compiled CUDA kernel parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CudaParamSpec {
    offset: usize,
    size: usize,
    kind: CudaParamKind,
}

impl CudaParamSpec {
    /// Constructs a validated parameter specification from `cuFuncGetParamInfo` `(offset, size)`
    /// paired with PTX [`CudaParamKind`].
    pub fn new(offset: usize, size: usize, kind: CudaParamKind) -> Result<Self, BackendError> {
        if size == 0 {
            return Err(BackendError::InvalidCapability(
                "CUDA kernel parameter byte size must be > 0",
            ));
        }
        let end = offset
            .checked_add(size)
            .ok_or(BackendError::InvalidCapability(
                "CUDA kernel parameter layout offset overflow",
            ))?;
        if end > MAX_CUDA_PARAM_BANK_BYTES {
            return Err(BackendError::InvalidCapability(
                "CUDA kernel parameter range exceeds constant-bank byte limit",
            ));
        }
        if matches!(
            kind,
            CudaParamKind::Pointer { .. } | CudaParamKind::Unused8Byte
        ) && size != 8
        {
            return Err(BackendError::InvalidCapability(
                "CUDA 64-bit pointer parameter width must be 8 bytes",
            ));
        }
        Ok(Self { offset, size, kind })
    }

    #[must_use]
    pub const fn offset(self) -> usize {
        self.offset
    }

    #[must_use]
    pub const fn size(self) -> usize {
        self.size
    }

    #[must_use]
    pub const fn end(self) -> usize {
        self.offset + self.size
    }

    #[must_use]
    pub const fn kind(self) -> CudaParamKind {
        self.kind
    }
}

/// Packs typed [`KernelArg`] values into a zero-initialized parameter buffer matching `expected`
/// [`CudaParamSpec`] entries, enforcing pointer-vs-scalar kind matching and read-only pointer
/// protection.
pub fn pack_cuda_kernel_args(
    args: &[KernelArg],
    expected: &[CudaParamSpec],
) -> Result<Vec<u8>, BackendError> {
    if args.len() != expected.len() {
        return Err(BackendError::InvalidCapability(
            "kernel launch argument count does not match compiled function signature",
        ));
    }
    let mut total_bytes = 0usize;
    for (idx, (&arg, &spec)) in args.iter().zip(expected.iter()).enumerate() {
        if spec.end() > MAX_CUDA_PARAM_BANK_BYTES {
            return Err(BackendError::InvalidCapability(
                "CUDA kernel parameter range exceeds constant-bank byte limit",
            ));
        }
        validate_arg_against_spec(arg, spec)?;
        if expected[..idx]
            .iter()
            .any(|prev| spec.offset() < prev.end() && prev.offset() < spec.end())
        {
            return Err(BackendError::InvalidCapability(
                "CUDA kernel parameter byte ranges overlap",
            ));
        }
        total_bytes = total_bytes.max(spec.end());
    }
    let mut buf = vec![0u8; total_bytes];
    for (&arg, &spec) in args.iter().zip(expected.iter()) {
        let dst = &mut buf[spec.offset()..spec.end()];
        match arg {
            KernelArg::DevPtr(p) => dst.copy_from_slice(&p.raw().to_ne_bytes()),
            KernelArg::NullDevPtr => dst.copy_from_slice(&0u64.to_ne_bytes()),
            KernelArg::U32(v) => dst.copy_from_slice(&v.to_ne_bytes()),
            KernelArg::I32(v) => dst.copy_from_slice(&v.to_ne_bytes()),
            KernelArg::U64(v) => dst.copy_from_slice(&v.to_ne_bytes()),
            KernelArg::I64(v) => dst.copy_from_slice(&v.to_ne_bytes()),
            KernelArg::F32(v) => dst.copy_from_slice(&v.to_ne_bytes()),
        }
    }
    Ok(buf)
}

fn validate_arg_against_spec(arg: KernelArg, spec: CudaParamSpec) -> Result<(), BackendError> {
    match (arg, spec.kind()) {
        (KernelArg::DevPtr(ptr), CudaParamKind::Pointer { writable }) => {
            if spec.size() != 8 {
                return Err(BackendError::InvalidCapability(
                    "CUDA pointer parameter width must be 8 bytes",
                ));
            }
            if ptr.is_read_only() && writable {
                return Err(BackendError::InvalidCapability(
                    "read-only registered DevicePtr cannot be passed to a writable CUDA kernel pointer",
                ));
            }
            Ok(())
        }
        (KernelArg::NullDevPtr, CudaParamKind::Pointer { .. }) => {
            if spec.size() == 8 {
                Ok(())
            } else {
                Err(BackendError::InvalidCapability(
                    "CUDA pointer parameter width must be 8 bytes",
                ))
            }
        }
        (KernelArg::U32(_) | KernelArg::I32(_) | KernelArg::F32(_), CudaParamKind::Scalar) => {
            if spec.size() == 4 {
                Ok(())
            } else {
                Err(BackendError::InvalidCapability(
                    "kernel launch argument byte width does not match compiled function parameter",
                ))
            }
        }
        (KernelArg::U64(_) | KernelArg::I64(_), CudaParamKind::Scalar) => {
            if spec.size() == 8 {
                Ok(())
            } else {
                Err(BackendError::InvalidCapability(
                    "kernel launch argument byte width does not match compiled function parameter",
                ))
            }
        }
        (
            KernelArg::DevPtr(_) | KernelArg::NullDevPtr | KernelArg::U64(_) | KernelArg::I64(_),
            CudaParamKind::Unused8Byte,
        ) => {
            if spec.size() == 8 {
                Ok(())
            } else {
                Err(BackendError::InvalidCapability(
                    "CUDA unused 8-byte parameter width must be 8 bytes",
                ))
            }
        }
        (_, CudaParamKind::Aggregate)
        | (KernelArg::DevPtr(_) | KernelArg::NullDevPtr, CudaParamKind::Scalar)
        | (
            KernelArg::U32(_)
            | KernelArg::I32(_)
            | KernelArg::U64(_)
            | KernelArg::I64(_)
            | KernelArg::F32(_),
            CudaParamKind::Pointer { .. },
        )
        | (KernelArg::U32(_) | KernelArg::I32(_) | KernelArg::F32(_), CudaParamKind::Unused8Byte) => {
            Err(BackendError::InvalidCapability(
                "CUDA kernel launch argument kind does not match compiled function parameter",
            ))
        }
    }
}

/// Fixed 256-bit parameter index set (`0..MAX_CUDA_KERNEL_PARAMS`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct ParamMask([u64; 4]);

impl ParamMask {
    const EMPTY: Self = Self([0; 4]);

    fn singleton(idx: usize) -> Self {
        let mut m = [0u64; 4];
        if idx < MAX_CUDA_KERNEL_PARAMS {
            m[idx / 64] = 1u64 << (idx % 64);
        }
        Self(m)
    }

    fn is_empty(self) -> bool {
        self.0 == [0; 4]
    }

    fn bitor(self, rhs: Self) -> Self {
        Self([
            self.0[0] | rhs.0[0],
            self.0[1] | rhs.0[1],
            self.0[2] | rhs.0[2],
            self.0[3] | rhs.0[3],
        ])
    }

    fn bitor_assign(&mut self, rhs: Self) -> bool {
        let next = self.bitor(rhs);
        let changed = next != *self;
        *self = next;
        changed
    }

    fn indices(self) -> impl Iterator<Item = usize> {
        (0..4).flat_map(move |word_idx| {
            let mut word = self.0[word_idx];
            core::iter::from_fn(move || {
                if word == 0 {
                    None
                } else {
                    let bit = word.trailing_zeros() as usize;
                    word &= word - 1;
                    Some(word_idx * 64 + bit)
                }
            })
        })
    }
}

#[derive(Debug, Clone)]
struct ParsedParamDecl {
    name: String,
    size_bytes: usize,
    is_aggregate: bool,
    has_explicit_ptr: bool,
}

/// Strips `//` line comments, `/* ... */` block comments, and the interior contents of `"..."`
/// string literals (replacing string contents with `""` while preserving embedded newlines) so
/// paths like `.file 1 "/tmp//a/*b*/{}.cu"` cannot spoof comments, braces, or `.entry` headers.
pub fn strip_ptx_comments(ptx: &str) -> Result<String, BackendError> {
    let ptx = ptx.trim_end_matches('\0');
    if ptx.as_bytes().contains(&0) {
        return Err(BackendError::InvalidCapability(
            "PTX text contains an interior NUL byte",
        ));
    }
    let bytes = ptx.as_bytes();
    let mut out = String::with_capacity(ptx.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'"' {
            out.push('"');
            i += 1;
            let mut closed = false;
            let mut newlines = 0usize;
            while i < bytes.len() {
                if bytes[i] == b'\\' {
                    i += 1;
                    if i >= bytes.len() {
                        break;
                    }
                    if bytes[i] == b'\n' {
                        newlines += 1;
                    }
                    let ch = ptx[i..].chars().next().unwrap_or('\0');
                    i += ch.len_utf8();
                } else if bytes[i] == b'"' {
                    i += 1;
                    closed = true;
                    break;
                } else {
                    if bytes[i] == b'\n' {
                        newlines += 1;
                    }
                    let ch = ptx[i..].chars().next().unwrap_or('\0');
                    i += ch.len_utf8();
                }
            }
            if !closed {
                return Err(BackendError::InvalidCapability(
                    "unterminated string literal in PTX module",
                ));
            }
            out.push('"');
            for _ in 0..newlines {
                out.push('\n');
            }
        } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
        } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            let mut closed = false;
            while i + 1 < bytes.len() {
                if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    i += 2;
                    closed = true;
                    break;
                }
                if bytes[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            if !closed {
                return Err(BackendError::InvalidCapability(
                    "unterminated block comment in PTX module",
                ));
            }
            out.push(' ');
        } else {
            let ch = ptx[i..].chars().next().unwrap_or('\0');
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    Ok(out)
}

/// Checks whether byte `b` can appear in a PTX identifier.
#[must_use]
pub const fn is_ptx_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'$' || b == b'.' || b == b'%'
}

/// Skips whitespace and any kernel performance-tuning directives (including `;`-terminated
/// `.pragma "...";` clauses, `.maxntid`, `.reqntid`, `.minnctapersm`, `.maxnreg`, `.noreturn`)
/// between an `.entry` parameter list and its `{` body or `;` prototype terminator.
#[must_use]
pub fn skip_ptx_entry_tuning_directives(s: &str, mut idx: usize) -> usize {
    let b = s.as_bytes();
    loop {
        idx = skip_ws(s, idx);
        if idx >= b.len() || b[idx] == b'{' || b[idx] == b';' {
            return idx;
        }
        if b[idx..].starts_with(b".pragma") {
            let after_kw = idx + b".pragma".len();
            if after_kw < b.len() && (b[after_kw].is_ascii_whitespace() || b[after_kw] == b'"') {
                idx = after_kw;
                while idx < b.len() && b[idx] != b';' && b[idx] != b'{' {
                    idx += 1;
                }
                if idx < b.len() && b[idx] == b';' {
                    idx += 1;
                    continue;
                }
                return idx;
            }
        }
        while idx < b.len() && b[idx] != b'{' && b[idx] != b';' && !b[idx].is_ascii_whitespace() {
            idx += 1;
        }
    }
}

#[derive(Debug, Clone, Default)]
struct ParsedPtxStmt<'a> {
    labels: Vec<&'a str>,
    local_param_decls: Vec<&'a str>,
    predicated: bool,
    inst: Option<(&'a str, &'a str)>,
}

fn consume_ptx_uint(s: &str) -> Option<&str> {
    let s = s.trim_start();
    let b = s.as_bytes();
    if b.is_empty() {
        return None;
    }
    let mut i = 0usize;
    if b.len() >= 2 && b[0] == b'0' && matches!(b[1], b'x' | b'X') {
        i = 2;
        let start = i;
        while i < b.len() && b[i].is_ascii_hexdigit() {
            i += 1;
        }
        if i == start {
            return None;
        }
    } else if b.len() >= 2 && b[0] == b'0' && matches!(b[1], b'b' | b'B') {
        i = 2;
        let start = i;
        while i < b.len() && matches!(b[i], b'0' | b'1') {
            i += 1;
        }
        if i == start {
            return None;
        }
    } else {
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        if i == 0 {
            return None;
        }
    }
    while i < b.len() && matches!(b[i], b'u' | b'U' | b'l' | b'L') {
        i += 1;
    }
    if i < b.len() && (is_ptx_ident_char(b[i]) || b[i] == b'.') {
        return None;
    }
    Some(&s[i..])
}

fn consume_ptx_string(s: &str) -> Option<&str> {
    let s = s.trim_start();
    let mut chars = s.char_indices();
    let Some((0, '"')) = chars.next() else {
        return None;
    };
    while let Some((idx, ch)) = chars.next() {
        if ch == '\\' {
            let _ = chars.next()?;
        } else if ch == '"' {
            return Some(&s[idx + 1..]);
        }
    }
    None
}

fn consume_ptx_label_token(s: &str) -> Option<&str> {
    let s = s.trim_start();
    let b = s.as_bytes();
    let mut i = 0usize;
    while i < b.len() && (b[i].is_ascii_alphanumeric() || matches!(b[i], b'_' | b'$' | b'%' | b'.'))
    {
        i += 1;
    }
    if i == 0 { None } else { Some(&s[i..]) }
}

fn skip_ptx_debug_directive<'a>(directive: &str, after_kw: &'a str) -> Option<&'a str> {
    if after_kw.is_empty() {
        return None;
    }
    match directive {
        ".ident" => {
            if !after_kw.as_bytes()[0].is_ascii_whitespace() && !after_kw.starts_with('"') {
                return None;
            }
            consume_ptx_string(after_kw)
        }
        ".file" => {
            if !after_kw.as_bytes()[0].is_ascii_whitespace() {
                return None;
            }
            let mut cur = consume_ptx_uint(after_kw)?;
            cur = consume_ptx_string(cur)?;
            while let Some(after_comma) = cur.trim_start().strip_prefix(',') {
                cur = consume_ptx_uint(after_comma)?;
            }
            Some(cur)
        }
        ".loc" => {
            if !after_kw.as_bytes()[0].is_ascii_whitespace() {
                return None;
            }
            let mut cur = consume_ptx_uint(after_kw)?;
            cur = consume_ptx_uint(cur)?;
            cur = consume_ptx_uint(cur)?;
            while let Some(after_comma) = cur.trim_start().strip_prefix(',') {
                let kw_start = after_comma.trim_start();
                let kb = kw_start.as_bytes();
                let mut klen = 0usize;
                while klen < kb.len() && (kb[klen].is_ascii_alphanumeric() || kb[klen] == b'_') {
                    klen += 1;
                }
                if klen == 0 {
                    return None;
                }
                let kw = &kw_start[..klen];
                let after_attr = &kw_start[klen..];
                match kw {
                    "function_name" => {
                        cur = consume_ptx_label_token(after_attr)?;
                        let trimmed = cur.trim_start();
                        if let Some(after_sign) = trimmed
                            .strip_prefix('+')
                            .or_else(|| trimmed.strip_prefix('-'))
                        {
                            cur = consume_ptx_uint(after_sign)?;
                        }
                    }
                    "inlined_at" => {
                        cur = consume_ptx_uint(after_attr)?;
                        cur = consume_ptx_uint(cur)?;
                        cur = consume_ptx_uint(cur)?;
                    }
                    _ => return None,
                }
            }
            Some(cur)
        }
        _ => None,
    }
}

fn parse_ptx_stmt_full(raw_stmt: &str) -> ParsedPtxStmt<'_> {
    let mut s = raw_stmt;
    let mut labels = Vec::new();
    let mut local_param_decls = Vec::new();
    let mut predicated = false;
    loop {
        s = s.trim_start_matches(|c: char| c.is_ascii_whitespace() || c == '{' || c == '}');
        if s.is_empty() {
            return ParsedPtxStmt {
                labels,
                local_param_decls,
                predicated,
                inst: None,
            };
        }
        if s.starts_with('.') {
            let sb = s.as_bytes();
            let mut dlen = 1usize;
            while dlen < sb.len() && (sb[dlen].is_ascii_alphanumeric() || sb[dlen] == b'_') {
                dlen += 1;
            }
            let directive = &s[..dlen];
            if matches!(directive, ".loc" | ".file" | ".ident") {
                let Some(rem) = skip_ptx_debug_directive(directive, &s[dlen..]) else {
                    return ParsedPtxStmt {
                        labels,
                        local_param_decls,
                        predicated,
                        inst: None,
                    };
                };
                s = rem;
                continue;
            }
            if directive == ".param" {
                local_param_decls.extend(extract_symbol_identifiers(&s[dlen..]));
            }
            return ParsedPtxStmt {
                labels,
                local_param_decls,
                predicated,
                inst: None,
            };
        }
        if s.starts_with('@') {
            predicated = true;
            s = s[1..].trim_start();
            if let Some(after_bang) = s.strip_prefix('!') {
                s = after_bang.trim_start();
            }
            let sb = s.as_bytes();
            let mut k = 0usize;
            while k < sb.len()
                && (sb[k].is_ascii_alphanumeric()
                    || sb[k] == b'_'
                    || sb[k] == b'$'
                    || sb[k] == b'%')
            {
                k += 1;
            }
            if k == 0 {
                return ParsedPtxStmt {
                    labels,
                    local_param_decls,
                    predicated,
                    inst: None,
                };
            }
            s = &s[k..];
            continue;
        }

        // Check for a statement label `<ident>:` (single `:`, never `::` scoped state space).
        let sb = s.as_bytes();
        let mut k = 0usize;
        while k < sb.len()
            && (sb[k].is_ascii_alphanumeric() || sb[k] == b'_' || sb[k] == b'$' || sb[k] == b'%')
        {
            k += 1;
        }
        if k > 0 {
            let after_ident = s[k..].trim_start();
            if after_ident.starts_with(':') && !after_ident.starts_with("::") {
                labels.push(&s[..k]);
                s = &after_ident[1..];
                continue;
            }
        }
        break;
    }

    if s.is_empty() || s.starts_with('.') {
        return ParsedPtxStmt {
            labels,
            local_param_decls,
            predicated,
            inst: None,
        };
    }

    let sb = s.as_bytes();
    let mut op_len = 0usize;
    while op_len < sb.len()
        && (sb[op_len].is_ascii_alphanumeric()
            || sb[op_len] == b'_'
            || sb[op_len] == b'.'
            || sb[op_len] == b':')
    {
        op_len += 1;
    }
    if op_len == 0 {
        return ParsedPtxStmt {
            labels,
            local_param_decls,
            predicated,
            inst: None,
        };
    }
    ParsedPtxStmt {
        labels,
        local_param_decls,
        predicated,
        inst: Some((&s[..op_len], s[op_len..].trim())),
    }
}

/// Strips leading block braces `{`/`}`, token-delimited PTX debug directives (`.loc`, `.file`,
/// `.ident`), labels (`$L1:` or `$L1 :`), and predicate guards (`@%p1`, `@!%p1`, `@ %p1`,
/// `@! %p1`) from a `;`-delimited PTX statement and returns `(opcode, operands_slice)`, or `None`
/// for empty statements and `;`-terminated `.`-prefixed directives.
#[must_use]
pub fn split_ptx_statement(raw_stmt: &str) -> Option<(&str, &str)> {
    parse_ptx_stmt_full(raw_stmt).inst
}

/// Parses every `.entry` kernel in `ptx_bytes` and returns a map from entry symbol name to ordered
/// [`CudaParamKind`] list.
pub fn parse_ptx_kernels(
    mut ptx_bytes: &[u8],
) -> Result<HashMap<String, Vec<CudaParamKind>>, BackendError> {
    while ptx_bytes.last() == Some(&0) {
        ptx_bytes = &ptx_bytes[..ptx_bytes.len() - 1];
    }
    if ptx_bytes.contains(&0) {
        return Err(BackendError::InvalidCapability(
            "compiled CUDA PTX module contains an interior NUL byte",
        ));
    }
    let raw_text = core::str::from_utf8(ptx_bytes).map_err(|_| {
        BackendError::InvalidCapability("compiled CUDA module is not valid UTF-8 PTX")
    })?;
    let clean = strip_ptx_comments(raw_text)?;
    if !clean.contains(".version") {
        return Err(BackendError::InvalidCapability(
            "compiled CUDA module is missing PTX .version header",
        ));
    }

    let mut kernels: HashMap<String, (bool, Vec<CudaParamKind>)> = HashMap::new();
    let bytes = clean.as_bytes();
    let mut pos = 0usize;
    let mut brace_depth = 0usize;

    while pos < bytes.len() {
        let b = bytes[pos];
        if b == b'{' {
            brace_depth += 1;
            pos += 1;
            continue;
        }
        if b == b'}' {
            brace_depth = brace_depth.saturating_sub(1);
            pos += 1;
            continue;
        }
        if brace_depth == 0 && bytes[pos..].starts_with(b".entry") {
            let prev_ok = pos == 0 || !is_ptx_ident_char(bytes[pos - 1]);
            let after = pos + b".entry".len();
            let next_ok = after < bytes.len() && bytes[after].is_ascii_whitespace();
            if prev_ok && next_ok {
                let parsed = parse_entry_at(&clean, after)?;
                let has_body = parsed.body.is_some();
                let kinds = match parsed.body {
                    Some(body) => analyze_entry_body(&parsed.params, body)?,
                    None => parsed
                        .params
                        .iter()
                        .map(classify_bodyless_param)
                        .collect::<Result<Vec<_>, _>>()?,
                };
                match (kernels.get(&parsed.name), has_body) {
                    (Some((true, _)), true) => {
                        return Err(BackendError::InvalidCapability(
                            "duplicate PTX `.entry` kernel definition in CUDA module",
                        ));
                    }
                    (Some((true, existing)), false) => {
                        if existing.len() != kinds.len() {
                            return Err(BackendError::InvalidCapability(
                                "PTX `.entry` prototype parameter count disagrees with definition",
                            ));
                        }
                    }
                    (Some((false, existing)), true) => {
                        if existing.len() != kinds.len() {
                            return Err(BackendError::InvalidCapability(
                                "PTX `.entry` definition parameter count disagrees with prototype",
                            ));
                        }
                        kernels.insert(parsed.name, (true, kinds));
                    }
                    (Some((false, existing)), false) => {
                        if existing.len() != kinds.len() {
                            return Err(BackendError::InvalidCapability(
                                "conflicting PTX `.entry` prototypes in CUDA module",
                            ));
                        }
                    }
                    (None, _) => {
                        kernels.insert(parsed.name, (has_body, kinds));
                    }
                }
                pos = parsed.next_pos;
                continue;
            }
        }
        pos += 1;
    }

    Ok(kernels
        .into_iter()
        .map(|(name, (_, kinds))| (name, kinds))
        .collect())
}

fn classify_bodyless_param(decl: &ParsedParamDecl) -> Result<CudaParamKind, BackendError> {
    if decl.is_aggregate {
        Ok(CudaParamKind::Aggregate)
    } else if decl.has_explicit_ptr {
        if decl.size_bytes != 8 {
            return Err(BackendError::InvalidCapability(
                "non-64-bit PTX `.ptr` parameter in `.entry` declaration",
            ));
        }
        // Fail-closed (`writable: true`) for bodyless prototypes regardless of `.const` state-space
        // tokens so an unanalyzed external prototype can never accept a read-only `DevicePtr`.
        Ok(CudaParamKind::Pointer { writable: true })
    } else if decl.size_bytes == 8 {
        Ok(CudaParamKind::Pointer { writable: true })
    } else {
        Ok(CudaParamKind::Scalar)
    }
}

fn skip_ws(s: &str, mut idx: usize) -> usize {
    let b = s.as_bytes();
    while idx < b.len() && b[idx].is_ascii_whitespace() {
        idx += 1;
    }
    idx
}

struct ParsedEntry<'a> {
    name: String,
    params: Vec<ParsedParamDecl>,
    body: Option<&'a str>,
    next_pos: usize,
}

fn parse_entry_at(s: &str, after_entry_kw: usize) -> Result<ParsedEntry<'_>, BackendError> {
    let b = s.as_bytes();
    let name_start = skip_ws(s, after_entry_kw);
    let mut i = name_start;
    while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_' || b[i] == b'$') {
        i += 1;
    }
    if i == name_start {
        return Err(BackendError::InvalidCapability(
            "malformed PTX `.entry` missing kernel symbol name",
        ));
    }
    let name = s[name_start..i].to_owned();
    i = skip_ws(s, i);

    let mut params = Vec::new();
    if i < b.len() && b[i] == b'(' {
        let params_start = i + 1;
        let mut depth = 1usize;
        i += 1;
        while i < b.len() && depth > 0 {
            if b[i] == b'(' {
                depth += 1;
            } else if b[i] == b')' {
                depth -= 1;
            }
            i += 1;
        }
        if depth != 0 {
            return Err(BackendError::InvalidCapability(
                "unterminated parameter list in PTX `.entry`",
            ));
        }
        let params_str = &s[params_start..i - 1];
        if !params_str.trim().is_empty() {
            for clause in params_str.split(',') {
                params.push(parse_param_clause(clause)?);
                if params.len() > MAX_CUDA_KERNEL_PARAMS {
                    return Err(BackendError::InvalidCapability(
                        "CUDA kernel parameter count exceeds limit",
                    ));
                }
            }
        }
    }

    i = skip_ptx_entry_tuning_directives(s, i);
    if i >= b.len() {
        return Err(BackendError::InvalidCapability(
            "unterminated PTX `.entry` declaration",
        ));
    }
    if b[i] == b';' {
        return Ok(ParsedEntry {
            name,
            params,
            body: None,
            next_pos: i + 1,
        });
    }

    let body_start = i + 1;
    let mut depth = 1usize;
    i += 1;
    while i < b.len() && depth > 0 {
        if b[i] == b'{' {
            depth += 1;
        } else if b[i] == b'}' {
            depth -= 1;
        }
        i += 1;
    }
    if depth != 0 {
        return Err(BackendError::InvalidCapability(
            "unterminated `{ ... }` body in PTX `.entry`",
        ));
    }
    let body = &s[body_start..i - 1];
    Ok(ParsedEntry {
        name,
        params,
        body: Some(body),
        next_pos: i,
    })
}

fn parse_param_clause(raw_clause: &str) -> Result<ParsedParamDecl, BackendError> {
    let trimmed = raw_clause.trim();
    let (without_array, array_len, is_array) = if let Some(before_close) = trimmed.strip_suffix(']')
    {
        let open_idx = before_close
            .rfind('[')
            .ok_or(BackendError::InvalidCapability(
                "malformed array bound in PTX `.param`",
            ))?;
        let digits = before_close[open_idx + 1..].trim();
        let len: usize = digits
            .parse()
            .map_err(|_| BackendError::InvalidCapability("invalid array length in PTX `.param`"))?;
        if len == 0 {
            return Err(BackendError::InvalidCapability(
                "zero-length array in PTX `.param`",
            ));
        }
        (before_close[..open_idx].trim_end(), len, true)
    } else {
        (trimmed, 1usize, false)
    };

    if without_array.contains('[') || without_array.contains(']') {
        return Err(BackendError::InvalidCapability(
            "unsupported multi-dimensional or malformed array in PTX `.param`",
        ));
    }

    let tokens: Vec<&str> = without_array.split_whitespace().collect();
    if tokens.first().copied() != Some(".param") || tokens.len() < 3 {
        return Err(BackendError::InvalidCapability(
            "malformed `.param` declaration in PTX `.entry`",
        ));
    }

    let name_part = tokens[tokens.len() - 1];
    if name_part.is_empty()
        || name_part.starts_with('.')
        || !name_part
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'$')
    {
        return Err(BackendError::InvalidCapability(
            "invalid parameter symbol name in PTX `.param`",
        ));
    }

    let mut elem_bytes: Option<usize> = None;
    let mut vec_lanes: usize = 1;
    let mut has_explicit_ptr = false;
    let mut idx = 1usize;
    let qual_end = tokens.len() - 1;
    while idx < qual_end {
        let tok = tokens[idx];
        match tok {
            ".align" => {
                if idx + 1 >= qual_end {
                    return Err(BackendError::InvalidCapability(
                        "missing alignment value after `.align` in PTX `.param`",
                    ));
                }
                let align_val: usize = tokens[idx + 1].parse().map_err(|_| {
                    BackendError::InvalidCapability(
                        "invalid `.align` integer in PTX `.param` declaration",
                    )
                })?;
                if !align_val.is_power_of_two() {
                    return Err(BackendError::InvalidCapability(
                        "non-power-of-two `.align` in PTX `.param` declaration",
                    ));
                }
                idx += 2;
                continue;
            }
            ".ptr" => has_explicit_ptr = true,
            ".const" | ".global" | ".shared" | ".local" | ".generic" | ".param" => {}
            ".v2" => vec_lanes = 2,
            ".v4" => vec_lanes = 4,
            ".v8" => vec_lanes = 8,
            ".b8" | ".u8" | ".s8" | ".e4m3" | ".e5m2" => {
                if elem_bytes.replace(1).is_some() {
                    return Err(BackendError::InvalidCapability(
                        "duplicate type specifier in PTX `.param`",
                    ));
                }
            }
            ".b16" | ".u16" | ".s16" | ".f16" | ".bf16" | ".e4m3x2" | ".e5m2x2" => {
                if elem_bytes.replace(2).is_some() {
                    return Err(BackendError::InvalidCapability(
                        "duplicate type specifier in PTX `.param`",
                    ));
                }
            }
            ".b32" | ".u32" | ".s32" | ".f32" | ".f16x2" | ".bf16x2" | ".tf32" => {
                if elem_bytes.replace(4).is_some() {
                    return Err(BackendError::InvalidCapability(
                        "duplicate type specifier in PTX `.param`",
                    ));
                }
            }
            ".b64" | ".u64" | ".s64" | ".f64" => {
                if elem_bytes.replace(8).is_some() {
                    return Err(BackendError::InvalidCapability(
                        "duplicate type specifier in PTX `.param`",
                    ));
                }
            }
            ".b128" => {
                if elem_bytes.replace(16).is_some() {
                    return Err(BackendError::InvalidCapability(
                        "duplicate type specifier in PTX `.param`",
                    ));
                }
            }
            _ => {
                return Err(BackendError::InvalidCapability(
                    "unrecognized qualifier or type in PTX `.param` declaration",
                ));
            }
        }
        idx += 1;
    }

    let elem = elem_bytes.ok_or(BackendError::InvalidCapability(
        "missing type specifier in PTX `.param` declaration",
    ))?;
    let size_bytes = elem
        .checked_mul(vec_lanes)
        .and_then(|v| v.checked_mul(array_len))
        .ok_or(BackendError::InvalidCapability(
            "PTX `.param` byte size overflow",
        ))?;
    Ok(ParsedParamDecl {
        name: name_part.to_owned(),
        size_bytes,
        is_aggregate: is_array || vec_lanes > 1,
        has_explicit_ptr,
    })
}

fn extract_registers(text: &str) -> Vec<&str> {
    let bytes = text.as_bytes();
    let mut regs = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let start = i;
            i += 1;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'$')
            {
                i += 1;
            }
            if i > start + 1 {
                regs.push(&text[start..i]);
            }
        } else {
            i += 1;
        }
    }
    regs
}

fn extract_symbol_identifiers(text: &str) -> Vec<&str> {
    let bytes = text.as_bytes();
    let mut syms = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' || bytes[i] == b'$' {
            let prev_is_reg_or_dot = i > 0
                && (bytes[i - 1] == b'%'
                    || bytes[i - 1] == b'.'
                    || is_ptx_ident_char(bytes[i - 1]));
            let start = i;
            i += 1;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'$')
            {
                i += 1;
            }
            if !prev_is_reg_or_dot {
                syms.push(&text[start..i]);
            }
        } else {
            i += 1;
        }
    }
    syms
}

fn extract_bare_param_symbols(text: &str, param_index_by_name: &HashMap<&str, usize>) -> ParamMask {
    let mut mask = ParamMask::EMPTY;
    for sym in extract_symbol_identifiers(text) {
        if let Some(&pidx) = param_index_by_name.get(sym) {
            mask = mask.bitor(ParamMask::singleton(pidx));
        }
    }
    mask
}

fn first_bracket_inner(text: &str) -> Option<&str> {
    let open = text.find('[')?;
    let rest = &text[open + 1..];
    let close = rest.find(']')?;
    Some(rest[..close].trim())
}

fn all_bracket_inners(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut rem = text;
    while let Some(open) = rem.find('[') {
        let after = &rem[open + 1..];
        let Some(close) = after.find(']') else {
            break;
        };
        out.push(after[..close].trim());
        rem = &after[close + 1..];
    }
    out
}

fn split_top_level_operands(text: &str) -> Vec<&str> {
    let mut ops = Vec::new();
    let bytes = text.as_bytes();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'{' | b'[' | b'(' => depth += 1,
            b'}' | b']' | b')' => depth = depth.saturating_sub(1),
            b',' if depth == 0 => {
                ops.push(text[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    let tail = text[start..].trim();
    if !tail.is_empty() {
        ops.push(tail);
    }
    ops
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PtxSpace {
    Generic,
    Global,
    Param,
    Shared,
    Local,
    Const,
}

/// Splits a PTX opcode into its root mnemonic and memory state space, handling PTX 7.8+/8.x
/// sub-spaces (`param::entry`, `shared::cta`, `shared::cluster`) and preceding consistency
/// modifiers (`.weak`, `.volatile`, `.relaxed.*`, `.acquire.*`, `.release.*`, `.mmio`).
fn classify_ptx_opcode(opcode: &str) -> (&str, PtxSpace) {
    let mut segs = opcode.split('.');
    let base = segs.next().unwrap_or("");
    let mut space = PtxSpace::Generic;
    for seg in segs {
        let root = seg.split("::").next().unwrap_or(seg);
        match root {
            "global" => space = PtxSpace::Global,
            "param" => space = PtxSpace::Param,
            "shared" => space = PtxSpace::Shared,
            "local" => space = PtxSpace::Local,
            "const" => space = PtxSpace::Const,
            _ => {}
        }
    }
    (base, space)
}

fn parse_u64_imm(tok: &str) -> Option<u64> {
    let t = tok.trim().trim_end_matches(['u', 'U', 'l', 'L']);
    if let Some(neg) = t.strip_prefix('-') {
        let mag = if let Some(h) = neg.strip_prefix("0x").or_else(|| neg.strip_prefix("0X")) {
            u64::from_str_radix(h, 16).ok()?
        } else {
            neg.parse::<u64>().ok()?
        };
        Some(mag.wrapping_neg())
    } else if let Some(h) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u64::from_str_radix(h, 16).ok()
    } else {
        t.parse::<u64>().ok()
    }
}

fn is_small_disjoint_or_offset(op: &str) -> bool {
    extract_registers(op).is_empty() && parse_u64_imm(op).is_some_and(|v| v < 4096)
}

fn is_high_alignment_and_mask(op: &str) -> bool {
    extract_registers(op).is_empty()
        && parse_u64_imm(op).is_some_and(|v| v >= 0xffff_ffff_ffff_f000)
}

#[derive(Clone, Copy, PartialEq, Eq, Default)]
struct RegTaint {
    raw: ParamMask,
    base64: ParamMask,
    ptr: ParamMask,
    arith: ParamMask,
    entry_param_addr: ParamMask,
    local_param_addr: u64,
    local_param_overflow: bool,
    non_global_addr: bool,
}

impl RegTaint {
    fn merge(&mut self, other: Self) -> bool {
        let before = *self;
        self.raw.bitor_assign(other.raw);
        self.base64.bitor_assign(other.base64);
        self.ptr.bitor_assign(other.ptr);
        self.arith.bitor_assign(other.arith);
        self.entry_param_addr.bitor_assign(other.entry_param_addr);
        self.local_param_addr |= other.local_param_addr;
        self.local_param_overflow |= other.local_param_overflow;
        self.non_global_addr |= other.non_global_addr;
        *self != before
    }

    fn is_pure_non_global_base(&self) -> bool {
        (self.non_global_addr
            || !self.entry_param_addr.is_empty()
            || self.local_param_addr != 0
            || self.local_param_overflow)
            && self.ptr.is_empty()
            && self.base64.is_empty()
    }
}

/// Dense O(1)-read register/local-param taint vector paired with a sparse active-slot list so
/// CFG label joins only store and merge slots with non-default provenance instead of allocating
/// `O(num_labels * num_virtual_registers)` dense matrices on large unrolled PTX kernels.
///
/// Intentionally omits `DerefMut` so every mutation goes through [`Self::set`], [`Self::merge_at`],
/// [`Self::reset_with_stack_ptrs`], or [`Self::load_from_label`] and cannot desynchronize
/// `active_ids`.
struct SparseRegState {
    slots: Vec<RegTaint>,
    active_ids: Vec<usize>,
    is_active: Vec<bool>,
}

impl SparseRegState {
    fn new(total_slots: usize) -> Self {
        Self {
            slots: vec![RegTaint::default(); total_slots],
            active_ids: Vec::new(),
            is_active: vec![false; total_slots],
        }
    }

    fn clear(&mut self) {
        for &id in &self.active_ids {
            self.slots[id] = RegTaint::default();
            self.is_active[id] = false;
        }
        self.active_ids.clear();
    }

    fn reset_with_stack_ptrs(&mut self) {
        self.clear();
        for id in 0..self.slots.len().min(4) {
            self.slots[id].non_global_addr = true;
            self.is_active[id] = true;
            self.active_ids.push(id);
        }
    }

    fn set(&mut self, id: usize, val: RegTaint) {
        self.slots[id] = val;
        if val != RegTaint::default() && !self.is_active[id] {
            self.is_active[id] = true;
            self.active_ids.push(id);
        }
    }

    fn merge_at(&mut self, id: usize, val: RegTaint) {
        if val != RegTaint::default() {
            let _ = self.slots[id].merge(val);
            if !self.is_active[id] {
                self.is_active[id] = true;
                self.active_ids.push(id);
            }
        }
    }

    fn merge_into_label(&self, label_map: &mut HashMap<usize, RegTaint>) -> bool {
        let mut changed = false;
        for &id in &self.active_ids {
            let src = self.slots[id];
            if src != RegTaint::default() {
                changed |= label_map.entry(id).or_default().merge(src);
            }
        }
        changed
    }

    fn load_from_label(&mut self, label_map: &HashMap<usize, RegTaint>) {
        self.clear();
        for (&id, &t) in label_map {
            if t != RegTaint::default() {
                self.slots[id] = t;
                self.is_active[id] = true;
                self.active_ids.push(id);
            }
        }
    }
}

impl core::ops::Deref for SparseRegState {
    type Target = [RegTaint];

    fn deref(&self) -> &Self::Target {
        &self.slots
    }
}

fn is_stack_ptr_reg(name: &str) -> bool {
    matches!(name, "%SP" | "%SPL" | "%sp" | "%spl")
}

/// Returns `true` only for standard PTX ALU/move/conversion opcodes whose `ops[0]` is guaranteed
/// by the PTX ISA to be a pure write-only destination register operand (never a read-only source
/// register as in `nanosleep.u32 %r1` or `tcgen05.dealloc %r1, %r2`). Unrecognized opcodes
/// conservatively merge (`predicated = true`) instead of overwriting `ops[0]` so unknown PTX
/// extensions fail closed and can never erase pointer or scalar provenance.
fn is_known_pure_def_alu(base: &str) -> bool {
    matches!(
        base,
        "mov"
            | "selp"
            | "slct"
            | "shfl"
            | "prmt"
            | "add"
            | "addc"
            | "sub"
            | "subc"
            | "mul"
            | "mul24"
            | "mad"
            | "madc"
            | "mad24"
            | "fma"
            | "div"
            | "rem"
            | "abs"
            | "neg"
            | "min"
            | "max"
            | "and"
            | "or"
            | "xor"
            | "not"
            | "cnot"
            | "lop3"
            | "shl"
            | "shr"
            | "shf"
            | "cvt"
            | "cvtpack"
            | "rcp"
            | "sqrt"
            | "rsqrt"
            | "sin"
            | "cos"
            | "lg2"
            | "ex2"
            | "tanh"
            | "bfi"
            | "bfe"
            | "bfind"
            | "brev"
            | "clz"
            | "popc"
            | "fns"
            | "dp4a"
            | "dp2a"
            | "sad"
            | "testp"
            | "copysign"
            | "redux"
    )
}

fn eval_expr_taint(text: &str, reg_ids: &HashMap<&str, usize>, regs: &[RegTaint]) -> RegTaint {
    let mut acc = RegTaint::default();
    for r in extract_registers(text) {
        if let Some(&id) = reg_ids.get(r) {
            let _ = acc.merge(regs[id]);
        }
    }
    acc
}

fn propagate_mask_alu(
    base: &str,
    ops: &[&str],
    reg_ids: &HashMap<&str, usize>,
    regs: &[RegTaint],
    proj: fn(&RegTaint) -> ParamMask,
) -> ParamMask {
    let get = |text: &str| -> ParamMask {
        let mut acc = ParamMask::EMPTY;
        for r in extract_registers(text) {
            if let Some(&id) = reg_ids.get(r) {
                acc = acc.bitor(proj(&regs[id]));
            }
        }
        acc
    };
    let get_arith = |text: &str| -> ParamMask {
        let mut acc = ParamMask::EMPTY;
        for r in extract_registers(text) {
            if let Some(&id) = reg_ids.get(r) {
                acc = acc.bitor(regs[id].arith);
            }
        }
        acc
    };

    match base {
        "mov" => {
            let mut acc = ParamMask::EMPTY;
            for &src_op in &ops[1..] {
                acc = acc.bitor(get(src_op));
            }
            acc
        }
        "selp" | "slct" if ops.len() >= 3 => get(ops[1]).bitor(get(ops[2])),
        "shfl" if ops.len() >= 2 => get(ops[1]),
        "prmt" if ops.len() >= 3 => get(ops[1]).bitor(get(ops[2])),
        "add" | "addc" if ops.len() >= 3 => get(ops[1]).bitor(get(ops[2])),
        "sub" | "subc" if ops.len() >= 3 => {
            let m1 = get(ops[1]);
            let m2 = get(ops[2]);
            if m2.is_empty() { m1 } else { ParamMask::EMPTY }
        }
        "mad" if ops.len() >= 4 => {
            let m1 = get(ops[1]);
            let m2 = get(ops[2]);
            let mut out = get(ops[3]);
            if extract_registers(ops[2]).is_empty() && parse_u64_imm(ops[2]) == Some(1) {
                out = out.bitor(m1);
            }
            if extract_registers(ops[1]).is_empty() && parse_u64_imm(ops[1]) == Some(1) {
                out = out.bitor(m2);
            }
            out
        }
        "or" if ops.len() >= 3 => {
            let m1 = get(ops[1]);
            let m2 = get(ops[2]);
            if !m1.is_empty()
                && m2.is_empty()
                && get_arith(ops[2]).is_empty()
                && is_small_disjoint_or_offset(ops[2])
            {
                m1
            } else if !m2.is_empty()
                && m1.is_empty()
                && get_arith(ops[1]).is_empty()
                && is_small_disjoint_or_offset(ops[1])
            {
                m2
            } else {
                ParamMask::EMPTY
            }
        }
        "and" if ops.len() >= 3 => {
            let m1 = get(ops[1]);
            let m2 = get(ops[2]);
            if !m1.is_empty()
                && m2.is_empty()
                && get_arith(ops[2]).is_empty()
                && is_high_alignment_and_mask(ops[2])
            {
                m1
            } else if !m2.is_empty()
                && m1.is_empty()
                && get_arith(ops[1]).is_empty()
                && is_high_alignment_and_mask(ops[1])
            {
                m2
            } else {
                ParamMask::EMPTY
            }
        }
        _ => ParamMask::EMPTY,
    }
}

fn propagate_non_global_alu(
    base: &str,
    ops: &[&str],
    reg_ids: &HashMap<&str, usize>,
    regs: &[RegTaint],
) -> (u64, bool, bool) {
    let get = |text: &str| -> (u64, bool, bool) {
        let t = eval_expr_taint(text, reg_ids, regs);
        (
            t.local_param_addr,
            t.local_param_overflow,
            t.non_global_addr,
        )
    };
    let get_arith = |text: &str| -> ParamMask { eval_expr_taint(text, reg_ids, regs).arith };

    match base {
        "mov" => {
            let mut lp = 0u64;
            let mut lpo = false;
            let mut ng = false;
            for &src_op in &ops[1..] {
                let (a, b, c) = get(src_op);
                lp |= a;
                lpo |= b;
                ng |= c;
            }
            (lp, lpo, ng)
        }
        "selp" | "slct" | "prmt" if ops.len() >= 3 => {
            let (lp1, lpo1, ng1) = get(ops[1]);
            let (lp2, lpo2, ng2) = get(ops[2]);
            (lp1 | lp2, lpo1 || lpo2, ng1 || ng2)
        }
        "shfl" if ops.len() >= 2 => get(ops[1]),
        "add" | "addc" if ops.len() >= 3 => {
            let (lp1, lpo1, ng1) = get(ops[1]);
            let (lp2, lpo2, ng2) = get(ops[2]);
            (lp1 | lp2, lpo1 || lpo2, ng1 || ng2)
        }
        "sub" | "subc" if ops.len() >= 3 => {
            let (lp1, lpo1, ng1) = get(ops[1]);
            let (lp2, lpo2, ng2) = get(ops[2]);
            let rhs_has_any = lp2 != 0 || lpo2 || ng2;
            if rhs_has_any {
                (0, false, false)
            } else {
                (lp1, lpo1, ng1)
            }
        }
        "mad" if ops.len() >= 4 => get(ops[3]),
        "or" if ops.len() >= 3 => {
            let (lp1, lpo1, ng1) = get(ops[1]);
            let (lp2, lpo2, ng2) = get(ops[2]);
            if (lp1 != 0 || lpo1 || ng1)
                && lp2 == 0
                && !lpo2
                && !ng2
                && get_arith(ops[2]).is_empty()
                && is_small_disjoint_or_offset(ops[2])
            {
                (lp1, lpo1, ng1)
            } else if (lp2 != 0 || lpo2 || ng2)
                && lp1 == 0
                && !lpo1
                && !ng1
                && get_arith(ops[1]).is_empty()
                && is_small_disjoint_or_offset(ops[1])
            {
                (lp2, lpo2, ng2)
            } else {
                (0, false, false)
            }
        }
        "and" if ops.len() >= 3 => {
            let (lp1, lpo1, ng1) = get(ops[1]);
            let (lp2, lpo2, ng2) = get(ops[2]);
            if (lp1 != 0 || lpo1 || ng1)
                && lp2 == 0
                && !lpo2
                && !ng2
                && get_arith(ops[2]).is_empty()
                && is_high_alignment_and_mask(ops[2])
            {
                (lp1, lpo1, ng1)
            } else if (lp2 != 0 || lpo2 || ng2)
                && lp1 == 0
                && !lpo1
                && !ng1
                && get_arith(ops[1]).is_empty()
                && is_high_alignment_and_mask(ops[1])
            {
                (lp2, lpo2, ng2)
            } else {
                (0, false, false)
            }
        }
        _ => (0, false, false),
    }
}

fn analyze_entry_body(
    params: &[ParsedParamDecl],
    body: &str,
) -> Result<Vec<CudaParamKind>, BackendError> {
    let n = params.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let param_index_by_name: HashMap<&str, usize> = params
        .iter()
        .enumerate()
        .map(|(i, p)| (p.name.as_str(), i))
        .collect();

    let mut stmts: Vec<ParsedPtxStmt<'_>> = Vec::new();
    for raw_stmt in body.split(';') {
        let parsed = parse_ptx_stmt_full(raw_stmt);
        if !parsed.labels.is_empty()
            || !parsed.local_param_decls.is_empty()
            || parsed.inst.is_some()
        {
            stmts.push(parsed);
        }
    }

    // Intern all registers (`%rd1`, `%r0`, `%SP`, ...) and local call `.param` symbols (`param0`,
    // `retval0`, ...) referenced in the `.entry` body into one flat CFG state vector so both
    // virtual registers and scoped `{ .param ... param0; }` call buffers are tracked
    // flow-sensitively across redeclarations, overwrites, and branches.
    let mut reg_ids: HashMap<&str, usize> = HashMap::new();
    for sp in ["%SP", "%SPL", "%sp", "%spl"] {
        let next = reg_ids.len();
        reg_ids.insert(sp, next);
    }
    let mut local_param_ids: HashMap<&str, usize> = HashMap::new();
    let mut label_indices: HashMap<&str, Vec<usize>> = HashMap::new();
    let mut all_labeled_stmts: Vec<usize> = Vec::new();

    for (sidx, stmt) in stmts.iter().enumerate() {
        if !stmt.labels.is_empty() {
            all_labeled_stmts.push(sidx);
            for &lbl in &stmt.labels {
                label_indices.entry(lbl).or_default().push(sidx);
            }
        }
        for &sym in &stmt.local_param_decls {
            if !param_index_by_name.contains_key(sym) && !local_param_ids.contains_key(sym) {
                let next = local_param_ids.len();
                local_param_ids.insert(sym, next);
            }
        }
        if let Some((opcode, rest)) = stmt.inst {
            for r in extract_registers(rest) {
                if !reg_ids.contains_key(r) {
                    let next = reg_ids.len();
                    reg_ids.insert(r, next);
                }
            }
            let (base, space) = classify_ptx_opcode(opcode);
            if space == PtxSpace::Param || base == "call" {
                for sym in extract_symbol_identifiers(rest) {
                    if !param_index_by_name.contains_key(sym) && !local_param_ids.contains_key(sym)
                    {
                        let next = local_param_ids.len();
                        local_param_ids.insert(sym, next);
                    }
                }
            }
        }
    }
    let num_regs = reg_ids.len();
    let num_local_params = local_param_ids.len();
    let total_slots = num_regs + num_local_params;

    let assign_dst_regs =
        |regs: &mut SparseRegState, dst_op: &str, val: RegTaint, predicated: bool| {
            let (primary_dst, pred_dst) = match dst_op.split_once('|') {
                Some((a, b)) => (a, Some(b)),
                None => (dst_op, None),
            };
            for dst_r in extract_registers(primary_dst) {
                if is_stack_ptr_reg(dst_r) {
                    continue;
                }
                if let Some(&id) = reg_ids.get(dst_r) {
                    if predicated {
                        regs.merge_at(id, val);
                    } else {
                        regs.set(id, val);
                    }
                }
            }
            // In PTX `d|p` syntax (e.g. `shfl.sync %r3|%p1`, `setp %p1|%p2`, `ld.global %f1|%p1`),
            // any register after `|` is a 1-bit boolean predicate and carries zero pointer/integer
            // provenance.
            if let Some(p_part) = pred_dst {
                for pred_r in extract_registers(p_part) {
                    if is_stack_ptr_reg(pred_r) {
                        continue;
                    }
                    if let Some(&id) = reg_ids.get(pred_r)
                        && !predicated
                    {
                        regs.set(id, RegTaint::default());
                    }
                }
            }
        };

    let mut param_loaded = vec![false; n];
    let mut param_is_ptr: Vec<bool> = params.iter().map(|p| p.has_explicit_ptr).collect();
    // Note: NVVM 20+ (`compute_120+`) emits `.param .u64 .ptr .align 1` without `.const` on all
    // C++ pointer parameters (including `const T*`), so `writable` for defined `.entry { ... }`
    // bodies is determined strictly by actual global/generic writes (or `call`s) in the body.
    let mut param_writable = vec![false; n];

    let mut mask_8byte_params = ParamMask::EMPTY;
    for (i, p) in params.iter().enumerate() {
        if !p.is_aggregate && p.size_bytes == 8 {
            mask_8byte_params = mask_8byte_params.bitor(ParamMask::singleton(i));
        }
    }

    let max_inner_iters = all_labeled_stmts
        .len()
        .saturating_mul(8)
        .saturating_add(stmts.len())
        .saturating_add(n)
        .saturating_add(16);

    for _ in 0..=n {
        let mut ptr_set_grew = false;
        let mut current_ptr_mask = ParamMask::EMPTY;
        for (i, &is_p) in param_is_ptr.iter().enumerate() {
            if is_p {
                current_ptr_mask = current_ptr_mask.bitor(ParamMask::singleton(i));
            }
        }

        let mut label_in: HashMap<usize, HashMap<usize, RegTaint>> = all_labeled_stmts
            .iter()
            .map(|&idx| (idx, HashMap::new()))
            .collect();
        let mut label_reachable: HashMap<usize, bool> =
            all_labeled_stmts.iter().map(|&idx| (idx, false)).collect();
        let mut regs = SparseRegState::new(total_slots);
        let mut local_shared_mem = RegTaint::default();
        let mut local_param_overflow_mem = RegTaint::default();
        // `(known_ptr_taint, base64_taint)` for 64-bit values written into global memory.
        let mut global_ptr_mem: (ParamMask, ParamMask) = (ParamMask::EMPTY, ParamMask::EMPTY);

        let resolve_mem_addr_mask = |addr_t: RegTaint, known_ptrs: ParamMask| -> ParamMask {
            let pm = addr_t.ptr;
            let bm = addr_t.base64;
            let am = addr_t.arith;
            let am_ptrs = ParamMask([
                am.0[0] & known_ptrs.0[0],
                am.0[1] & known_ptrs.0[1],
                am.0[2] & known_ptrs.0[2],
                am.0[3] & known_ptrs.0[3],
            ]);
            let has_non_global_base = addr_t.non_global_addr
                || !addr_t.entry_param_addr.is_empty()
                || addr_t.local_param_addr != 0
                || addr_t.local_param_overflow;
            let base = if !pm.is_empty() {
                pm
            } else if !bm.is_empty() {
                let am_8 = ParamMask([
                    am.0[0] & mask_8byte_params.0[0],
                    am.0[1] & mask_8byte_params.0[1],
                    am.0[2] & mask_8byte_params.0[2],
                    am.0[3] & mask_8byte_params.0[3],
                ]);
                bm.bitor(am_8)
            } else if has_non_global_base {
                ParamMask::EMPTY
            } else {
                am
            };
            base.bitor(am_ptrs)
        };

        let make_entry_param_load_taint = |sym_mask: ParamMask,
                                           param_is_ptr: &[bool],
                                           param_loaded: &mut [bool],
                                           changed: &mut bool|
         -> RegTaint {
            let mut ptr_seed = ParamMask::EMPTY;
            let mut base64_seed = ParamMask::EMPTY;
            for pidx in sym_mask.indices() {
                if !param_loaded[pidx] {
                    param_loaded[pidx] = true;
                    *changed = true;
                }
                if params[pidx].has_explicit_ptr || param_is_ptr[pidx] {
                    ptr_seed = ptr_seed.bitor(ParamMask::singleton(pidx));
                }
                if !params[pidx].is_aggregate && params[pidx].size_bytes == 8 {
                    base64_seed = base64_seed.bitor(ParamMask::singleton(pidx));
                }
            }
            RegTaint {
                raw: sym_mask,
                base64: base64_seed,
                ptr: ptr_seed,
                arith: sym_mask,
                ..RegTaint::default()
            }
        };

        for _ in 0..max_inner_iters {
            let mut changed = false;
            regs.reset_with_stack_ptrs();
            let mut reachable = true;

            for (sidx, stmt) in stmts.iter().enumerate() {
                if !stmt.labels.is_empty() {
                    if reachable {
                        if let Some(rflag) = label_reachable.get_mut(&sidx)
                            && !*rflag
                        {
                            *rflag = true;
                            changed = true;
                        }
                        if let Some(in_map) = label_in.get_mut(&sidx) {
                            changed |= regs.merge_into_label(in_map);
                        }
                    }
                    reachable = label_reachable.get(&sidx).copied().unwrap_or(false);
                    if reachable && let Some(in_map) = label_in.get(&sidx) {
                        regs.load_from_label(in_map);
                    }
                }
                if !reachable {
                    continue;
                }

                // Scoped `.param` declarations inside `{ // Callseq Start ... }` blocks reset
                // reused NVRTC call-parameter symbols (`param0`, `retval0`, ...) for the new scope.
                for &decl_sym in &stmt.local_param_decls {
                    if let Some(&lp_id) = local_param_ids.get(decl_sym) {
                        regs.set(num_regs + lp_id, RegTaint::default());
                    }
                }

                let Some((opcode, rest)) = stmt.inst else {
                    continue;
                };
                let (base, space) = classify_ptx_opcode(opcode);

                if base == "bra" {
                    let ops = split_top_level_operands(rest);
                    let targets: Option<&[usize]> = ops
                        .last()
                        .and_then(|tgt| label_indices.get(tgt.trim()))
                        .map(Vec::as_slice);
                    let slice = targets.unwrap_or(all_labeled_stmts.as_slice());
                    for &t_idx in slice {
                        if let Some(rflag) = label_reachable.get_mut(&t_idx)
                            && !*rflag
                        {
                            *rflag = true;
                            changed = true;
                        }
                        if let Some(in_map) = label_in.get_mut(&t_idx) {
                            changed |= regs.merge_into_label(in_map);
                        }
                    }
                    if !stmt.predicated {
                        reachable = false;
                    }
                    continue;
                }

                if base == "brx" {
                    for &t_idx in &all_labeled_stmts {
                        if let Some(rflag) = label_reachable.get_mut(&t_idx)
                            && !*rflag
                        {
                            *rflag = true;
                            changed = true;
                        }
                        if let Some(in_map) = label_in.get_mut(&t_idx) {
                            changed |= regs.merge_into_label(in_map);
                        }
                    }
                    if !stmt.predicated {
                        reachable = false;
                    }
                    continue;
                }

                if matches!(base, "ret" | "exit") {
                    if !stmt.predicated {
                        reachable = false;
                    }
                    continue;
                }

                if matches!(base, "ld" | "ldu") && space == PtxSpace::Param {
                    let ops = split_top_level_operands(rest);
                    if ops.len() >= 2
                        && let Some(inner) = first_bracket_inner(ops[1])
                    {
                        let addr_t = eval_expr_taint(inner, &reg_ids, &regs);
                        let sym_mask = extract_bare_param_symbols(inner, &param_index_by_name)
                            .bitor(addr_t.entry_param_addr);
                        let mut loaded = if !sym_mask.is_empty() {
                            make_entry_param_load_taint(
                                sym_mask,
                                &param_is_ptr,
                                &mut param_loaded,
                                &mut changed,
                            )
                        } else {
                            RegTaint::default()
                        };
                        for sym in extract_symbol_identifiers(inner) {
                            if let Some(&lp_id) = local_param_ids.get(sym) {
                                let _ = loaded.merge(regs[num_regs + lp_id]);
                            }
                        }
                        let mut lp_bits = addr_t.local_param_addr;
                        while lp_bits != 0 {
                            let bit = lp_bits.trailing_zeros() as usize;
                            if bit < num_local_params {
                                let _ = loaded.merge(regs[num_regs + bit]);
                            }
                            lp_bits &= lp_bits - 1;
                        }
                        if addr_t.local_param_overflow {
                            let _ = loaded.merge(local_param_overflow_mem);
                        }
                        assign_dst_regs(&mut regs, ops[0], loaded, stmt.predicated);
                    }
                    continue;
                }

                if base == "st" && space == PtxSpace::Param {
                    let ops = split_top_level_operands(rest);
                    if ops.len() >= 2
                        && let Some(inner) = first_bracket_inner(ops[0])
                    {
                        let mut val_t = RegTaint::default();
                        for &vop in &ops[1..] {
                            let _ = val_t.merge(eval_expr_taint(vop, &reg_ids, &regs));
                        }
                        val_t.local_param_addr = 0;
                        val_t.local_param_overflow = false;
                        val_t.non_global_addr = false;

                        let addr_t = eval_expr_taint(inner, &reg_ids, &regs);
                        for sym in extract_symbol_identifiers(inner) {
                            if let Some(&lp_id) = local_param_ids.get(sym) {
                                regs.merge_at(num_regs + lp_id, val_t);
                            }
                        }
                        let mut lp_bits = addr_t.local_param_addr;
                        while lp_bits != 0 {
                            let bit = lp_bits.trailing_zeros() as usize;
                            if bit < num_local_params {
                                regs.merge_at(num_regs + bit, val_t);
                            }
                            lp_bits &= lp_bits - 1;
                        }
                        if addr_t.local_param_overflow {
                            changed |= local_param_overflow_mem.merge(val_t);
                        }
                    }
                    continue;
                }

                if matches!(base, "st" | "atom" | "red")
                    && matches!(space, PtxSpace::Local | PtxSpace::Shared)
                {
                    let ops = split_top_level_operands(rest);
                    let bracket_pos = ops.iter().position(|op| op.contains('['));
                    let val_ops = bracket_pos
                        .and_then(|idx| ops.get(idx + 1..))
                        .unwrap_or(&[]);
                    for &vop in val_ops {
                        let mut vt = eval_expr_taint(vop, &reg_ids, &regs);
                        vt.non_global_addr = false;
                        vt.local_param_addr = 0;
                        vt.local_param_overflow = false;
                        changed |= local_shared_mem.merge(vt);
                    }
                    if base == "atom" && !ops.is_empty() && bracket_pos != Some(0) {
                        assign_dst_regs(&mut regs, ops[0], local_shared_mem, stmt.predicated);
                    }
                    continue;
                }

                if matches!(base, "ld" | "ldu")
                    && matches!(space, PtxSpace::Local | PtxSpace::Shared)
                {
                    let ops = split_top_level_operands(rest);
                    if !ops.is_empty() {
                        assign_dst_regs(&mut regs, ops[0], local_shared_mem, stmt.predicated);
                    }
                    continue;
                }

                if base == "cvta" {
                    let ops = split_top_level_operands(rest);
                    if ops.len() >= 2 {
                        let src_t = eval_expr_taint(ops[1], &reg_ids, &regs);
                        match space {
                            PtxSpace::Param => {
                                let pam = extract_bare_param_symbols(ops[1], &param_index_by_name)
                                    .bitor(src_t.entry_param_addr);
                                let mut lp_mask = src_t.local_param_addr;
                                let mut lp_ovf = src_t.local_param_overflow;
                                for sym in extract_symbol_identifiers(ops[1]) {
                                    if let Some(&lp_id) = local_param_ids.get(sym) {
                                        if lp_id < 64 {
                                            lp_mask |= 1u64 << lp_id;
                                        } else {
                                            lp_ovf = true;
                                        }
                                    }
                                }
                                for pidx in pam.indices() {
                                    if !param_loaded[pidx] {
                                        param_loaded[pidx] = true;
                                        changed = true;
                                    }
                                }
                                let out_t = RegTaint {
                                    entry_param_addr: pam,
                                    local_param_addr: lp_mask,
                                    local_param_overflow: lp_ovf,
                                    non_global_addr: lp_mask != 0 || lp_ovf,
                                    ..RegTaint::default()
                                };
                                assign_dst_regs(&mut regs, ops[0], out_t, stmt.predicated);
                            }
                            PtxSpace::Local | PtxSpace::Shared => {
                                let out_t = RegTaint {
                                    non_global_addr: true,
                                    ..RegTaint::default()
                                };
                                assign_dst_regs(&mut regs, ops[0], out_t, stmt.predicated);
                            }
                            PtxSpace::Const => {
                                assign_dst_regs(
                                    &mut regs,
                                    ops[0],
                                    RegTaint::default(),
                                    stmt.predicated,
                                );
                            }
                            PtxSpace::Global | PtxSpace::Generic => {
                                let src_m = if !src_t.ptr.is_empty() {
                                    src_t.ptr
                                } else if !src_t.base64.is_empty() {
                                    src_t.base64
                                } else if !src_t.raw.is_empty() {
                                    src_t.raw
                                } else {
                                    src_t.arith
                                };
                                for pidx in src_m.indices() {
                                    if !param_is_ptr[pidx] {
                                        param_is_ptr[pidx] = true;
                                        current_ptr_mask =
                                            current_ptr_mask.bitor(ParamMask::singleton(pidx));
                                        ptr_set_grew = true;
                                        changed = true;
                                    }
                                }
                                let out_t = RegTaint {
                                    raw: src_t.raw,
                                    base64: src_m,
                                    ptr: src_m,
                                    arith: src_m.bitor(src_t.arith),
                                    ..RegTaint::default()
                                };
                                assign_dst_regs(&mut regs, ops[0], out_t, stmt.predicated);
                            }
                        }
                    }
                    continue;
                }

                if base == "call" {
                    let ops = split_top_level_operands(rest);
                    let has_ret_tuple = ops.first().is_some_and(|op| op.starts_with('('));
                    let (ret_op, callee_op, arg_op) = if has_ret_tuple {
                        (
                            ops.first().copied(),
                            ops.get(1).copied(),
                            ops.get(2).copied().filter(|s| s.starts_with('(')),
                        )
                    } else {
                        (
                            None,
                            ops.first().copied(),
                            ops.get(1).copied().filter(|s| s.starts_with('(')),
                        )
                    };

                    let mut arg_mask = ParamMask::EMPTY;
                    for part in [callee_op, arg_op].into_iter().flatten() {
                        let rt = eval_expr_taint(part, &reg_ids, &regs);
                        arg_mask = arg_mask
                            .bitor(rt.ptr)
                            .bitor(rt.base64)
                            .bitor(rt.raw)
                            .bitor(rt.arith)
                            .bitor(rt.entry_param_addr)
                            .bitor(extract_bare_param_symbols(part, &param_index_by_name));
                        let mut lp_bits = rt.local_param_addr;
                        while lp_bits != 0 {
                            let bit = lp_bits.trailing_zeros() as usize;
                            if bit < num_local_params {
                                let lpt = regs[num_regs + bit];
                                arg_mask = arg_mask
                                    .bitor(lpt.ptr)
                                    .bitor(lpt.base64)
                                    .bitor(lpt.raw)
                                    .bitor(lpt.arith)
                                    .bitor(lpt.entry_param_addr);
                            }
                            lp_bits &= lp_bits - 1;
                        }
                        if rt.local_param_overflow {
                            arg_mask = arg_mask
                                .bitor(local_param_overflow_mem.ptr)
                                .bitor(local_param_overflow_mem.base64)
                                .bitor(local_param_overflow_mem.raw)
                                .bitor(local_param_overflow_mem.arith)
                                .bitor(local_param_overflow_mem.entry_param_addr);
                        }
                        for sym in extract_symbol_identifiers(part) {
                            if let Some(&lp_id) = local_param_ids.get(sym) {
                                let lpt = regs[num_regs + lp_id];
                                arg_mask = arg_mask
                                    .bitor(lpt.ptr)
                                    .bitor(lpt.base64)
                                    .bitor(lpt.raw)
                                    .bitor(lpt.arith)
                                    .bitor(lpt.entry_param_addr);
                            }
                        }
                    }

                    let mut call_ptr_ret = ParamMask::EMPTY;
                    for pidx in arg_mask.indices() {
                        if !param_loaded[pidx] {
                            param_loaded[pidx] = true;
                            changed = true;
                        }
                        if params[pidx].has_explicit_ptr
                            || param_is_ptr[pidx]
                            || (!params[pidx].is_aggregate && params[pidx].size_bytes == 8)
                        {
                            call_ptr_ret = call_ptr_ret.bitor(ParamMask::singleton(pidx));
                            if !param_is_ptr[pidx] {
                                param_is_ptr[pidx] = true;
                                current_ptr_mask =
                                    current_ptr_mask.bitor(ParamMask::singleton(pidx));
                                ptr_set_grew = true;
                                changed = true;
                            }
                            if !param_writable[pidx] {
                                param_writable[pidx] = true;
                                changed = true;
                            }
                        }
                    }

                    if let Some(rets) = ret_op {
                        let ret_t = RegTaint {
                            raw: call_ptr_ret,
                            base64: call_ptr_ret,
                            ptr: call_ptr_ret,
                            arith: call_ptr_ret,
                            ..RegTaint::default()
                        };
                        assign_dst_regs(&mut regs, rets, ret_t, stmt.predicated);
                        for sym in extract_symbol_identifiers(rets) {
                            if let Some(&lp_id) = local_param_ids.get(sym) {
                                if stmt.predicated {
                                    regs.merge_at(num_regs + lp_id, ret_t);
                                } else {
                                    regs.set(num_regs + lp_id, ret_t);
                                }
                            }
                        }
                    }
                    continue;
                }

                if opcode.starts_with("cp.reduce.async.") {
                    if let Some(dst_addr) = first_bracket_inner(rest) {
                        let eff = resolve_mem_addr_mask(
                            eval_expr_taint(dst_addr, &reg_ids, &regs),
                            current_ptr_mask,
                        );
                        for pidx in eff.indices() {
                            if !param_is_ptr[pidx] {
                                param_is_ptr[pidx] = true;
                                current_ptr_mask =
                                    current_ptr_mask.bitor(ParamMask::singleton(pidx));
                                ptr_set_grew = true;
                                changed = true;
                            }
                            if !param_writable[pidx] {
                                param_writable[pidx] = true;
                                changed = true;
                            }
                        }
                    }
                    continue;
                }

                if opcode.starts_with("cp.async.") {
                    let brackets = all_bracket_inners(rest);
                    if opcode.contains(".global.shared")
                        && let Some(&dst_addr) = brackets.first()
                    {
                        let eff = resolve_mem_addr_mask(
                            eval_expr_taint(dst_addr, &reg_ids, &regs),
                            current_ptr_mask,
                        );
                        for pidx in eff.indices() {
                            if !param_is_ptr[pidx] {
                                param_is_ptr[pidx] = true;
                                current_ptr_mask =
                                    current_ptr_mask.bitor(ParamMask::singleton(pidx));
                                ptr_set_grew = true;
                                changed = true;
                            }
                            if !param_writable[pidx] {
                                param_writable[pidx] = true;
                                changed = true;
                            }
                        }
                    } else {
                        let read_bracket = brackets.get(1).or_else(|| brackets.first()).copied();
                        if let Some(src_addr) = read_bracket {
                            let eff = resolve_mem_addr_mask(
                                eval_expr_taint(src_addr, &reg_ids, &regs),
                                current_ptr_mask,
                            );
                            for pidx in eff.indices() {
                                if !param_is_ptr[pidx] {
                                    param_is_ptr[pidx] = true;
                                    current_ptr_mask =
                                        current_ptr_mask.bitor(ParamMask::singleton(pidx));
                                    ptr_set_grew = true;
                                    changed = true;
                                }
                            }
                        }
                    }
                    continue;
                }

                let is_write = (matches!(base, "st" | "atom" | "red")
                    && matches!(space, PtxSpace::Global | PtxSpace::Generic))
                    || matches!(base, "sust" | "sured")
                    || (base == "multimem"
                        && (opcode.contains(".st.") || opcode.contains(".red.")));
                if is_write {
                    let ops = split_top_level_operands(rest);
                    let bracket_pos = ops.iter().position(|op| op.contains('['));
                    let val_ops = bracket_pos
                        .and_then(|idx| ops.get(idx + 1..))
                        .unwrap_or(&[]);
                    if let Some(addr_expr) = first_bracket_inner(rest) {
                        let addr_t = eval_expr_taint(addr_expr, &reg_ids, &regs);

                        let mut combined_val = RegTaint::default();
                        for &vop in val_ops {
                            let _ = combined_val.merge(eval_expr_taint(vop, &reg_ids, &regs));
                        }
                        combined_val.local_param_addr = 0;
                        combined_val.local_param_overflow = false;
                        combined_val.non_global_addr = false;

                        if space == PtxSpace::Generic {
                            let mut lp_bits = addr_t.local_param_addr;
                            while lp_bits != 0 {
                                let bit = lp_bits.trailing_zeros() as usize;
                                if bit < num_local_params {
                                    regs.merge_at(num_regs + bit, combined_val);
                                }
                                lp_bits &= lp_bits - 1;
                            }
                            if addr_t.local_param_overflow {
                                changed |= local_param_overflow_mem.merge(combined_val);
                            }
                            if addr_t.non_global_addr {
                                changed |= local_shared_mem.merge(combined_val);
                            }
                        }

                        // Always resolve global pointer provenance without `continue;` short-circuits
                        // so `selp` / CFG joins mixing `.shared` and `.global` addresses still mark
                        // the global pointer writable!
                        let eff = resolve_mem_addr_mask(addr_t, current_ptr_mask);
                        let may_hit_global = space == PtxSpace::Global
                            || !eff.is_empty()
                            || !addr_t.is_pure_non_global_base();
                        if may_hit_global {
                            let am = combined_val.arith;
                            let am_ptrs = ParamMask([
                                am.0[0] & current_ptr_mask.0[0],
                                am.0[1] & current_ptr_mask.0[1],
                                am.0[2] & current_ptr_mask.0[2],
                                am.0[3] & current_ptr_mask.0[3],
                            ]);
                            let pm = combined_val.ptr.bitor(am_ptrs);
                            let bm = combined_val.base64;
                            if !pm.is_empty() {
                                changed |= global_ptr_mem.0.bitor_assign(pm);
                            }
                            if !bm.is_empty() {
                                changed |= global_ptr_mem.1.bitor_assign(bm);
                            }
                        }

                        for pidx in eff.indices() {
                            if !param_is_ptr[pidx] {
                                param_is_ptr[pidx] = true;
                                current_ptr_mask =
                                    current_ptr_mask.bitor(ParamMask::singleton(pidx));
                                ptr_set_grew = true;
                                changed = true;
                            }
                            if !param_writable[pidx] {
                                param_writable[pidx] = true;
                                changed = true;
                            }
                        }

                        if base == "atom" && !ops.is_empty() && bracket_pos != Some(0) {
                            let mut atom_out = RegTaint::default();
                            if space == PtxSpace::Generic && addr_t.non_global_addr {
                                let _ = atom_out.merge(local_shared_mem);
                            }
                            if may_hit_global {
                                atom_out.ptr = atom_out.ptr.bitor(global_ptr_mem.0);
                                atom_out.arith = atom_out.arith.bitor(global_ptr_mem.0);
                                atom_out.base64 = atom_out.base64.bitor(global_ptr_mem.1);
                            }
                            assign_dst_regs(&mut regs, ops[0], atom_out, stmt.predicated);
                        }
                    }
                    continue;
                }

                if matches!(
                    base,
                    "setp" | "set" | "isspacep" | "vote" | "elect" | "activemask"
                ) {
                    let ops = split_top_level_operands(rest);
                    if !ops.is_empty() && !ops[0].contains('[') {
                        assign_dst_regs(&mut regs, ops[0], RegTaint::default(), stmt.predicated);
                    }
                    continue;
                }

                let is_read = (matches!(base, "ld" | "ldu" | "prefetch" | "prefetchu")
                    && matches!(space, PtxSpace::Global | PtxSpace::Generic))
                    || (base == "multimem" && opcode.contains(".ld_reduce."));
                if is_read {
                    let ops = split_top_level_operands(rest);
                    if let Some(addr_expr) = first_bracket_inner(rest) {
                        let addr_t = eval_expr_taint(addr_expr, &reg_ids, &regs);
                        let eff = resolve_mem_addr_mask(addr_t, current_ptr_mask);
                        for pidx in eff.indices() {
                            if !param_is_ptr[pidx] {
                                param_is_ptr[pidx] = true;
                                current_ptr_mask =
                                    current_ptr_mask.bitor(ParamMask::singleton(pidx));
                                ptr_set_grew = true;
                                changed = true;
                            }
                        }

                        if (matches!(base, "ld" | "ldu") || base == "multimem") && !ops.is_empty() {
                            let mut loaded = RegTaint::default();
                            if space == PtxSpace::Generic {
                                if !addr_t.entry_param_addr.is_empty() {
                                    let _ = loaded.merge(make_entry_param_load_taint(
                                        addr_t.entry_param_addr,
                                        &param_is_ptr,
                                        &mut param_loaded,
                                        &mut changed,
                                    ));
                                }
                                let mut lp_bits = addr_t.local_param_addr;
                                while lp_bits != 0 {
                                    let bit = lp_bits.trailing_zeros() as usize;
                                    if bit < num_local_params {
                                        let _ = loaded.merge(regs[num_regs + bit]);
                                    }
                                    lp_bits &= lp_bits - 1;
                                }
                                if addr_t.local_param_overflow {
                                    let _ = loaded.merge(local_param_overflow_mem);
                                }
                                if addr_t.non_global_addr {
                                    let _ = loaded.merge(local_shared_mem);
                                }
                            }
                            let may_hit_global = space == PtxSpace::Global
                                || !eff.is_empty()
                                || !addr_t.is_pure_non_global_base();
                            if may_hit_global {
                                loaded.ptr = loaded.ptr.bitor(global_ptr_mem.0);
                                loaded.arith = loaded.arith.bitor(global_ptr_mem.0);
                                loaded.base64 = loaded.base64.bitor(global_ptr_mem.1);
                            }
                            assign_dst_regs(&mut regs, ops[0], loaded, stmt.predicated);
                        }
                    }
                    continue;
                }

                if matches!(
                    base,
                    "bar" | "barrier" | "membar" | "fence" | "trap" | "brkpt" | "nanosleep"
                ) {
                    continue;
                }

                if matches!(base, "ld" | "ldu" | "prefetch" | "prefetchu")
                    && space == PtxSpace::Const
                {
                    let ops = split_top_level_operands(rest);
                    if matches!(base, "ld" | "ldu") && !ops.is_empty() && !ops[0].contains('[') {
                        assign_dst_regs(&mut regs, ops[0], RegTaint::default(), stmt.predicated);
                    }
                    continue;
                }

                let ops = split_top_level_operands(rest);
                if ops.first().is_some_and(|op0| op0.contains('[')) {
                    if matches!(space, PtxSpace::Global | PtxSpace::Generic)
                        && let Some(addr_expr) = first_bracket_inner(ops[0])
                    {
                        let eff = resolve_mem_addr_mask(
                            eval_expr_taint(addr_expr, &reg_ids, &regs),
                            current_ptr_mask,
                        );
                        for pidx in eff.indices() {
                            if !param_is_ptr[pidx] {
                                param_is_ptr[pidx] = true;
                                current_ptr_mask =
                                    current_ptr_mask.bitor(ParamMask::singleton(pidx));
                                ptr_set_grew = true;
                                changed = true;
                            }
                        }
                    }
                    continue;
                }

                if ops.len() >= 2 {
                    let mut src_arith = ParamMask::EMPTY;
                    let mut src_raw = ParamMask::EMPTY;
                    let mut bare_all = ParamMask::EMPTY;
                    let value_src_ops = if matches!(base, "selp" | "slct") && ops.len() >= 4 {
                        &ops[1..3]
                    } else if base == "shfl" && ops.len() >= 2 {
                        &ops[1..2]
                    } else {
                        &ops[1..]
                    };
                    for &src_op in value_src_ops {
                        let st = eval_expr_taint(src_op, &reg_ids, &regs);
                        src_arith = src_arith.bitor(st.arith);
                        src_raw = src_raw.bitor(st.raw);
                        let bare_syms = extract_bare_param_symbols(src_op, &param_index_by_name);
                        for pidx in bare_syms.indices() {
                            if !param_loaded[pidx] {
                                param_loaded[pidx] = true;
                                changed = true;
                            }
                        }
                        bare_all = bare_all.bitor(bare_syms);
                    }
                    src_arith = src_arith.bitor(bare_all);

                    let src_ptr = propagate_mask_alu(base, &ops, &reg_ids, &regs, |t| t.ptr);
                    let src_base64 = if matches!(base, "add" | "addc") && ops.len() >= 3 {
                        let t1 = eval_expr_taint(ops[1], &reg_ids, &regs);
                        let t2 = eval_expr_taint(ops[2], &reg_ids, &regs);
                        if (t1.is_pure_non_global_base() && t2.ptr.is_empty())
                            || (t2.is_pure_non_global_base() && t1.ptr.is_empty())
                        {
                            ParamMask::EMPTY
                        } else {
                            propagate_mask_alu(base, &ops, &reg_ids, &regs, |t| t.base64)
                        }
                    } else {
                        propagate_mask_alu(base, &ops, &reg_ids, &regs, |t| t.base64)
                    };
                    let mut src_entry_param_addr =
                        propagate_mask_alu(base, &ops, &reg_ids, &regs, |t| t.entry_param_addr);
                    if matches!(base, "mov" | "selp" | "add" | "addc") {
                        src_entry_param_addr = src_entry_param_addr.bitor(bare_all);
                    }
                    let (src_lp, src_lpo, src_ng) =
                        propagate_non_global_alu(base, &ops, &reg_ids, &regs);

                    let is_copy_op = matches!(base, "mov" | "selp");
                    let out_t = RegTaint {
                        raw: if is_copy_op {
                            src_raw
                        } else {
                            ParamMask::EMPTY
                        },
                        base64: src_base64,
                        ptr: src_ptr,
                        arith: src_arith,
                        entry_param_addr: src_entry_param_addr,
                        local_param_addr: src_lp,
                        local_param_overflow: src_lpo,
                        non_global_addr: src_ng,
                    };
                    let merge_only = stmt.predicated || !is_known_pure_def_alu(base);
                    assign_dst_regs(&mut regs, ops[0], out_t, merge_only);
                }
            }

            if !changed {
                break;
            }
        }

        if !ptr_set_grew {
            break;
        }
    }

    params
        .iter()
        .enumerate()
        .map(|(i, decl)| {
            if decl.is_aggregate {
                if param_is_ptr[i] {
                    return Err(BackendError::InvalidCapability(
                        "aggregate PTX `.param` used to form global memory address",
                    ));
                }
                Ok(CudaParamKind::Aggregate)
            } else if decl.has_explicit_ptr || param_is_ptr[i] {
                if decl.size_bytes != 8 {
                    return Err(BackendError::InvalidCapability(
                        "non-64-bit PTX parameter used to form global memory address",
                    ));
                }
                Ok(CudaParamKind::Pointer {
                    writable: param_writable[i],
                })
            } else if decl.size_bytes == 8 && !param_loaded[i] {
                Ok(CudaParamKind::Unused8Byte)
            } else {
                Ok(CudaParamKind::Scalar)
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use fwe_core::backend::DevicePtr;

    use super::*;

    #[test]
    fn parses_nvrtc_ptx_distinguishing_ro_ptr_rw_ptr_u64_scalars_and_unused_params()
    -> Result<(), BackendError> {
        let ptx = b"\
// Generated by NVIDIA NVVM Compiler
.version 9.0
.target sm_90
.address_size 64
.file 1 \"/tmp//build_\xce\xbb/*not_comment*/{.entry fake() { st.global.u32 [%rd1], 1; }}/probe.cu\"

.visible .entry fwe_probe(
\t.param .u64 fwe_probe_param_0,
\t.param .u64 fwe_probe_param_1,
\t.param .u64 fwe_probe_param_2,
\t.param .u64 fwe_probe_param_3,
\t.param .u32 fwe_probe_param_4,
\t.param .u64 fwe_probe_param_5
)
{
\t.reg .f32 %f<4>;
\t.reg .b32 %r<6>;
\t.reg .b64 %rd<12>;

\tld.param.u64 %rd1, [fwe_probe_param_0];
\tld.param.u64 %rd2, [fwe_probe_param_1];
\tld.param.u64 %rd3, [fwe_probe_param_2];
\tld.param.u64 %rd4, [fwe_probe_param_3];
\tld.param.u32 %r1, [fwe_probe_param_4];
\tcvta.to.global.u64 %rd5, %rd1;
\tcvta.to.global.u64 %rd6, %rd2;
\tshl.b64 %rd7, %rd3, 2;
\tadd.s64 %rd8, %rd5, %rd7;
\tor.b64 %rd10, %rd8, 4;
\tld.global.nc.f32 %f1, [%rd10];
\tcvt.rn.f32.u64 %f2, %rd4;
\tadd.f32 %f3, %f1, %f2;
\tmov.b64 {%r2, %r3}, %rd6;
\tshfl.sync.idx.b32 %r4, %r2, 0, 31, -1;
\tshfl.sync.idx.b32 %r5, %r3, 0, 31, -1;
\tmov.b64 %rd11, {%r4, %r5};
\tadd.s64 %rd9, %rd11, %rd7;
\tst.global.f32 [%rd9], %f3;
\tret;
}
\0";
        let kernels = parse_ptx_kernels(ptx)?;
        assert!(!kernels.contains_key("fake"));
        let kinds = kernels
            .get("fwe_probe")
            .ok_or(BackendError::InvalidCapability("missing fwe_probe"))?;
        assert_eq!(
            kinds.as_slice(),
            &[
                CudaParamKind::Pointer { writable: false },
                CudaParamKind::Pointer { writable: true },
                CudaParamKind::Scalar,
                CudaParamKind::Scalar,
                CudaParamKind::Scalar,
                CudaParamKind::Unused8Byte,
            ]
        );

        let offsets_sizes = [(0, 8), (8, 8), (16, 8), (24, 8), (32, 4), (40, 8)];
        let specs: Vec<CudaParamSpec> = offsets_sizes
            .into_iter()
            .zip(kinds.iter().copied())
            .map(|((off, sz), kind)| CudaParamSpec::new(off, sz, kind))
            .collect::<Result<Vec<_>, _>>()?;

        let ro_ptr = DevicePtr::new_read_only(0x1000_0000, 64)?;
        let rw_ptr = DevicePtr::new(0x2000_0000, 64)?;

        let packed = pack_cuda_kernel_args(
            &[
                KernelArg::DevPtr(ro_ptr),
                KernelArg::DevPtr(rw_ptr),
                KernelArg::U64(3),
                KernelArg::I64(-1),
                KernelArg::U32(7),
                KernelArg::NullDevPtr,
            ],
            &specs,
        )?;
        assert_eq!(packed.len(), 48);
        assert_eq!(&packed[0..8], &ro_ptr.raw().to_ne_bytes());
        assert_eq!(&packed[8..16], &rw_ptr.raw().to_ne_bytes());
        assert_eq!(&packed[36..40], &[0, 0, 0, 0]);

        assert!(
            pack_cuda_kernel_args(
                &[
                    KernelArg::DevPtr(ro_ptr),
                    KernelArg::DevPtr(ro_ptr),
                    KernelArg::U64(0),
                    KernelArg::U64(0),
                    KernelArg::U32(1),
                    KernelArg::NullDevPtr,
                ],
                &specs,
            )
            .is_err()
        );
        assert!(
            pack_cuda_kernel_args(
                &[
                    KernelArg::U64(ro_ptr.raw()),
                    KernelArg::DevPtr(rw_ptr),
                    KernelArg::U64(0),
                    KernelArg::U64(0),
                    KernelArg::U32(1),
                    KernelArg::NullDevPtr,
                ],
                &specs,
            )
            .is_err()
        );
        assert!(
            pack_cuda_kernel_args(
                &[
                    KernelArg::DevPtr(ro_ptr),
                    KernelArg::DevPtr(rw_ptr),
                    KernelArg::DevPtr(rw_ptr),
                    KernelArg::U64(0),
                    KernelArg::U32(1),
                    KernelArg::NullDevPtr,
                ],
                &specs,
            )
            .is_err()
        );

        Ok(())
    }

    #[test]
    fn handles_utf8_outside_strings_spaced_aggregates_v8_and_param_bank_bounds()
    -> Result<(), BackendError> {
        let ptx_with_utf8 = "\
.version 8.5
.target sm_90
// UTF-8 marker: \u{03bb}
.section .debug_str { .b8 0xce, 0xbb }
// Non-ASCII byte outside string: \u{00a0}
.entry agg_kernel(
\t.param .align 8 .b8 pair_spaced[ 8 ],
\t.param .align 8 .b8 pair_gap [8],
\t.param .v8 .b8 vec8_bytes
)
{
\tret;
}
";
        let kernels = parse_ptx_kernels(ptx_with_utf8.as_bytes())?;
        assert_eq!(
            kernels.get("agg_kernel").map(Vec::as_slice),
            Some(
                [
                    CudaParamKind::Aggregate,
                    CudaParamKind::Aggregate,
                    CudaParamKind::Aggregate,
                ]
                .as_slice()
            )
        );

        let bad_qual =
            b".version 8.5\n.target sm_90\n.entry bad(.param .unknown_qual .u64 p) { ret; }\n";
        assert!(parse_ptx_kernels(bad_qual).is_err());

        assert!(CudaParamSpec::new(usize::MAX - 8, 8, CudaParamKind::Scalar).is_err());
        assert!(
            CudaParamSpec::new(MAX_CUDA_PARAM_BANK_BYTES - 4, 8, CudaParamKind::Scalar).is_err()
        );
        let max_ok = CudaParamSpec::new(MAX_CUDA_PARAM_BANK_BYTES - 4, 4, CudaParamKind::Scalar)?;
        assert_eq!(max_ok.end(), MAX_CUDA_PARAM_BANK_BYTES);
        Ok(())
    }

    #[test]
    fn closes_indirect_param_shared_local_ptr_sub_multimem_and_32bit_forge_bypasses()
    -> Result<(), BackendError> {
        let ptx = b"\
.version 9.0
.target sm_90
.address_size 64

.entry tricky(
\t.param .u64 p_indirect_rw,
\t.param .u64 p_shared_rw,
\t.param .u64 p_local_vec_rw,
\t.param .u64 p_ro_anchor,
\t.param .u64 p_sub_laundered_rw,
\t.param .u64 p_multimem_rw,
\t.param .u64 p_cpreduce_rw,
\t.param .u64 p_ldu_ro
)
{
\t.reg .b64 %rd<25>;
\t.reg .u32 %r<4>;
\t.shared .align 8 .b8 sh[16];
\t.local .align 16 .b8 loc[32];

\tmov.u64 %rd1, p_indirect_rw;
\tcvta.param.u64 %rd2, %rd1;
\tld.u64 %rd3, [%rd2];
\tst.global.u32 [%rd3], 1;

\tld.param.u64 %rd4, [p_shared_rw];
\tst.shared.u64 [sh], %rd4;
\tld.shared.u64 %rd5, [sh];
\tst.global.u32 [%rd5], 2;

\tld.param.u64 %rd6, [p_local_vec_rw];
\tmov.u64 %rd7, 0;
\tst.local.v2.u64 [loc+0], {%rd7, %rd6};
\tld.local.u64 %rd8, [loc+8];
\tst.global.u32 [%rd8], 3;

\tld.param.u64 %rd9, [p_ro_anchor];
\tcvta.to.global.u64 %rd10, %rd9;
\tld.global.u32 %r1, [%rd10];
\tsub.u64 %rd11, %rd10, %rd10;
\tld.param.u64 %rd12, [p_sub_laundered_rw];
\tadd.u64 %rd13, %rd12, %rd11;
\tst.global.u32 [%rd13], %r1;

\tld.param.u64 %rd14, [p_multimem_rw];
\tcvta.to.global.u64 %rd15, %rd14;
\tmultimem.st.global.f32 [%rd15], 0f00000000;

\tld.param.u64 %rd16, [p_cpreduce_rw];
\tcvta.to.global.u64 %rd17, %rd16;
\tcp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%rd17], [sh], 4;

\tld.param.u64 %rd18, [p_ldu_ro];
\tcvta.to.global.u64 %rd19, %rd18;
\tldu.global.u32 %r2, [%rd19];
\tret;
}
";
        let kernels = parse_ptx_kernels(ptx)?;
        let kinds = kernels
            .get("tricky")
            .ok_or(BackendError::InvalidCapability("missing tricky"))?;
        assert_eq!(
            kinds.as_slice(),
            &[
                CudaParamKind::Pointer { writable: true },
                CudaParamKind::Pointer { writable: true },
                CudaParamKind::Pointer { writable: true },
                CudaParamKind::Pointer { writable: true },
                CudaParamKind::Pointer { writable: true },
                CudaParamKind::Pointer { writable: true },
                CudaParamKind::Pointer { writable: true },
                CudaParamKind::Pointer { writable: false },
            ]
        );

        let forge_32_ptx = b"\
.version 8.5
.target sm_90
.address_size 64
.entry forge32(.param .u32 p_lo, .param .u32 p_hi)
{
\t.reg .b32 %r<3>;
\t.reg .b64 %rd<2>;
\tld.param.u32 %r1, [p_lo];
\tld.param.u32 %r2, [p_hi];
\tmov.b64 %rd1, {%r1, %r2};
\tst.global.u32 [%rd1], 1;
\tret;
}
";
        assert!(parse_ptx_kernels(forge_32_ptx).is_err());
        Ok(())
    }

    #[test]
    fn rejects_interior_nul_duplicate_entries_and_closes_scoped_space_xor_and_lexer_bypasses()
    -> Result<(), BackendError> {
        // 1. Interior NUL byte spoofing (`<writable>\0<empty>\0`) must be rejected.
        let nul_spoof = b".version 8.5\n.target sm_90\n.entry k(.param .u64 p) { .reg .b64 %rd1; ld.param.u64 %rd1, [p]; st.global.u32 [%rd1], 1; ret; }\n\0.entry k(.param .u64 p) { ret; }\n\0";
        assert!(parse_ptx_kernels(nul_spoof).is_err());

        // 2. Duplicate `.entry` body definitions must be rejected.
        let dup_entry = b".version 8.5\n.target sm_90\n.entry k(.param .u64 p) { ret; }\n.entry k(.param .u64 p) { ret; }\n";
        assert!(parse_ptx_kernels(dup_entry).is_err());

        // 3. Scoped state spaces (`ld.param::entry`, `st.shared::cta`, `ld.weak.param`),
        //    `NullDevPtr + p_ro_victim` pre-`cvta` addition, `xor.b64` zeroed-pointer carrier,
        //    `.pragma "nounroll";` before `{`, tight `$L1:st.global.u32[%rd1],1`, and spaced
        //    `@! %p1 { st.global.u32[%rd2], 1; }` must all mark every written pointer writable.
        let ptx = b"\
.version 8.5
.target sm_90
.address_size 64

.extern .entry bodyless_proto(.param .u64 .ptr .const p_ext);

.entry hardened(
\t.param .u64 p_param_entry_rw,
\t.param .u64 p_weak_shared_cta_rw,
\t.param .u64 p_null_carrier,
\t.param .u64 p_ro_added_before_cvta,
\t.param .u64 p_xor_anchor,
\t.param .u64 p_xor_laundered_rw,
\t.param .u64 p_tight_syntax_rw
)
.pragma \"nounroll\";
.maxntid 128, 1, 1
{
\t.reg .pred %p<2>;
\t.reg .b64 %rd<20>;
\t.reg .u32 %r<4>;
\t.shared .align 8 .b8 sh[16];

\tld.param::entry.u64 %rd1, [p_param_entry_rw];
\tst.global.u32 [%rd1], 1;

\tld.weak.param.u64 %rd2, [p_weak_shared_cta_rw];
\tst.volatile.shared::cta.u64 [sh], %rd2;
\tld.relaxed.cta.shared::cta.u64 %rd3, [sh];
\tst.global.u32 [%rd3], 2;

\tld.param.u64 %rd4, [p_null_carrier];
\tcvta.to.global.u64 %rd5, %rd4;
\tld.param.u64 %rd6, [p_ro_added_before_cvta];
\tcvta.to.global.u64 %rd7, %rd6;
\tld.global.u32 %r1, [%rd7];
\tadd.u64 %rd8, %rd5, %rd6;
\tst.global.u32 [%rd8], %r1;

\tld.param.u64 %rd9, [p_xor_anchor];
\tcvta.to.global.u64 %rd10, %rd9;
\tld.global.u32 %r2, [%rd10];
\txor.b64 %rd11, %rd10, %rd10;
\tld.param.u64 %rd12, [p_xor_laundered_rw];
\tadd.u64 %rd13, %rd12, %rd11;
\tst.global.u32 [%rd13], %r2;

\tld.param.u64 %rd14, [p_tight_syntax_rw];
\t$L_tight:st.global.u32[%rd14], 7;
\t$L_spaced : @! %p1 {st.global.u32[%rd14], 9;}
\tret;
}
";
        let kernels = parse_ptx_kernels(ptx)?;
        assert_eq!(
            kernels.get("bodyless_proto").map(Vec::as_slice),
            Some([CudaParamKind::Pointer { writable: true }].as_slice())
        );
        let kinds = kernels
            .get("hardened")
            .ok_or(BackendError::InvalidCapability("missing hardened"))?;
        assert_eq!(
            kinds.as_slice(),
            &[
                CudaParamKind::Pointer { writable: true },
                CudaParamKind::Pointer { writable: true },
                CudaParamKind::Pointer { writable: true },
                CudaParamKind::Pointer { writable: true },
                CudaParamKind::Pointer { writable: true },
                CudaParamKind::Pointer { writable: true },
                CudaParamKind::Pointer { writable: true },
            ]
        );
        Ok(())
    }

    #[test]
    fn handles_loc_directives_func_call_params_shared_atomics_global_bounce_and_u8_u64_indexing()
    -> Result<(), BackendError> {
        let ptx = b"\
.version 8.5
.target sm_90
.address_size 64

.func (.param .b64 func_retval0) passthrough_writer(
\t.param .b64 func_param0,
\t.param .b32 func_param1
)
{
\t.reg .b64 %rd<2>;
\tld.param.u64 %rd1, [func_param0];
\tst.param.b64 [func_retval0+0], %rd1;
\tret;
}

.entry abi_edges(
\t.param .u64 p_loc_rw,
\t.param .u64 p_call_ptr_rw,
\t.param .u32 p_call_u32_scalar,
\t.param .u64 p_atom_shared_rw,
\t.param .u64 p_global_scratch_rw,
\t.param .u64 p_global_bounced_rw,
\t.param .u64 .ptr p_u8_ro_base,
\t.param .u64 p_u64_byte_offset,
\t.param .u64 .ptr p_u8_out_rw
)
{
\t.reg .b64 %rd<32>;
\t.reg .u32 %r<8>;
\t.shared .align 8 .b8 sh[16];

\t// 1. Line-delimited `.loc` / `.file` directives without `;` before `ld.param` and `st.global`.
\t.file 2 \"kernel.cu\"
\t.loc 2 14 3
\tld.param.u64 %rd1, [p_loc_rw];
\tcvta.to.global.u64 %rd2, %rd1;
\tld.global.u32 %r1, [%rd2];
\t.loc 2 15 3
\tst.global.u32 [%rd2], %r1;

\t// 2. Standard PTX `.func` call ABI (`st.param` + `call.uni (retval0), fn, (param0, param1)`
\t//    + `ld.param [retval0]`): 64-bit pointer becomes writable, 32-bit argument stays Scalar.
\tld.param.u64 %rd3, [p_call_ptr_rw];
\tld.param.u32 %r2, [p_call_u32_scalar];
\t{
\t\t.param .b64 param0;
\t\t.param .b32 param1;
\t\t.param .b64 retval0;
\t\tst.param.b64 [param0+0], %rd3;
\t\tst.param.b32 [param1+0], %r2;
\t\tcall.uni (retval0), passthrough_writer, (param0, param1);
\t\tld.param.b64 %rd4, [retval0+0];
\t}
\tst.global.u32 [%rd4], 5;

\t// 3. `.shared` atomic exchange pointer bounce (`atom.shared.exch.b64` + `ld.shared.u64`).
\tld.param.u64 %rd5, [p_atom_shared_rw];
\tcvta.to.global.u64 %rd6, %rd5;
\tld.global.u32 %r3, [%rd6];
\tatom.shared.exch.b64 %rd7, [sh], %rd6;
\tld.shared.u64 %rd8, [sh];
\tst.global.u32 [%rd8], %r3;

\t// 4. Global scratch memory pointer bounce (`st.global.u64` + `ld.global.u64`).
\tld.param.u64 %rd9, [p_global_scratch_rw];
\tcvta.to.global.u64 %rd10, %rd9;
\tld.param.u64 %rd11, [p_global_bounced_rw];
\tcvta.to.global.u64 %rd12, %rd11;
\tld.global.u32 %r4, [%rd12];
\tst.global.u64 [%rd10], %rd12;
\tld.global.u64 %rd13, [%rd10];
\tst.global.u32 [%rd13], %r4;

\t// 5. Unshifted 1-byte-stride indexing (`const u8* base, u64 byte_offset` -> `base[byte_offset]`):
\t//    `p_u8_ro_base` stays read-only Pointer and `p_u64_byte_offset` stays 64-bit Scalar.
\tld.param.u64 %rd14, [p_u8_ro_base];
\tld.param.u64 %rd15, [p_u64_byte_offset];
\tld.param.u64 %rd16, [p_u8_out_rw];
\tcvta.to.global.u64 %rd17, %rd14;
\tcvta.to.global.u64 %rd18, %rd16;
\tadd.s64 %rd19, %rd17, %rd15;
\tld.global.u8 %r5, [%rd19];
\tadd.s64 %rd20, %rd18, %rd15;
\tst.global.u8 [%rd20], %r5;
\tret;
}
";
        let kernels = parse_ptx_kernels(ptx)?;
        let kinds = kernels
            .get("abi_edges")
            .ok_or(BackendError::InvalidCapability("missing abi_edges"))?;
        assert_eq!(
            kinds.as_slice(),
            &[
                CudaParamKind::Pointer { writable: true },
                CudaParamKind::Pointer { writable: true },
                CudaParamKind::Scalar,
                CudaParamKind::Pointer { writable: true },
                CudaParamKind::Pointer { writable: true },
                CudaParamKind::Pointer { writable: true },
                CudaParamKind::Pointer { writable: false },
                CudaParamKind::Scalar,
                CudaParamKind::Pointer { writable: true },
            ]
        );
        Ok(())
    }

    #[test]
    fn handles_same_line_and_multiline_debug_directives_selp_space_mix_reg_reuse_and_multi_call()
    -> Result<(), BackendError> {
        let ptx = b"\
.version 8.5
.target sm_90
.address_size 64

.func void_writer(.param .b64 vp0)
{
\tret;
}

.func (.param .b64 s_ret) scale_u32(.param .b32 sp0)
{
\t.reg .u32 %r<2>;
\t.reg .u64 %rd<2>;
\tld.param.u32 %r1, [sp0];
\tcvt.u64.u32 %rd1, %r1;
\tst.param.b64 [s_ret+0], %rd1;
\tret;
}

.func (.param .b64 m_ret) mixed_off(.param .b64 mp0, .param .b32 mp1)
{
\t.reg .u32 %r<2>;
\t.reg .u64 %rd<2>;
\tld.param.u32 %r1, [mp1];
\tcvt.u64.u32 %rd1, %r1;
\tst.param.b64 [m_ret+0], %rd1;
\tret;
}

.entry cfg_and_debug_edges(
\t.param .u64 p_sameline_loc_rw,
\t.param .u64 p_multiline_loc_rw,
\t.param .u64 p_selp_shared_global_rw,
\t.param .u64 p_shared_sub_zero_rw,
\t.param .u64 p_reused_reg_rw,
\t.param .u64 p_smem_u64_idx_scalar,
\t.param .u64 p_call_rw_ptr,
\t.param .u32 p_call_u32_a,
\t.param .u32 p_call_u32_b,
\t.param .u64 .ptr p_ro_lookup,
\t.param .align 8 .b8 p_agg_ro[16]
)
{
\t.reg .pred %p<3>;
\t.reg .b64 %rd<36>;
\t.reg .u32 %r<12>;
\t.shared .align 8 .b8 smem[64];

\t// 1. Same-line `.file` (with timestamp + size) and `.loc` without newline before instruction.
\t.file 3 \"inline.cu\", 1700000000, 4096 ld.param.u64 %rd2, [p_sameline_loc_rw];
\t.loc 3 21 5 st.global.u32 [%rd2], 11;

\t// 2. Multi-line wrapped extended `.loc` (`function_name label+off, inlined_at ...`).
\tld.param.u64 %rd3, [p_multiline_loc_rw];
\t.loc 3 42 7,
\t\tfunction_name $L__info_string0+16,
\t\tinlined_at 3 10 2
\t\tst.global.u32 [%rd3], 22;

\t// 3. `selp.b64` choosing between `.shared` and `.global` followed by generic `st.u32`.
\tcvta.to.shared.u64 %rd4, smem;
\tld.param.u64 %rd5, [p_selp_shared_global_rw];
\tcvta.to.global.u64 %rd6, %rd5;
\tselp.b64 %rd7, %rd4, %rd6, %p1;
\tst.u32 [%rd7], 33;

\t// 4. `sub.u64 %rd_z, %rd_sh, %rd_sh` added to global pointer followed by generic `st.u32`.
\tsub.u64 %rd8, %rd4, %rd4;
\tld.param.u64 %rd9, [p_shared_sub_zero_rw];
\tadd.u64 %rd10, %rd9, %rd8;
\tst.u32 [%rd10], 44;

\t// 5. Pure `.shared` address + 64-bit scalar offset (`p_smem_u64_idx_scalar` stays Scalar).
\tld.param.u64 %rd11, [p_smem_u64_idx_scalar];
\tadd.u64 %rd12, %rd4, %rd11;
\tst.u32 [%rd12], 55;

\t// 6. Non-SSA virtual register reuse: `%rd1` holds `.shared`, then `.param`, then global `out`.
\tcvta.to.shared.u64 %rd1, smem;
\tst.u32 [%rd1], 1;
\tcvta.param.u64 %rd1, p_agg_ro;
\tld.u32 %r1, [%rd1];
\tld.param.u64 %rd1, [p_reused_reg_rw];
\tst.u32 [%rd1], %r1;

\t// 7. Sequential `.func` calls with distinct `.param` buffers + mixed `(ptr, u32)` return
\t//    offset indexing a read-only base pointer without tainting 32-bit scalars as pointers.
\tld.param.u64 %rd20, [p_call_rw_ptr];
\tld.param.u32 %r2, [p_call_u32_a];
\tld.param.u32 %r3, [p_call_u32_b];
\tld.param.u64 %rd21, [p_ro_lookup];
\tcvta.to.global.u64 %rd22, %rd21;
\t{
\t\t.param .b64 c0_p0;
\t\tst.param.b64 [c0_p0+0], %rd20;
\t\tcall.uni void_writer, (c0_p0);
\t}
\t{
\t\t.param .b32 c1_p0;
\t\t.param .b64 c1_ret;
\t\tst.param.b32 [c1_p0+0], %r2;
\t\tcall.uni (c1_ret), scale_u32, (c1_p0);
\t\tld.param.b64 %rd23, [c1_ret+0];
\t}
\tadd.s64 %rd24, %rd22, %rd23;
\tld.global.u32 %r4, [%rd24];
\t{
\t\t.param .b64 c2_p0;
\t\t.param .b32 c2_p1;
\t\t.param .b64 c2_ret;
\t\tst.param.b64 [c2_p0+0], %rd20;
\t\tst.param.b32 [c2_p1+0], %r3;
\t\tcall.uni (c2_ret), mixed_off, (c2_p0, c2_p1);
\t\tld.param.b64 %rd25, [c2_ret+0];
\t}
\tadd.s64 %rd26, %rd22, %rd25;
\tld.global.u32 %r5, [%rd26];
\tret;
}
";
        let kernels = parse_ptx_kernels(ptx)?;
        let kinds = kernels
            .get("cfg_and_debug_edges")
            .ok_or(BackendError::InvalidCapability(
                "missing cfg_and_debug_edges",
            ))?;
        assert_eq!(
            kinds.as_slice(),
            &[
                CudaParamKind::Pointer { writable: true },
                CudaParamKind::Pointer { writable: true },
                CudaParamKind::Pointer { writable: true },
                CudaParamKind::Pointer { writable: true },
                CudaParamKind::Pointer { writable: true },
                CudaParamKind::Scalar,
                CudaParamKind::Pointer { writable: true },
                CudaParamKind::Scalar,
                CudaParamKind::Scalar,
                CudaParamKind::Pointer { writable: false },
                CudaParamKind::Aggregate,
            ]
        );
        Ok(())
    }

    #[test]
    fn isolates_reused_scoped_call_params_predicate_defs_and_generic_stack_param_spills()
    -> Result<(), BackendError> {
        let ptx = b"\
.version 8.5
.target sm_90
.address_size 64

.func (.param .b64 f_ret) ptr_helper(.param .b64 f_p0)
{
\t.reg .b64 %rd<2>;
\tld.param.u64 %rd1, [f_p0];
\tst.param.b64 [f_ret+0], %rd1;
\tret;
}

.func (.param .b64 f_ret2) slot_from_u32(.param .b32 f_idx)
{
\t.reg .b64 %rd<2>;
\tmov.u64 %rd1, 0;
\tst.param.b64 [f_ret2+0], %rd1;
\tret;
}

.entry scoped_and_pred_edges(
\t.param .u64 p_call0_rw,
\t.param .u32 p_call1_u32_idx,
\t.param .u32 p_call2_slot_idx,
\t.param .u64 .ptr p_ro_shfl_pred,
\t.param .u64 p_selp_out_a_rw,
\t.param .u64 p_selp_out_b_rw,
\t.param .u64 .ptr p_sp_spilled_indirect_rw
)
{
\t.reg .pred %p<4>;
\t.reg .b32 %r<12>;
\t.reg .b64 %rd<24>;

\t// 1. Standard NVRTC reused `param0` / `retval0` across distinct `{ ... }` call blocks:
\t//    Call 0 passes 64-bit pointer `p_call0_rw`; Call 1 redeclares `param0`/`retval0` for
\t//    32-bit `p_call1_u32_idx` and adds `retval0` to read-only `p_ro_shfl_pred` (`p_ro_shfl_pred`
\t//    must NOT inherit `p_call0_rw` or become writable); Call 2 redeclares `param0`/`retval0`
\t//    for 32-bit `p_call2_slot_idx` returning a module-global slot pointer and stores to it.
\tld.param.u64 %rd1, [p_call0_rw];
\t{
\t\t.param .b64 param0;
\t\t.param .b64 retval0;
\t\tst.param.b64 [param0+0], %rd1;
\t\tcall.uni (retval0), ptr_helper, (param0);
\t\tld.param.b64 %rd2, [retval0+0];
\t}
\tst.global.u32 [%rd2], 1;

\tld.param.u32 %r1, [p_call1_u32_idx];
\t{
\t\t.param .b32 param0;
\t\t.param .b64 retval0;
\t\tst.param.b32 [param0+0], %r1;
\t\tcall.uni (retval0), slot_from_u32, (param0);
\t\tld.param.b64 %rd3, [retval0+0];
\t}
\tld.param.u64 %rd4, [p_ro_shfl_pred];
\tcvta.to.global.u64 %rd5, %rd4;
\tadd.s64 %rd6, %rd5, %rd3;
\tld.global.u32 %r2, [%rd6];

\tld.param.u32 %r3, [p_call2_slot_idx];
\t{
\t\t.param .b32 param0;
\t\t.param .b64 retval0;
\t\tst.param.b32 [param0+0], %r3;
\t\tcall.uni (retval0), slot_from_u32, (param0);
\t\tld.param.b64 %rd7, [retval0+0];
\t}
\tst.global.u32 [%rd7], %r2;

\t// 2. `shfl.sync %r5|%p1` + `setp %p1` + `isspacep %p2` + 1-operand `activemask.b32 %r6` +
\t//    `selp.b64 ..., %p1`: read-only `p_ro_shfl_pred` must NOT leak through `%p1` into `selp`.
\tmov.b64 {%r4, %r5}, %rd5;
\tshfl.sync.idx.b32 %r6|%p1, %r4, 0, 31, -1;
\tactivemask.b32 %r6;
\tisspacep.global %p2, %rd5;
\tsetp.eq.u32 %p1, %r6, 0;
\tld.param.u64 %rd8, [p_selp_out_a_rw];
\tld.param.u64 %rd9, [p_selp_out_b_rw];
\tselp.b64 %rd10, %rd8, %rd9, %p1;
\tst.global.u32 [%rd10], 9;

\t// 3. Generic stack spill (`st.u64 [%SP+0]`) of a `cvta.param.u64` handle reloaded and written.
\tcvta.param.u64 %rd11, p_sp_spilled_indirect_rw;
\tst.u64 [%SP+0], %rd11;
\tld.u64 %rd12, [%SP+0];
\tld.u64 %rd13, [%rd12];
\tst.global.u32 [%rd13], 77;
\tret;
}
";
        let kernels = parse_ptx_kernels(ptx)?;
        let kinds = kernels
            .get("scoped_and_pred_edges")
            .ok_or(BackendError::InvalidCapability(
                "missing scoped_and_pred_edges",
            ))?;
        assert_eq!(
            kinds.as_slice(),
            &[
                CudaParamKind::Pointer { writable: true },
                CudaParamKind::Scalar,
                CudaParamKind::Scalar,
                CudaParamKind::Pointer { writable: false },
                CudaParamKind::Pointer { writable: true },
                CudaParamKind::Pointer { writable: true },
                CudaParamKind::Pointer { writable: true },
            ]
        );

        // Also ensure 32-bit forge cannot hide behind `shfl d|p` + `selp` predicate taint.
        let forge_via_pred_ptx = b"\
.version 8.5
.target sm_90
.address_size 64
.entry forge_pred(.param .u32 p_bad32)
{
\t.reg .pred %p<2>;
\t.reg .b32 %r<5>;
\t.reg .b64 %rd<4>;
\t.shared .align 8 .b8 smem[16];
\tcvta.to.shared.u64 %rd1, smem;
\tmov.b64 {%r1, %r2}, %rd1;
\tshfl.sync.idx.b32 %r3|%p1, %r1, 0, 31, -1;
\tld.param.u32 %r4, [p_bad32];
\tcvt.u64.u32 %rd2, %r4;
\tselp.b64 %rd3, %rd2, %rd2, %p1;
\tst.u32 [%rd3], 1;
\tret;
}
";
        assert!(parse_ptx_kernels(forge_via_pred_ptx).is_err());

        // 1-operand source-register instructions (`nanosleep.u32 %r1`) and unknown multi-operand
        // instructions (`tcgen05.dealloc ... %r1, %r2`) must fail closed and never erase taint.
        let nanosleep_rw_ptx = b"\
.version 8.5
.target sm_90
.address_size 64
.entry sleep_launder(.param .u64 .ptr p_sleep_rw)
{
\t.reg .b32 %r<4>;
\t.reg .b64 %rd<4>;
\tld.param.u64 %rd1, [p_sleep_rw];
\tmov.b64 {%r1, %r2}, %rd1;
\tnanosleep.u32 %r1;
\tnanosleep.u32 %r2;
\ttcg_future_op.u32 %r1, %r3;
\tmov.b64 %rd2, {%r1, %r2};
\tst.global.u32 [%rd2], 1;
\tret;
}
";
        let sleep_kernels = parse_ptx_kernels(nanosleep_rw_ptx)?;
        assert_eq!(
            sleep_kernels.get("sleep_launder").map(Vec::as_slice),
            Some([CudaParamKind::Pointer { writable: true }].as_slice())
        );

        let nanosleep_forge32_ptx = b"\
.version 8.5
.target sm_90
.address_size 64
.entry sleep_forge32(.param .u32 p_bad32)
{
\t.reg .b32 %r<2>;
\t.reg .b64 %rd<2>;
\tld.param.u32 %r1, [p_bad32];
\tnanosleep.u32 %r1;
\tcvt.u64.u32 %rd1, %r1;
\tst.global.u32 [%rd1], 1;
\tret;
}
";
        assert!(parse_ptx_kernels(nanosleep_forge32_ptx).is_err());
        Ok(())
    }

    #[test]
    fn sparse_cfg_handles_thousands_of_labels_and_untainted_ssa_regs_without_blowup()
    -> Result<(), BackendError> {
        let mut ptx = String::from(
            ".version 8.5\n.target sm_89\n.address_size 64\n\
             .visible .entry big_unrolled(\n\
             \t.param .u64 p_ro,\n\
             \t.param .u64 p_rw,\n\
             \t.param .u32 p_n\n\
             )\n{\n\
             \tld.param.u64 %rd1, [p_ro];\n\
             \tld.param.u64 %rd2, [p_rw];\n\
             \tld.param.u32 %r0, [p_n];\n",
        );
        for blk in 0..400usize {
            let r_base = blk * 20 + 10;
            ptx.push_str(&format!("$L_BB_{blk}:\n"));
            for k in 0..20usize {
                let r = r_base + k;
                ptx.push_str(&format!("\tfma.rn.f32 %f{r}, %f1, %f2, %f3;\n"));
            }
            ptx.push_str(&format!("\tld.global.f32 %f1, [%rd1+{blk}];\n"));
            if blk + 1 < 400 {
                ptx.push_str(&format!("\t@%p1 bra $L_BB_{};\n", blk + 1));
            }
        }
        ptx.push_str("\t@%p2 bra $L_BB_0;\n\tst.global.f32 [%rd2], %f1;\n\tret;\n}\n");
        let parsed = parse_ptx_kernels(ptx.as_bytes())?;
        assert_eq!(
            parsed.get("big_unrolled").map(Vec::as_slice),
            Some(
                [
                    CudaParamKind::Pointer { writable: false },
                    CudaParamKind::Pointer { writable: true },
                    CudaParamKind::Scalar,
                ]
                .as_slice()
            )
        );
        Ok(())
    }
}
