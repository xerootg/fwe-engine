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

use std::collections::{HashMap, HashSet};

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
    /// pointer (or passes it to a non-inlined `.func` call, or declares a bodyless `.ptr` without
    /// `.const`), so read-only registered [`fwe_core::backend::DevicePtr`] handles are rejected.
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
    has_const: bool,
}

/// Strips `//` line comments, `/* ... */` block comments, and the interior contents of `"..."`
/// string literals (replacing string contents with `""` while preserving embedded newlines) so
/// paths like `.file 1 "/tmp//a/*b*/{}.cu"` cannot spoof comments, braces, or `.entry` headers.
pub fn strip_ptx_comments(ptx: &str) -> Result<String, BackendError> {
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
pub const fn is_ptx_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'$' || b == b'.' || b == b'%'
}

/// Parses every `.entry` kernel in `ptx_bytes` and returns a map from entry symbol name to ordered
/// [`CudaParamKind`] list.
pub fn parse_ptx_kernels(
    mut ptx_bytes: &[u8],
) -> Result<HashMap<String, Vec<CudaParamKind>>, BackendError> {
    while ptx_bytes.last() == Some(&0) {
        ptx_bytes = &ptx_bytes[..ptx_bytes.len() - 1];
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
                match kernels.get(&parsed.name) {
                    Some((true, _)) if !has_body => {}
                    _ => {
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
        Ok(CudaParamKind::Pointer {
            writable: !decl.has_const,
        })
    } else if decl.size_bytes == 8 {
        // Fail-closed when only an `.extern .entry` prototype without a body exists.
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
        i = skip_ws(s, i);
    }

    // Skip optional kernel performance-tuning directives (`.maxntid`, `.reqntid`, `.minnctapersm`, ...)
    // between the parameter list and `;` or `{`.
    while i < b.len() && b[i] != b'{' && b[i] != b';' {
        i += 1;
    }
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
    // Extract any trailing `[ N ]` array suffix before whitespace-splitting qualifiers so
    // `.b8 pair[8]`, `.b8 pair[ 8 ]`, and `.b8 pair [ 8 ]` all parse identically.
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
    let mut has_const = false;
    let mut idx = 1usize;
    let qual_end = tokens.len() - 1;
    while idx < qual_end {
        let tok = tokens[idx];
        match tok {
            ".align" => {
                let align_tok =
                    tokens
                        .get(idx + 1)
                        .copied()
                        .ok_or(BackendError::InvalidCapability(
                            "missing alignment value after `.align` in PTX `.param`",
                        ))?;
                if idx + 1 >= qual_end {
                    return Err(BackendError::InvalidCapability(
                        "missing alignment value after `.align` in PTX `.param`",
                    ));
                }
                let align_val: usize = align_tok.parse().map_err(|_| {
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
            ".const" => has_const = true,
            ".global" | ".shared" | ".local" | ".generic" | ".param" => {}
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
        has_const,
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

fn extract_bare_param_symbols(text: &str, param_index_by_name: &HashMap<&str, usize>) -> ParamMask {
    let bytes = text.as_bytes();
    let mut mask = ParamMask::EMPTY;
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
            if !prev_is_reg_or_dot && let Some(&pidx) = param_index_by_name.get(&text[start..i]) {
                mask = mask.bitor(ParamMask::singleton(pidx));
            }
        } else {
            i += 1;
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

    let mut insts: Vec<(&str, &str)> = Vec::new();
    for raw_stmt in body.split(';') {
        let mut s = raw_stmt.trim();
        loop {
            s = s.trim_start_matches(['{', '}']).trim_start();
            if s.is_empty() {
                break;
            }
            let first_tok = s.split_whitespace().next().unwrap_or("");
            if first_tok.ends_with(':') || first_tok.starts_with('@') {
                s = s[first_tok.len()..].trim_start();
                continue;
            }
            break;
        }
        if s.is_empty() || s.starts_with('.') {
            continue;
        }
        let opcode = s.split_whitespace().next().unwrap_or("");
        let rest = s[opcode.len()..].trim();
        insts.push((opcode, rest));
    }

    let mut param_loaded = vec![false; n];
    let mut param_is_ptr: Vec<bool> = params.iter().map(|p| p.has_explicit_ptr).collect();
    // Note: NVVM 20+ (`compute_120+`) emits `.param .u64 .ptr .align 1` without `.const` on all
    // C++ pointer parameters (including `const T*`), so `writable` for defined `.entry { ... }`
    // bodies is determined strictly by actual global/generic writes (or `call`s) in the body.
    let mut param_writable = vec![false; n];

    let mut raw_taint: HashMap<&str, ParamMask> = HashMap::new();
    // Unscaled 64-bit parameter base provenance (generic pointer candidates before `cvta.to.global`).
    let mut base64_taint: HashMap<&str, ParamMask> = HashMap::new();
    let mut ptr_taint: HashMap<&str, ParamMask> = HashMap::new();
    let mut arith_taint: HashMap<&str, ParamMask> = HashMap::new();
    // Registers holding `.param`-space addresses (e.g. `mov.u64 %rd1, param_0` or `cvta.param`).
    let mut param_addr_taint: HashMap<&str, ParamMask> = HashMap::new();
    // Registers holding `.local` or `.shared` addresses (`%SP`, `%SPL`, `cvta.local`, `cvta.shared`).
    let mut local_shared_addr_regs: HashSet<&str> = HashSet::from(["%SP", "%SPL", "%sp", "%spl"]);
    // Conservative whole-`.local`/`.shared` memory taint `(raw, base64, ptr, arith)`.
    let mut local_shared_mem: (ParamMask, ParamMask, ParamMask, ParamMask) = (
        ParamMask::EMPTY,
        ParamMask::EMPTY,
        ParamMask::EMPTY,
        ParamMask::EMPTY,
    );
    let mut mask_8byte_params = ParamMask::EMPTY;
    for (i, p) in params.iter().enumerate() {
        if !p.is_aggregate && p.size_bytes == 8 {
            mask_8byte_params = mask_8byte_params.bitor(ParamMask::singleton(i));
        }
    }

    let max_iters = insts.len().saturating_add(4);
    for _ in 0..max_iters {
        let mut changed = false;

        let union_regs = |map: &HashMap<&str, ParamMask>, text: &str| -> ParamMask {
            let mut acc = ParamMask::EMPTY;
            for r in extract_registers(text) {
                if let Some(&m) = map.get(r) {
                    acc = acc.bitor(m);
                }
            }
            acc
        };

        for &(opcode, rest) in &insts {
            if opcode.starts_with("ld.param.") {
                let ops = split_top_level_operands(rest);
                if ops.len() >= 2
                    && let Some(inner) = first_bracket_inner(ops[1])
                {
                    let sym_mask = extract_bare_param_symbols(inner, &param_index_by_name)
                        .bitor(union_regs(&param_addr_taint, inner));
                    for pidx in sym_mask.indices() {
                        if !param_loaded[pidx] {
                            param_loaded[pidx] = true;
                            changed = true;
                        }
                    }
                    let mut ptr_seed = ParamMask::EMPTY;
                    let mut base64_seed = ParamMask::EMPTY;
                    for pidx in sym_mask.indices() {
                        if params[pidx].has_explicit_ptr {
                            ptr_seed = ptr_seed.bitor(ParamMask::singleton(pidx));
                        }
                        if !params[pidx].is_aggregate && params[pidx].size_bytes == 8 {
                            base64_seed = base64_seed.bitor(ParamMask::singleton(pidx));
                        }
                    }
                    for dst_r in extract_registers(ops[0]) {
                        changed |= raw_taint.entry(dst_r).or_default().bitor_assign(sym_mask);
                        changed |= arith_taint.entry(dst_r).or_default().bitor_assign(sym_mask);
                        if !base64_seed.is_empty() {
                            changed |= base64_taint
                                .entry(dst_r)
                                .or_default()
                                .bitor_assign(base64_seed);
                        }
                        if !ptr_seed.is_empty() {
                            changed |= ptr_taint.entry(dst_r).or_default().bitor_assign(ptr_seed);
                        }
                    }
                }
                continue;
            }

            if opcode.starts_with("st.local.") || opcode.starts_with("st.shared.") {
                let ops = split_top_level_operands(rest);
                if ops.len() >= 2 {
                    changed |= local_shared_mem
                        .0
                        .bitor_assign(union_regs(&raw_taint, ops[1]));
                    changed |= local_shared_mem
                        .1
                        .bitor_assign(union_regs(&base64_taint, ops[1]));
                    changed |= local_shared_mem
                        .2
                        .bitor_assign(union_regs(&ptr_taint, ops[1]));
                    changed |= local_shared_mem
                        .3
                        .bitor_assign(union_regs(&arith_taint, ops[1]));
                }
                continue;
            }

            if opcode.starts_with("ld.local.") || opcode.starts_with("ld.shared.") {
                let ops = split_top_level_operands(rest);
                if !ops.is_empty() {
                    let (rm, bm, pm, am) = local_shared_mem;
                    for dst_r in extract_registers(ops[0]) {
                        if !rm.is_empty() {
                            changed |= raw_taint.entry(dst_r).or_default().bitor_assign(rm);
                        }
                        if !bm.is_empty() {
                            changed |= base64_taint.entry(dst_r).or_default().bitor_assign(bm);
                        }
                        if !pm.is_empty() {
                            changed |= ptr_taint.entry(dst_r).or_default().bitor_assign(pm);
                        }
                        if !am.is_empty() {
                            changed |= arith_taint.entry(dst_r).or_default().bitor_assign(am);
                        }
                    }
                }
                continue;
            }

            if opcode.starts_with("cvta.") {
                let ops = split_top_level_operands(rest);
                if ops.len() >= 2 {
                    if opcode.starts_with("cvta.param") || opcode.starts_with("cvta.to.param") {
                        let pam = extract_bare_param_symbols(ops[1], &param_index_by_name)
                            .bitor(union_regs(&param_addr_taint, ops[1]));
                        for pidx in pam.indices() {
                            if !param_loaded[pidx] {
                                param_loaded[pidx] = true;
                                changed = true;
                            }
                        }
                        for dst_r in extract_registers(ops[0]) {
                            if !pam.is_empty() {
                                changed |=
                                    param_addr_taint.entry(dst_r).or_default().bitor_assign(pam);
                            }
                        }
                    } else if opcode.starts_with("cvta.local")
                        || opcode.starts_with("cvta.to.local")
                        || opcode.starts_with("cvta.shared")
                        || opcode.starts_with("cvta.to.shared")
                    {
                        for dst_r in extract_registers(ops[0]) {
                            changed |= local_shared_addr_regs.insert(dst_r);
                        }
                    } else if !opcode.starts_with("cvta.const")
                        && !opcode.starts_with("cvta.to.const")
                    {
                        let pm = union_regs(&ptr_taint, ops[1]);
                        let bm = union_regs(&base64_taint, ops[1]);
                        let rm = union_regs(&raw_taint, ops[1]);
                        let am = union_regs(&arith_taint, ops[1]);
                        let src_m = if !pm.is_empty() {
                            pm
                        } else if !bm.is_empty() {
                            bm
                        } else if !rm.is_empty() {
                            rm
                        } else {
                            am
                        };
                        for pidx in src_m.indices() {
                            if !param_is_ptr[pidx] {
                                param_is_ptr[pidx] = true;
                                changed = true;
                            }
                        }
                        for dst_r in extract_registers(ops[0]) {
                            changed |= ptr_taint.entry(dst_r).or_default().bitor_assign(src_m);
                            changed |= base64_taint.entry(dst_r).or_default().bitor_assign(src_m);
                            changed |= arith_taint.entry(dst_r).or_default().bitor_assign(src_m);
                        }
                    }
                }
                continue;
            }

            // Subroutine call: fail-closed, marking any tainted parameter reaching `call` as a
            // writable pointer.
            if opcode == "call" || opcode.starts_with("call.") {
                let m = union_regs(&ptr_taint, rest)
                    .bitor(union_regs(&raw_taint, rest))
                    .bitor(union_regs(&arith_taint, rest))
                    .bitor(union_regs(&param_addr_taint, rest))
                    .bitor(extract_bare_param_symbols(rest, &param_index_by_name));
                for pidx in m.indices() {
                    if !param_is_ptr[pidx] || !param_writable[pidx] {
                        param_is_ptr[pidx] = true;
                        param_writable[pidx] = true;
                        changed = true;
                    }
                }
                continue;
            }

            let resolve_mem_addr_mask = |addr_expr: &str,
                                         ptr_map: &HashMap<&str, ParamMask>,
                                         base64_map: &HashMap<&str, ParamMask>,
                                         arith_map: &HashMap<&str, ParamMask>|
             -> ParamMask {
                let pm = union_regs(ptr_map, addr_expr);
                if !pm.is_empty() {
                    return pm;
                }
                let bm = union_regs(base64_map, addr_expr);
                let am = union_regs(arith_map, addr_expr);
                if !bm.is_empty() {
                    let am_8 = ParamMask([
                        am.0[0] & mask_8byte_params.0[0],
                        am.0[1] & mask_8byte_params.0[1],
                        am.0[2] & mask_8byte_params.0[2],
                        am.0[3] & mask_8byte_params.0[3],
                    ]);
                    bm.bitor(am_8)
                } else {
                    am
                }
            };

            // Async copy (`cp.async.*` and `cp.reduce.async.bulk.*`).
            if opcode.starts_with("cp.reduce.async.") {
                if let Some(dst_addr) = first_bracket_inner(rest) {
                    let eff =
                        resolve_mem_addr_mask(dst_addr, &ptr_taint, &base64_taint, &arith_taint);
                    for pidx in eff.indices() {
                        if !param_is_ptr[pidx] || !param_writable[pidx] {
                            param_is_ptr[pidx] = true;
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
                    let eff =
                        resolve_mem_addr_mask(dst_addr, &ptr_taint, &base64_taint, &arith_taint);
                    for pidx in eff.indices() {
                        if !param_is_ptr[pidx] || !param_writable[pidx] {
                            param_is_ptr[pidx] = true;
                            param_writable[pidx] = true;
                            changed = true;
                        }
                    }
                } else {
                    let read_bracket = brackets.get(1).or_else(|| brackets.first()).copied();
                    if let Some(src_addr) = read_bracket {
                        let eff = resolve_mem_addr_mask(
                            src_addr,
                            &ptr_taint,
                            &base64_taint,
                            &arith_taint,
                        );
                        for pidx in eff.indices() {
                            if !param_is_ptr[pidx] {
                                param_is_ptr[pidx] = true;
                                changed = true;
                            }
                        }
                    }
                }
                continue;
            }

            // Global/generic memory writes: `st.*`, `atom.*`, `red.*`, `sust.*`, `sured.*`,
            // `multimem.st.*`, `multimem.red.*`.
            let is_write = (opcode.starts_with("st.")
                && !opcode.starts_with("st.shared")
                && !opcode.starts_with("st.local")
                && !opcode.starts_with("st.param"))
                || (opcode.starts_with("atom.")
                    && !opcode.starts_with("atom.shared")
                    && !opcode.starts_with("atom.local"))
                || (opcode.starts_with("red.")
                    && !opcode.starts_with("red.shared")
                    && !opcode.starts_with("red.local"))
                || opcode.starts_with("sust.")
                || opcode.starts_with("sured.")
                || opcode.starts_with("multimem.st.")
                || opcode.starts_with("multimem.red.");
            if is_write {
                let ops = split_top_level_operands(rest);
                if let Some(addr_expr) = first_bracket_inner(rest) {
                    let is_generic_st =
                        opcode.starts_with("st.") && !opcode.starts_with("st.global");
                    let addr_regs = extract_registers(addr_expr);
                    if is_generic_st
                        && !addr_regs.is_empty()
                        && addr_regs.iter().all(|r| local_shared_addr_regs.contains(r))
                        && let Some(&val_op) = ops.get(1)
                    {
                        changed |= local_shared_mem
                            .0
                            .bitor_assign(union_regs(&raw_taint, val_op));
                        changed |= local_shared_mem
                            .1
                            .bitor_assign(union_regs(&base64_taint, val_op));
                        changed |= local_shared_mem
                            .2
                            .bitor_assign(union_regs(&ptr_taint, val_op));
                        changed |= local_shared_mem
                            .3
                            .bitor_assign(union_regs(&arith_taint, val_op));
                    }
                    let eff =
                        resolve_mem_addr_mask(addr_expr, &ptr_taint, &base64_taint, &arith_taint);
                    for pidx in eff.indices() {
                        if !param_is_ptr[pidx] || !param_writable[pidx] {
                            param_is_ptr[pidx] = true;
                            param_writable[pidx] = true;
                            changed = true;
                        }
                    }
                }
                continue;
            }

            // Global/generic memory reads (`ld.*`, `ldu.*`, `multimem.ld_reduce.*`, `prefetch*`,
            // `isspacep.*`), including generic `ld.*` through a `cvta.param` or `cvta.local` address.
            let is_read = (opcode.starts_with("ld.")
                && !opcode.starts_with("ld.param")
                && !opcode.starts_with("ld.local")
                && !opcode.starts_with("ld.shared")
                && !opcode.starts_with("ld.const"))
                || (opcode.starts_with("ldu.") && !opcode.starts_with("ldu.const"))
                || opcode.starts_with("multimem.ld_reduce.")
                || (opcode.starts_with("prefetch")
                    && !opcode.contains(".shared")
                    && !opcode.contains(".local"))
                || opcode.starts_with("isspacep.");
            if is_read {
                let ops = split_top_level_operands(rest);
                if let Some(addr_expr) = first_bracket_inner(rest) {
                    let is_generic_ld =
                        opcode.starts_with("ld.") && !opcode.starts_with("ld.global");
                    let pam = union_regs(&param_addr_taint, addr_expr);
                    if is_generic_ld && !pam.is_empty() && !ops.is_empty() {
                        let mut ptr_seed = ParamMask::EMPTY;
                        let mut base64_seed = ParamMask::EMPTY;
                        for pidx in pam.indices() {
                            if !param_loaded[pidx] {
                                param_loaded[pidx] = true;
                                changed = true;
                            }
                            if params[pidx].has_explicit_ptr {
                                ptr_seed = ptr_seed.bitor(ParamMask::singleton(pidx));
                            }
                            if !params[pidx].is_aggregate && params[pidx].size_bytes == 8 {
                                base64_seed = base64_seed.bitor(ParamMask::singleton(pidx));
                            }
                        }
                        for dst_r in extract_registers(ops[0]) {
                            changed |= raw_taint.entry(dst_r).or_default().bitor_assign(pam);
                            changed |= arith_taint.entry(dst_r).or_default().bitor_assign(pam);
                            if !base64_seed.is_empty() {
                                changed |= base64_taint
                                    .entry(dst_r)
                                    .or_default()
                                    .bitor_assign(base64_seed);
                            }
                            if !ptr_seed.is_empty() {
                                changed |=
                                    ptr_taint.entry(dst_r).or_default().bitor_assign(ptr_seed);
                            }
                        }
                        continue;
                    }

                    let addr_regs = extract_registers(addr_expr);
                    if is_generic_ld
                        && !ops.is_empty()
                        && addr_regs.iter().any(|r| local_shared_addr_regs.contains(r))
                    {
                        let (rm, bm, pm, am) = local_shared_mem;
                        for dst_r in extract_registers(ops[0]) {
                            if !rm.is_empty() {
                                changed |= raw_taint.entry(dst_r).or_default().bitor_assign(rm);
                            }
                            if !bm.is_empty() {
                                changed |= base64_taint.entry(dst_r).or_default().bitor_assign(bm);
                            }
                            if !pm.is_empty() {
                                changed |= ptr_taint.entry(dst_r).or_default().bitor_assign(pm);
                            }
                            if !am.is_empty() {
                                changed |= arith_taint.entry(dst_r).or_default().bitor_assign(am);
                            }
                        }
                    }

                    let eff =
                        resolve_mem_addr_mask(addr_expr, &ptr_taint, &base64_taint, &arith_taint);
                    for pidx in eff.indices() {
                        if !param_is_ptr[pidx] {
                            param_is_ptr[pidx] = true;
                            changed = true;
                        }
                    }
                }
                continue;
            }

            // Non-value / predicate / constant-load instructions do not produce pointer addresses.
            if opcode == "ret"
                || opcode == "exit"
                || opcode.starts_with("bra")
                || opcode.starts_with("bar")
                || opcode.starts_with("membar")
                || opcode.starts_with("fence")
                || opcode == "trap"
                || opcode == "brkpt"
                || opcode.starts_with("setp.")
                || opcode.starts_with("atom.shared")
                || opcode.starts_with("red.shared")
                || opcode.starts_with("atom.local")
                || opcode.starts_with("red.local")
                || opcode.starts_with("ld.const")
                || opcode.starts_with("ldu.const")
                || opcode.starts_with("st.param")
            {
                continue;
            }

            // Register-to-register ALU / move / bitcast / pack / unpack / shuffle propagation.
            let ops = split_top_level_operands(rest);
            if ops.len() >= 2 {
                let mut src_arith = ParamMask::EMPTY;
                let mut src_raw = ParamMask::EMPTY;
                let mut src_param_addr = ParamMask::EMPTY;
                let mut any_src_local_shared = false;
                for &src_op in &ops[1..] {
                    src_arith = src_arith.bitor(union_regs(&arith_taint, src_op));
                    src_raw = src_raw.bitor(union_regs(&raw_taint, src_op));
                    let bare_syms = extract_bare_param_symbols(src_op, &param_index_by_name);
                    for pidx in bare_syms.indices() {
                        if !param_loaded[pidx] {
                            param_loaded[pidx] = true;
                            changed = true;
                        }
                    }
                    src_param_addr = src_param_addr
                        .bitor(bare_syms)
                        .bitor(union_regs(&param_addr_taint, src_op));
                    if extract_registers(src_op)
                        .iter()
                        .any(|r| local_shared_addr_regs.contains(r))
                    {
                        any_src_local_shared = true;
                    }
                }

                // Propagate `ptr_taint` across all value-producing ops (including `or.b64`,
                // `and.b64`, `addc`, 32-bit split/shuffle/repack `{ %r1, %r2 }`), EXCEPT `sub*`
                // when the subtracted RHS carries `ptr_taint` (`ptr - ptr` is a scalar difference,
                // never a base pointer, preventing `(p_ro - p_ro) + p_rw_no_cvta` from masking
                // `p_rw_no_cvta`'s `arith_taint`).
                let src_ptr = if (opcode.starts_with("sub.") || opcode.starts_with("subc."))
                    && ops.len() >= 3
                {
                    let rhs_ptr = union_regs(&ptr_taint, ops[2]);
                    if rhs_ptr.is_empty() {
                        union_regs(&ptr_taint, ops[1])
                    } else {
                        ParamMask::EMPTY
                    }
                } else {
                    let mut acc = ParamMask::EMPTY;
                    for &src_op in &ops[1..] {
                        acc = acc.bitor(union_regs(&ptr_taint, src_op));
                    }
                    acc
                };

                let is_scaling_op = opcode.starts_with("mul.")
                    || opcode.starts_with("shl.")
                    || opcode.starts_with("shr.")
                    || opcode.starts_with("div.")
                    || opcode.starts_with("rem.")
                    || opcode.starts_with("cvt.");
                let src_base64 = if is_scaling_op {
                    ParamMask::EMPTY
                } else if (opcode.starts_with("sub.") || opcode.starts_with("subc."))
                    && ops.len() >= 3
                {
                    let rhs_base = union_regs(&base64_taint, ops[2]);
                    if rhs_base.is_empty() {
                        union_regs(&base64_taint, ops[1])
                    } else {
                        ParamMask::EMPTY
                    }
                } else if opcode.starts_with("mad.") && ops.len() >= 4 {
                    union_regs(&base64_taint, ops[3])
                } else {
                    let mut acc = ParamMask::EMPTY;
                    for &src_op in &ops[1..] {
                        acc = acc.bitor(union_regs(&base64_taint, src_op));
                    }
                    acc
                };

                let is_copy_op = opcode.starts_with("mov.") || opcode.starts_with("selp.");
                for dst_r in extract_registers(ops[0]) {
                    if !src_arith.is_empty() {
                        changed |= arith_taint
                            .entry(dst_r)
                            .or_default()
                            .bitor_assign(src_arith);
                    }
                    if is_copy_op && !src_raw.is_empty() {
                        changed |= raw_taint.entry(dst_r).or_default().bitor_assign(src_raw);
                    }
                    if !src_base64.is_empty() {
                        changed |= base64_taint
                            .entry(dst_r)
                            .or_default()
                            .bitor_assign(src_base64);
                    }
                    if !src_ptr.is_empty() {
                        changed |= ptr_taint.entry(dst_r).or_default().bitor_assign(src_ptr);
                    }
                    if !src_param_addr.is_empty() {
                        changed |= param_addr_taint
                            .entry(dst_r)
                            .or_default()
                            .bitor_assign(src_param_addr);
                    }
                    if any_src_local_shared {
                        changed |= local_shared_addr_regs.insert(dst_r);
                    }
                }
            }
        }

        if !changed {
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
\t// Pointer offset via `or.b64` (`InstCombine` `or disjoint`) and 32-bit split/repack must
\t// preserve `ptr_taint` without tainting `u64` scalar `fwe_probe_param_2`.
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

        // Passing read-only `DevicePtr` to writable `param_1` or `KernelArg::U64` to pointers fails.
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
        // Multi-byte UTF-8 outside comments/strings + whitespace-spaced `[ 8 ]` / `name [8]`
        // arrays + `.v8` vector parameters must never panic and must classify as `Aggregate`.
        let ptx_with_utf8 = "\
.version 8.5
.target sm_90
// UTF-8 marker: \u{03bb}
.section .debug_str { .b8 0xce, 0xbb }
// Non-ASCII byte outside string at top level before `.entry`: \u{00a0}
.entry agg_kernel(
\t.param .align 8 .b8 pair_spaced[ 8 ],
\t.param .align 8 .b8 pair_gap [8],
\t.param .v8 .b8 vec8_bytes
)
{
\tret;
}
";
        // Trim the synthetic `\u{00a0}` whitespace check directly through `parse_ptx_kernels`.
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

        // Unknown `.param` qualifier is rejected rather than silently ignored.
        let bad_qual =
            b".version 8.5\n.target sm_90\n.entry bad(.param .unknown_qual .u64 p) { ret; }\n";
        assert!(parse_ptx_kernels(bad_qual).is_err());

        // Constant-bank byte ceiling (`MAX_CUDA_PARAM_BANK_BYTES = 32_764`) prevents overflow/OOM.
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
        // 1. Indirect `.param` address (`mov.u64 %rd1, p_ind; cvta.param.u64`), `.shared` staging,
        //    `.local` vector spill + scalar reload, `(p_ro - p_ro) + p_no_cvta` subtraction trap,
        //    `multimem.st`, `cp.reduce.async.bulk`, and `ldu.global`.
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

        // 2. Non-64-bit parameters packed to forge a 64-bit global address (`(u32 lo, u32 hi)`)
        //    must be rejected at `parse_ptx_kernels` time.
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
}
