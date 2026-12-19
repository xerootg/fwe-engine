#![forbid(unsafe_code)]
//! Safe PTX `.entry` parameter analysis and ABI-checked kernel argument packing.
//!
//! CUDA C++ compiled by NVRTC lowers every 64-bit pointer and 64-bit integer kernel parameter to
//! `.param .u64 <entry>_param_<i>` in PTX, while `cuFuncGetParamInfo` reports only `(offset, size)`
//! byte ranges. To enforce [`fwe_core::backend::DevicePtr::is_read_only`] and prevent scalar-vs-
//! pointer type confusion in safe [`fwe_core::backend::Launch::launch`], this module parses the
//! PTX `.entry` declarations and tracks parameter register provenance across the `.entry` body to
//! classify each parameter as read-only pointer, writable pointer, scalar, dead 8-byte slot, or
//! by-value aggregate before packing launch bytes.

use std::collections::HashMap;

use fwe_core::backend::{BackendError, KernelArg};

/// Maximum kernel parameter count supported by `CudaBackend` (`cuFuncGetParamInfo` bound).
pub const MAX_CUDA_KERNEL_PARAMS: usize = 256;

/// Parameter access and kind inferred from a compiled PTX `.entry`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CudaParamKind {
    /// Device pointer dereferenced in global/generic memory (or explicitly declared `.ptr`).
    ///
    /// When `writable` is `true`, the kernel may store, atomically update, or reduce through this
    /// pointer (or passes it to a non-inlined `.func` call, or declares `.ptr` without `.const`),
    /// so read-only registered [`fwe_core::backend::DevicePtr`] handles are rejected.
    Pointer { writable: bool },
    /// By-value scalar integer or floating-point parameter (`4` or `8` bytes).
    Scalar,
    /// Dead-code-eliminated 8-byte `.u64`/`.s64`/`.b64` parameter with zero `ld.param` reads in
    /// the `.entry` body and no `.ptr` qualifier (never read by the GPU hardware).
    Unused8Byte,
    /// By-value aggregate or vector parameter (`.b8 name[N]`, `.v2`, `.v4`) unsupported by scalar
    /// [`KernelArg`] variants.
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
        let _ = offset
            .checked_add(size)
            .ok_or(BackendError::InvalidCapability(
                "CUDA kernel parameter layout offset overflow",
            ))?;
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

/// Strips `//` line comments and `/* ... */` block comments from PTX text.
pub fn strip_ptx_comments(ptx: &str) -> Result<String, BackendError> {
    let bytes = ptx.as_bytes();
    let mut out = String::with_capacity(ptx.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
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

fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'$' || b == b'.'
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
        if brace_depth == 0 && clean[pos..].starts_with(".entry") {
            let prev_ok = pos == 0 || !is_ident_char(bytes[pos - 1]);
            let after = pos + ".entry".len();
            let next_ok = after < bytes.len() && bytes[after].is_ascii_whitespace();
            if prev_ok && next_ok {
                let parsed = parse_entry_at(&clean, after)?;
                let has_body = parsed.body.is_some();
                let kinds = match parsed.body {
                    Some(body) => analyze_entry_body(&parsed.params, body),
                    None => parsed
                        .params
                        .iter()
                        .map(classify_bodyless_param)
                        .collect::<Vec<_>>(),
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

fn classify_bodyless_param(decl: &ParsedParamDecl) -> CudaParamKind {
    if decl.is_aggregate {
        CudaParamKind::Aggregate
    } else if decl.has_explicit_ptr {
        CudaParamKind::Pointer {
            writable: !decl.has_const,
        }
    } else if decl.size_bytes == 8 {
        // Fail-closed when only an `.extern .entry` prototype without a body exists.
        CudaParamKind::Pointer { writable: true }
    } else {
        CudaParamKind::Scalar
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

    // Skip any optional kernel performance-tuning directives (`.maxntid`, `.reqntid`, `.minnctapersm`, ...)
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

    // `b[i] == b'{'`: slice matching `{ ... }` body.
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

fn parse_param_clause(clause: &str) -> Result<ParsedParamDecl, BackendError> {
    let tokens: Vec<&str> = clause.split_whitespace().collect();
    if tokens.first().copied() != Some(".param") || tokens.len() < 3 {
        return Err(BackendError::InvalidCapability(
            "malformed `.param` declaration in PTX `.entry`",
        ));
    }
    let mut elem_bytes: Option<usize> = None;
    let mut vec_lanes: usize = 1;
    let mut has_explicit_ptr = false;
    let mut has_const = false;
    let mut idx = 1usize;
    while idx + 1 < tokens.len() {
        let tok = tokens[idx];
        match tok {
            ".align" => {
                idx += 2;
                continue;
            }
            ".ptr" => has_explicit_ptr = true,
            ".const" => has_const = true,
            ".global" | ".shared" | ".local" | ".generic" => {}
            ".v2" => vec_lanes = 2,
            ".v4" => vec_lanes = 4,
            ".b8" | ".u8" | ".s8" => elem_bytes = Some(1),
            ".b16" | ".u16" | ".s16" | ".f16" | ".bf16" => elem_bytes = Some(2),
            ".b32" | ".u32" | ".s32" | ".f32" | ".f16x2" | ".bf16x2" => elem_bytes = Some(4),
            ".b64" | ".u64" | ".s64" | ".f64" => elem_bytes = Some(8),
            ".b128" => elem_bytes = Some(16),
            _ => {}
        }
        idx += 1;
    }

    let raw_name = *tokens.last().ok_or(BackendError::InvalidCapability(
        "missing parameter name in PTX `.param`",
    ))?;
    let (name_part, array_len, is_array) = if let Some((base, rest)) = raw_name.split_once('[') {
        let digits = rest
            .strip_suffix(']')
            .ok_or(BackendError::InvalidCapability(
                "malformed array bound in PTX `.param`",
            ))?;
        let len: usize = digits
            .trim()
            .parse()
            .map_err(|_| BackendError::InvalidCapability("invalid array length in PTX `.param`"))?;
        if len == 0 {
            return Err(BackendError::InvalidCapability(
                "zero-length array in PTX `.param`",
            ));
        }
        (base, len, true)
    } else {
        (raw_name, 1usize, false)
    };
    if name_part.is_empty() {
        return Err(BackendError::InvalidCapability(
            "empty parameter name in PTX `.param`",
        ));
    }
    let elem = elem_bytes.ok_or(BackendError::InvalidCapability(
        "unrecognized type in PTX `.param` declaration",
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

fn analyze_entry_body(params: &[ParsedParamDecl], body: &str) -> Vec<CudaParamKind> {
    let n = params.len();
    if n == 0 {
        return Vec::new();
    }
    let param_index_by_name: HashMap<&str, usize> = params
        .iter()
        .enumerate()
        .map(|(i, p)| (p.name.as_str(), i))
        .collect();

    // Pre-parse instructions `(opcode, operands_slice)` once for fixpoint iteration.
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
    let mut ptr_taint: HashMap<&str, ParamMask> = HashMap::new();
    let mut arith_taint: HashMap<&str, ParamMask> = HashMap::new();
    let mut local_taint: HashMap<&str, (ParamMask, ParamMask, ParamMask)> = HashMap::new();

    let max_iters = insts.len().saturating_add(2);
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
                    let base_name = inner.split(['+', '-']).next().unwrap_or("").trim();
                    if let Some(&pidx) = param_index_by_name.get(base_name) {
                        if !param_loaded[pidx] {
                            param_loaded[pidx] = true;
                            changed = true;
                        }
                        let m = ParamMask::singleton(pidx);
                        for dst_r in extract_registers(ops[0]) {
                            changed |= raw_taint.entry(dst_r).or_default().bitor_assign(m);
                            changed |= arith_taint.entry(dst_r).or_default().bitor_assign(m);
                            if params[pidx].has_explicit_ptr {
                                changed |= ptr_taint.entry(dst_r).or_default().bitor_assign(m);
                            }
                        }
                    }
                }
                continue;
            }

            if opcode.starts_with("st.local.") {
                let ops = split_top_level_operands(rest);
                if ops.len() >= 2
                    && let Some(slot) = first_bracket_inner(ops[0])
                {
                    let rm = union_regs(&raw_taint, ops[1]);
                    let pm = union_regs(&ptr_taint, ops[1]);
                    let am = union_regs(&arith_taint, ops[1]);
                    let entry = local_taint.entry(slot).or_default();
                    changed |= entry.0.bitor_assign(rm);
                    changed |= entry.1.bitor_assign(pm);
                    changed |= entry.2.bitor_assign(am);
                }
                continue;
            }

            if opcode.starts_with("ld.local.") {
                let ops = split_top_level_operands(rest);
                if ops.len() >= 2
                    && let Some(slot) = first_bracket_inner(ops[1])
                    && let Some(&(rm, pm, am)) = local_taint.get(slot)
                {
                    for dst_r in extract_registers(ops[0]) {
                        changed |= raw_taint.entry(dst_r).or_default().bitor_assign(rm);
                        changed |= ptr_taint.entry(dst_r).or_default().bitor_assign(pm);
                        changed |= arith_taint.entry(dst_r).or_default().bitor_assign(am);
                    }
                }
                continue;
            }

            if opcode.starts_with("cvta.") {
                let is_non_global = opcode.starts_with("cvta.shared")
                    || opcode.starts_with("cvta.to.shared")
                    || opcode.starts_with("cvta.local")
                    || opcode.starts_with("cvta.to.local")
                    || opcode.starts_with("cvta.const")
                    || opcode.starts_with("cvta.to.const")
                    || opcode.starts_with("cvta.param")
                    || opcode.starts_with("cvta.to.param");
                if !is_non_global {
                    let ops = split_top_level_operands(rest);
                    if ops.len() >= 2 {
                        let pm = union_regs(&ptr_taint, ops[1]);
                        let rm = union_regs(&raw_taint, ops[1]);
                        let am = union_regs(&arith_taint, ops[1]);
                        let src_m = if !pm.is_empty() {
                            pm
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
                    .bitor(union_regs(&arith_taint, rest));
                for pidx in m.indices() {
                    if !param_is_ptr[pidx] || !param_writable[pidx] {
                        param_is_ptr[pidx] = true;
                        param_writable[pidx] = true;
                        changed = true;
                    }
                }
                continue;
            }

            // Global/generic memory writes: `st.*`, `atom.*`, `red.*`, `sust.*`.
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
                || opcode.starts_with("sust.");
            if is_write {
                if let Some(addr_expr) = first_bracket_inner(rest) {
                    let pm = union_regs(&ptr_taint, addr_expr);
                    let eff = if !pm.is_empty() {
                        pm
                    } else {
                        union_regs(&arith_taint, addr_expr)
                    };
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

            // Async copy (`cp.async.* [shared_dst], [global_src], ...`): second bracket is global read;
            // `cp.async.bulk.global.*` writes global dst in first bracket.
            if opcode.starts_with("cp.async.") {
                let brackets = all_bracket_inners(rest);
                if opcode.contains(".global.shared")
                    && let Some(&dst_addr) = brackets.first()
                {
                    let pm = union_regs(&ptr_taint, dst_addr);
                    let eff = if !pm.is_empty() {
                        pm
                    } else {
                        union_regs(&arith_taint, dst_addr)
                    };
                    for pidx in eff.indices() {
                        if !param_is_ptr[pidx] || !param_writable[pidx] {
                            param_is_ptr[pidx] = true;
                            param_writable[pidx] = true;
                            changed = true;
                        }
                    }
                } else if let Some(&src_addr) = brackets.get(1) {
                    let pm = union_regs(&ptr_taint, src_addr);
                    let eff = if !pm.is_empty() {
                        pm
                    } else {
                        union_regs(&arith_taint, src_addr)
                    };
                    for pidx in eff.indices() {
                        if !param_is_ptr[pidx] {
                            param_is_ptr[pidx] = true;
                            changed = true;
                        }
                    }
                }
                continue;
            }

            // Global/generic memory reads (`ld.*`, `prefetch*`, `isspacep*`).
            let is_read = (opcode.starts_with("ld.")
                && !opcode.starts_with("ld.param")
                && !opcode.starts_with("ld.local")
                && !opcode.starts_with("ld.shared")
                && !opcode.starts_with("ld.const"))
                || (opcode.starts_with("prefetch")
                    && !opcode.contains(".shared")
                    && !opcode.contains(".local"))
                || opcode.starts_with("isspacep.");
            if is_read {
                if let Some(addr_expr) = first_bracket_inner(rest) {
                    let pm = union_regs(&ptr_taint, addr_expr);
                    let eff = if !pm.is_empty() {
                        pm
                    } else {
                        union_regs(&arith_taint, addr_expr)
                    };
                    for pidx in eff.indices() {
                        if !param_is_ptr[pidx] {
                            param_is_ptr[pidx] = true;
                            changed = true;
                        }
                    }
                }
                continue;
            }

            // Non-value / predicate / shared-memory instructions do not propagate pointer addresses.
            if opcode == "ret"
                || opcode == "exit"
                || opcode.starts_with("bra")
                || opcode.starts_with("bar")
                || opcode.starts_with("membar")
                || opcode.starts_with("fence")
                || opcode == "trap"
                || opcode == "brkpt"
                || opcode.starts_with("setp.")
                || opcode.starts_with("ld.shared")
                || opcode.starts_with("st.shared")
                || opcode.starts_with("atom.shared")
                || opcode.starts_with("red.shared")
                || opcode.starts_with("ld.const")
                || opcode.starts_with("st.param")
            {
                continue;
            }

            // Register-to-register ALU / move / select propagation.
            let ops = split_top_level_operands(rest);
            if ops.len() >= 2 {
                let mut src_arith = ParamMask::EMPTY;
                let mut src_raw = ParamMask::EMPTY;
                let mut src_ptr = ParamMask::EMPTY;
                for &src_op in &ops[1..] {
                    src_arith = src_arith.bitor(union_regs(&arith_taint, src_op));
                    src_raw = src_raw.bitor(union_regs(&raw_taint, src_op));
                    src_ptr = src_ptr.bitor(union_regs(&ptr_taint, src_op));
                }
                let is_copy_64 = matches!(
                    opcode,
                    "mov.u64" | "mov.b64" | "mov.s64" | "selp.u64" | "selp.b64" | "selp.s64"
                );
                let is_ptr_arith_64 = is_copy_64
                    || opcode.starts_with("add.u64")
                    || opcode.starts_with("add.s64")
                    || opcode.starts_with("add.b64")
                    || opcode.starts_with("sub.u64")
                    || opcode.starts_with("sub.s64")
                    || opcode.starts_with("sub.b64")
                    || opcode.starts_with("mad.lo.u64")
                    || opcode.starts_with("mad.lo.s64")
                    || opcode.starts_with("mad.wide.");
                for dst_r in extract_registers(ops[0]) {
                    if !src_arith.is_empty() {
                        changed |= arith_taint
                            .entry(dst_r)
                            .or_default()
                            .bitor_assign(src_arith);
                    }
                    if is_copy_64 && !src_raw.is_empty() {
                        changed |= raw_taint.entry(dst_r).or_default().bitor_assign(src_raw);
                    }
                    if is_ptr_arith_64 && !src_ptr.is_empty() {
                        changed |= ptr_taint.entry(dst_r).or_default().bitor_assign(src_ptr);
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
                CudaParamKind::Aggregate
            } else if decl.has_explicit_ptr || (decl.size_bytes == 8 && param_is_ptr[i]) {
                CudaParamKind::Pointer {
                    writable: param_writable[i],
                }
            } else if decl.size_bytes == 8 && !param_loaded[i] {
                CudaParamKind::Unused8Byte
            } else {
                CudaParamKind::Scalar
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
\t.reg .b32 %r<2>;
\t.reg .b64 %rd<10>;

\tld.param.u64 %rd1, [fwe_probe_param_0];
\tld.param.u64 %rd2, [fwe_probe_param_1];
\tld.param.u64 %rd3, [fwe_probe_param_2];
\tld.param.u64 %rd4, [fwe_probe_param_3];
\tld.param.u32 %r1, [fwe_probe_param_4];
\tcvta.to.global.u64 %rd5, %rd1;
\tcvta.to.global.u64 %rd6, %rd2;
\tshl.b64 %rd7, %rd3, 2;
\tadd.s64 %rd8, %rd5, %rd7;
\tld.global.nc.f32 %f1, [%rd8];
\tcvt.rn.f32.u64 %f2, %rd4;
\tadd.f32 %f3, %f1, %f2;
\tadd.s64 %rd9, %rd6, %rd7;
\tst.global.f32 [%rd9], %f3;
\tret;
}
\0";
        let kernels = parse_ptx_kernels(ptx)?;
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

        // Valid launch: read-only registered pointer for `ro`, writable pointer for `rw`, 64-bit
        // scalars for `idx` and `addend`, 32-bit scalar for `n`, and `NullDevPtr` for unused slot.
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

        // Writable `DevicePtr` is also valid for a read-only input pointer parameter.
        assert!(
            pack_cuda_kernel_args(
                &[
                    KernelArg::DevPtr(rw_ptr),
                    KernelArg::DevPtr(rw_ptr),
                    KernelArg::U64(0),
                    KernelArg::U64(0),
                    KernelArg::U32(1),
                    KernelArg::U64(0),
                ],
                &specs,
            )
            .is_ok()
        );

        // Passing a read-only registered `DevicePtr` to writable `param_1` MUST fail.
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

        // Passing `KernelArg::U64(raw_addr)` to either pointer parameter (`param_0` or `param_1`)
        // MUST fail so safe `Launch::launch` cannot bypass `validate_live_device_range`.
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
                    KernelArg::U64(rw_ptr.raw()),
                    KernelArg::U64(0),
                    KernelArg::U64(0),
                    KernelArg::U32(1),
                    KernelArg::NullDevPtr,
                ],
                &specs,
            )
            .is_err()
        );

        // Passing `KernelArg::DevPtr` to a scalar `u64` parameter (`param_2`) MUST fail.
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
    fn generic_ptx_without_cvta_explicit_ptr_atomics_and_aggregates_classify_soundly()
    -> Result<(), BackendError> {
        let ptx = b"\
.version 8.5
.target sm_86
.address_size 64

/* Generic-address store without `cvta.to.global`, atomic write, NVVM-20 `.ptr` without `.const`
   on both read-only and read-write pointers, and by-value aggregate. */
.entry hand_ptx(
\t.param .u64 p_raw_write,
\t.param .u64 p_atomic,
\t.param .u64 .ptr .align 1 p_nvvm20_unused_ro,
\t.param .u64 .ptr .align 1 p_nvvm20_rw,
\t.param .align 8 .b8 byval_pair[8]
)
{
\t.reg .b64 %rd<5>;
\t.reg .u32 %r<3>;
\tld.param.u64 %rd1, [p_raw_write];
\tld.param.u64 %rd2, [p_atomic];
\tld.param.u64 %rd3, [p_nvvm20_rw];
\tcvta.to.global.u64 %rd4, %rd3;
\tst.global.u32 [%rd1], 1;
\tatom.global.add.u32 %r1, [%rd2], 1;
\tred.global.add.u32 [%rd4], 1;
\tret;
}
";
        let kernels = parse_ptx_kernels(ptx)?;
        let kinds = kernels
            .get("hand_ptx")
            .ok_or(BackendError::InvalidCapability("missing hand_ptx"))?;
        assert_eq!(
            kinds.as_slice(),
            &[
                CudaParamKind::Pointer { writable: true },
                CudaParamKind::Pointer { writable: true },
                CudaParamKind::Pointer { writable: false },
                CudaParamKind::Pointer { writable: true },
                CudaParamKind::Aggregate,
            ]
        );

        // By-value struct parameter (`Aggregate`) rejects scalar `U64`.
        let agg_spec = [CudaParamSpec::new(0, 8, CudaParamKind::Aggregate)?];
        assert!(pack_cuda_kernel_args(&[KernelArg::U64(0)], &agg_spec).is_err());
        Ok(())
    }
}
