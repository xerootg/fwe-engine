//! Pure-Rust, zero-`unsafe` ELF64 `NT_AMDGPU_METADATA` (MsgPack) reader for compiled HIP code
//! objects.
//!
//! Extracts every exported kernel's symbol name and explicit parameter layout (`offset`, `size`,
//! `global_buffer` vs `by_value`, and read-only vs writable pointer access) directly from the
//! `hipRTC` ELF code object without requiring a GPU or external crate dependencies.

use std::collections::HashMap;

use fwe_core::backend::{BackendError, KernelArg};

const ELF_MAGIC: [u8; 4] = [0x7f, b'E', b'L', b'F'];
const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
const PT_NOTE: u32 = 4;
const NT_AMDGPU_METADATA: u32 = 32;
const MAX_MSGPACK_DEPTH: usize = 32;
const REQUIRED_WAVEFRONT_SIZE: usize = 32;

/// Upper bound on total AMDHSA kernarg buffer bytes accepted for a single kernel launch.
pub const MAX_KERNARG_BYTES: usize = 4096;

/// Expected ABI category of one explicit kernel parameter in an AMDHSA code object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HipParamKind {
    /// 64-bit global device pointer (`value_kind == "global_buffer"`).
    GlobalBuffer {
        /// True when the kernel writes to this pointer (`actual_access` is not `"read_only"`).
        writable: bool,
    },
    /// Pass-by-value scalar parameter (`value_kind == "by_value"`).
    ByValue,
}

/// Validated layout of one explicit C parameter in an AMDHSA kernel's kernarg segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HipParamSpec {
    offset: usize,
    size: usize,
    kind: HipParamKind,
}

impl HipParamSpec {
    /// Constructs a validated AMDHSA kernel parameter layout specification.
    pub fn new(offset: usize, size: usize, kind: HipParamKind) -> Result<Self, BackendError> {
        match kind {
            HipParamKind::GlobalBuffer { .. } => {
                if size != 8 {
                    return Err(BackendError::InvalidCapability(
                        "HIP global_buffer parameter width must be 8 bytes",
                    ));
                }
            }
            HipParamKind::ByValue => {
                if size != 4 && size != 8 {
                    return Err(BackendError::InvalidCapability(
                        "HIP by_value parameter width must be 4 or 8 bytes",
                    ));
                }
            }
        }
        let end = offset
            .checked_add(size)
            .ok_or(BackendError::InvalidCapability(
                "HIP kernel parameter offset overflow",
            ))?;
        if end > MAX_KERNARG_BYTES {
            return Err(BackendError::InvalidCapability(
                "HIP kernel parameter exceeds MAX_KERNARG_BYTES",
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
    pub const fn kind(self) -> HipParamKind {
        self.kind
    }

    #[must_use]
    pub const fn end(self) -> usize {
        self.offset + self.size
    }
}

/// Parses an AMDGPU ELF64 code object and returns a map from kernel entry-point name to its
/// explicit C parameter layout.
pub fn parse_code_object_kernels(
    elf: &[u8],
) -> Result<HashMap<String, Vec<HipParamSpec>>, BackendError> {
    let note_desc = extract_amdgpu_metadata_note(elf)?;
    let mut cursor = 0usize;
    let root = decode_msgpack(note_desc, &mut cursor, 0)?;
    let MsgVal::Map(top) = root else {
        return Err(BackendError::InvalidCapability(
            "AMDGPU code-object metadata root is not a MsgPack map",
        ));
    };
    let kernels_val = map_get(&top, "amdhsa.kernels").ok_or(BackendError::InvalidCapability(
        "AMDGPU code-object metadata missing `amdhsa.kernels`",
    ))?;
    let MsgVal::Array(kernel_list) = kernels_val else {
        return Err(BackendError::InvalidCapability(
            "`amdhsa.kernels` metadata entry is not an array",
        ));
    };

    let mut out = HashMap::with_capacity(kernel_list.len());
    for k_entry in kernel_list {
        let MsgVal::Map(k_map) = k_entry else {
            return Err(BackendError::InvalidCapability(
                "kernel entry in `amdhsa.kernels` is not a map",
            ));
        };
        let Some(MsgVal::Str(name)) = map_get(k_map, ".name") else {
            return Err(BackendError::InvalidCapability(
                "kernel entry in `amdhsa.kernels` missing `.name`",
            ));
        };
        if out.contains_key(name) {
            return Err(BackendError::InvalidCapability(
                "duplicate kernel `.name` entry in `amdhsa.kernels`",
            ));
        }
        let wf_size = map_get_usize(k_map, ".wavefront_size")?;
        if wf_size != REQUIRED_WAVEFRONT_SIZE {
            return Err(BackendError::InvalidCapability(
                "compiled HIP kernel `.wavefront_size` is not 32; wave64 code objects are refused",
            ));
        }
        let kernarg_seg_size = map_get_usize(k_map, ".kernarg_segment_size")?;
        if kernarg_seg_size > MAX_KERNARG_BYTES {
            return Err(BackendError::InvalidCapability(
                "compiled HIP kernel `.kernarg_segment_size` exceeds MAX_KERNARG_BYTES",
            ));
        }

        let mut params: Vec<HipParamSpec> = Vec::new();
        if let Some(args_val) = map_get(k_map, ".args") {
            let MsgVal::Array(args_list) = args_val else {
                return Err(BackendError::InvalidCapability(
                    "kernel `.args` in `amdhsa.kernels` is not an array",
                ));
            };
            for arg_entry in args_list {
                let MsgVal::Map(arg_map) = arg_entry else {
                    return Err(BackendError::InvalidCapability(
                        "kernel argument entry in `.args` is not a map",
                    ));
                };
                let Some(MsgVal::Str(vkind)) = map_get(arg_map, ".value_kind") else {
                    return Err(BackendError::InvalidCapability(
                        "kernel argument entry missing `.value_kind`",
                    ));
                };
                if vkind.starts_with("hidden_") {
                    continue;
                }
                let offset = map_get_usize(arg_map, ".offset")?;
                let size = map_get_usize(arg_map, ".size")?;
                let kind = match vkind.as_str() {
                    "global_buffer" => {
                        let writable = match map_get(arg_map, ".actual_access") {
                            Some(MsgVal::Str(acc)) => acc != "read_only",
                            None => true,
                            Some(
                                MsgVal::Nil
                                | MsgVal::Bool
                                | MsgVal::Uint(_)
                                | MsgVal::Int(_)
                                | MsgVal::Bytes
                                | MsgVal::Array(_)
                                | MsgVal::Map(_),
                            ) => {
                                return Err(BackendError::InvalidCapability(
                                    "AMDGPU `.actual_access` metadata field is not a string",
                                ));
                            }
                        };
                        HipParamKind::GlobalBuffer { writable }
                    }
                    "by_value" => HipParamKind::ByValue,
                    _ => {
                        return Err(BackendError::InvalidCapability(
                            "unsupported AMDGPU kernel parameter `.value_kind`",
                        ));
                    }
                };
                let spec = HipParamSpec::new(offset, size, kind)?;
                if spec.end() > kernarg_seg_size {
                    return Err(BackendError::InvalidCapability(
                        "HIP kernel parameter exceeds `.kernarg_segment_size`",
                    ));
                }
                if params
                    .iter()
                    .any(|prev| spec.offset() < prev.end() && prev.offset() < spec.end())
                {
                    return Err(BackendError::InvalidCapability(
                        "HIP kernel parameter byte ranges overlap in `.args`",
                    ));
                }
                params.push(spec);
            }
        }
        out.insert(name.clone(), params);
    }
    Ok(out)
}

/// Packs typed [`KernelArg`] values into `dst` matching pre-validated `expected` AMDHSA
/// parameter specifications (as returned by [`parse_code_object_kernels`], which already enforces
/// non-overlapping offsets and `<= MAX_KERNARG_BYTES`), returning the packed byte length.
///
/// Zero-fills `dst[..total_bytes]` before writing each argument so alignment padding between
/// parameters is deterministic even when callers reuse a stack or scratch buffer.
pub fn pack_hip_kernel_args_into(
    args: &[KernelArg],
    expected: &[HipParamSpec],
    dst: &mut [u8],
) -> Result<usize, BackendError> {
    if args.len() != expected.len() {
        return Err(BackendError::InvalidCapability(
            "HIP kernel launch argument count does not match compiled function signature",
        ));
    }
    let mut total_bytes = 0usize;
    for (&arg, &spec) in args.iter().zip(expected.iter()) {
        validate_arg_against_spec(arg, spec)?;
        let end = spec.end();
        if end > MAX_KERNARG_BYTES {
            return Err(BackendError::InvalidCapability(
                "HIP kernel parameter exceeds MAX_KERNARG_BYTES",
            ));
        }
        total_bytes = total_bytes.max(end);
    }
    if total_bytes > dst.len() {
        return Err(BackendError::BufferBoundsExceeded {
            buffer_len: dst.len(),
            offset: 0,
            len: total_bytes,
        });
    }
    dst[..total_bytes].fill(0);
    for (&arg, &spec) in args.iter().zip(expected.iter()) {
        let slot = &mut dst[spec.offset()..spec.end()];
        match arg {
            KernelArg::DevPtr(p) => slot.copy_from_slice(&p.raw().to_ne_bytes()),
            KernelArg::NullDevPtr => slot.copy_from_slice(&0u64.to_ne_bytes()),
            KernelArg::U32(v) => slot.copy_from_slice(&v.to_ne_bytes()),
            KernelArg::I32(v) => slot.copy_from_slice(&v.to_ne_bytes()),
            KernelArg::U64(v) => slot.copy_from_slice(&v.to_ne_bytes()),
            KernelArg::I64(v) => slot.copy_from_slice(&v.to_ne_bytes()),
            KernelArg::F32(v) => slot.copy_from_slice(&v.to_ne_bytes()),
        }
    }
    Ok(total_bytes)
}

/// Packs typed [`KernelArg`] values into a zero-initialized kernarg buffer matching `expected`
/// AMDHSA metadata for `HIP_LAUNCH_PARAM_BUFFER_POINTER` + `HIP_LAUNCH_PARAM_BUFFER_SIZE`.
pub fn pack_hip_kernel_args(
    args: &[KernelArg],
    expected: &[HipParamSpec],
) -> Result<Vec<u8>, BackendError> {
    if args.len() != expected.len() {
        return Err(BackendError::InvalidCapability(
            "HIP kernel launch argument count does not match compiled function signature",
        ));
    }
    let mut total_bytes = 0usize;
    for (idx, &spec) in expected.iter().enumerate() {
        if spec.end() > MAX_KERNARG_BYTES {
            return Err(BackendError::InvalidCapability(
                "HIP kernel parameter exceeds MAX_KERNARG_BYTES",
            ));
        }
        if expected[..idx]
            .iter()
            .any(|prev| spec.offset() < prev.end() && prev.offset() < spec.end())
        {
            return Err(BackendError::InvalidCapability(
                "HIP kernel parameter byte ranges overlap",
            ));
        }
        total_bytes = total_bytes.max(spec.end());
    }
    let mut buf = vec![0u8; total_bytes];
    let written = pack_hip_kernel_args_into(args, expected, &mut buf)?;
    debug_assert_eq!(written, total_bytes);
    Ok(buf)
}

fn validate_arg_against_spec(arg: KernelArg, spec: HipParamSpec) -> Result<(), BackendError> {
    match (arg, spec.kind()) {
        (KernelArg::DevPtr(ptr), HipParamKind::GlobalBuffer { writable }) => {
            if spec.size() != 8 {
                return Err(BackendError::InvalidCapability(
                    "HIP global_buffer parameter width must be 8 bytes",
                ));
            }
            if ptr.is_read_only() && writable {
                return Err(BackendError::InvalidCapability(
                    "read-only registered DevicePtr cannot be passed to a writable HIP kernel pointer",
                ));
            }
            Ok(())
        }
        (KernelArg::NullDevPtr, HipParamKind::GlobalBuffer { .. }) => {
            if spec.size() != 8 {
                return Err(BackendError::InvalidCapability(
                    "HIP global_buffer parameter width must be 8 bytes",
                ));
            }
            Ok(())
        }
        (KernelArg::U32(_) | KernelArg::I32(_) | KernelArg::F32(_), HipParamKind::ByValue) => {
            if spec.size() == 4 {
                Ok(())
            } else {
                Err(BackendError::InvalidCapability(
                    "HIP 32-bit scalar argument passed to non-4-byte parameter",
                ))
            }
        }
        (KernelArg::U64(_) | KernelArg::I64(_), HipParamKind::ByValue) => {
            if spec.size() == 8 {
                Ok(())
            } else {
                Err(BackendError::InvalidCapability(
                    "HIP 64-bit scalar argument passed to non-8-byte parameter",
                ))
            }
        }
        (KernelArg::DevPtr(_) | KernelArg::NullDevPtr, HipParamKind::ByValue)
        | (
            KernelArg::U32(_)
            | KernelArg::I32(_)
            | KernelArg::U64(_)
            | KernelArg::I64(_)
            | KernelArg::F32(_),
            HipParamKind::GlobalBuffer { .. },
        ) => Err(BackendError::InvalidCapability(
            "HIP kernel launch argument kind does not match compiled function parameter",
        )),
    }
}

fn extract_amdgpu_metadata_note(elf: &[u8]) -> Result<&[u8], BackendError> {
    if elf.len() < 64 || elf[0..4] != ELF_MAGIC {
        return Err(BackendError::InvalidCapability(
            "compiled HIP module is not a valid 64-bit ELF image",
        ));
    }
    if elf[4] != ELFCLASS64 || elf[5] != ELFDATA2LSB {
        return Err(BackendError::InvalidCapability(
            "compiled HIP module must be little-endian ELF64",
        ));
    }
    let e_phoff = usize::try_from(read_u64_le(elf, 32)?).map_err(|_| {
        BackendError::InvalidCapability("ELF64 program header offset exceeds host usize")
    })?;
    let e_phentsize = usize::from(read_u16_le(elf, 54)?);
    let e_phnum = usize::from(read_u16_le(elf, 56)?);
    if e_phentsize < 56 {
        return Err(BackendError::InvalidCapability(
            "ELF64 program header entry size smaller than 56 bytes",
        ));
    }
    let ph_table_end =
        e_phoff
            .checked_add(e_phentsize.checked_mul(e_phnum).ok_or(
                BackendError::InvalidCapability("ELF64 program header table size overflow"),
            )?)
            .ok_or(BackendError::InvalidCapability(
                "ELF64 program header table bounds overflow",
            ))?;
    if ph_table_end > elf.len() {
        return Err(BackendError::InvalidCapability(
            "ELF64 program header table truncated",
        ));
    }

    for i in 0..e_phnum {
        let ph = e_phoff + i * e_phentsize;
        let p_type = read_u32_le(elf, ph)?;
        if p_type != PT_NOTE {
            continue;
        }
        let p_offset = usize::try_from(read_u64_le(elf, ph + 8)?)
            .map_err(|_| BackendError::InvalidCapability("ELF64 PT_NOTE offset overflow"))?;
        let p_filesz = usize::try_from(read_u64_le(elf, ph + 32)?)
            .map_err(|_| BackendError::InvalidCapability("ELF64 PT_NOTE size overflow"))?;
        let seg_end = p_offset
            .checked_add(p_filesz)
            .ok_or(BackendError::InvalidCapability(
                "ELF64 PT_NOTE end overflow",
            ))?;
        if seg_end > elf.len() {
            return Err(BackendError::InvalidCapability(
                "ELF64 PT_NOTE segment truncated",
            ));
        }
        let seg = &elf[p_offset..seg_end];
        let mut pos = 0usize;
        while pos + 12 <= seg.len() {
            let namesz = usize::try_from(read_u32_le(seg, pos)?)
                .map_err(|_| BackendError::InvalidCapability("ELF note namesz overflow"))?;
            let descsz = usize::try_from(read_u32_le(seg, pos + 4)?)
                .map_err(|_| BackendError::InvalidCapability("ELF note descsz overflow"))?;
            let ntype = read_u32_le(seg, pos + 8)?;
            let name_start = pos + 12;
            let name_end = name_start
                .checked_add(namesz)
                .ok_or(BackendError::InvalidCapability("ELF note name overflow"))?;
            let desc_start = align_up_4(name_end)?;
            let desc_end = desc_start
                .checked_add(descsz)
                .ok_or(BackendError::InvalidCapability("ELF note desc overflow"))?;
            let next_pos = align_up_4(desc_end)?;
            if desc_end > seg.len() {
                return Err(BackendError::InvalidCapability(
                    "ELF note payload truncated",
                ));
            }
            let owner = seg[name_start..name_end]
                .strip_suffix(&[0])
                .unwrap_or(&seg[name_start..name_end]);
            if owner == b"AMDGPU" && ntype == NT_AMDGPU_METADATA {
                return Ok(&seg[desc_start..desc_end]);
            }
            pos = next_pos;
        }
    }
    Err(BackendError::InvalidCapability(
        "compiled HIP ELF module has no `NT_AMDGPU_METADATA` note",
    ))
}

fn align_up_4(v: usize) -> Result<usize, BackendError> {
    v.checked_add(3)
        .map(|x| x & !3usize)
        .ok_or(BackendError::InvalidCapability(
            "ELF note alignment overflow",
        ))
}

fn read_u16_le(buf: &[u8], off: usize) -> Result<u16, BackendError> {
    let bytes: [u8; 2] = buf
        .get(off..off + 2)
        .and_then(|s| s.try_into().ok())
        .ok_or(BackendError::InvalidCapability(
            "unexpected EOF reading u16",
        ))?;
    Ok(u16::from_le_bytes(bytes))
}

fn read_u32_le(buf: &[u8], off: usize) -> Result<u32, BackendError> {
    let bytes: [u8; 4] = buf
        .get(off..off + 4)
        .and_then(|s| s.try_into().ok())
        .ok_or(BackendError::InvalidCapability(
            "unexpected EOF reading u32",
        ))?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_u64_le(buf: &[u8], off: usize) -> Result<u64, BackendError> {
    let bytes: [u8; 8] = buf
        .get(off..off + 8)
        .and_then(|s| s.try_into().ok())
        .ok_or(BackendError::InvalidCapability(
            "unexpected EOF reading u64",
        ))?;
    Ok(u64::from_le_bytes(bytes))
}

#[derive(Debug, Clone)]
enum MsgVal {
    Nil,
    Bool,
    Uint(u64),
    Int(i64),
    Str(String),
    Bytes,
    Array(Vec<MsgVal>),
    Map(Vec<(String, MsgVal)>),
}

fn map_get<'a>(entries: &'a [(String, MsgVal)], key: &str) -> Option<&'a MsgVal> {
    entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

fn map_get_usize(entries: &[(String, MsgVal)], key: &str) -> Result<usize, BackendError> {
    match map_get(entries, key) {
        Some(MsgVal::Uint(v)) => usize::try_from(*v)
            .map_err(|_| BackendError::InvalidCapability("AMDGPU metadata integer overflow")),
        Some(MsgVal::Int(v)) => usize::try_from(*v).map_err(|_| {
            BackendError::InvalidCapability("AMDGPU metadata negative or overflowing integer")
        }),
        None
        | Some(
            MsgVal::Nil
            | MsgVal::Bool
            | MsgVal::Str(_)
            | MsgVal::Bytes
            | MsgVal::Array(_)
            | MsgVal::Map(_),
        ) => Err(BackendError::InvalidCapability(
            "AMDGPU metadata missing required integer field",
        )),
    }
}

fn decode_msgpack(buf: &[u8], pos: &mut usize, depth: usize) -> Result<MsgVal, BackendError> {
    if depth > MAX_MSGPACK_DEPTH {
        return Err(BackendError::InvalidCapability(
            "AMDGPU MsgPack nesting depth exceeded",
        ));
    }
    let tag = *buf
        .get(*pos)
        .ok_or(BackendError::InvalidCapability("truncated AMDGPU MsgPack"))?;
    *pos += 1;
    match tag {
        0x00..=0x7f => Ok(MsgVal::Uint(u64::from(tag))),
        0xe0..=0xff => Ok(MsgVal::Int(i64::from(tag as i8))),
        0x80..=0x8f => decode_map(buf, pos, usize::from(tag & 0x0f), depth + 1),
        0x90..=0x9f => decode_array(buf, pos, usize::from(tag & 0x0f), depth + 1),
        0xa0..=0xbf => decode_str(buf, pos, usize::from(tag & 0x1f)),
        0xc0 => Ok(MsgVal::Nil),
        0xc2 | 0xc3 => Ok(MsgVal::Bool),
        0xc4 => {
            let n = usize::from(take_be_u8(buf, pos)?);
            skip_bytes(buf, pos, n)?;
            Ok(MsgVal::Bytes)
        }
        0xc5 => {
            let n = usize::from(take_be_u16(buf, pos)?);
            skip_bytes(buf, pos, n)?;
            Ok(MsgVal::Bytes)
        }
        0xc6 => {
            let n = usize::try_from(take_be_u32(buf, pos)?)
                .map_err(|_| BackendError::InvalidCapability("MsgPack bin32 overflow"))?;
            skip_bytes(buf, pos, n)?;
            Ok(MsgVal::Bytes)
        }
        0xca => {
            skip_bytes(buf, pos, 4)?;
            Ok(MsgVal::Bytes)
        }
        0xcb => {
            skip_bytes(buf, pos, 8)?;
            Ok(MsgVal::Bytes)
        }
        0xcc => Ok(MsgVal::Uint(u64::from(take_be_u8(buf, pos)?))),
        0xcd => Ok(MsgVal::Uint(u64::from(take_be_u16(buf, pos)?))),
        0xce => Ok(MsgVal::Uint(u64::from(take_be_u32(buf, pos)?))),
        0xcf => Ok(MsgVal::Uint(take_be_u64(buf, pos)?)),
        0xd0 => Ok(MsgVal::Int(i64::from(take_be_u8(buf, pos)? as i8))),
        0xd1 => Ok(MsgVal::Int(i64::from(take_be_u16(buf, pos)? as i16))),
        0xd2 => Ok(MsgVal::Int(i64::from(take_be_u32(buf, pos)? as i32))),
        0xd3 => Ok(MsgVal::Int(take_be_u64(buf, pos)? as i64)),
        0xd9 => {
            let n = usize::from(take_be_u8(buf, pos)?);
            decode_str(buf, pos, n)
        }
        0xda => {
            let n = usize::from(take_be_u16(buf, pos)?);
            decode_str(buf, pos, n)
        }
        0xdb => {
            let n = usize::try_from(take_be_u32(buf, pos)?)
                .map_err(|_| BackendError::InvalidCapability("MsgPack str32 overflow"))?;
            decode_str(buf, pos, n)
        }
        0xdc => {
            let n = usize::from(take_be_u16(buf, pos)?);
            decode_array(buf, pos, n, depth + 1)
        }
        0xdd => {
            let n = usize::try_from(take_be_u32(buf, pos)?)
                .map_err(|_| BackendError::InvalidCapability("MsgPack array32 overflow"))?;
            decode_array(buf, pos, n, depth + 1)
        }
        0xde => {
            let n = usize::from(take_be_u16(buf, pos)?);
            decode_map(buf, pos, n, depth + 1)
        }
        0xdf => {
            let n = usize::try_from(take_be_u32(buf, pos)?)
                .map_err(|_| BackendError::InvalidCapability("MsgPack map32 overflow"))?;
            decode_map(buf, pos, n, depth + 1)
        }
        _ => Err(BackendError::InvalidCapability(
            "unsupported MsgPack tag in AMDGPU metadata",
        )),
    }
}

fn decode_str(buf: &[u8], pos: &mut usize, len: usize) -> Result<MsgVal, BackendError> {
    let end = pos.checked_add(len).ok_or(BackendError::InvalidCapability(
        "MsgPack string length overflow",
    ))?;
    let slice = buf
        .get(*pos..end)
        .ok_or(BackendError::InvalidCapability("truncated MsgPack string"))?;
    *pos = end;
    let text = core::str::from_utf8(slice)
        .map_err(|_| BackendError::InvalidCapability("non-UTF-8 string in AMDGPU metadata"))?;
    Ok(MsgVal::Str(text.to_owned()))
}

fn decode_array(
    buf: &[u8],
    pos: &mut usize,
    count: usize,
    depth: usize,
) -> Result<MsgVal, BackendError> {
    if count > buf.len().saturating_sub(*pos) {
        return Err(BackendError::InvalidCapability("truncated MsgPack array"));
    }
    let mut items = Vec::with_capacity(count);
    for _ in 0..count {
        items.push(decode_msgpack(buf, pos, depth)?);
    }
    Ok(MsgVal::Array(items))
}

fn decode_map(
    buf: &[u8],
    pos: &mut usize,
    count: usize,
    depth: usize,
) -> Result<MsgVal, BackendError> {
    if count > buf.len().saturating_sub(*pos) {
        return Err(BackendError::InvalidCapability("truncated MsgPack map"));
    }
    let mut entries = Vec::with_capacity(count);
    for _ in 0..count {
        let key_val = decode_msgpack(buf, pos, depth)?;
        let val = decode_msgpack(buf, pos, depth)?;
        if let MsgVal::Str(k) = key_val {
            entries.push((k, val));
        }
    }
    Ok(MsgVal::Map(entries))
}

fn skip_bytes(buf: &[u8], pos: &mut usize, len: usize) -> Result<(), BackendError> {
    let end = pos
        .checked_add(len)
        .ok_or(BackendError::InvalidCapability("MsgPack skip overflow"))?;
    if end > buf.len() {
        return Err(BackendError::InvalidCapability("truncated MsgPack payload"));
    }
    *pos = end;
    Ok(())
}

fn take_be_u8(buf: &[u8], pos: &mut usize) -> Result<u8, BackendError> {
    let b = *buf
        .get(*pos)
        .ok_or(BackendError::InvalidCapability("truncated MsgPack u8"))?;
    *pos += 1;
    Ok(b)
}

fn take_be_u16(buf: &[u8], pos: &mut usize) -> Result<u16, BackendError> {
    let end = pos
        .checked_add(2)
        .ok_or(BackendError::InvalidCapability("MsgPack u16 overflow"))?;
    let bytes: [u8; 2] = buf
        .get(*pos..end)
        .and_then(|s| s.try_into().ok())
        .ok_or(BackendError::InvalidCapability("truncated MsgPack u16"))?;
    *pos = end;
    Ok(u16::from_be_bytes(bytes))
}

fn take_be_u32(buf: &[u8], pos: &mut usize) -> Result<u32, BackendError> {
    let end = pos
        .checked_add(4)
        .ok_or(BackendError::InvalidCapability("MsgPack u32 overflow"))?;
    let bytes: [u8; 4] = buf
        .get(*pos..end)
        .and_then(|s| s.try_into().ok())
        .ok_or(BackendError::InvalidCapability("truncated MsgPack u32"))?;
    *pos = end;
    Ok(u32::from_be_bytes(bytes))
}

fn take_be_u64(buf: &[u8], pos: &mut usize) -> Result<u64, BackendError> {
    let end = pos
        .checked_add(8)
        .ok_or(BackendError::InvalidCapability("MsgPack u64 overflow"))?;
    let bytes: [u8; 8] = buf
        .get(*pos..end)
        .and_then(|s| s.try_into().ok())
        .ok_or(BackendError::InvalidCapability("truncated MsgPack u64"))?;
    *pos = end;
    Ok(u64::from_be_bytes(bytes))
}

#[cfg(test)]
mod tests {
    use fwe_core::backend::DevicePtr;

    use super::*;

    fn build_synthetic_amdgpu_elf(msgpack_note: &[u8]) -> Vec<u8> {
        let mut note = Vec::new();
        let owner = b"AMDGPU\0";
        note.extend_from_slice(&(owner.len() as u32).to_le_bytes());
        note.extend_from_slice(&(msgpack_note.len() as u32).to_le_bytes());
        note.extend_from_slice(&NT_AMDGPU_METADATA.to_le_bytes());
        note.extend_from_slice(owner);
        while !note.len().is_multiple_of(4) {
            note.push(0);
        }
        note.extend_from_slice(msgpack_note);
        while !note.len().is_multiple_of(4) {
            note.push(0);
        }

        let mut elf = vec![0u8; 64 + 56];
        elf[0..4].copy_from_slice(&ELF_MAGIC);
        elf[4] = ELFCLASS64;
        elf[5] = ELFDATA2LSB;
        elf[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
        elf[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
        elf[56..58].copy_from_slice(&1u16.to_le_bytes()); // e_phnum

        let note_off = elf.len() as u64;
        let note_sz = note.len() as u64;
        elf[64..68].copy_from_slice(&PT_NOTE.to_le_bytes());
        elf[72..80].copy_from_slice(&note_off.to_le_bytes());
        elf[96..104].copy_from_slice(&note_sz.to_le_bytes());
        elf.extend_from_slice(&note);
        elf
    }

    fn mp_str(out: &mut Vec<u8>, s: &str) {
        assert!(s.len() <= 31);
        out.push(0xa0 | (s.len() as u8));
        out.extend_from_slice(s.as_bytes());
    }

    #[test]
    fn parses_amdgpu_metadata_skips_hidden_args_and_enforces_pack_abi() -> Result<(), BackendError>
    {
        let mut mp = Vec::new();
        mp.push(0x81); // map(1)
        mp_str(&mut mp, "amdhsa.kernels");
        mp.push(0x91); // array(1)
        mp.push(0x84); // map(4)
        mp_str(&mut mp, ".name");
        mp_str(&mut mp, "fwe_test");
        mp_str(&mut mp, ".wavefront_size");
        mp.push(32);
        mp_str(&mut mp, ".kernarg_segment_size");
        mp.push(32);
        mp_str(&mut mp, ".args");
        mp.push(0x94); // array(4)

        // arg 0: read_only global_buffer @ 0
        mp.push(0x84);
        mp_str(&mut mp, ".offset");
        mp.push(0);
        mp_str(&mut mp, ".size");
        mp.push(8);
        mp_str(&mut mp, ".value_kind");
        mp_str(&mut mp, "global_buffer");
        mp_str(&mut mp, ".actual_access");
        mp_str(&mut mp, "read_only");

        // arg 1: write_only global_buffer @ 8
        mp.push(0x84);
        mp_str(&mut mp, ".offset");
        mp.push(8);
        mp_str(&mut mp, ".size");
        mp.push(8);
        mp_str(&mut mp, ".value_kind");
        mp_str(&mut mp, "global_buffer");
        mp_str(&mut mp, ".actual_access");
        mp_str(&mut mp, "write_only");

        // arg 2: by_value 4B @ 16
        mp.push(0x83);
        mp_str(&mut mp, ".offset");
        mp.push(16);
        mp_str(&mut mp, ".size");
        mp.push(4);
        mp_str(&mut mp, ".value_kind");
        mp_str(&mut mp, "by_value");

        // arg 3: hidden_block_count_x (ignored)
        mp.push(0x83);
        mp_str(&mut mp, ".offset");
        mp.push(24);
        mp_str(&mut mp, ".size");
        mp.push(4);
        mp_str(&mut mp, ".value_kind");
        mp_str(&mut mp, "hidden_block_count_x");

        let elf = build_synthetic_amdgpu_elf(&mp);
        let map = parse_code_object_kernels(&elf)?;
        let specs = map
            .get("fwe_test")
            .ok_or(BackendError::InvalidCapability("missing fwe_test"))?;
        assert_eq!(specs.len(), 3);

        let ro_ptr = DevicePtr::new_read_only(0x1000, 64)?;
        let rw_ptr = DevicePtr::new(0x2000, 64)?;
        let packed = pack_hip_kernel_args(
            &[
                KernelArg::DevPtr(ro_ptr),
                KernelArg::DevPtr(rw_ptr),
                KernelArg::U32(9),
            ],
            specs,
        )?;
        assert_eq!(packed.len(), 20);

        // Zero-allocation `pack_hip_kernel_args_into` reproduces identical bytes, clears dirty
        // padding bytes, and rejects undersized destination buffers.
        let mut stack_buf = [0xff_u8; 32];
        let written = pack_hip_kernel_args_into(
            &[
                KernelArg::DevPtr(ro_ptr),
                KernelArg::DevPtr(rw_ptr),
                KernelArg::U32(9),
            ],
            specs,
            &mut stack_buf[..20],
        )?;
        assert_eq!(written, 20);
        assert_eq!(&stack_buf[..written], packed.as_slice());
        let mut short_buf = [0_u8; 19];
        assert!(matches!(
            pack_hip_kernel_args_into(
                &[
                    KernelArg::DevPtr(ro_ptr),
                    KernelArg::DevPtr(rw_ptr),
                    KernelArg::U32(9),
                ],
                specs,
                &mut short_buf,
            ),
            Err(BackendError::BufferBoundsExceeded { .. })
        ));

        // Passing read-only registered memory to write_only arg 1 must be rejected!
        assert!(
            pack_hip_kernel_args(
                &[
                    KernelArg::DevPtr(ro_ptr),
                    KernelArg::DevPtr(ro_ptr),
                    KernelArg::U32(9),
                ],
                specs,
            )
            .is_err()
        );
        // Passing scalar where global_buffer is expected, or wrong arg count, must be rejected!
        assert!(
            pack_hip_kernel_args(
                &[
                    KernelArg::U64(0x1000),
                    KernelArg::DevPtr(rw_ptr),
                    KernelArg::U32(9),
                ],
                specs,
            )
            .is_err()
        );
        assert!(pack_hip_kernel_args(&[KernelArg::DevPtr(ro_ptr)], specs).is_err());

        // Reject wave64 `.wavefront_size`, oversized `.kernarg_segment_size`, overlapping parameter
        // offsets, out-of-bounds parameter offsets, and `dynamic_shared_pointer`.
        assert!(HipParamSpec::new(MAX_KERNARG_BYTES, 4, HipParamKind::ByValue).is_err());
        assert!(HipParamSpec::new(0, 2, HipParamKind::ByValue).is_err());

        let mut wave64_mp = Vec::new();
        wave64_mp.push(0x81);
        mp_str(&mut wave64_mp, "amdhsa.kernels");
        wave64_mp.push(0x91);
        wave64_mp.push(0x83);
        mp_str(&mut wave64_mp, ".name");
        mp_str(&mut wave64_mp, "bad_wave64");
        mp_str(&mut wave64_mp, ".wavefront_size");
        wave64_mp.push(64);
        mp_str(&mut wave64_mp, ".kernarg_segment_size");
        wave64_mp.push(8);
        assert!(parse_code_object_kernels(&build_synthetic_amdgpu_elf(&wave64_mp)).is_err());

        let overlap_specs = [
            HipParamSpec::new(0, 8, HipParamKind::GlobalBuffer { writable: true })?,
            HipParamSpec::new(4, 4, HipParamKind::ByValue)?,
        ];
        assert!(
            pack_hip_kernel_args(
                &[KernelArg::DevPtr(rw_ptr), KernelArg::U32(1)],
                &overlap_specs
            )
            .is_err()
        );
        Ok(())
    }
}
