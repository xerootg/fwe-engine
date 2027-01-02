//! GGUF v3 writer: the one place in the workspace that serialises a GGUF file.
//!
//! Tensors are laid out in the order given, each at the next multiple of
//! [`GGUF_DEFAULT_ALIGNMENT`] from the start of the data section, which is itself aligned.
//! Every payload is checked against [`GgmlType::tensor_byte_len`] before anything is written,
//! so a writer never produces a file the reader in [`crate::gguf`] would reject for size.

use std::collections::HashSet;
use std::io::Write;
use std::path::Path;

use crate::gguf::{GGUF_DEFAULT_ALIGNMENT, GGUF_MAGIC, GGUF_VERSION, GgmlType, GgufError};

/// One metadata key with its value. The variants name the GGUF value type that is written.
#[derive(Debug, Clone, Copy)]
pub enum GgufKv<'a> {
    U32(&'a str, u32),
    I32(&'a str, i32),
    F32(&'a str, f32),
    Bool(&'a str, bool),
    Str(&'a str, &'a str),
    U32Array(&'a str, &'a [u32]),
    I32Array(&'a str, &'a [i32]),
    U64Array(&'a str, &'a [u64]),
    F32Array(&'a str, &'a [f32]),
    BoolArray(&'a str, &'a [bool]),
    StrArray(&'a str, &'a [&'a str]),
}

impl GgufKv<'_> {
    fn key(&self) -> &str {
        match *self {
            Self::U32(k, _)
            | Self::I32(k, _)
            | Self::F32(k, _)
            | Self::Bool(k, _)
            | Self::Str(k, _)
            | Self::U32Array(k, _)
            | Self::I32Array(k, _)
            | Self::U64Array(k, _)
            | Self::F32Array(k, _)
            | Self::BoolArray(k, _)
            | Self::StrArray(k, _) => k,
        }
    }
}

/// One tensor: GGML dimensions (`ne0` innermost), type and encoded bytes.
#[derive(Debug, Clone, Copy)]
pub struct GgufTensorData<'a> {
    pub name: &'a str,
    pub dims: &'a [u64],
    pub ggml_type: GgmlType,
    pub payload: &'a [u8],
}

const VT_U32: u32 = 4;
const VT_I32: u32 = 5;
const VT_F32: u32 = 6;
const VT_BOOL: u32 = 7;
const VT_STRING: u32 = 8;
const VT_ARRAY: u32 = 9;
const VT_U64: u32 = 10;

/// One tensor directory declaration without payload bytes.
struct GgufTensorSpec<'a> {
    name: &'a str,
    dims: &'a [u64],
    ggml_type: GgmlType,
}

/// Encodes a validated GGUF v3 header (metadata + aligned tensor directory + padding up to the
/// data section), returning `(header_bytes, rel_offsets, total_data_bytes)`.
fn encode_gguf_header(
    kvs: &[GgufKv<'_>],
    tensors: &[GgufTensorSpec<'_>],
) -> Result<(Vec<u8>, Vec<u64>, u64), GgufError> {
    let mut keys = HashSet::with_capacity(kvs.len());
    for kv in kvs {
        // The data section is always aligned to GGUF_DEFAULT_ALIGNMENT; a reader would honour a
        // different `general.alignment` and misplace every tensor.
        if kv.key() == "general.alignment" {
            return Err(GgufError::InvalidMetadataValue("general.alignment"));
        }
        if !keys.insert(kv.key()) {
            return Err(GgufError::DuplicateMetadataKey(kv.key().to_owned()));
        }
    }
    let mut names = HashSet::with_capacity(tensors.len());
    let mut rel_offsets = Vec::with_capacity(tensors.len());
    let mut cursor = 0u64;
    for t in tensors {
        if !names.insert(t.name) {
            return Err(GgufError::DuplicateTensorName(t.name.to_owned()));
        }
        let expected = t.ggml_type.tensor_byte_len(t.dims)?;
        let aligned = align(cursor)?;
        rel_offsets.push(aligned);
        cursor = aligned
            .checked_add(expected)
            .ok_or(GgufError::SizeOverflow)?;
    }

    let mut head = Vec::new();
    head.extend_from_slice(&GGUF_MAGIC);
    head.extend_from_slice(&GGUF_VERSION.to_le_bytes());
    head.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    head.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for kv in kvs {
        put_kv(&mut head, kv);
    }
    for (t, &rel) in tensors.iter().zip(&rel_offsets) {
        put_str(&mut head, t.name);
        head.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for &d in t.dims {
            head.extend_from_slice(&d.to_le_bytes());
        }
        head.extend_from_slice(&t.ggml_type.raw().to_le_bytes());
        head.extend_from_slice(&rel.to_le_bytes());
    }
    let data_start = align(head.len() as u64)?;
    head.resize(
        usize::try_from(data_start).map_err(|_| GgufError::SizeOverflow)?,
        0,
    );
    Ok((head, rel_offsets, cursor))
}

/// Serialises a complete GGUF v3 file into `out`.
pub fn write_gguf(
    out: &mut impl Write,
    kvs: &[GgufKv<'_>],
    tensors: &[GgufTensorData<'_>],
) -> Result<(), GgufError> {
    let mut specs = Vec::with_capacity(tensors.len());
    for t in tensors {
        let expected = t.ggml_type.tensor_byte_len(t.dims)?;
        if expected != t.payload.len() as u64 {
            return Err(GgufError::TensorPayloadLen {
                tensor: t.name.to_owned(),
                expected,
                actual: t.payload.len() as u64,
            });
        }
        specs.push(GgufTensorSpec {
            name: t.name,
            dims: t.dims,
            ggml_type: t.ggml_type,
        });
    }
    let (head, rel_offsets, _) = encode_gguf_header(kvs, &specs)?;
    out.write_all(&head).map_err(GgufError::Io)?;

    let mut written = 0u64;
    for (t, &rel) in tensors.iter().zip(&rel_offsets) {
        let pad = usize::try_from(rel - written).map_err(|_| GgufError::SizeOverflow)?;
        out.write_all(&vec![0u8; pad]).map_err(GgufError::Io)?;
        out.write_all(t.payload).map_err(GgufError::Io)?;
        written = rel + t.payload.len() as u64;
    }
    Ok(())
}

/// Writes a sparse GGUF v3 file at `path` whose header and logical length match `tensors`
/// without materialising tensor payload bytes on disk (test helper for payload-budget guards).
#[cfg(test)]
pub(crate) fn write_sparse_gguf_file(
    path: &Path,
    kvs: &[GgufKv<'_>],
    tensors: &[(&str, &[u64], GgmlType)],
) -> Result<(), GgufError> {
    let specs: Vec<GgufTensorSpec<'_>> = tensors
        .iter()
        .map(|&(name, dims, ggml_type)| GgufTensorSpec {
            name,
            dims,
            ggml_type,
        })
        .collect();
    let (head, _, data_bytes) = encode_gguf_header(kvs, &specs)?;
    let total_len = (head.len() as u64)
        .checked_add(data_bytes)
        .ok_or(GgufError::SizeOverflow)?;
    let mut file = std::fs::File::create(path).map_err(GgufError::Io)?;
    file.write_all(&head).map_err(GgufError::Io)?;
    file.set_len(total_len).map_err(GgufError::Io)?;
    Ok(())
}

/// Writes a complete GGUF v3 file at `path` and syncs it to disk.
pub fn write_gguf_file(
    path: &Path,
    kvs: &[GgufKv<'_>],
    tensors: &[GgufTensorData<'_>],
) -> Result<(), GgufError> {
    let mut file = std::io::BufWriter::new(std::fs::File::create(path).map_err(GgufError::Io)?);
    write_gguf(&mut file, kvs, tensors)?;
    let file = file
        .into_inner()
        .map_err(|e| GgufError::Io(e.into_error()))?;
    file.sync_all().map_err(GgufError::Io)?;
    Ok(())
}

fn align(offset: u64) -> Result<u64, GgufError> {
    offset
        .checked_next_multiple_of(GGUF_DEFAULT_ALIGNMENT)
        .ok_or(GgufError::SizeOverflow)
}

fn put_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn put_array_head(buf: &mut Vec<u8>, elem_type: u32, len: usize) {
    buf.extend_from_slice(&VT_ARRAY.to_le_bytes());
    buf.extend_from_slice(&elem_type.to_le_bytes());
    buf.extend_from_slice(&(len as u64).to_le_bytes());
}

fn put_kv(buf: &mut Vec<u8>, kv: &GgufKv<'_>) {
    put_str(buf, kv.key());
    match *kv {
        GgufKv::U32(_, v) => {
            buf.extend_from_slice(&VT_U32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        }
        GgufKv::I32(_, v) => {
            buf.extend_from_slice(&VT_I32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        }
        GgufKv::F32(_, v) => {
            buf.extend_from_slice(&VT_F32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        }
        GgufKv::Bool(_, v) => {
            buf.extend_from_slice(&VT_BOOL.to_le_bytes());
            buf.push(u8::from(v));
        }
        GgufKv::Str(_, v) => {
            buf.extend_from_slice(&VT_STRING.to_le_bytes());
            put_str(buf, v);
        }
        GgufKv::U32Array(_, vals) => {
            put_array_head(buf, VT_U32, vals.len());
            vals.iter()
                .for_each(|v| buf.extend_from_slice(&v.to_le_bytes()));
        }
        GgufKv::I32Array(_, vals) => {
            put_array_head(buf, VT_I32, vals.len());
            vals.iter()
                .for_each(|v| buf.extend_from_slice(&v.to_le_bytes()));
        }
        GgufKv::U64Array(_, vals) => {
            put_array_head(buf, VT_U64, vals.len());
            vals.iter()
                .for_each(|v| buf.extend_from_slice(&v.to_le_bytes()));
        }
        GgufKv::F32Array(_, vals) => {
            put_array_head(buf, VT_F32, vals.len());
            vals.iter()
                .for_each(|v| buf.extend_from_slice(&v.to_le_bytes()));
        }
        GgufKv::BoolArray(_, vals) => {
            put_array_head(buf, VT_BOOL, vals.len());
            buf.extend(vals.iter().map(|&v| u8::from(v)));
        }
        GgufKv::StrArray(_, vals) => {
            put_array_head(buf, VT_STRING, vals.len());
            vals.iter().for_each(|v| put_str(buf, v));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{GgufFile, GgufValue};

    #[test]
    fn written_file_reads_back_with_every_value_kind() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("w.gguf");
        let q8 = vec![7u8; 2 * 34];
        let f32s: Vec<u8> = [1.0f32, -2.0, 3.5]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        write_gguf_file(
            &path,
            &[
                GgufKv::Str("general.architecture", "test"),
                GgufKv::U32("a.u32", 7),
                GgufKv::I32("a.i32", -7),
                GgufKv::F32("a.f32", 0.5),
                GgufKv::Bool("a.bool", true),
                GgufKv::U32Array("a.u32s", &[1, 2, 3]),
                GgufKv::I32Array("a.i32s", &[-1, 2]),
                GgufKv::U64Array("a.u64s", &[9]),
                GgufKv::F32Array("a.f32s", &[0.25]),
                GgufKv::BoolArray("a.bools", &[true, false]),
                GgufKv::StrArray("a.strs", &["x", "yz"]),
            ],
            &[
                GgufTensorData {
                    name: "f",
                    dims: &[3],
                    ggml_type: GgmlType::F32,
                    payload: &f32s,
                },
                GgufTensorData {
                    name: "q",
                    dims: &[32, 2],
                    ggml_type: GgmlType::Q8_0,
                    payload: &q8,
                },
            ],
        )?;
        let mut file = GgufFile::open(&path)?;
        let md = file.metadata();
        assert_eq!(md.get("a.u32"), Some(&GgufValue::U32(7)));
        assert_eq!(md.get("a.i32"), Some(&GgufValue::I32(-7)));
        assert_eq!(md.get("a.f32"), Some(&GgufValue::F32(0.5)));
        assert_eq!(md.get("a.bool"), Some(&GgufValue::Bool(true)));
        assert_eq!(
            md.get("a.u32s"),
            Some(&GgufValue::Array(vec![
                GgufValue::U32(1),
                GgufValue::U32(2),
                GgufValue::U32(3)
            ]))
        );
        assert_eq!(
            md.get("a.i32s"),
            Some(&GgufValue::Array(vec![
                GgufValue::I32(-1),
                GgufValue::I32(2)
            ]))
        );
        assert_eq!(
            md.get("a.u64s"),
            Some(&GgufValue::Array(vec![GgufValue::U64(9)]))
        );
        assert_eq!(
            md.get("a.f32s"),
            Some(&GgufValue::Array(vec![GgufValue::F32(0.25)]))
        );
        assert_eq!(
            md.get("a.bools"),
            Some(&GgufValue::Array(vec![
                GgufValue::Bool(true),
                GgufValue::Bool(false)
            ]))
        );
        assert_eq!(
            md.get("a.strs"),
            Some(&GgufValue::Array(vec![
                GgufValue::String("x".into()),
                GgufValue::String("yz".into())
            ]))
        );
        assert_eq!(file.read_tensor_f32("f", &[3])?, vec![1.0, -2.0, 3.5]);
        assert_eq!(file.read_tensor_bytes("q", 1024)?, q8);
        Ok(())
    }

    #[test]
    fn rejects_wrong_payload_size_duplicates_and_a_foreign_alignment() {
        let short = [0u8; 33];
        let err = write_gguf(
            &mut Vec::new(),
            &[],
            &[GgufTensorData {
                name: "q",
                dims: &[32],
                ggml_type: GgmlType::Q8_0,
                payload: &short,
            }],
        );
        assert!(matches!(err, Err(GgufError::TensorPayloadLen { .. })));
        let err = write_gguf(
            &mut Vec::new(),
            &[GgufKv::U32("k", 1), GgufKv::U32("k", 2)],
            &[],
        );
        assert!(matches!(err, Err(GgufError::DuplicateMetadataKey(_))));
        let err = write_gguf(
            &mut Vec::new(),
            &[GgufKv::U32("general.alignment", 64)],
            &[],
        );
        assert!(matches!(
            err,
            Err(GgufError::InvalidMetadataValue("general.alignment"))
        ));
    }
}
