//! Streaming offline packer from GGUF v3 into hardware-native aligned weight bundles.

use std::collections::HashMap;
use std::fmt;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use fwe_core::config::{LayerIndex, ModelConfig};
use fwe_core::tensor::{MatrixShape, RowRange, TensorError, TensorRole, WeightFormat};

use crate::bundle::{BundleError, NativeBundleManifest, PackedTensorSlice};
use crate::gguf::{GgmlType, GgufError, GgufFile};

/// Streaming copy buffer size (4 MiB) so multi-gigabyte tensors pack with bounded RAM.
const STREAM_CHUNK_BYTES: usize = 4 * 1024 * 1024;

/// Default per-device binary blob filename for a `WeightFormat`.
#[must_use]
pub const fn default_blob_filename(format: WeightFormat) -> &'static str {
    match format {
        WeightFormat::CpuTiledIq4Xs => "cpu_weights.bin",
        WeightFormat::GpuWarpIq4Xs => "gpu_weights.bin",
        WeightFormat::FpgaBurstIq4Xs => "fpga_iq4xs_weights.bin",
        WeightFormat::FpgaCptcTrellis => "fpga_cptc_weights.bin",
    }
}

/// Packing instruction for one contiguous row slice of a GGUF tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackDirective {
    pub gguf_tensor_name: String,
    pub slice_name: String,
    pub layer: Option<LayerIndex>,
    pub role: TensorRole,
    pub rows: RowRange,
    pub target_format: WeightFormat,
}

struct BlobWriter {
    writer: BufWriter<File>,
    cursor: u64,
}

impl BlobWriter {
    fn create(path: &Path) -> Result<Self, PackError> {
        let file = File::create(path).map_err(PackError::Io)?;
        Ok(Self {
            writer: BufWriter::new(file),
            cursor: 0,
        })
    }

    fn align_to(&mut self, align: u64) -> Result<u64, PackError> {
        let rem = self.cursor % align;
        if rem != 0 {
            let pad = (align - rem) as usize;
            const ZEROS: [u8; 4096] = [0u8; 4096];
            let mut left = pad;
            while left > 0 {
                let n = left.min(ZEROS.len());
                self.writer.write_all(&ZEROS[..n]).map_err(PackError::Io)?;
                left -= n;
            }
            self.cursor = self
                .cursor
                .checked_add(pad as u64)
                .ok_or(PackError::SizeOverflow)?;
        }
        Ok(self.cursor)
    }

    fn write_bytes(&mut self, bytes: &[u8]) -> Result<(), PackError> {
        self.writer.write_all(bytes).map_err(PackError::Io)?;
        self.cursor = self
            .cursor
            .checked_add(bytes.len() as u64)
            .ok_or(PackError::SizeOverflow)?;
        Ok(())
    }

    fn finish(mut self) -> Result<(), PackError> {
        self.writer.flush().map_err(PackError::Io)?;
        self.writer
            .into_inner()
            .map_err(|e| PackError::Io(e.into_error()))?
            .sync_all()
            .map_err(PackError::Io)
    }
}

/// Streams IQ4_XS tensor row slices from `gguf` into aligned per-device blobs under `output_dir`
/// and writes a validated `manifest.json`.
pub fn pack_iq4_xs_bundle(
    gguf: &mut GgufFile,
    model_id: impl Into<String>,
    model_config: ModelConfig,
    directives: &[PackDirective],
    output_dir: &Path,
) -> Result<NativeBundleManifest, PackError> {
    if directives.is_empty() {
        return Err(PackError::EmptyPackPlan);
    }

    // Pre-validate every directive against GGUF metadata before creating or writing files.
    let mut validated = Vec::with_capacity(directives.len());
    for dir in directives {
        match dir.target_format {
            WeightFormat::CpuTiledIq4Xs
            | WeightFormat::GpuWarpIq4Xs
            | WeightFormat::FpgaBurstIq4Xs => {}
            WeightFormat::FpgaCptcTrellis => {
                return Err(PackError::UnsupportedPackTarget {
                    tensor: dir.gguf_tensor_name.clone(),
                    target: dir.target_format,
                });
            }
        }
        let info = gguf
            .tensor(&dir.gguf_tensor_name)
            .ok_or_else(|| GgufError::MissingTensor(dir.gguf_tensor_name.clone()))?;
        if info.ggml_type() != GgmlType::Iq4Xs {
            return Err(PackError::UnsupportedSourceType {
                tensor: dir.gguf_tensor_name.clone(),
                actual: info.ggml_type(),
            });
        }
        if info.dims().len() != 2 {
            return Err(PackError::NotMatrixTensor {
                tensor: dir.gguf_tensor_name.clone(),
                rank: info.dims().len(),
            });
        }
        let cols = usize::try_from(info.dims()[0]).map_err(|_| PackError::SizeOverflow)?;
        let rows_total = usize::try_from(info.dims()[1]).map_err(|_| PackError::SizeOverflow)?;
        let shape = MatrixShape::new(rows_total, cols)?;
        if dir.rows.end() > rows_total {
            return Err(PackError::RowSliceExceedsTensor {
                tensor: dir.gguf_tensor_name.clone(),
                row_end: dir.rows.end(),
                tensor_rows: rows_total,
            });
        }
        let row_bytes = dir.target_format.row_bytes(cols)? as u64;
        let src_offset = (dir.rows.start() as u64)
            .checked_mul(row_bytes)
            .ok_or(PackError::SizeOverflow)?;
        let byte_len = (dir.rows.len() as u64)
            .checked_mul(row_bytes)
            .ok_or(PackError::SizeOverflow)?;
        validated.push((dir, shape, src_offset, byte_len));
    }

    fs::create_dir_all(output_dir).map_err(PackError::Io)?;

    let mut writers: HashMap<&'static str, BlobWriter> = HashMap::new();
    let mut slices = Vec::with_capacity(validated.len());
    let mut chunk_buf = vec![0u8; STREAM_CHUNK_BYTES];

    for (dir, shape, src_offset, byte_len) in validated {
        let blob_name = default_blob_filename(dir.target_format);
        if !writers.contains_key(blob_name) {
            let blob_path = output_dir.join(blob_name);
            writers.insert(blob_name, BlobWriter::create(&blob_path)?);
        }
        let writer = writers
            .get_mut(blob_name)
            .ok_or(PackError::InternalWriterMissing)?;
        let align = dir.target_format.required_alignment() as u64;
        let dst_offset = writer.align_to(align)?;

        let mut remaining = byte_len;
        let mut cursor = src_offset;
        while remaining > 0 {
            let n = (remaining as usize).min(chunk_buf.len());
            gguf.read_tensor_slice(&dir.gguf_tensor_name, cursor, &mut chunk_buf[..n])?;
            writer.write_bytes(&chunk_buf[..n])?;
            cursor = cursor
                .checked_add(n as u64)
                .ok_or(PackError::SizeOverflow)?;
            remaining -= n as u64;
        }

        slices.push(PackedTensorSlice::new(
            dir.slice_name.clone(),
            dir.layer,
            dir.role,
            dir.target_format,
            shape,
            dir.rows,
            PathBuf::from(blob_name),
            dst_offset,
            byte_len,
        )?);
    }

    for (_, writer) in writers {
        writer.finish()?;
    }

    let manifest = NativeBundleManifest::new(model_id, model_config, slices)?;
    manifest.write_json(&output_dir.join("manifest.json"))?;
    Ok(manifest)
}

/// Errors encountered during offline bundle packing.
#[derive(Debug)]
pub enum PackError {
    EmptyPackPlan,
    UnsupportedSourceType {
        tensor: String,
        actual: GgmlType,
    },
    UnsupportedPackTarget {
        tensor: String,
        target: WeightFormat,
    },
    NotMatrixTensor {
        tensor: String,
        rank: usize,
    },
    RowSliceExceedsTensor {
        tensor: String,
        row_end: usize,
        tensor_rows: usize,
    },
    SizeOverflow,
    InternalWriterMissing,
    Gguf(GgufError),
    Bundle(BundleError),
    Tensor(TensorError),
    Io(std::io::Error),
}

impl From<GgufError> for PackError {
    fn from(value: GgufError) -> Self {
        Self::Gguf(value)
    }
}

impl From<BundleError> for PackError {
    fn from(value: BundleError) -> Self {
        Self::Bundle(value)
    }
}

impl From<TensorError> for PackError {
    fn from(value: TensorError) -> Self {
        Self::Tensor(value)
    }
}

impl fmt::Display for PackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyPackPlan => write!(f, "pack plan contains no directives"),
            Self::UnsupportedSourceType { tensor, actual } => write!(
                f,
                "tensor `{tensor}` has GGML type {actual:?}; IQ4_XS packer requires Iq4Xs"
            ),
            Self::UnsupportedPackTarget { tensor, target } => write!(
                f,
                "tensor `{tensor}` target format {target:?} requires dedicated trellis encoder"
            ),
            Self::NotMatrixTensor { tensor, rank } => {
                write!(f, "tensor `{tensor}` has rank {rank}, expected 2D matrix")
            }
            Self::RowSliceExceedsTensor {
                tensor,
                row_end,
                tensor_rows,
            } => write!(
                f,
                "row slice end {row_end} exceeds tensor `{tensor}` row count {tensor_rows}"
            ),
            Self::SizeOverflow => write!(f, "pack byte size arithmetic overflow"),
            Self::InternalWriterMissing => write!(f, "internal blob writer lookup failed"),
            Self::Gguf(err) => write!(f, "GGUF error: {err}"),
            Self::Bundle(err) => write!(f, "bundle error: {err}"),
            Self::Tensor(err) => write!(f, "tensor error: {err}"),
            Self::Io(err) => write!(f, "I/O error: {err}"),
        }
    }
}

impl std::error::Error for PackError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::test_helpers::{SyntheticKv, SyntheticTensor, write_synthetic_gguf};
    use fwe_core::quant::{IQ4_XS_BLOCK_BYTES, Iq4XsBlock};

    #[test]
    fn packs_iq4_xs_gguf_into_aligned_cpu_and_fpga_slices_bit_exact()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let gguf_path = dir.path().join("model.gguf");
        let bundle_dir = dir.path().join("bundle");

        // 8 rows x 256 cols IQ4_XS tensor (8 * 136 bytes)
        let mut expected_blocks = Vec::with_capacity(8);
        let mut payload = Vec::with_capacity(8 * IQ4_XS_BLOCK_BYTES);
        for row in 0..8usize {
            let mut qs = [0u8; 128];
            for (i, b) in qs.iter_mut().enumerate() {
                *b = (((row * 7 + i * 3) & 0x0f) as u8) | ((((row * 5 + i + 1) & 0x0f) as u8) << 4);
            }
            let blk = Iq4XsBlock::from_parts(0x3c00, 0xaaaa, [0x11, 0x22, 0x33, 0x44], qs);
            payload.extend_from_slice(&blk.to_le_bytes());
            expected_blocks.push(blk);
        }

        let kvs = [
            SyntheticKv::Str("general.architecture", "qwen35"),
            SyntheticKv::U32("qwen35.block_count", 5),
            SyntheticKv::U32("qwen35.nextn_predict_layers", 1),
            SyntheticKv::U32("qwen35.embedding_length", 256),
            SyntheticKv::U32("qwen35.feed_forward_length", 8),
            SyntheticKv::U32("qwen35.context_length", 2048),
            SyntheticKv::U32("qwen35.attention.head_count", 4),
            SyntheticKv::U32("qwen35.attention.head_count_kv", 2),
            SyntheticKv::U32("qwen35.attention.key_length", 64),
            SyntheticKv::F32("qwen35.attention.layer_norm_rms_epsilon", 1e-6),
            SyntheticKv::F32("qwen35.rope.freq_base", 10_000_000.0),
            SyntheticKv::U32("qwen35.rope.dimension_count", 16),
            SyntheticKv::U32Array("qwen35.rope.dimension_sections", &[3, 3, 2, 0]),
            SyntheticKv::U32("qwen35.ssm.conv_kernel", 4),
            SyntheticKv::U32("qwen35.ssm.state_size", 32),
            SyntheticKv::U32("qwen35.ssm.group_count", 2),
            SyntheticKv::U32("qwen35.ssm.time_step_rank", 4),
            SyntheticKv::U32("qwen35.full_attention_interval", 4),
            SyntheticKv::U32("tokenizer.ggml.eos_token_id", 1),
        ];
        let emb_payload = vec![0u8; 256 * 16 * 4];
        let tensors = [
            SyntheticTensor {
                name: "token_embd.weight",
                dims: &[256, 16],
                ggml_type: 0,
                payload: &emb_payload,
            },
            SyntheticTensor {
                name: "blk.0.ffn_gate.weight",
                dims: &[256, 8],
                ggml_type: 23,
                payload: &payload,
            },
        ];
        write_synthetic_gguf(&gguf_path, &kvs, &tensors)?;

        let mut gguf = GgufFile::open(&gguf_path)?;
        let cfg = gguf.extract_qwen35_config()?;
        let layer0 = cfg.layer_index(0)?;

        let directives = vec![
            PackDirective {
                gguf_tensor_name: "blk.0.ffn_gate.weight".to_owned(),
                slice_name: "blk.0.ffn_gate.fpga".to_owned(),
                layer: Some(layer0),
                role: TensorRole::FfnGate,
                rows: RowRange::new(0, 2, 8)?,
                target_format: WeightFormat::FpgaBurstIq4Xs,
            },
            PackDirective {
                gguf_tensor_name: "blk.0.ffn_gate.weight".to_owned(),
                slice_name: "blk.0.ffn_gate.cpu".to_owned(),
                layer: Some(layer0),
                role: TensorRole::FfnGate,
                rows: RowRange::new(2, 8, 8)?,
                target_format: WeightFormat::CpuTiledIq4Xs,
            },
        ];

        let manifest = pack_iq4_xs_bundle(&mut gguf, "MiniQwen", cfg, &directives, &bundle_dir)?;
        let reloaded = NativeBundleManifest::read_json(&bundle_dir.join("manifest.json"))?;
        assert_eq!(reloaded, manifest);
        assert_eq!(reloaded.slices().len(), 2);

        let fpga_blocks = reloaded.slices()[0].read_iq4_xs_blocks(&bundle_dir)?;
        let cpu_blocks = reloaded.slices()[1].read_iq4_xs_blocks(&bundle_dir)?;
        assert_eq!(fpga_blocks.as_slice(), &expected_blocks[0..2]);
        assert_eq!(cpu_blocks.as_slice(), &expected_blocks[2..8]);
        Ok(())
    }
}
