//! Hardware-native IQ4_XS burst repacking and Q8_K activation blob encoding for FPGA engines.
//!
//! Layout contract:
//! - Weights are interleaved in 4-row groups (`FPGA_ROWS_PER_GROUP = 4`) so each super-block
//!   column streams 4 x 136 = 544 bytes = 17 contiguous 256-bit AXI DDR4 beats.
//! - Q8_K activations strip host `bsums` and pack all 256-byte signed `qs` vectors contiguously,
//!   followed by the `f32` super-block scales zero-padded to a 32-byte AXI beat boundary.

use core::fmt;

use fwe_core::quant::{IQ4_XS_BLOCK_BYTES, Iq4XsBlock, Q8KBlock, QK_K, QuantError};

/// Number of matrix rows interleaved into one FPGA DDR4 burst group.
pub const FPGA_ROWS_PER_GROUP: usize = 4;

/// Maximum IQ4_XS / Q8_K super-blocks per row supported by the current FPGA URAM activation slot.
pub const FPGA_MAX_SUPER_BLOCKS: usize = 128;

/// AXI data bus beat width in bytes (256-bit bus).
pub const FPGA_AXI_BEAT_BYTES: usize = 32;

/// Bytes per 4-row interleaved super-block group (`4 * 136 = 544 = 17 * 32`).
pub const FPGA_GROUP_SUPER_BLOCK_BYTES: usize = FPGA_ROWS_PER_GROUP * IQ4_XS_BLOCK_BYTES;

/// Maximum encoded activation blob size in bytes for `FPGA_MAX_SUPER_BLOCKS`.
pub const FPGA_ACT_BLOB_MAX_BYTES: usize =
    ((8 * FPGA_MAX_SUPER_BLOCKS) + FPGA_MAX_SUPER_BLOCKS.div_ceil(8)) * FPGA_AXI_BEAT_BYTES;

/// Errors returned while repacking FPGA weights or packing activation blobs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FormatError {
    ZeroRows,
    RowCountNotGroupAligned { rows: usize },
    InvalidSuperBlockCount { nb: usize },
    InputBlockCountMismatch { expected: usize, actual: usize },
    InputByteLengthMismatch { expected: usize, actual: usize },
    OutputBufferTooSmall { required: usize, actual: usize },
    SizeOverflow,
    Quant(QuantError),
}

impl From<QuantError> for FormatError {
    fn from(value: QuantError) -> Self {
        Self::Quant(value)
    }
}

impl fmt::Display for FormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroRows => write!(f, "FPGA weight slice must contain at least 4 rows"),
            Self::RowCountNotGroupAligned { rows } => write!(
                f,
                "FPGA weight row count {rows} is not a multiple of {FPGA_ROWS_PER_GROUP}"
            ),
            Self::InvalidSuperBlockCount { nb } => write!(
                f,
                "super-block count {nb} out of supported range 1..={FPGA_MAX_SUPER_BLOCKS}"
            ),
            Self::InputBlockCountMismatch { expected, actual } => write!(
                f,
                "input block count mismatch: expected {expected}, got {actual}"
            ),
            Self::InputByteLengthMismatch { expected, actual } => write!(
                f,
                "input byte length mismatch: expected {expected}, got {actual}"
            ),
            Self::OutputBufferTooSmall { required, actual } => write!(
                f,
                "output buffer too small: need at least {required} bytes, got {actual}"
            ),
            Self::SizeOverflow => write!(f, "byte length arithmetic overflow"),
            Self::Quant(err) => write!(f, "quantization decode error: {err}"),
        }
    }
}

impl std::error::Error for FormatError {}

/// Computes the exact repacked byte length for `n_rows x nb` IQ4_XS super-blocks.
pub fn burst_weight_byte_len(nb: usize, n_rows: usize) -> Result<usize, FormatError> {
    if n_rows == 0 {
        return Err(FormatError::ZeroRows);
    }
    if !n_rows.is_multiple_of(FPGA_ROWS_PER_GROUP) {
        return Err(FormatError::RowCountNotGroupAligned { rows: n_rows });
    }
    if nb == 0 || nb > FPGA_MAX_SUPER_BLOCKS {
        return Err(FormatError::InvalidSuperBlockCount { nb });
    }
    n_rows
        .checked_mul(nb)
        .and_then(|blocks| blocks.checked_mul(IQ4_XS_BLOCK_BYTES))
        .ok_or(FormatError::SizeOverflow)
}

/// Computes the exact 32-byte-aligned activation blob length in bytes for `nb` Q8_K super-blocks.
pub fn activation_blob_len(nb: usize) -> Result<usize, FormatError> {
    if nb == 0 || nb > FPGA_MAX_SUPER_BLOCKS {
        return Err(FormatError::InvalidSuperBlockCount { nb });
    }
    // 256 qs bytes per super-block (= 8 beats) plus 4-byte f32 scales rounded up to 32-byte beats.
    let beats = (8 * nb) + nb.div_ceil(8);
    Ok(beats * FPGA_AXI_BEAT_BYTES)
}

/// Repacks row-major `Iq4XsBlock` weights into the FPGA's 4-row interleaved DDR4 burst layout.
///
/// Order: `for grp in 0..(n_rows / 4) { for j in 0..nb { for r in 0..4 { block[grp*4+r, j] } } }`.
/// Returns the exact number of bytes written to `out`.
pub fn repack_iq4_xs_burst_4row(
    rows: &[Iq4XsBlock],
    nb: usize,
    n_rows: usize,
    out: &mut [u8],
) -> Result<usize, FormatError> {
    let total_bytes = burst_weight_byte_len(nb, n_rows)?;
    let expected_blocks = n_rows.checked_mul(nb).ok_or(FormatError::SizeOverflow)?;
    if rows.len() != expected_blocks {
        return Err(FormatError::InputBlockCountMismatch {
            expected: expected_blocks,
            actual: rows.len(),
        });
    }
    if out.len() < total_bytes {
        return Err(FormatError::OutputBufferTooSmall {
            required: total_bytes,
            actual: out.len(),
        });
    }

    let groups = n_rows / FPGA_ROWS_PER_GROUP;
    let mut cursor = 0usize;
    for grp in 0..groups {
        let row_base = grp * FPGA_ROWS_PER_GROUP;
        for j in 0..nb {
            for r in 0..FPGA_ROWS_PER_GROUP {
                let block = rows[(row_base + r) * nb + j];
                out[cursor..cursor + IQ4_XS_BLOCK_BYTES].copy_from_slice(&block.to_le_bytes());
                cursor += IQ4_XS_BLOCK_BYTES;
            }
        }
    }
    Ok(total_bytes)
}

/// Unpacks 4-row interleaved FPGA DDR4 burst bytes back into row-major `Iq4XsBlock`s.
pub fn unpack_iq4_xs_burst_4row(
    burst: &[u8],
    nb: usize,
    n_rows: usize,
) -> Result<Vec<Iq4XsBlock>, FormatError> {
    let expected_bytes = burst_weight_byte_len(nb, n_rows)?;
    if burst.len() != expected_bytes {
        return Err(FormatError::InputByteLengthMismatch {
            expected: expected_bytes,
            actual: burst.len(),
        });
    }
    let expected_blocks = n_rows.checked_mul(nb).ok_or(FormatError::SizeOverflow)?;
    let zero_block = Iq4XsBlock::from_parts(0, 0, [0; 4], [0; 128]);
    let mut rows = vec![zero_block; expected_blocks];

    let groups = n_rows / FPGA_ROWS_PER_GROUP;
    let mut cursor = 0usize;
    for grp in 0..groups {
        let row_base = grp * FPGA_ROWS_PER_GROUP;
        for j in 0..nb {
            for r in 0..FPGA_ROWS_PER_GROUP {
                let block = Iq4XsBlock::from_le_bytes(&burst[cursor..cursor + IQ4_XS_BLOCK_BYTES])?;
                rows[(row_base + r) * nb + j] = block;
                cursor += IQ4_XS_BLOCK_BYTES;
            }
        }
    }
    Ok(rows)
}

/// Packs a single column of `Q8KBlock` activations into the FPGA DDR4/URAM activation blob format.
///
/// Layout:
/// - `[0 .. 256 * nb)`: signed `i8` quantized activations (`qs`) for super-blocks `0..nb`
/// - `[256 * nb .. 256 * nb + 4 * nb)`: little-endian `f32` super-block scales (`d`)
/// - `[256 * nb + 4 * nb .. blob_len)`: zero padding to a 32-byte AXI beat boundary
///
/// Returns the exact number of bytes written to `out`.
pub fn pack_q8_k_activation_blob(
    act_blocks: &[Q8KBlock],
    out: &mut [u8],
) -> Result<usize, FormatError> {
    let nb = act_blocks.len();
    let total_bytes = activation_blob_len(nb)?;
    if out.len() < total_bytes {
        return Err(FormatError::OutputBufferTooSmall {
            required: total_bytes,
            actual: out.len(),
        });
    }

    let qs_section_bytes = QK_K * nb;
    out[qs_section_bytes..total_bytes].fill(0);

    for (j, block) in act_blocks.iter().enumerate() {
        let qs_dst = &mut out[j * QK_K..(j + 1) * QK_K];
        for (dst_byte, &q_signed) in qs_dst.iter_mut().zip(block.qs().iter()) {
            *dst_byte = q_signed as u8;
        }
        let scale_off = qs_section_bytes + (4 * j);
        out[scale_off..scale_off + 4].copy_from_slice(&block.d().to_le_bytes());
    }
    Ok(total_bytes)
}

/// Packs a K-column activation region: `act_blocks` holds `K` columns of `nb` blocks each, and
/// column `c`'s blob (`pack_q8_k_activation_blob`) lands at byte `c * activation_blob_len(nb)`.
///
/// Returns the region length in bytes (`K * activation_blob_len(nb)`).
pub fn pack_q8_k_activation_region(
    act_blocks: &[Q8KBlock],
    nb: usize,
    out: &mut [u8],
) -> Result<usize, FormatError> {
    let blob_len = activation_blob_len(nb)?;
    if act_blocks.is_empty() || !act_blocks.len().is_multiple_of(nb) {
        return Err(FormatError::InputBlockCountMismatch {
            expected: nb,
            actual: act_blocks.len(),
        });
    }
    let columns = act_blocks.len() / nb;
    let region_len = blob_len
        .checked_mul(columns)
        .ok_or(FormatError::SizeOverflow)?;
    if out.len() < region_len {
        return Err(FormatError::OutputBufferTooSmall {
            required: region_len,
            actual: out.len(),
        });
    }
    for (column, blob) in act_blocks
        .chunks_exact(nb)
        .zip(out[..region_len].chunks_exact_mut(blob_len))
    {
        pack_q8_k_activation_blob(column, blob)?;
    }
    Ok(region_len)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn activation_region_places_column_blobs_back_to_back() -> Result<(), Box<dyn std::error::Error>>
    {
        let nb = 3;
        let mut blocks = Vec::new();
        for c in 0..4usize {
            for b in 0..nb {
                let mut raw = [0.0_f32; QK_K];
                for (i, v) in raw.iter_mut().enumerate() {
                    *v = ((i + 31 * c + 7 * b) as f32 - 128.0) * 0.01;
                }
                blocks.push(Q8KBlock::quantize(&raw)?);
            }
        }
        let blob_len = activation_blob_len(nb)?;
        let mut region = vec![0xAAu8; 4 * blob_len + 64];
        assert_eq!(
            pack_q8_k_activation_region(&blocks, nb, &mut region)?,
            4 * blob_len
        );
        let mut one = vec![0u8; blob_len];
        for c in 0..4 {
            pack_q8_k_activation_blob(&blocks[c * nb..(c + 1) * nb], &mut one)?;
            assert_eq!(&region[c * blob_len..(c + 1) * blob_len], &one[..]);
        }
        assert!(region[4 * blob_len..].iter().all(|&b| b == 0xAA));
        assert!(pack_q8_k_activation_region(&blocks[..5], nb, &mut region).is_err());
        assert!(pack_q8_k_activation_region(&blocks, nb, &mut region[..blob_len]).is_err());
        Ok(())
    }

    #[test]
    fn burst_repack_roundtrips_and_matches_4row_interleave() -> Result<(), FormatError> {
        let nb = 3;
        let n_rows = 8;
        let mut rows = Vec::with_capacity(n_rows * nb);
        for r in 0..n_rows {
            for j in 0..nb {
                let d_f16 = ((r as u16) << 8) | (j as u16);
                let scales_h = ((r * 17 + j * 3) & 0xffff) as u16;
                let scales_l = [r as u8, j as u8, (r + j) as u8, (r ^ j) as u8];
                let qs = [(r * 13 + j * 5) as u8; 128];
                rows.push(Iq4XsBlock::from_parts(d_f16, scales_h, scales_l, qs));
            }
        }

        let byte_len = burst_weight_byte_len(nb, n_rows)?;
        assert_eq!(byte_len, n_rows * nb * IQ4_XS_BLOCK_BYTES);
        assert_eq!(byte_len % FPGA_AXI_BEAT_BYTES, 0);

        let mut packed = vec![0u8; byte_len];
        let written = repack_iq4_xs_burst_4row(&rows, nb, n_rows, &mut packed)?;
        assert_eq!(written, byte_len);

        // First 4 blocks in burst must be (row 0..4, sb 0), next 4 blocks (row 0..4, sb 1).
        for r in 0..4 {
            let off = r * IQ4_XS_BLOCK_BYTES;
            let decoded = Iq4XsBlock::from_le_bytes(&packed[off..off + IQ4_XS_BLOCK_BYTES])?;
            assert_eq!(decoded, rows[r * nb]);
        }
        for r in 0..4 {
            let off = (4 + r) * IQ4_XS_BLOCK_BYTES;
            let decoded = Iq4XsBlock::from_le_bytes(&packed[off..off + IQ4_XS_BLOCK_BYTES])?;
            assert_eq!(decoded, rows[r * nb + 1]);
        }

        let unpacked = unpack_iq4_xs_burst_4row(&packed, nb, n_rows)?;
        assert_eq!(unpacked, rows);
        Ok(())
    }

    #[test]
    fn burst_repack_rejects_unaligned_rows_and_oversized_nb() {
        let block = Iq4XsBlock::from_parts(0x3c00, 0, [0; 4], [0; 128]);
        let mut out = vec![0u8; 4096];
        assert_eq!(
            repack_iq4_xs_burst_4row(&[block; 6], 2, 3, &mut out),
            Err(FormatError::RowCountNotGroupAligned { rows: 3 })
        );
        assert_eq!(
            burst_weight_byte_len(FPGA_MAX_SUPER_BLOCKS + 1, 4),
            Err(FormatError::InvalidSuperBlockCount {
                nb: FPGA_MAX_SUPER_BLOCKS + 1
            })
        );
        assert_eq!(burst_weight_byte_len(1, 0), Err(FormatError::ZeroRows));
    }

    #[test]
    fn activation_blob_layout_and_padding_match_axi_beats() -> Result<(), Box<dyn std::error::Error>>
    {
        // nb = 2: 2 * 256 = 512 qs bytes + 32-byte padded scale beat = 544 bytes.
        assert_eq!(activation_blob_len(2)?, 544);
        // nb = 20 (hidden_size 5120): 5120 + ceil(20/8)*32 = 5120 + 96 = 5216 bytes.
        assert_eq!(activation_blob_len(20)?, 5216);
        // nb = 128: 32768 + 512 = 33280 bytes.
        assert_eq!(activation_blob_len(128)?, FPGA_ACT_BLOB_MAX_BYTES);

        let mut raw0 = [0.0_f32; QK_K];
        let mut raw1 = [0.0_f32; QK_K];
        for i in 0..QK_K {
            raw0[i] = ((i as f32) - 127.0) * 0.02;
            raw1[i] = ((i as f32) - 64.0) * -0.01;
        }
        let b0 = Q8KBlock::quantize(&raw0)?;
        let b1 = Q8KBlock::quantize(&raw1)?;

        // Pre-fill with sentinel bytes to verify zero-padding of tail beat.
        let mut blob = vec![0xAAu8; 600];
        let written = pack_q8_k_activation_blob(&[b0, b1], &mut blob)?;
        assert_eq!(written, 544);

        for (i, &q) in b0.qs().iter().enumerate() {
            assert_eq!(blob[i] as i8, q);
        }
        for (i, &q) in b1.qs().iter().enumerate() {
            assert_eq!(blob[256 + i] as i8, q);
        }
        let d0 = f32::from_le_bytes([blob[512], blob[513], blob[514], blob[515]]);
        let d1 = f32::from_le_bytes([blob[516], blob[517], blob[518], blob[519]]);
        assert_eq!(d0.to_bits(), b0.d().to_bits());
        assert_eq!(d1.to_bits(), b1.d().to_bits());
        assert!(blob[520..544].iter().all(|&b| b == 0));
        Ok(())
    }
}
