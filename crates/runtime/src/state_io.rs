//! Streamed little-endian serialization of sequence states and compact checkpoints.
//!
//! Every stream opens with a four-byte magic (`FWES` for a full sequence state, `FWEC` for a
//! compact sequence checkpoint), a format version, and an architecture tag, and closes with a
//! trailer of `[END_MAGIC, byte_count, checksum]`. The checksum is a 64-bit FNV-1a rolling
//! hash over every payload byte from the opening magic through the end of the payload, so a
//! single flipped payload byte fails the trailer. Readers validate framing and the trailer
//! before their caller commits any restored state, and never allocate from untrusted stream
//! lengths: every count is first validated against the target runner's own geometry.

use std::io::Read;
use std::io::Write;

use fwe_core::attention::KvPrecision;
use fwe_core::config::LayerKind;
use fwe_core::glm5::Glm5Mixer;
use fwe_core::rope::MropePosition;

/// Opening magic of a full sequence state stream.
pub(crate) const STATE_MAGIC: [u8; 4] = *b"FWES";
/// Opening magic of a compact sequence checkpoint stream.
pub(crate) const CHECKPOINT_MAGIC: [u8; 4] = *b"FWEC";
/// Trailer magic closing both stream kinds.
pub(crate) const END_MAGIC: u32 = u32::from_le_bytes(*b"FWEE");
/// Stream format version.
pub(crate) const FORMAT_VERSION: u32 = 1;
/// Architecture tag of a `Qwen35Runner` stream.
pub(crate) const ARCH_QWEN35: u32 = 1;
/// Architecture tag of a `Qwen4Runner` stream.
pub(crate) const ARCH_QWEN4: u32 = 2;
/// Architecture tag of a `Glm5Runner` stream.
pub(crate) const ARCH_GLM5: u32 = 3;

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// `std::io::Write` sink that counts bytes and discards them, so a caller can size a state
/// stream (`state_serialized_bytes`) with the exact writer path that fills it.
pub(crate) struct CountingSink {
    count: usize,
}

impl CountingSink {
    pub(crate) const fn new() -> Self {
        Self { count: 0 }
    }

    pub(crate) const fn count(&self) -> usize {
        self.count
    }
}

impl Write for CountingSink {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.count = self.count.saturating_add(buf.len());
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Byte-counting, checksumming writer over a caller-provided sink.
///
/// Every payload byte fed through this writer — from the opening magic through the end of the
/// payload — folds into a 64-bit FNV-1a hash and a byte count; [`Self::finish_trailer`] then
/// emits the un-hashed trailer.
pub(crate) struct HashingWriter<'a> {
    inner: &'a mut dyn Write,
    hash: u64,
    count: u64,
}

impl HashingWriter<'_> {
    pub(crate) fn new(inner: &mut dyn Write) -> HashingWriter<'_> {
        HashingWriter {
            inner,
            hash: FNV_OFFSET,
            count: 0,
        }
    }

    fn fold(&mut self, byte: u8) {
        self.hash ^= u64::from(byte);
        self.hash = self.hash.wrapping_mul(FNV_PRIME);
        self.count += 1;
    }

    pub(crate) fn byte(&mut self, v: u8) -> std::io::Result<()> {
        self.fold(v);
        self.inner.write_all(&[v])
    }

    pub(crate) fn bytes(&mut self, buf: &[u8]) -> std::io::Result<()> {
        for &b in buf {
            self.fold(b);
        }
        self.inner.write_all(buf)
    }

    pub(crate) fn u32(&mut self, v: u32) -> std::io::Result<()> {
        self.bytes(&v.to_le_bytes())
    }

    pub(crate) fn u64(&mut self, v: u64) -> std::io::Result<()> {
        self.bytes(&v.to_le_bytes())
    }

    pub(crate) fn f32_slice(&mut self, values: &[f32]) -> std::io::Result<()> {
        let mut buf = [0_u8; 256 * 4];
        for chunk in values.chunks(256) {
            let used = chunk.len() * 4;
            for (dst, &v) in buf[..used].as_chunks_mut::<4>().0.iter_mut().zip(chunk) {
                *dst = v.to_le_bytes();
            }
            self.bytes(&buf[..used])?;
        }
        Ok(())
    }

    pub(crate) fn u16_slice(&mut self, values: &[u16]) -> std::io::Result<()> {
        let mut buf = [0_u8; 512 * 2];
        for chunk in values.chunks(512) {
            let used = chunk.len() * 2;
            for (dst, &v) in buf[..used].as_chunks_mut::<2>().0.iter_mut().zip(chunk) {
                *dst = v.to_le_bytes();
            }
            self.bytes(&buf[..used])?;
        }
        Ok(())
    }

    pub(crate) fn mrope(&mut self, pos: MropePosition) -> std::io::Result<()> {
        for axis in pos.axes() {
            self.u32(axis)?;
        }
        Ok(())
    }

    /// Emits the trailer `[END_MAGIC, byte_count, checksum]` (not hashed) and flushes the
    /// sink. The byte count covers every hashed payload byte, opening magic included.
    pub(crate) fn finish_trailer(&mut self) -> std::io::Result<()> {
        self.inner.write_all(&END_MAGIC.to_le_bytes())?;
        self.inner.write_all(&self.count.to_le_bytes())?;
        self.inner.write_all(&self.hash.to_le_bytes())?;
        self.inner.flush()
    }

    /// Total bytes this stream emits: every hashed payload byte plus the 20-byte trailer.
    #[must_use]
    pub(crate) fn total_bytes(&self) -> usize {
        usize::try_from(self.count.saturating_add(20)).unwrap_or(usize::MAX)
    }
}

/// Checksumming reader over a caller-provided source.
///
/// Mirrors [`HashingWriter`]: every payload byte folds into the same 64-bit FNV-1a hash and
/// byte count, and [`Self::finish_trailer`] validates the trailer magic, the exact byte
/// count, the checksum, and that no trailing bytes follow the stream.
pub(crate) struct HashingReader<'a> {
    inner: &'a mut dyn Read,
    hash: u64,
    count: u64,
}

impl HashingReader<'_> {
    pub(crate) fn new(inner: &mut dyn Read) -> HashingReader<'_> {
        HashingReader {
            inner,
            hash: FNV_OFFSET,
            count: 0,
        }
    }

    fn fold(&mut self, byte: u8) {
        self.hash ^= u64::from(byte);
        self.hash = self.hash.wrapping_mul(FNV_PRIME);
        self.count += 1;
    }

    fn take(&mut self, buf: &mut [u8]) -> std::io::Result<()> {
        self.inner.read_exact(buf)?;
        for &b in &*buf {
            self.fold(b);
        }
        Ok(())
    }

    fn array<const N: usize>(&mut self) -> std::io::Result<[u8; N]> {
        let mut buf = [0_u8; N];
        self.take(&mut buf)?;
        Ok(buf)
    }

    /// Reads exactly `buf.len()` bytes into `buf`, folding each into the checksum.
    pub(crate) fn read_into(&mut self, buf: &mut [u8]) -> std::io::Result<()> {
        self.take(buf)
    }

    /// Reads `dst.len()` little-endian f32 values into `dst`, validating finiteness before
    /// any value lands in `dst` so a bad stream cannot leave partial floats behind.
    pub(crate) fn f32_slice_finite(&mut self, dst: &mut [f32]) -> std::io::Result<()> {
        let mut scratch = vec![0_u8; dst.len() * 4];
        self.take(&mut scratch)?;
        let chunks = scratch.as_chunks::<4>().0;
        for chunk in chunks {
            if !f32::from_le_bytes(*chunk).is_finite() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "non-finite f32 in state stream",
                ));
            }
        }
        for (chunk, out) in chunks.iter().zip(dst.iter_mut()) {
            *out = f32::from_le_bytes(*chunk);
        }
        Ok(())
    }

    /// Reads `dst.len()` little-endian `u16` halves into `dst`.
    pub(crate) fn u16_slice(&mut self, dst: &mut [u16]) -> std::io::Result<()> {
        let mut scratch = vec![0_u8; dst.len() * 2];
        self.take(&mut scratch)?;
        for (chunk, out) in scratch.as_chunks::<2>().0.iter().zip(dst.iter_mut()) {
            *out = u16::from_le_bytes(*chunk);
        }
        Ok(())
    }

    pub(crate) fn byte(&mut self) -> std::io::Result<u8> {
        Ok(self.array::<1>()?[0])
    }

    pub(crate) fn u32(&mut self) -> std::io::Result<u32> {
        Ok(u32::from_le_bytes(self.array::<4>()?))
    }

    pub(crate) fn u64(&mut self) -> std::io::Result<u64> {
        Ok(u64::from_le_bytes(self.array::<8>()?))
    }

    pub(crate) fn mrope(&mut self) -> std::io::Result<MropePosition> {
        let t = self.u32()?;
        let h = self.u32()?;
        let w = self.u32()?;
        Ok(MropePosition::grid(t, h, w))
    }

    /// Reads and validates the trailer `[END_MAGIC, byte_count, checksum]`, then rejects any
    /// trailing bytes.
    pub(crate) fn finish_trailer(&mut self) -> Result<(), StateIoError> {
        let mut magic = [0_u8; 4];
        self.inner
            .read_exact(&mut magic)
            .map_err(StateIoError::Truncated)?;
        if magic != END_MAGIC.to_le_bytes() {
            return Err(StateIoError::BadEndMagic(magic));
        }
        let mut trailer = [0_u8; 16];
        self.inner
            .read_exact(&mut trailer)
            .map_err(StateIoError::Truncated)?;
        let (chunks, _rest) = trailer.as_chunks::<8>();
        let count = u64::from_le_bytes(chunks[0]);
        let checksum = u64::from_le_bytes(chunks[1]);
        if count != self.count {
            return Err(StateIoError::ByteCountMismatch {
                expected: count,
                actual: self.count,
            });
        }
        if checksum != self.hash {
            return Err(StateIoError::ChecksumMismatch {
                expected: checksum,
                actual: self.hash,
            });
        }
        let mut trailing = [0_u8; 1];
        match self.inner.read(&mut trailing) {
            Ok(0) => Ok(()),
            Ok(_) => Err(StateIoError::TrailingBytes),
            Err(err) if err.kind() == std::io::ErrorKind::UnexpectedEof => Ok(()),
            Err(err) => Err(StateIoError::Truncated(err)),
        }
    }
}

/// Header and trailer validation failures plus malformed transport reads.
#[derive(Debug)]
pub(crate) enum StateIoError {
    /// The stream ended before a fixed-size field completed.
    Truncated(std::io::Error),
    /// The trailer magic is not the expected `FWEE`.
    BadEndMagic([u8; 4]),
    /// The trailer byte count does not match the bytes hashed since the opening magic.
    ByteCountMismatch { expected: u64, actual: u64 },
    /// The trailer checksum does not match the hashed payload.
    ChecksumMismatch { expected: u64, actual: u64 },
    /// Bytes follow the trailer, so the stream is not a cleanly framed state.
    TrailingBytes,
}

impl std::fmt::Display for StateIoError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Truncated(err) => write!(f, "stream ended inside the state: {err}"),
            Self::BadEndMagic(magic) => {
                write!(f, "trailer magic mismatch: {magic:02x?}")
            }
            Self::ByteCountMismatch { expected, actual } => {
                write!(
                    f,
                    "state byte count mismatch: trailer says {expected}, read {actual}"
                )
            }
            Self::ChecksumMismatch { expected, actual } => {
                write!(
                    f,
                    "state checksum mismatch: trailer says {expected:016x}, computed {actual:016x}"
                )
            }
            Self::TrailingBytes => write!(f, "trailing bytes after the state trailer"),
        }
    }
}

impl std::error::Error for StateIoError {}

impl From<StateIoError> for std::io::Error {
    fn from(err: StateIoError) -> Self {
        std::io::Error::other(err.to_string())
    }
}

/// Writes a `usize` length or count as little-endian `u32`, rejecting values past `u32::MAX`.
pub(crate) fn write_len_u32(w: &mut HashingWriter<'_>, v: usize) -> std::io::Result<()> {
    let v = u32::try_from(v).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "state length exceeds the u32 stream encoding",
        )
    })?;
    w.u32(v)
}

/// Reads a `u32` length or count as `usize`, rejecting values past `usize::MAX`.
pub(crate) fn read_len_u32(r: &mut HashingReader<'_>) -> std::io::Result<usize> {
    let v = r.u32()?;
    usize::try_from(v).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "state length exceeds the platform usize",
        )
    })
}

/// Writes a `usize` length or count as little-endian `u64`.
pub(crate) fn write_len_u64(w: &mut HashingWriter<'_>, v: usize) -> std::io::Result<()> {
    w.u64(u64::try_from(v).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "state length exceeds the u64 stream encoding",
        )
    })?)
}

/// Reads a `u64` length or count as `usize`, rejecting values past `usize::MAX`.
pub(crate) fn read_len_u64(r: &mut HashingReader<'_>) -> std::io::Result<usize> {
    let v = r.u64()?;
    usize::try_from(v).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "state length exceeds the platform usize",
        )
    })
}

/// Stream tag of a hybrid trunk layer kind (`0` = full attention, `1` = linear attention).
#[must_use]
pub(crate) fn layer_kind_tag(kind: LayerKind) -> u8 {
    match kind {
        LayerKind::FullAttention => 0,
        LayerKind::LinearAttention => 1,
    }
}

/// The hybrid trunk layer kind a stream tag names, or `None` for an unknown tag.
#[must_use]
pub(crate) fn layer_kind_from_tag(tag: u8) -> Option<LayerKind> {
    match tag {
        0 => Some(LayerKind::FullAttention),
        1 => Some(LayerKind::LinearAttention),
        _ => None,
    }
}

/// Stream tag of a GLM-5.3-Flash trunk mixer (`0` = KDA, `1` = DSA).
#[must_use]
pub(crate) fn mixer_tag(mixer: Glm5Mixer) -> u8 {
    match mixer {
        Glm5Mixer::Kda => 0,
        Glm5Mixer::Dsa => 1,
    }
}

/// The GLM-5.3-Flash trunk mixer a stream tag names, or `None` for an unknown tag.
#[must_use]
pub(crate) fn mixer_from_tag(tag: u8) -> Option<Glm5Mixer> {
    match tag {
        0 => Some(Glm5Mixer::Kda),
        1 => Some(Glm5Mixer::Dsa),
        _ => None,
    }
}

/// Stream tag of a KV precision (`0` = f32, `1` = f16, `2` = q8_0).
#[must_use]
pub(crate) fn precision_tag(precision: KvPrecision) -> u8 {
    match precision {
        KvPrecision::F32 => 0,
        KvPrecision::F16 => 1,
        KvPrecision::Q8_0 => 2,
    }
}

/// The KV precision a stream tag names, or `None` for an unknown tag.
#[must_use]
pub(crate) fn precision_from_tag(tag: u8) -> Option<KvPrecision> {
    match tag {
        0 => Some(KvPrecision::F32),
        1 => Some(KvPrecision::F16),
        2 => Some(KvPrecision::Q8_0),
        _ => None,
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    //! Test-only re-creation of the stream checksum so corruption tests can patch payload
    //! bytes and re-seal the trailer.

    use super::{FNV_OFFSET, FNV_PRIME};

    pub(crate) fn fnv1a64(bytes: &[u8]) -> u64 {
        let mut hash = FNV_OFFSET;
        for &b in bytes {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(FNV_PRIME);
        }
        hash
    }

    /// The byte offset of `needle` (an 8-byte little-endian pattern) in `haystack`.
    pub(crate) fn find_u64(haystack: &[u8], needle: u64) -> Option<usize> {
        let bytes = needle.to_le_bytes();
        haystack.windows(8).position(|w| w == bytes)
    }

    #[test]
    fn chunked_slice_io_round_trips_and_f32_slice_finite_is_atomic_on_error()
    -> Result<(), Box<dyn std::error::Error>> {
        let floats: Vec<f32> = (0..600).map(|i| (i as f32) * 0.25 - 50.0).collect();
        let halves: Vec<u16> = (0..1100).map(|i| (i as u16).wrapping_mul(17)).collect();
        let mut buf = Vec::new();
        {
            let mut w = super::HashingWriter::new(&mut buf);
            w.f32_slice(&floats)?;
            w.u16_slice(&halves)?;
            w.finish_trailer()?;
        }
        let mut got_f = vec![0.0_f32; floats.len()];
        let mut got_h = vec![0_u16; halves.len()];
        {
            let mut cur = std::io::Cursor::new(&buf);
            let mut r = super::HashingReader::new(&mut cur);
            r.f32_slice_finite(&mut got_f)?;
            r.u16_slice(&mut got_h)?;
            r.finish_trailer()?;
        }
        assert_eq!(got_f, floats);
        assert_eq!(got_h, halves);

        // Non-finite element late in the slice rejects without mutating any element of `dst`.
        let mut bad_bytes = Vec::new();
        {
            let mut w = super::HashingWriter::new(&mut bad_bytes);
            w.f32_slice(&[1.0, 2.0, f32::NAN, 4.0])?;
            w.finish_trailer()?;
        }
        let mut dst = [77.0_f32; 4];
        let mut cur = std::io::Cursor::new(&bad_bytes);
        let mut r = super::HashingReader::new(&mut cur);
        assert!(r.f32_slice_finite(&mut dst).is_err());
        assert_eq!(dst, [77.0_f32; 4]);
        Ok(())
    }
}
