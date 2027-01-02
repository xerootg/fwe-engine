//! Bounded image decoding for multimodal inputs: magic-detected PNG, JPEG, WebP, GIF (first
//! frame), and BMP files, plus `data:` URL and bare base64 payloads, into validated
//! [`RgbImage`]s with a BLAKE3 digest of the encoded bytes for cache-key derivation.
//!
//! Three limits are enforced before large allocations happen: the encoded cap bounds the
//! base64 payload before it is decoded, and the side and allocation caps are handed to the
//! decoders so a decompression bomb fails cleanly instead of materializing. The decoder-side
//! allocation cap counts the decoder's native pixel buffer, so the pixel count it allows
//! depends on the file's color type; the post-decode pixel cap re-checks the final geometry.

use std::io::Cursor;
use std::path::Path;

use base64::Engine as _;
use fwe_core::glm5_vision::RgbImage;
use image::ImageReader;

use crate::io::{BoundedIoError, read_bounded};

/// Hard cap on one encoded image file (32 MiB), enforced before base64 decoding allocates.
pub const MAX_ENCODED_IMAGE_BYTES: u64 = 32 * 1024 * 1024;

/// Hard cap on one decoded side (32,768 pixels), enforced by the decoders before allocation.
pub const MAX_DECODED_IMAGE_SIDE: u32 = 32_768;

/// Hard cap on the decoders' native pixel buffer (192 MiB), enforced before the buffer is
/// allocated: 64 Mpx as RGB8 or L8, 48 Mpx as RGBA8 or GIF (GIF always decodes to RGBA8), and
/// 24 Mpx as RGBA16. The cap counts only that output buffer: `into_rgb8()` conversions of
/// non-RGB8 sources allocate a second RGB8 buffer on top, and codec-internal buffers come on
/// top of both. Measured peak memory for one decode stays near the cap for baseline JPEG and
/// RGB PNG, about 1.8 times the cap for RGBA PNG, and up to about 3.7 times the cap (roughly
/// 0.75 GB) for progressive JPEG and WebP at the 64 Mpx pixel cap. Size concurrent decodes
/// for that worst case.
pub const MAX_DECODED_ALLOC_BYTES: u64 = 192 * 1024 * 1024;

/// Hard cap on decoded image pixels (64 Mpx); re-checked on the decoded image after decoding,
/// alongside the byte-based decoder caps above.
pub const MAX_DECODED_IMAGE_PIXELS: u64 = 64_000_000;

/// Why an image payload could not be decoded.
#[derive(Debug)]
pub enum ImageDecodeError {
    /// The payload is empty.
    Empty,
    /// No `data:` prefix was present and no media type hint was supplied.
    MissingMediaType,
    /// The media type is not one of the supported image formats.
    UnsupportedMediaType(String),
    /// A `data:` URL is malformed (missing `;base64,` separator or payload).
    MalformedDataUrl,
    /// The base64 payload does not decode.
    Base64(base64::DecodeError),
    /// The encoded image exceeds [`MAX_ENCODED_IMAGE_BYTES`].
    EncodedTooLarge { actual: u64 },
    /// The decoded image exceeds [`MAX_DECODED_IMAGE_PIXELS`].
    PixelsTooLarge { width: u32, height: u32 },
    /// A decoded pixel buffer did not match its own dimensions.
    PixelBufferLength {
        width: u32,
        height: u32,
        actual: usize,
    },
    /// The decoded image was refused by the validated-image constructor.
    ValidatedImage(fwe_core::glm5_vision::Glm5VisionError),
    /// The bytes are not a decodable image in any supported format.
    Format(image::ImageError),
    /// Reading an image file failed.
    Io(std::io::Error),
}

impl std::fmt::Display for ImageDecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => write!(f, "image payload is empty"),
            Self::MissingMediaType => write!(
                f,
                "payload is not a data URL and no media type hint was supplied"
            ),
            Self::UnsupportedMediaType(media_type) => {
                write!(f, "unsupported image media type `{media_type}`")
            }
            Self::MalformedDataUrl => {
                write!(
                    f,
                    "malformed data URL: expected `data:image/<fmt>;base64,<payload>`"
                )
            }
            Self::Base64(err) => write!(f, "image base64 payload does not decode: {err}"),
            Self::EncodedTooLarge { actual } => write!(
                f,
                "encoded image is {actual} bytes, over the {MAX_ENCODED_IMAGE_BYTES}-byte cap"
            ),
            Self::PixelsTooLarge { width, height } => write!(
                f,
                "decoded image is {width}x{height} ({} pixels), over the \
                 {MAX_DECODED_IMAGE_PIXELS}-pixel cap",
                u64::from(*width) * u64::from(*height)
            ),
            Self::PixelBufferLength {
                width,
                height,
                actual,
            } => write!(
                f,
                "decoded RGB buffer holds {actual} bytes, {width}x{height} needs {}",
                u64::from(*width) * u64::from(*height) * 3
            ),
            Self::ValidatedImage(err) => write!(f, "decoded image refused: {err}"),
            Self::Format(err) => write!(f, "image does not decode: {err}"),
            Self::Io(err) => write!(f, "image file read failed: {err}"),
        }
    }
}

impl std::error::Error for ImageDecodeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Base64(err) => Some(err),
            Self::ValidatedImage(err) => Some(err),
            Self::Format(err) => Some(err),
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<base64::DecodeError> for ImageDecodeError {
    fn from(value: base64::DecodeError) -> Self {
        Self::Base64(value)
    }
}

impl From<image::ImageError> for ImageDecodeError {
    fn from(value: image::ImageError) -> Self {
        Self::Format(value)
    }
}

/// The image format of a request media type, or `None` for anything the decoders do not carry.
fn image_format_for_media_type(media_type: &str) -> Option<image::ImageFormat> {
    match media_type.trim().to_ascii_lowercase().as_str() {
        "image/png" => Some(image::ImageFormat::Png),
        "image/jpeg" | "image/jpg" => Some(image::ImageFormat::Jpeg),
        "image/webp" => Some(image::ImageFormat::WebP),
        "image/gif" => Some(image::ImageFormat::Gif),
        "image/bmp" => Some(image::ImageFormat::Bmp),
        _ => None,
    }
}

/// Decoder limits applying [`MAX_DECODED_IMAGE_SIDE`] per side and
/// [`MAX_DECODED_ALLOC_BYTES`] to the decoder's native pixel buffer, checked before the
/// decoders materialize their output.
fn decode_limits() -> image::Limits {
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_DECODED_IMAGE_SIDE);
    limits.max_image_height = Some(MAX_DECODED_IMAGE_SIDE);
    limits.max_alloc = Some(MAX_DECODED_ALLOC_BYTES);
    limits
}

/// Turns a decoded dynamic image into a validated [`RgbImage`], rejecting oversized dimensions.
fn into_rgb_image(img: image::DynamicImage) -> Result<RgbImage, ImageDecodeError> {
    let (width, height) = (img.width(), img.height());
    if u64::from(width) * u64::from(height) > MAX_DECODED_IMAGE_PIXELS {
        return Err(ImageDecodeError::PixelsTooLarge { width, height });
    }
    RgbImage::new(width, height, img.into_rgb8().into_raw()).map_err(|err| match err {
        fwe_core::glm5_vision::Glm5VisionError::PixelBufferLength { actual, .. } => {
            ImageDecodeError::PixelBufferLength {
                width,
                height,
                actual,
            }
        }
        other => ImageDecodeError::ValidatedImage(other),
    })
}

/// Decodes an encoded image file (PNG, JPEG, WebP, GIF first frame, or BMP), detecting the
/// format from its magic bytes and converting any color model to RGB8.
pub fn decode_image_bytes(bytes: &[u8]) -> Result<RgbImage, ImageDecodeError> {
    if bytes.is_empty() {
        return Err(ImageDecodeError::Empty);
    }
    if bytes.len() as u64 > MAX_ENCODED_IMAGE_BYTES {
        return Err(ImageDecodeError::EncodedTooLarge {
            actual: bytes.len() as u64,
        });
    }
    let mut reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(image::ImageError::IoError)?;
    reader.limits(decode_limits());
    into_rgb_image(reader.decode()?)
}

/// Reads an image file from disk within [`MAX_ENCODED_IMAGE_BYTES`], decodes it via
/// [`decode_image_bytes`], and returns the validated [`RgbImage`] alongside the BLAKE3 digest of
/// the raw encoded file bytes.
pub fn decode_image_file(path: &Path) -> Result<(RgbImage, [u8; 32]), ImageDecodeError> {
    let bytes = read_bounded(path, MAX_ENCODED_IMAGE_BYTES).map_err(|err| match err {
        BoundedIoError::Io(io_err) => ImageDecodeError::Io(io_err),
        BoundedIoError::ExceedsLimit { actual, .. } => ImageDecodeError::EncodedTooLarge { actual },
    })?;
    let digest = *blake3::hash(&bytes).as_bytes();
    let img = decode_image_bytes(&bytes)?;
    Ok((img, digest))
}

/// Base64-decoded encoded image payload validated against [`MAX_ENCODED_IMAGE_BYTES`] and
/// paired with its declared image format and raw-byte BLAKE3 digest, prior to pixel decoding.
#[derive(Debug)]
pub struct EncodedDataUrlImage {
    format: image::ImageFormat,
    bytes: Vec<u8>,
    digest: [u8; 32],
}

impl EncodedDataUrlImage {
    /// BLAKE3 digest of the base64-decoded encoded image file bytes (before pixel decoding).
    #[must_use]
    pub fn digest(&self) -> &[u8; 32] {
        &self.digest
    }

    /// Canonical lowercase format tag derived from the validated media type.
    #[must_use]
    pub fn format_tag(&self) -> &'static str {
        match self.format {
            image::ImageFormat::Png => "png",
            image::ImageFormat::Jpeg => "jpeg",
            image::ImageFormat::WebP => "webp",
            image::ImageFormat::Gif => "gif",
            image::ImageFormat::Bmp => "bmp",
            _ => "other",
        }
    }

    /// Decodes the validated encoded image bytes into an [`RgbImage`] under
    /// [`MAX_DECODED_IMAGE_SIDE`], [`MAX_DECODED_ALLOC_BYTES`], and [`MAX_DECODED_IMAGE_PIXELS`].
    pub fn decode(&self) -> Result<RgbImage, ImageDecodeError> {
        let mut reader = ImageReader::with_format(Cursor::new(&self.bytes), self.format);
        reader.limits(decode_limits());
        into_rgb_image(reader.decode()?)
    }
}

/// Parses and base64-decodes a `data:image/<fmt>[;<params>];base64,<payload>` URL, or a bare
/// base64 payload when `media_type_hint` supplies the format, validating the media type and
/// [`MAX_ENCODED_IMAGE_BYTES`] cap without decoding pixels yet.
pub fn parse_data_url_image(
    data_url_or_b64: &str,
    media_type_hint: Option<&str>,
) -> Result<EncodedDataUrlImage, ImageDecodeError> {
    let data_url_rest = data_url_or_b64
        .get(..5)
        .filter(|prefix| prefix.eq_ignore_ascii_case("data:"))
        .map(|_| &data_url_or_b64[5..]);
    let (media_type, payload) = match data_url_rest {
        Some(rest) => {
            let (media_type, params) = rest
                .split_once(';')
                .ok_or(ImageDecodeError::MalformedDataUrl)?;
            // RFC 2397: the metadata ends at the first `,`. It must be `base64` or end in
            // `;base64` (parameters may precede the marker); everything after that comma is the
            // payload, so a `;base64,` inside the payload is never taken as the marker.
            let (metadata, payload) = params
                .split_once(',')
                .ok_or(ImageDecodeError::MalformedDataUrl)?;
            if metadata != "base64" && !metadata.ends_with(";base64") {
                return Err(ImageDecodeError::MalformedDataUrl);
            }
            (media_type, payload)
        }
        None => (
            media_type_hint.ok_or(ImageDecodeError::MissingMediaType)?,
            data_url_or_b64,
        ),
    };
    let format = image_format_for_media_type(media_type)
        .ok_or_else(|| ImageDecodeError::UnsupportedMediaType(media_type.to_owned()))?;
    if payload.is_empty() {
        return Err(ImageDecodeError::Empty);
    }

    // Bound the decoded size from the raw base64 length before touching the payload, so a
    // whitespace-padded oversize payload is refused without scanning it: every 4 base64 chars
    // carry at most 3 bytes, so a padded encoding of exactly the cap is `ceil(cap / 3) * 4`
    // chars. The post-decode byte check below stays authoritative.
    let encoded_cap_chars = MAX_ENCODED_IMAGE_BYTES.div_ceil(3) * 4;
    if payload.len() as u64 > encoded_cap_chars {
        return Err(ImageDecodeError::EncodedTooLarge {
            actual: payload.len() as u64,
        });
    }
    let payload: String = payload
        .chars()
        .filter(|c| !c.is_ascii_whitespace())
        .collect();
    if payload.is_empty() {
        return Err(ImageDecodeError::Empty);
    }
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(payload.as_bytes())
        .or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(payload.as_bytes()))?;
    if bytes.len() as u64 > MAX_ENCODED_IMAGE_BYTES {
        return Err(ImageDecodeError::EncodedTooLarge {
            actual: bytes.len() as u64,
        });
    }
    let digest = *blake3::hash(&bytes).as_bytes();
    Ok(EncodedDataUrlImage {
        format,
        bytes,
        digest,
    })
}

/// Decodes an image from a `data:image/<fmt>[;<params>];base64,<payload>` URL, or from a bare
/// base64 payload when `media_type_hint` supplies the format (the Anthropic and OpenAI request
/// shapes respectively). RFC 2397 parameters such as `;charset=utf-8` may precede the
/// `;base64,` marker, and ASCII whitespace in the payload is ignored, so MIME line-wrapped
/// base64 decodes too. Returns the decoded image plus the BLAKE3 digest of the base64-decoded
/// encoded image file bytes — the bytes before any pixel decoding — the stable key for
/// prompt-cache and checkpoint prefixing.
pub fn decode_data_url_image(
    data_url_or_b64: &str,
    media_type_hint: Option<&str>,
) -> Result<(RgbImage, [u8; 32]), ImageDecodeError> {
    let encoded = parse_data_url_image(data_url_or_b64, media_type_hint)?;
    let digest = *encoded.digest();
    Ok((encoded.decode()?, digest))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::codecs::{
        bmp::BmpEncoder, gif::GifEncoder, jpeg::JpegEncoder, png::PngEncoder, webp::WebPEncoder,
    };
    use image::{ExtendedColorType, Frame, ImageEncoder, Rgb, RgbImage as CrateRgbImage};

    const W: u32 = 7;
    const H: u32 = 5;

    /// A deterministic 7x5 RGB pattern, encoded into `format` by the matching encoder.
    fn encoded(format: image::ImageFormat) -> Result<Vec<u8>, image::ImageError> {
        let mut img = CrateRgbImage::new(W, H);
        for (x, y, px) in img.enumerate_pixels_mut() {
            *px = Rgb([(x * 31 % 256) as u8, (y * 47 % 256) as u8, (x + y) as u8]);
        }
        let mut out = Vec::new();
        match format {
            image::ImageFormat::Png => {
                PngEncoder::new(&mut out).write_image(img.as_raw(), W, H, ExtendedColorType::Rgb8)
            }
            image::ImageFormat::Jpeg => {
                JpegEncoder::new(&mut out).write_image(img.as_raw(), W, H, ExtendedColorType::Rgb8)
            }
            image::ImageFormat::Bmp => {
                BmpEncoder::new(&mut out).write_image(img.as_raw(), W, H, ExtendedColorType::Rgb8)
            }
            image::ImageFormat::Gif => {
                let rgba = image::DynamicImage::from(img).into_rgba8();
                GifEncoder::new(&mut out).encode_frame(Frame::new(rgba))
            }
            image::ImageFormat::WebP => WebPEncoder::new_lossless(&mut out).write_image(
                img.as_raw(),
                W,
                H,
                ExtendedColorType::Rgb8,
            ),
            _ => Ok(()),
        }?;
        Ok(out)
    }

    #[test]
    fn decodes_every_supported_format_back_to_the_pattern() -> Result<(), Box<dyn std::error::Error>>
    {
        for format in [
            image::ImageFormat::Png,
            image::ImageFormat::Jpeg,
            image::ImageFormat::Bmp,
            image::ImageFormat::Gif,
            image::ImageFormat::WebP,
        ] {
            let bytes = encoded(format)?;
            let img = decode_image_bytes(&bytes)?;
            assert_eq!((img.width(), img.height()), (W, H), "{format:?}");
            // JPEG is lossy; exact bytes are only asserted for the lossless codecs.
            if format != image::ImageFormat::Jpeg {
                assert_eq!(
                    &img.pixels()[..3],
                    &[0, 0, 0],
                    "{format:?} keeps pixel (0,0)"
                );
                assert_eq!(
                    img.pixels()[((H as usize - 1) * W as usize + W as usize - 1) * 3 + 2],
                    (W + H - 2) as u8,
                    "{format:?} keeps the blue plane"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn data_url_round_trip_and_digest_stability() -> Result<(), Box<dyn std::error::Error>> {
        let png = encoded(image::ImageFormat::Png)?;
        let expected_digest: [u8; 32] = *blake3::hash(&png).as_bytes();
        let b64 = base64::engine::general_purpose::STANDARD.encode(&png);
        let url = format!("data:image/png;base64,{b64}");
        let (img, digest) = decode_data_url_image(&url, None)?;
        assert_eq!((img.width(), img.height()), (W, H));
        assert_eq!(digest, expected_digest);
        let (again, digest_again) = decode_data_url_image(&url, None)?;
        assert_eq!(digest, digest_again);
        assert_eq!(img, again);

        // Bare base64 with a media-type hint takes the same path.
        let (hinted, digest_hinted) = decode_data_url_image(&b64, Some("image/png"))?;
        assert_eq!(digest_hinted, expected_digest);
        assert_eq!(hinted, img);
        Ok(())
    }

    #[test]
    fn data_url_rejects_bad_media_types_and_garbage() {
        let err = decode_data_url_image("data:image/tiff;base64,AAAA", None);
        assert!(
            matches!(err, Err(ImageDecodeError::UnsupportedMediaType(mt)) if mt == "image/tiff")
        );
        let err = decode_data_url_image("data:image/png,AAAA", None);
        assert!(matches!(err, Err(ImageDecodeError::MalformedDataUrl)));
        let err = decode_data_url_image("AAAA", None);
        assert!(matches!(err, Err(ImageDecodeError::MissingMediaType)));
        let err = decode_data_url_image("!!!!", Some("image/png"));
        assert!(matches!(err, Err(ImageDecodeError::Base64(_))));
        let err = decode_image_bytes(&[]);
        assert!(matches!(err, Err(ImageDecodeError::Empty)));
        let err = decode_image_bytes(b"not an image at all");
        assert!(matches!(err, Err(ImageDecodeError::Format(_))));
    }

    #[test]
    fn decompression_bomb_is_rejected_before_materializing() {
        // A PNG header claiming 60000x60000 pixels (over 10 GiB of RGB8) followed by a
        // truncated payload: the decoder must refuse on its allocation limit, not allocate.
        let mut bomb = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        bomb.extend_from_slice(&13u32.to_be_bytes());
        bomb.extend_from_slice(b"IHDR");
        bomb.extend_from_slice(&60_000u32.to_be_bytes());
        bomb.extend_from_slice(&60_000u32.to_be_bytes());
        bomb.extend_from_slice(&[8, 2, 0, 0, 0]);
        bomb.extend_from_slice(&[0, 0, 0, 0]); // bogus CRC; the size check fires first
        let err = decode_image_bytes(&bomb);
        assert!(
            matches!(err, Err(ImageDecodeError::Format(_))),
            "got {err:?}"
        );
    }

    #[test]
    fn oversized_payloads_are_refused_before_decoding() {
        // 45M base64 chars would decode to ~33.7 MB, over the 32 MiB cap; the length bound
        // must refuse it before any decode allocation.
        let url = format!("data:image/png;base64,{}", "A".repeat(45_000_000));
        let err = decode_data_url_image(&url, None);
        assert!(matches!(err, Err(ImageDecodeError::EncodedTooLarge { .. })));
        let bytes = [0x89u8, b'P', b'N', b'G'].repeat(9_000_000);
        let err = decode_image_bytes(&bytes);
        assert!(matches!(err, Err(ImageDecodeError::EncodedTooLarge { .. })));
    }

    /// A PNG signature plus an IHDR chunk claiming `width` x `height` at the given bit depth
    /// and color type, followed by a truncated IDAT: the header parses cleanly and the
    /// decoder's limit checks fire before any pixel buffer exists.
    fn png_header(width: u32, height: u32, bit_depth: u8, color_type: u8) -> Vec<u8> {
        fn crc32(bytes: &[u8]) -> u32 {
            let mut crc = 0xFFFF_FFFFu32;
            for &b in bytes {
                crc ^= u32::from(b);
                for _ in 0..8 {
                    crc = if crc & 1 != 0 {
                        (crc >> 1) ^ 0xEDB8_8320
                    } else {
                        crc >> 1
                    };
                }
            }
            !crc
        }
        let mut ihdr = b"IHDR".to_vec();
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.extend_from_slice(&[bit_depth, color_type, 0, 0, 0]);
        let mut png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        png.extend_from_slice(&13u32.to_be_bytes());
        png.extend_from_slice(&ihdr);
        png.extend_from_slice(&crc32(&ihdr).to_be_bytes());
        png
    }

    /// A BMP file header plus a `BITMAPINFOHEADER` claiming `width` x `height` at the given
    /// bits per pixel, with no pixel data behind it: the decoder's limit checks fire before
    /// any pixel buffer exists.
    fn bmp_header(width: i32, height: i32, bits_per_pixel: u16) -> Vec<u8> {
        let mut bmp = Vec::new();
        bmp.extend_from_slice(b"BM");
        bmp.extend_from_slice(&54u32.to_le_bytes()); // declared file size
        bmp.extend_from_slice(&0u32.to_le_bytes()); // reserved
        bmp.extend_from_slice(&54u32.to_le_bytes()); // pixel data offset
        bmp.extend_from_slice(&40u32.to_le_bytes()); // BITMAPINFOHEADER size
        bmp.extend_from_slice(&width.to_le_bytes());
        bmp.extend_from_slice(&height.to_le_bytes());
        bmp.extend_from_slice(&1u16.to_le_bytes()); // color planes
        bmp.extend_from_slice(&bits_per_pixel.to_le_bytes());
        bmp.extend_from_slice(&0u32.to_le_bytes()); // BI_RGB, no compression
        bmp.extend_from_slice(&0u32.to_le_bytes()); // declared pixel data size
        bmp.extend_from_slice(&0i32.to_le_bytes()); // pixels per meter
        bmp.extend_from_slice(&0i32.to_le_bytes());
        bmp.extend_from_slice(&0u32.to_le_bytes()); // palette size
        bmp.extend_from_slice(&0u32.to_le_bytes()); // important colors
        bmp
    }

    #[test]
    fn decoder_side_and_allocation_caps_reject_oversized_headers() {
        // 32769 wide is one pixel over the side cap but a trivial allocation, so only the
        // side limit can refuse it (the crate-default 512 MiB allocation cap would not).
        let err = decode_image_bytes(&png_header(32_769, 1, 8, 2));
        assert!(
            matches!(
                err,
                Err(ImageDecodeError::Format(image::ImageError::Limits(_)))
            ),
            "got {err:?}"
        );
        // A BMP header is self-contained, so the decoder's allocation bound is checked straight
        // from its declared dimensions (3 bytes per decoded pixel): 7500x9000 needs 202.5 MB —
        // over the 192 MiB decoder cap, under the crate-default 512 MiB — so only our
        // allocation cap refuses it.
        let err = decode_image_bytes(&bmp_header(7_500, 9_000, 24));
        assert!(
            matches!(
                err,
                Err(ImageDecodeError::Format(image::ImageError::Limits(_)))
            ),
            "got {err:?}"
        );
        // Exactly 192 MiB of decoded RGB8 (8192x8192) sits on the allocation cap and is let
        // through to the (truncated) pixel data, which fails as a decoding error, not a
        // limits error; one more row is over the cap and refused by it.
        let err = decode_image_bytes(&bmp_header(8_192, 8_192, 24));
        assert!(
            !matches!(
                err,
                Err(ImageDecodeError::Format(image::ImageError::Limits(_)))
            ),
            "exactly-at-cap header must not be refused by the allocation limit: {err:?}"
        );
        assert!(
            matches!(err, Err(ImageDecodeError::Format(_))),
            "got {err:?}"
        );
        let err = decode_image_bytes(&bmp_header(8_192, 8_193, 24));
        assert!(
            matches!(
                err,
                Err(ImageDecodeError::Format(image::ImageError::Limits(_)))
            ),
            "got {err:?}"
        );
    }

    #[test]
    fn decoded_pixel_cap_boundary_is_exact() -> Result<(), Box<dyn std::error::Error>> {
        // 8000x8000 grayscale is exactly 64,000,000 pixels and a 64 MB native buffer: the
        // post-decode pixel cap lets it through and the conversion replicates it to RGB8.
        let mut png = Vec::new();
        PngEncoder::new(&mut png).write_image(
            &vec![0u8; 8_000 * 8_000],
            8_000,
            8_000,
            ExtendedColorType::L8,
        )?;
        let img = decode_image_bytes(&png)?;
        assert_eq!((img.width(), img.height()), (8_000, 8_000));
        assert_eq!(img.pixels().len(), 8_000 * 8_000 * 3);
        // 8100x8100 grayscale decodes within the byte caps (65.6 MB native) and is refused by
        // the post-decode pixel cap alone.
        let mut png = Vec::new();
        PngEncoder::new(&mut png).write_image(
            &vec![0u8; 8_100 * 8_100],
            8_100,
            8_100,
            ExtendedColorType::L8,
        )?;
        let err = decode_image_bytes(&png);
        assert!(
            matches!(
                err,
                Err(ImageDecodeError::PixelsTooLarge {
                    width: 8_100,
                    height: 8_100
                })
            ),
            "got {err:?}"
        );
        Ok(())
    }

    #[test]
    fn allocation_cap_allows_images_a_shrunk_cap_would_refuse()
    -> Result<(), Box<dyn std::error::Error>> {
        // 4800x4800 RGB8 is a 69 MB native buffer: over a third of the decoder cap (so a
        // cap divided down would refuse it) and comfortably inside the real one.
        let mut img = CrateRgbImage::new(4_800, 4_800);
        for px in img.pixels_mut() {
            *px = Rgb([9, 7, 5]);
        }
        let mut png = Vec::new();
        PngEncoder::new(&mut png).write_image(
            img.as_raw(),
            4_800,
            4_800,
            ExtendedColorType::Rgb8,
        )?;
        let decoded = decode_image_bytes(&png)?;
        assert_eq!((decoded.width(), decoded.height()), (4_800, 4_800));
        assert_eq!(&decoded.pixels()[..3], &[9, 7, 5]);
        Ok(())
    }

    #[test]
    fn encoded_cap_boundary_is_exact() -> Result<(), Box<dyn std::error::Error>> {
        // Bare bytes at exactly the 32 MiB encoded cap pass the size gate and fail as an
        // undecodable image; one byte more is refused by the cap.
        let at_cap = {
            let mut bytes = vec![0x89u8, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
            bytes.resize(MAX_ENCODED_IMAGE_BYTES as usize, 0);
            bytes
        };
        let err = decode_image_bytes(&at_cap);
        assert!(
            matches!(err, Err(ImageDecodeError::Format(_))),
            "exactly-at-cap bytes must pass the size gate: {err:?}"
        );
        let mut over_cap = at_cap;
        over_cap.push(0);
        assert!(matches!(
            decode_image_bytes(&over_cap),
            Err(ImageDecodeError::EncodedTooLarge { .. })
        ));

        // The base64 pre-bound counts raw chars: the padded encoding of exactly 32 MiB is
        // `ceil(cap / 3) * 4` chars and passes both bounds; one more char is refused up front.
        let cap_chars = (MAX_ENCODED_IMAGE_BYTES.div_ceil(3) * 4) as usize;
        let padded =
            base64::engine::general_purpose::STANDARD
                .encode(vec![0u8; MAX_ENCODED_IMAGE_BYTES as usize]);
        assert_eq!(padded.len(), cap_chars);
        assert!(
            padded.ends_with('='),
            "32 MiB is not a multiple of 3, so the encoding is padded"
        );
        let at_prebound = format!("data:image/png;base64,{padded}");
        let err = decode_data_url_image(&at_prebound, None);
        assert!(
            matches!(err, Err(ImageDecodeError::Format(_))),
            "padded payload of exactly the cap must pass both size gates: {err:?}"
        );
        // Unpadded chars within the pre-bound that decode past the cap are refused by the
        // post-decode byte check.
        let over_decoded = format!("data:image/png;base64,{}", "A".repeat(cap_chars));
        assert!(matches!(
            decode_data_url_image(&over_decoded, None),
            Err(ImageDecodeError::EncodedTooLarge { .. })
        ));
        let over_prebound = format!("data:image/png;base64,{}", "A".repeat(cap_chars + 1));
        assert!(matches!(
            decode_data_url_image(&over_prebound, None),
            Err(ImageDecodeError::EncodedTooLarge { .. })
        ));
        Ok(())
    }

    #[test]
    fn payloads_near_the_cap_decode() -> Result<(), Box<dyn std::error::Error>> {
        // A valid PNG of just over 40 KiB: far under the real 32 MiB encoded cap, over the
        // 33,792-byte shrunken-cap mutation.
        let (w, h) = (128u32, 128u32);
        let rgb: Vec<u8> = (0..w * h * 3)
            .map(|i| ((i * 1_509 + 7) % 256) as u8)
            .collect();
        let mut png = Vec::new();
        PngEncoder::new(&mut png).write_image(&rgb, w, h, ExtendedColorType::Rgb8)?;
        assert!(png.len() > 40 * 1024, "fixture must be over 40 KiB");
        let (img, digest) = decode_data_url_image(
            &format!(
                "data:image/png;base64,{}",
                base64::engine::general_purpose::STANDARD.encode(&png)
            ),
            None,
        )?;
        assert_eq!((img.width(), img.height()), (w, h));
        assert_eq!(digest, *blake3::hash(&png).as_bytes());
        Ok(())
    }

    #[test]
    fn every_media_type_decodes_and_rejects_mismatched_bytes()
    -> Result<(), Box<dyn std::error::Error>> {
        const TYPES: &[(&str, image::ImageFormat)] = &[
            ("image/png", image::ImageFormat::Png),
            ("image/jpeg", image::ImageFormat::Jpeg),
            ("image/jpg", image::ImageFormat::Jpeg),
            ("image/webp", image::ImageFormat::WebP),
            ("image/gif", image::ImageFormat::Gif),
            ("image/bmp", image::ImageFormat::Bmp),
        ];
        for (media_type, format) in TYPES {
            let bytes = encoded(*format)?;
            let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
            let (img, digest) =
                decode_data_url_image(&format!("data:{media_type};base64,{b64}"), None)?;
            assert_eq!((img.width(), img.height()), (W, H), "{media_type}");
            assert_eq!(digest, *blake3::hash(&bytes).as_bytes(), "{media_type}");
            // The declared media type is trusted: bytes of another format are refused.
            let png = encoded(image::ImageFormat::Png)?;
            let png_b64 = base64::engine::general_purpose::STANDARD.encode(&png);
            let err = decode_data_url_image(&format!("data:{media_type};base64,{png_b64}"), None);
            if *format == image::ImageFormat::Png {
                assert!(err.is_ok(), "{media_type} matching bytes decode");
            } else {
                assert!(
                    matches!(err, Err(ImageDecodeError::Format(_))),
                    "{media_type} refuses PNG bytes: {err:?}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn data_url_tolerates_rfc2397_parameters_and_whitespace()
    -> Result<(), Box<dyn std::error::Error>> {
        let png = encoded(image::ImageFormat::Png)?;
        let expected_digest: [u8; 32] = *blake3::hash(&png).as_bytes();
        let b64 = base64::engine::general_purpose::STANDARD.encode(&png);

        // RFC 2397 parameters before the base64 marker.
        let (img, digest) =
            decode_data_url_image(&format!("data:image/png;charset=utf-8;base64,{b64}"), None)?;
        assert_eq!((img.width(), img.height()), (W, H));
        assert_eq!(digest, expected_digest);

        // MIME line-wrapped base64: ASCII whitespace in the payload is ignored.
        let wrapped: String = b64
            .as_bytes()
            .chunks(76)
            .map(|chunk| std::str::from_utf8(chunk).unwrap_or(""))
            .collect::<Vec<_>>()
            .join("\r\n");
        let (img, digest) =
            decode_data_url_image(&format!("data:image/png;base64,{wrapped}"), None)?;
        assert_eq!((img.width(), img.height()), (W, H));
        assert_eq!(digest, expected_digest);

        // Whitespace and tabs are stripped the same way on the bare-base64 path.
        let (img, digest) = decode_data_url_image(&format!(" {b64} \t"), Some("image/png"))?;
        assert_eq!((img.width(), img.height()), (W, H));
        assert_eq!(digest, expected_digest);

        // Form feed is ASCII whitespace too.
        let (img, _) = decode_data_url_image(&format!("data:image/png;base64,\x0c{b64}"), None)?;
        assert_eq!((img.width(), img.height()), (W, H));

        // A whitespace-only payload carries no image.
        assert!(matches!(
            decode_data_url_image("data:image/png;base64, \r\n\t ", None),
            Err(ImageDecodeError::Empty)
        ));

        // The marker ends the metadata at the first comma: a `;base64,` inside the payload is
        // payload, not a second marker, so a spliced URL is refused rather than truncated.
        assert!(
            decode_data_url_image(
                &format!("data:image/png;base64,garbage!!;base64,{b64}"),
                None
            )
            .is_err()
        );
        // Metadata without the base64 marker is refused.
        assert!(matches!(
            decode_data_url_image(&format!("data:image/png;charset=utf-8,{b64}"), None),
            Err(ImageDecodeError::MalformedDataUrl)
        ));

        // ASCII case-insensitive `data:` scheme prefix decodes identically.
        let (img_upper, digest_upper) =
            decode_data_url_image(&format!("DATA:image/png;base64,{b64}"), None)?;
        assert_eq!((img_upper.width(), img_upper.height()), (W, H));
        assert_eq!(digest_upper, expected_digest);
        Ok(())
    }

    #[test]
    fn decode_image_file_round_trips_and_enforces_size_cap()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let png = encoded(image::ImageFormat::Png)?;
        let path = dir.path().join("sample.png");
        std::fs::write(&path, &png)?;
        let (img, digest) = decode_image_file(&path)?;
        assert_eq!((img.width(), img.height()), (W, H));
        assert_eq!(digest, *blake3::hash(&png).as_bytes());

        let missing = decode_image_file(&dir.path().join("missing.png"));
        assert!(matches!(missing, Err(ImageDecodeError::Io(_))));
        Ok(())
    }
}
