//! Bounded image decoding for multimodal inputs: magic-detected PNG, JPEG, WebP, GIF (first
//! frame), and BMP files, plus `data:` URL and bare base64 payloads, into validated
//! [`RgbImage`]s with a BLAKE3 digest of the encoded bytes for cache-key derivation.
//!
//! Both limits below are enforced before large allocations happen: the encoded cap bounds the
//! base64 payload before it is decoded, and the pixel cap is handed to the decoders as an
//! allocation limit so a decompression bomb fails cleanly instead of materializing.

use std::io::Cursor;

use base64::Engine as _;
use fwe_core::glm5_vision::RgbImage;
use image::ImageReader;

/// Hard cap on one encoded image file (32 MiB), enforced before base64 decoding allocates.
pub const MAX_ENCODED_IMAGE_BYTES: u64 = 32 * 1024 * 1024;

/// Hard cap on decoded image pixels (64 Mpx, 192 MiB as RGB8); enforced by the decoders before
/// the full pixel buffer is allocated and re-checked on the decoded image.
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
        }
    }
}

impl std::error::Error for ImageDecodeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Base64(err) => Some(err),
            Self::ValidatedImage(err) => Some(err),
            Self::Format(err) => Some(err),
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

/// Decoder limits rejecting any image whose decoded buffer would exceed the pixel cap, applied
/// before the decoders materialize their output.
fn decode_limits() -> image::Limits {
    let mut limits = image::Limits::default();
    limits.max_image_width = None;
    limits.max_image_height = None;
    limits.max_alloc = Some(MAX_DECODED_IMAGE_PIXELS * 3);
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

/// Decodes an image from a `data:image/<fmt>;base64,<payload>` URL, or from a bare base64
/// payload when `media_type_hint` supplies the format (the Anthropic and OpenAI request
/// shapes respectively). Returns the decoded image plus the BLAKE3 digest of the raw decoded
/// image bytes, the stable key for prompt-cache and checkpoint prefixing.
pub fn decode_data_url_image(
    data_url_or_b64: &str,
    media_type_hint: Option<&str>,
) -> Result<(RgbImage, [u8; 32]), ImageDecodeError> {
    let (media_type, payload) = match data_url_or_b64.strip_prefix("data:") {
        Some(rest) => {
            let (media_type, payload) = rest
                .split_once(';')
                .ok_or(ImageDecodeError::MalformedDataUrl)?;
            let payload = payload
                .strip_prefix("base64,")
                .ok_or(ImageDecodeError::MalformedDataUrl)?;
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

    // Bound the decoded size from the base64 length before the decoder allocates: every 4
    // base64 chars carry at most 3 bytes.
    let encoded_cap_chars = MAX_ENCODED_IMAGE_BYTES / 3 * 4 + 3;
    if payload.len() as u64 > encoded_cap_chars {
        return Err(ImageDecodeError::EncodedTooLarge {
            actual: payload.len() as u64,
        });
    }
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(payload)
        .or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(payload))?;
    if bytes.len() as u64 > MAX_ENCODED_IMAGE_BYTES {
        return Err(ImageDecodeError::EncodedTooLarge {
            actual: bytes.len() as u64,
        });
    }
    let digest = *blake3::hash(&bytes).as_bytes();
    let mut reader = ImageReader::with_format(Cursor::new(&bytes), format);
    reader.limits(decode_limits());
    Ok((into_rgb_image(reader.decode()?)?, digest))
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
}
