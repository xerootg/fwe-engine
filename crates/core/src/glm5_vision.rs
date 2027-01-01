//! GLM-5.3-Flash vision preprocessing: canvas fitting, Pillow-compatible bicubic resampling,
//! planar normalization, and the merge-block-major position ids the tower consumes.
//!
//! The pipeline mirrors the reference `glm5v` image preprocessor: the source image is scaled to
//! a content rectangle that fits a ceil-aligned black canvas, the canvas is bounded by a pixel
//! budget expressed in single-frame pixels, and the result is normalized into channel planes.
//! Resampling is the Pillow-compatible separable bicubic filter with 22-bit fixed-point
//! coefficients (`a = -0.5`), so outputs match the reference bit-for-bit.

use core::fmt;

/// Fixed-point fractional bits of the resampler (`32 - 8 - 2`: i32 accumulators over u8 pixels
/// with two guard bits).
const PRECISION_BITS: u32 = 22;

/// Rounding bias of one fixed-point accumulation (`0.5` in `PRECISION_BITS` arithmetic).
const ACCUMULATOR_BIAS: i32 = 1 << (PRECISION_BITS - 1);

/// Largest side a resize target may have, matching the reference resampler's guard.
const MAX_RESIZE_SIDE: u32 = 65_536;

/// Why a [`Glm5VisionConfig`] could not be built or an image could not be preprocessed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Glm5VisionError {
    /// A size that must be positive is zero.
    ZeroSize(&'static str),
    /// `embedding_length` is not divisible by `head_count`.
    HeadDimIndivisible {
        embedding_length: u32,
        head_count: u32,
    },
    /// The per-head width is not a multiple of four, as the 2D axial RoPE layout requires.
    HeadDimNotQuad { head_dim: u32 },
    /// The minimum pixel budget is below one aligned merge block.
    MinPixelsBelowBlock { min_pixels: u64, block: u64 },
    /// The maximum pixel budget is below the minimum pixel budget.
    MaxPixelsBelowMin { max_pixels: u64, min_pixels: u64 },
    /// A value that must be strictly positive is not.
    NonPositive(&'static str),
    /// A normalization constant is not finite.
    NonFinite(&'static str),
    /// A per-channel normalization standard deviation is not strictly positive.
    NonPositiveStd(usize),
    /// An image's pixel buffer does not hold exactly `width * height * 3` bytes.
    PixelBufferLength {
        width: u32,
        height: u32,
        actual: usize,
    },
    /// Canvas geometry left the integer domain (absurd pixel budgets or overflow).
    GeometryOverflow(&'static str),
    /// A resize target is zero-sided or beyond the resampler's guard.
    ResizeTarget { width: u32, height: u32 },
    /// A computed buffer does not hold the length its geometry requires.
    Length {
        what: &'static str,
        expected: usize,
        actual: usize,
    },
}

impl fmt::Display for Glm5VisionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroSize(what) => write!(f, "{what} must be positive"),
            Self::HeadDimIndivisible {
                embedding_length,
                head_count,
            } => write!(
                f,
                "embedding length {embedding_length} is not divisible by head count {head_count}"
            ),
            Self::HeadDimNotQuad { head_dim } => {
                write!(f, "head dimension {head_dim} is not a multiple of four")
            }
            Self::MinPixelsBelowBlock { min_pixels, block } => write!(
                f,
                "image_min_pixels {min_pixels} is below one aligned merge block ({block})"
            ),
            Self::MaxPixelsBelowMin {
                max_pixels,
                min_pixels,
            } => write!(
                f,
                "image_max_pixels {max_pixels} is below image_min_pixels {min_pixels}"
            ),
            Self::NonPositive(what) => write!(f, "{what} must be positive"),
            Self::NonFinite(what) => write!(f, "{what} must be finite"),
            Self::NonPositiveStd(channel) => {
                write!(f, "image_std[{channel}] must be positive")
            }
            Self::PixelBufferLength {
                width,
                height,
                actual,
            } => write!(
                f,
                "RGB buffer holds {actual} bytes, {width}x{height} needs {}",
                u64::from(*width) * u64::from(*height) * 3
            ),
            Self::GeometryOverflow(what) => write!(f, "{what} overflows the canvas geometry"),
            Self::ResizeTarget { width, height } => write!(
                f,
                "resize target {width}x{height} is out of range (max {MAX_RESIZE_SIDE})"
            ),
            Self::Length {
                what,
                expected,
                actual,
            } => write!(f, "{what}: expected {expected} values, got {actual}"),
        }
    }
}

impl std::error::Error for Glm5VisionError {}

/// Validated vision-tower configuration of a `glm5v` multimodal projector.
///
/// Every field is checked at construction; the production values are the ones the reference
/// `mmproj-BF16` checkpoint carries.
#[derive(Debug, Clone, PartialEq)]
pub struct Glm5VisionConfig {
    patch_size: u32,
    spatial_merge_size: u32,
    image_size: u32,
    embedding_length: u32,
    feed_forward_length: u32,
    block_count: u32,
    head_count: u32,
    projection_dim: u32,
    merger_ffn_length: u32,
    image_min_pixels: u64,
    image_max_pixels: u64,
    swiglu_clamp: f32,
    layer_norm_eps: f32,
    rope_theta: f32,
    image_mean: [f32; 3],
    image_std: [f32; 3],
}

impl Glm5VisionConfig {
    /// Validates every invariant and builds the configuration.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        patch_size: u32,
        spatial_merge_size: u32,
        image_size: u32,
        embedding_length: u32,
        feed_forward_length: u32,
        block_count: u32,
        head_count: u32,
        projection_dim: u32,
        merger_ffn_length: u32,
        image_min_pixels: u64,
        image_max_pixels: u64,
        swiglu_clamp: f32,
        layer_norm_eps: f32,
        rope_theta: f32,
        image_mean: [f32; 3],
        image_std: [f32; 3],
    ) -> Result<Self, Glm5VisionError> {
        if patch_size == 0 {
            return Err(Glm5VisionError::ZeroSize("patch size"));
        }
        if spatial_merge_size == 0 {
            return Err(Glm5VisionError::ZeroSize("spatial merge size"));
        }
        if image_size == 0 {
            return Err(Glm5VisionError::ZeroSize("image size"));
        }
        if embedding_length == 0 {
            return Err(Glm5VisionError::ZeroSize("embedding length"));
        }
        if feed_forward_length == 0 {
            return Err(Glm5VisionError::ZeroSize("feed-forward length"));
        }
        if block_count == 0 {
            return Err(Glm5VisionError::ZeroSize("block count"));
        }
        if head_count == 0 {
            return Err(Glm5VisionError::ZeroSize("head count"));
        }
        if projection_dim == 0 {
            return Err(Glm5VisionError::ZeroSize("projection dimension"));
        }
        if merger_ffn_length == 0 {
            return Err(Glm5VisionError::ZeroSize("merger feed-forward length"));
        }
        if !embedding_length.is_multiple_of(head_count) {
            return Err(Glm5VisionError::HeadDimIndivisible {
                embedding_length,
                head_count,
            });
        }
        let head_dim = embedding_length / head_count;
        if !head_dim.is_multiple_of(4) {
            return Err(Glm5VisionError::HeadDimNotQuad { head_dim });
        }
        let block = u64::from(patch_size) * u64::from(spatial_merge_size);
        let block = block
            .checked_mul(block)
            .ok_or(Glm5VisionError::GeometryOverflow("patch-size product"))?;
        if image_min_pixels < block {
            return Err(Glm5VisionError::MinPixelsBelowBlock {
                min_pixels: image_min_pixels,
                block,
            });
        }
        if image_max_pixels < image_min_pixels {
            return Err(Glm5VisionError::MaxPixelsBelowMin {
                max_pixels: image_max_pixels,
                min_pixels: image_min_pixels,
            });
        }
        if !swiglu_clamp.is_finite() || swiglu_clamp <= 0.0 {
            return Err(Glm5VisionError::NonPositive("swiglu clamp"));
        }
        if !layer_norm_eps.is_finite() || layer_norm_eps <= 0.0 {
            return Err(Glm5VisionError::NonPositive("layer-norm epsilon"));
        }
        if !rope_theta.is_finite() || rope_theta <= 0.0 {
            return Err(Glm5VisionError::NonPositive("RoPE theta"));
        }
        if image_mean.iter().any(|v| !v.is_finite()) {
            return Err(Glm5VisionError::NonFinite("image mean"));
        }
        for (channel, &std) in image_std.iter().enumerate() {
            if !std.is_finite() {
                return Err(Glm5VisionError::NonFinite("image std"));
            }
            if std <= 0.0 {
                return Err(Glm5VisionError::NonPositiveStd(channel));
            }
        }
        Ok(Self {
            patch_size,
            spatial_merge_size,
            image_size,
            embedding_length,
            feed_forward_length,
            block_count,
            head_count,
            projection_dim,
            merger_ffn_length,
            image_min_pixels,
            image_max_pixels,
            swiglu_clamp,
            layer_norm_eps,
            rope_theta,
            image_mean,
            image_std,
        })
    }

    /// Width and height of one input patch in pixels (production `14`).
    pub const fn patch_size(&self) -> u32 {
        self.patch_size
    }

    /// Side of the 2x2 (production) patch merge, in patches.
    pub const fn spatial_merge_size(&self) -> u32 {
        self.spatial_merge_size
    }

    /// Reference warm-up image side (production `448`); dynamic canvases are not bound to it.
    pub const fn image_size(&self) -> u32 {
        self.image_size
    }

    /// Vision hidden width (production `1024`).
    pub const fn embedding_length(&self) -> u32 {
        self.embedding_length
    }

    /// Vision MLP width (production `4096`).
    pub const fn feed_forward_length(&self) -> u32 {
        self.feed_forward_length
    }

    /// Vision block count (production `24`).
    pub const fn block_count(&self) -> u32 {
        self.block_count
    }

    /// Attention head count (production `16`).
    pub const fn head_count(&self) -> u32 {
        self.head_count
    }

    /// Per-head width, `embedding_length / head_count` (production `64`).
    pub const fn head_dim(&self) -> u32 {
        self.embedding_length / self.head_count
    }

    /// Width of the vectors the projector feeds into the text model (production `4096`); a
    /// paired text model's embedding width must match.
    pub const fn projection_dim(&self) -> u32 {
        self.projection_dim
    }

    /// Merger MLP width, the inner dimension of `mm.gate` / `mm.up` / `mm.down`
    /// (production `10240`).
    pub const fn merger_ffn_length(&self) -> u32 {
        self.merger_ffn_length
    }

    /// Single-frame pixel floor of the canvas budget (production `12_544`, sixteen tokens).
    pub const fn image_min_pixels(&self) -> u64 {
        self.image_min_pixels
    }

    /// Single-frame pixel ceiling of the canvas budget (production `6_272_000`, 8000 tokens).
    pub const fn image_max_pixels(&self) -> u64 {
        self.image_max_pixels
    }

    /// Clamp of the vision SwiGLU activations (production `10.0`).
    pub const fn swiglu_clamp(&self) -> f32 {
        self.swiglu_clamp
    }

    /// Epsilon of the vision layer norms (production `1e-5`).
    pub const fn layer_norm_eps(&self) -> f32 {
        self.layer_norm_eps
    }

    /// Base of the 2D axial vision RoPE (production `10_000.0`).
    pub const fn rope_theta(&self) -> f32 {
        self.rope_theta
    }

    /// Per-channel normalization means.
    pub const fn image_mean(&self) -> [f32; 3] {
        self.image_mean
    }

    /// Per-channel normalization standard deviations.
    pub const fn image_std(&self) -> [f32; 3] {
        self.image_std
    }

    /// Side in pixels of the block the canvas is aligned to: `patch_size * spatial_merge_size`
    /// (production `28`).
    pub fn align_factor(&self) -> u64 {
        u64::from(self.patch_size) * u64::from(self.spatial_merge_size)
    }
}

/// An interleaved RGB8 image with an exact `width * height * 3` pixel buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbImage {
    width: u32,
    height: u32,
    rgb: Vec<u8>,
}

impl RgbImage {
    /// Takes ownership of `rgb`, checking it holds exactly `width * height * 3` bytes.
    pub fn new(width: u32, height: u32, rgb: Vec<u8>) -> Result<Self, Glm5VisionError> {
        let expected = u64::from(width)
            .checked_mul(u64::from(height))
            .and_then(|px| px.checked_mul(3))
            .ok_or(Glm5VisionError::GeometryOverflow("image pixel count"))?;
        if expected != rgb.len() as u64 {
            return Err(Glm5VisionError::PixelBufferLength {
                width,
                height,
                actual: rgb.len(),
            });
        }
        Ok(Self { width, height, rgb })
    }

    /// Image width in pixels.
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Image height in pixels.
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// The interleaved RGB8 pixels, row-major, three bytes per pixel.
    pub fn pixels(&self) -> &[u8] {
        &self.rgb
    }
}

/// A preprocessed image, ready for the vision tower: the padded canvas in channel-plane
/// layout, its geometry, and the merge-block-major position ids.
#[derive(Debug, Clone, PartialEq)]
pub struct PreprocessedGlm5Image {
    canvas_width: u32,
    canvas_height: u32,
    content_width: u32,
    content_height: u32,
    n_patches_x: u32,
    n_patches_y: u32,
    n_output_tokens: u32,
    planar_rgb: Vec<f32>,
    positions: Vec<i32>,
}

impl PreprocessedGlm5Image {
    #[allow(clippy::too_many_arguments)]
    fn new(
        canvas_width: u32,
        canvas_height: u32,
        content_width: u32,
        content_height: u32,
        patch_size: u32,
        spatial_merge_size: u32,
        planar_rgb: Vec<f32>,
        positions: Vec<i32>,
    ) -> Result<Self, Glm5VisionError> {
        let pixels = u64::from(canvas_width) * u64::from(canvas_height);
        let expected_planar = pixels
            .checked_mul(3)
            .ok_or(Glm5VisionError::GeometryOverflow("canvas pixel count"))?;
        if expected_planar != planar_rgb.len() as u64 {
            return Err(Glm5VisionError::Length {
                what: "planar canvas",
                expected: usize::try_from(expected_planar).unwrap_or(usize::MAX),
                actual: planar_rgb.len(),
            });
        }
        let n_patches_x = u64::from(canvas_width) / u64::from(patch_size);
        let n_patches_y = u64::from(canvas_height) / u64::from(patch_size);
        let n_patches = n_patches_x
            .checked_mul(n_patches_y)
            .ok_or(Glm5VisionError::GeometryOverflow("patch count"))?;
        let merge_sq = u64::from(spatial_merge_size) * u64::from(spatial_merge_size);
        if n_patches % merge_sq != 0 || n_patches > u64::from(u32::MAX) {
            return Err(Glm5VisionError::GeometryOverflow("merge-block count"));
        }
        let n_output_tokens = (n_patches / merge_sq) as u32;
        let expected_positions = n_patches
            .checked_mul(4)
            .ok_or(Glm5VisionError::GeometryOverflow("position count"))?;
        if expected_positions != positions.len() as u64 {
            return Err(Glm5VisionError::Length {
                what: "position ids",
                expected: usize::try_from(expected_positions).unwrap_or(usize::MAX),
                actual: positions.len(),
            });
        }
        Ok(Self {
            canvas_width,
            canvas_height,
            content_width,
            content_height,
            n_patches_x: u32::try_from(n_patches_x).unwrap_or(u32::MAX),
            n_patches_y: u32::try_from(n_patches_y).unwrap_or(u32::MAX),
            n_output_tokens,
            planar_rgb,
            positions,
        })
    }

    /// Canvas width in pixels, a multiple of the alignment factor.
    pub const fn canvas_width(&self) -> u32 {
        self.canvas_width
    }

    /// Canvas height in pixels, a multiple of the alignment factor.
    pub const fn canvas_height(&self) -> u32 {
        self.canvas_height
    }

    /// Width of the rescaled content in the canvas top-left corner; the rest is black padding.
    pub const fn content_width(&self) -> u32 {
        self.content_width
    }

    /// Height of the rescaled content in the canvas top-left corner.
    pub const fn content_height(&self) -> u32 {
        self.content_height
    }

    /// Patch-grid columns of the canvas.
    pub const fn n_patches_x(&self) -> u32 {
        self.n_patches_x
    }

    /// Patch-grid rows of the canvas.
    pub const fn n_patches_y(&self) -> u32 {
        self.n_patches_y
    }

    /// Embedding rows the projector emits: one per merge block of `spatial_merge_size^2`
    /// patches.
    pub const fn n_output_tokens(&self) -> u32 {
        self.n_output_tokens
    }

    /// Normalized planes laid out `[channel][y * canvas_width + x]`, channel `0` red,
    /// channel `1` green, channel `2` blue, each plane `canvas_width * canvas_height` long.
    pub fn planar_rgb(&self) -> &[f32] {
        &self.planar_rgb
    }

    /// Position ids of length `4 * n_patches`, merge-block-major: the four patches of a merge
    /// block are consecutive, and the four sections hold `(y, x, y, x)`.
    pub fn positions(&self) -> &[i32] {
        &self.positions
    }
}

/// Runs the full `glm5v` image preprocessing: canvas sizing, bicubic resampling, top-left
/// compositing onto the black canvas, planar normalization, and position ids.
pub fn preprocess_glm5_image(
    img: &RgbImage,
    cfg: &Glm5VisionConfig,
) -> Result<PreprocessedGlm5Image, Glm5VisionError> {
    let geometry = plan_canvas_geometry(img, cfg)?;

    let content = resize_bicubic(img, geometry.content_w, geometry.content_h)?;

    let canvas_w = usize::try_from(geometry.canvas_w)
        .ok()
        .ok_or(Glm5VisionError::GeometryOverflow("canvas width"))?;
    let canvas_h = usize::try_from(geometry.canvas_h)
        .ok()
        .ok_or(Glm5VisionError::GeometryOverflow("canvas height"))?;
    let plane_len = canvas_w
        .checked_mul(canvas_h)
        .ok_or(Glm5VisionError::GeometryOverflow("canvas pixel count"))?;
    let mut canvas = vec![
        0u8;
        plane_len
            .checked_mul(3)
            .ok_or(Glm5VisionError::GeometryOverflow("canvas pixel count"))?
    ];
    let content_row = geometry.content_w as usize * 3;
    for y in 0..geometry.content_h {
        let src = y as usize * content_row;
        let dst = y as usize * canvas_w * 3;
        canvas[dst..dst + content_row].copy_from_slice(&content.rgb[src..src + content_row]);
    }

    let mut planar = vec![0.0f32; 3 * plane_len];
    for (channel, plane) in planar.chunks_exact_mut(plane_len).enumerate() {
        let mean = cfg.image_mean[channel];
        let std = cfg.image_std[channel];
        for (dst, px) in plane.iter_mut().zip(canvas.as_chunks::<3>().0) {
            *dst = (f32::from(px[channel]) / 255.0 - mean) / std;
        }
    }

    let patch = u64::from(cfg.patch_size);
    let n_patches_x = u64::from(geometry.canvas_w) / patch;
    let n_patches_y = u64::from(geometry.canvas_h) / patch;
    let n_patches = n_patches_x
        .checked_mul(n_patches_y)
        .ok_or(Glm5VisionError::GeometryOverflow("patch count"))?;
    let positions =
        merge_block_positions(n_patches, n_patches_x, n_patches_y, cfg.spatial_merge_size)?;

    PreprocessedGlm5Image::new(
        geometry.canvas_w,
        geometry.canvas_h,
        geometry.content_w,
        geometry.content_h,
        cfg.patch_size,
        cfg.spatial_merge_size,
        planar,
        positions,
    )
}

/// Canvas and content geometry of one preprocessing run, in pixels.
struct CanvasGeometry {
    canvas_w: u32,
    canvas_h: u32,
    content_w: u32,
    content_h: u32,
}

/// Reproduces the reference canvas sizing: ceil-align both sides to
/// `patch_size * spatial_merge_size`, upscale when the aligned canvas undershoots the pixel
/// floor, binary-search the largest aligned canvas within the pixel ceiling otherwise, then
/// fit the content into the canvas without upscaling (unless below the floor).
fn plan_canvas_geometry(
    img: &RgbImage,
    cfg: &Glm5VisionConfig,
) -> Result<CanvasGeometry, Glm5VisionError> {
    let factor = i64::try_from(cfg.align_factor())
        .map_err(|_| Glm5VisionError::GeometryOverflow("alignment factor"))?;
    let min_px = i64::try_from(cfg.image_min_pixels)
        .map_err(|_| Glm5VisionError::GeometryOverflow("image_min_pixels"))?;
    let max_px = i64::try_from(cfg.image_max_pixels)
        .map_err(|_| Glm5VisionError::GeometryOverflow("image_max_pixels"))?;
    let height = i64::from(img.height());
    let width = i64::from(img.width());

    let align = |v: i64| -> Result<i64, Glm5VisionError> {
        v.checked_add(factor - 1)
            .ok_or(Glm5VisionError::GeometryOverflow("aligned side"))
            .map(|v| v / factor * factor)
    };

    let mut canvas_h = align(i64::from(img.height()))?;
    let mut canvas_w = align(i64::from(img.width()))?;

    if canvas_h
        .checked_mul(canvas_w)
        .ok_or(Glm5VisionError::GeometryOverflow("canvas pixel count"))?
        < min_px
    {
        let scale = (min_px as f64 / (height * width) as f64).sqrt();
        canvas_h = align(1.max(ceil_to_i64(height as f64 * scale)))?;
        canvas_w = align(1.max(ceil_to_i64(width as f64 * scale)))?;
    }

    if canvas_h
        .checked_mul(canvas_w)
        .ok_or(Glm5VisionError::GeometryOverflow("canvas pixel count"))?
        > max_px
    {
        // Largest content height whose aligned canvas still fits the budget.
        let mut lo = 1i64;
        let mut hi = height;
        let mut best_h = factor;
        let mut best_w = factor;
        while lo <= hi {
            let ch = (lo + hi) / 2;
            let cw = 1.max(width * ch / height);
            let ah = align(ch)?;
            let aw = align(cw)?;
            if ah
                .checked_mul(aw)
                .map(|pixels| pixels <= max_px)
                .unwrap_or(false)
            {
                best_h = ah;
                best_w = aw;
                lo = ch + 1;
            } else {
                hi = ch - 1;
            }
        }
        canvas_h = best_h;
        canvas_w = best_w;
    }

    let mut scale = (canvas_h as f64 / height as f64).min(canvas_w as f64 / width as f64);
    if height * width >= min_px {
        scale = scale.min(1.0);
    }
    let content_h = 1.max(canvas_h.min(floor_to_i64(height as f64 * scale)));
    let content_w = 1.max(canvas_w.min(floor_to_i64(width as f64 * scale)));

    Ok(CanvasGeometry {
        canvas_w: u32::try_from(canvas_w)
            .map_err(|_| Glm5VisionError::GeometryOverflow("canvas width"))?,
        canvas_h: u32::try_from(canvas_h)
            .map_err(|_| Glm5VisionError::GeometryOverflow("canvas height"))?,
        content_w: u32::try_from(content_w)
            .map_err(|_| Glm5VisionError::GeometryOverflow("content width"))?,
        content_h: u32::try_from(content_h)
            .map_err(|_| Glm5VisionError::GeometryOverflow("content height"))?,
    })
}

/// `f64.ceil()` as `i64`, saturating like the reference's cast instead of wrapping.
fn ceil_to_i64(v: f64) -> i64 {
    if v >= i64::MAX as f64 {
        i64::MAX
    } else if v <= i64::MIN as f64 {
        i64::MIN
    } else {
        v.ceil() as i64
    }
}

/// `f64.floor()` as `i64`, saturating like the reference's cast instead of wrapping.
fn floor_to_i64(v: f64) -> i64 {
    if v >= i64::MAX as f64 {
        i64::MAX
    } else if v <= i64::MIN as f64 {
        i64::MIN
    } else {
        v.floor() as i64
    }
}

/// Merge-block-major position ids: for every merge block in row-major block order, its four
/// patches in row-major order, with the four sections holding `(y, x, y, x)`.
fn merge_block_positions(
    n_patches: u64,
    n_patches_x: u64,
    n_patches_y: u64,
    spatial_merge_size: u32,
) -> Result<Vec<i32>, Glm5VisionError> {
    let merge = u64::from(spatial_merge_size);
    let total = n_patches
        .checked_mul(4)
        .ok_or(Glm5VisionError::GeometryOverflow("position count"))?;
    let n = usize::try_from(n_patches).map_err(|_| Glm5VisionError::GeometryOverflow("patches"))?;
    let mut positions = vec![
        0i32;
        usize::try_from(total)
            .map_err(|_| Glm5VisionError::GeometryOverflow("position count"))?
    ];
    let mut ptr = 0usize;
    for ty in 0..n_patches_y / merge {
        for tx in 0..n_patches_x / merge {
            for dy in 0..merge {
                for dx in 0..merge {
                    let y = (ty * merge + dy) as i32;
                    let x = (tx * merge + dx) as i32;
                    positions[ptr] = y;
                    positions[n + ptr] = x;
                    positions[2 * n + ptr] = y;
                    positions[3 * n + ptr] = x;
                    ptr += 1;
                }
            }
        }
    }
    Ok(positions)
}

/// One resampling axis: the contributing source range and fixed-point weight of every
/// destination pixel.
struct AxisCoeffs {
    xmin: Vec<u32>,
    xcnt: Vec<u32>,
    /// `ksize` fixed-point weights per destination pixel, `1 << PRECISION_BITS` == 1.0.
    weights: Vec<i32>,
    ksize: usize,
}

/// Bicubic filter kernel with the Pillow parameterization `a = -0.5`.
fn bicubic_weight(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

/// Precomputes the normalized 22-bit fixed-point filter coefficients of one axis, matching the
/// reference resampler's double arithmetic term for term.
fn precompute_weights(in_size: u32, out_size: u32) -> AxisCoeffs {
    let in_size = i64::from(in_size);
    let out_size = i64::from(out_size);
    let scale = in_size as f64 / out_size as f64;
    // When upsampling, keep the filter at full sharpness instead of widening it.
    let filterscale = scale.max(1.0);
    let support = 2.0 * filterscale;
    let ksize = (support.ceil() as usize) * 2 + 1;
    let ss = 1.0 / filterscale;

    let mut coeffs = AxisCoeffs {
        xmin: Vec::with_capacity(out_size as usize),
        xcnt: Vec::with_capacity(out_size as usize),
        weights: vec![0; out_size as usize * ksize],
        ksize,
    };
    let mut pre_weights = vec![0.0f64; out_size as usize * ksize];
    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let mut xmin = (center - support + 0.5) as i64;
        if xmin < 0 {
            xmin = 0;
        }
        let mut xmax = (center + support + 0.5) as i64;
        if xmax > in_size {
            xmax = in_size;
        }
        let xcnt = (xmax - xmin).max(0) as usize;

        let row = &mut pre_weights[xx as usize * ksize..][..ksize];
        let mut ww = 0.0f64;
        for (x, w) in row.iter_mut().take(xcnt).enumerate() {
            let v = bicubic_weight((x as f64 + xmin as f64 - center + 0.5) * ss);
            *w = v;
            ww += v;
        }
        for w in row.iter_mut().take(xcnt) {
            if ww != 0.0 {
                *w /= ww;
            }
        }
        // Fixed-point conversion: add +/- 0.5 and truncate toward zero.
        for (dst, w) in coeffs.weights[xx as usize * ksize..][..xcnt]
            .iter_mut()
            .zip(row.iter().take(xcnt))
        {
            let rounded = w * f64::from(1u32 << PRECISION_BITS) + if *w < 0.0 { -0.5 } else { 0.5 };
            *dst = rounded as i32;
        }

        coeffs.xmin.push(xmin as u32);
        coeffs.xcnt.push(xcnt as u32);
    }
    coeffs
}

/// Clamps a shifted fixed-point accumulator into a pixel value.
fn clip8(v: i32) -> u8 {
    if v <= 0 {
        0
    } else if v >= 255 {
        255
    } else {
        v as u8
    }
}

/// Horizontal pass: resamples width to `out_nx`, preserving height, on interleaved RGB8.
fn resample_horizontal(src: &[u8], in_nx: usize, in_ny: usize, c: &AxisCoeffs) -> Vec<u8> {
    let out_nx = c.xmin.len();
    let mut out = vec![0u8; out_nx * in_ny * 3];
    for yy in 0..in_ny {
        let src_row = &src[yy * in_nx * 3..][..in_nx * 3];
        let dst_row = &mut out[yy * out_nx * 3..][..out_nx * 3];
        for (xx, dst) in dst_row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let xmin = c.xmin[xx] as usize;
            let xcnt = c.xcnt[xx] as usize;
            let ks = &c.weights[xx * c.ksize..][..xcnt];
            let (mut s0, mut s1, mut s2) = (ACCUMULATOR_BIAS, ACCUMULATOR_BIAS, ACCUMULATOR_BIAS);
            for (k, &w) in ks.iter().enumerate() {
                let p = &src_row[(xmin + k) * 3..][..3];
                s0 = s0.wrapping_add(i32::from(p[0]).wrapping_mul(w));
                s1 = s1.wrapping_add(i32::from(p[1]).wrapping_mul(w));
                s2 = s2.wrapping_add(i32::from(p[2]).wrapping_mul(w));
            }
            dst[0] = clip8(s0 >> PRECISION_BITS);
            dst[1] = clip8(s1 >> PRECISION_BITS);
            dst[2] = clip8(s2 >> PRECISION_BITS);
        }
    }
    out
}

/// Vertical pass: resamples height to `out_ny`, preserving width, on interleaved RGB8.
fn resample_vertical(src: &[u8], in_nx: usize, out_ny: usize, c: &AxisCoeffs) -> Vec<u8> {
    let row = in_nx * 3;
    let mut out = vec![0u8; row * out_ny];
    let mut acc = vec![0i32; row];
    for yy in 0..out_ny {
        acc.iter_mut().for_each(|a| *a = ACCUMULATOR_BIAS);
        let ymin = c.xmin[yy] as usize;
        let ycnt = c.xcnt[yy] as usize;
        let ks = &c.weights[yy * c.ksize..][..ycnt];
        for (y, &w) in ks.iter().enumerate() {
            let src_row = &src[(ymin + y) * row..][..row];
            for (a, &s) in acc.iter_mut().zip(src_row) {
                *a = a.wrapping_add(i32::from(s).wrapping_mul(w));
            }
        }
        let dst_row = &mut out[yy * row..][..row];
        for (dst, &a) in dst_row.iter_mut().zip(acc.iter()) {
            *dst = clip8(a >> PRECISION_BITS);
        }
    }
    out
}

/// Separable Pillow-compatible bicubic resample of an RGB8 image; an unchanged size copies.
fn resize_bicubic(src: &RgbImage, dst_w: u32, dst_h: u32) -> Result<RgbImage, Glm5VisionError> {
    if dst_w == 0 || dst_h == 0 || dst_w > MAX_RESIZE_SIDE || dst_h > MAX_RESIZE_SIDE {
        return Err(Glm5VisionError::ResizeTarget {
            width: dst_w,
            height: dst_h,
        });
    }
    if dst_w == src.width && dst_h == src.height {
        return Ok(src.clone());
    }
    let need_horizontal = dst_w != src.width;
    let need_vertical = dst_h != src.height;
    let horiz = need_horizontal.then(|| precompute_weights(src.width, dst_w));
    let vert = need_vertical.then(|| precompute_weights(src.height, dst_h));

    let data = src.pixels();
    let tmp = match &horiz {
        Some(c) => resample_horizontal(data, src.width as usize, src.height as usize, c),
        None => data.to_vec(),
    };
    let mid_w = if need_horizontal { dst_w } else { src.width };
    let out = match &vert {
        Some(c) => resample_vertical(&tmp, mid_w as usize, dst_h as usize, c),
        None => tmp,
    };
    RgbImage::new(dst_w, dst_h, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Production-shaped configuration.
    fn production_config() -> Result<Glm5VisionConfig, Glm5VisionError> {
        Glm5VisionConfig::new(
            14,
            2,
            448,
            1024,
            4096,
            24,
            16,
            4096,
            10_240,
            12_544,
            6_272_000,
            10.0,
            1e-5,
            10_000.0,
            [0.481_454_66, 0.457_827_5, 0.408_210_73],
            [0.268_629_55, 0.261_302_6, 0.275_777_1],
        )
    }

    #[test]
    fn production_config_matches_the_reference_checkpoint() -> Result<(), Glm5VisionError> {
        let cfg = production_config()?;
        assert_eq!(cfg.patch_size(), 14);
        assert_eq!(cfg.spatial_merge_size(), 2);
        assert_eq!(cfg.align_factor(), 28);
        assert_eq!(cfg.head_dim(), 64);
        assert_eq!(cfg.projection_dim(), 4096);
        assert_eq!(cfg.merger_ffn_length(), 10_240);
        assert_eq!(cfg.image_min_pixels(), 12_544);
        assert_eq!(cfg.image_max_pixels(), 6_272_000);
        assert_eq!(cfg.rope_theta(), 10_000.0);
        Ok(())
    }

    #[test]
    fn config_validation_rejects_broken_invariants() {
        // head dim indivisible
        let err = Glm5VisionConfig::new(
            14, 2, 448, 1000, 4096, 24, 16, 4096, 10_240, 12_544, 6_272_000, 10.0, 1e-5, 10_000.0,
            [0.0; 3], [1.0; 3],
        );
        assert!(matches!(
            err,
            Err(Glm5VisionError::HeadDimIndivisible { .. })
        ));
        // head dim not a multiple of four
        let err = Glm5VisionConfig::new(
            14, 2, 448, 62, 4096, 24, 1, 4096, 10_240, 12_544, 6_272_000, 10.0, 1e-5, 10_000.0,
            [0.0; 3], [1.0; 3],
        );
        assert!(matches!(
            err,
            Err(Glm5VisionError::HeadDimNotQuad { head_dim: 62 })
        ));
        // min pixels below one aligned block (28 * 28)
        let err = Glm5VisionConfig::new(
            14, 2, 448, 1024, 4096, 24, 16, 4096, 10_240, 783, 6_272_000, 10.0, 1e-5, 10_000.0,
            [0.0; 3], [1.0; 3],
        );
        assert!(matches!(
            err,
            Err(Glm5VisionError::MinPixelsBelowBlock { .. })
        ));
        // max below min
        let err = Glm5VisionConfig::new(
            14, 2, 448, 1024, 4096, 24, 16, 4096, 10_240, 12_544, 12_543, 10.0, 1e-5, 10_000.0,
            [0.0; 3], [1.0; 3],
        );
        assert!(matches!(
            err,
            Err(Glm5VisionError::MaxPixelsBelowMin { .. })
        ));
        // zero patch size, zero head count, zero eps
        for err in [
            Glm5VisionConfig::new(
                0, 2, 448, 1024, 4096, 24, 16, 4096, 10_240, 12_544, 6_272_000, 10.0, 1e-5,
                10_000.0, [0.0; 3], [1.0; 3],
            ),
            Glm5VisionConfig::new(
                14, 2, 448, 1024, 4096, 24, 0, 4096, 10_240, 12_544, 6_272_000, 10.0, 1e-5,
                10_000.0, [0.0; 3], [1.0; 3],
            ),
            Glm5VisionConfig::new(
                14, 2, 448, 1024, 4096, 24, 16, 4096, 10_240, 12_544, 6_272_000, 10.0, 0.0,
                10_000.0, [0.0; 3], [1.0; 3],
            ),
            Glm5VisionConfig::new(
                14, 2, 448, 1024, 4096, 24, 16, 4096, 10_240, 12_544, 6_272_000, 0.0, 1e-5,
                10_000.0, [0.0; 3], [1.0; 3],
            ),
        ] {
            assert!(matches!(
                err,
                Err(Glm5VisionError::ZeroSize(_) | Glm5VisionError::NonPositive(_))
            ));
        }
        // zero std in any channel, non-finite mean
        for channel in 0..3 {
            let mut std = [0.5; 3];
            std[channel] = 0.0;
            let err = Glm5VisionConfig::new(
                14, 2, 448, 1024, 4096, 24, 16, 4096, 10_240, 12_544, 6_272_000, 10.0, 1e-5,
                10_000.0, [0.0; 3], std,
            );
            assert!(matches!(err, Err(Glm5VisionError::NonPositiveStd(c)) if c == channel));
        }
        let err = Glm5VisionConfig::new(
            14,
            2,
            448,
            1024,
            4096,
            24,
            16,
            4096,
            10_240,
            12_544,
            6_272_000,
            10.0,
            1e-5,
            10_000.0,
            [f32::NAN, 0.0, 0.0],
            [1.0; 3],
        );
        assert!(matches!(err, Err(Glm5VisionError::NonFinite(_))));
    }

    #[test]
    fn rgb_image_rejects_mismatched_buffers() -> Result<(), Glm5VisionError> {
        assert!(RgbImage::new(2, 2, vec![0; 11]).is_err());
        assert!(RgbImage::new(2, 2, vec![0; 13]).is_err());
        let img = RgbImage::new(2, 2, vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])?;
        assert_eq!(img.pixels(), &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
        Ok(())
    }

    #[test]
    fn aligned_image_within_budget_is_an_exact_copy() -> Result<(), Glm5VisionError> {
        let cfg = production_config()?;
        // 448x448 is already aligned, at 200704 >= 12544 pixels, so nothing scales.
        let (w, h) = (448u32, 448u32);
        let rgb: Vec<u8> = (0..w * h * 3).map(|i| (i % 251) as u8).collect();
        let img = RgbImage::new(w, h, rgb)?;
        let out = preprocess_glm5_image(&img, &cfg)?;
        assert_eq!((out.canvas_width(), out.canvas_height()), (448, 448));
        assert_eq!((out.content_width(), out.content_height()), (448, 448));
        assert_eq!(out.n_patches_x(), 32);
        assert_eq!(out.n_patches_y(), 32);
        assert_eq!(out.n_output_tokens(), 16 * 16);
        assert_eq!(out.planar_rgb().len(), 3 * 448 * 448);
        assert_eq!(out.positions().len(), 4 * 32 * 32);
        // identity resample keeps every byte; plane 0 must match the red bytes normalized.
        for (i, &v) in out.planar_rgb()[..448 * 448].iter().enumerate() {
            let raw = f32::from(img.pixels()[i * 3]);
            assert_eq!(v, (raw / 255.0 - cfg.image_mean()[0]) / cfg.image_std()[0]);
        }
        Ok(())
    }

    #[test]
    fn small_image_is_upscaled_to_the_pixel_floor() -> Result<(), Glm5VisionError> {
        let cfg = production_config()?;
        // 10x10: aligned canvas 28x28 = 784 < 12544, scale = sqrt(12544/100) = 11.2,
        // ceil(10 * 11.2) = 112, already a multiple of 28.
        let img = RgbImage::new(10, 10, vec![128; 300])?;
        let out = preprocess_glm5_image(&img, &cfg)?;
        assert_eq!((out.canvas_width(), out.canvas_height()), (112, 112));
        assert_eq!((out.content_width(), out.content_height()), (112, 112));
        assert_eq!(out.n_output_tokens(), 4 * 4);
        // gray content everywhere: normalization is channel-independent of position
        for (c, plane) in out
            .planar_rgb()
            .as_chunks::<{ 112 * 112 }>()
            .0
            .iter()
            .enumerate()
        {
            let expected = (128.0f32 / 255.0 - cfg.image_mean()[c]) / cfg.image_std()[c];
            assert!(plane.iter().all(|&v| (v - expected).abs() < 1e-6));
        }
        Ok(())
    }

    #[test]
    fn non_multiple_image_gets_black_padding() -> Result<(), Glm5VisionError> {
        let cfg = production_config()?;
        // 30x20: aligned canvas 56x28 = 1568 < 12544 -> scale = sqrt(12544/600) ~ 4.5723
        // ceil(30*4.5723) = 138 -> align 140; ceil(20*4.5723) = 92 -> align 112;
        // final scale = min(112/20, 140/30) = 4.6667 -> content floor(30*4.6667) x floor(20*4.6667)
        let img = RgbImage::new(30, 20, vec![255; 30 * 20 * 3])?;
        let out = preprocess_glm5_image(&img, &cfg)?;
        assert_eq!((out.canvas_width(), out.canvas_height()), (140, 112));
        assert_eq!((out.content_width(), out.content_height()), (140, 93));
        assert_eq!(out.n_output_tokens(), 5 * 4);
        let (cw, ch, aw) = (
            out.content_width() as usize,
            out.content_height() as usize,
            out.canvas_width() as usize,
        );
        // white content: normalized value of 255 per channel; black padding: value of 0
        for (c, plane) in out
            .planar_rgb()
            .chunks_exact(aw * out.canvas_height() as usize)
            .enumerate()
        {
            let white = (255.0f32 / 255.0 - cfg.image_mean()[c]) / cfg.image_std()[c];
            let black = (0.0f32 - cfg.image_mean()[c]) / cfg.image_std()[c];
            for y in 0..out.canvas_height() as usize {
                for x in 0..aw {
                    let expected = if y < ch && x < cw { white } else { black };
                    assert!(
                        (plane[y * aw + x] - expected).abs() < 1e-5,
                        "plane {c} at ({x}, {y})"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn huge_image_is_capped_by_the_pixel_budget() -> Result<(), Glm5VisionError> {
        let cfg = production_config()?;
        // 20000x10000 = 2e8 > 6272000: binary search must find the largest aligned canvas
        // whose merge-block count stays within 8000 output tokens.
        let img = RgbImage::new(20_000, 10_000, vec![0; 20_000 * 10_000 * 3])?;
        let out = preprocess_glm5_image(&img, &cfg)?;
        assert!(u64::from(out.n_output_tokens()) <= 8000);
        assert_eq!(
            u64::from(out.canvas_width()) % 28,
            0,
            "canvas width aligned"
        );
        assert_eq!(out.canvas_height() % 28, 0, "canvas height aligned");
        assert!(u64::from(out.canvas_width()) * u64::from(out.canvas_height()) <= 6_272_000);
        // content preserves the aspect ratio within a factor and never upscales
        assert!(out.content_width() <= out.canvas_width());
        assert!(out.content_height() <= out.canvas_height());
        assert_eq!(
            f64::from(out.content_width()) / f64::from(out.content_height()),
            2.0,
            "content keeps the 2:1 aspect"
        );
        Ok(())
    }

    #[test]
    fn bicubic_matches_the_pillow_reference_values() -> Result<(), Glm5VisionError> {
        // Reference values produced by Pillow's `Image.resize(..., BICUBIC)` on a deterministic
        // 5x3 gradient; the resampler must reproduce them exactly.
        let (w, h) = (5u32, 3u32);
        let rgb: Vec<u8> = (0..w * h)
            .flat_map(|i| {
                let x = i % w;
                let y = i / w;
                [
                    ((x * 47 + y * 89 + 13) % 256) as u8,
                    ((x * 11 + y * 31 + 200) % 256) as u8,
                    ((x * 97 + y * 7 + 5) % 256) as u8,
                ]
            })
            .collect();
        let img = RgbImage::new(w, h, rgb)?;

        let upscale = resize_bicubic(&img, 11, 7)?;
        let expected_upscale: [u8; 11 * 7 * 3] = [
            0, 196, 0, 9, 198, 15, 31, 203, 59, 55, 209, 111, 77, 213, 171, 98, 219, 198, 118, 235,
            129, 141, 252, 45, 174, 255, 63, 209, 255, 122, 223, 255, 145, 17, 204, 0, 26, 206, 17,
            47, 211, 61, 72, 217, 113, 95, 223, 173, 117, 227, 200, 139, 220, 131, 161, 212, 47,
            174, 215, 65, 183, 221, 124, 186, 224, 147, 53, 231, 1, 62, 233, 19, 83, 238, 63, 109,
            245, 115, 139, 254, 175, 168, 254, 202, 199, 189, 133, 217, 113, 49, 177, 102, 67, 117,
            113, 126, 91, 117, 149, 98, 230, 3, 107, 232, 23, 129, 237, 67, 153, 244, 119, 175,
            255, 179, 196, 253, 206, 232, 145, 137, 248, 22, 53, 171, 0, 71, 61, 14, 130, 14, 20,
            153, 143, 133, 6, 154, 135, 27, 182, 140, 71, 192, 147, 123, 157, 155, 183, 128, 156,
            210, 151, 90, 141, 177, 15, 57, 138, 4, 75, 77, 14, 134, 51, 19, 157, 179, 26, 9, 192,
            28, 29, 227, 33, 73, 222, 40, 125, 127, 45, 185, 45, 49, 212, 53, 43, 143, 88, 35, 59,
            103, 38, 77, 112, 44, 136, 115, 46, 159, 196, 0, 11, 209, 0, 31, 246, 0, 75, 235, 0,
            127, 116, 1, 187, 13, 6, 214, 14, 22, 145, 54, 40, 61, 89, 48, 79, 123, 52, 138, 138,
            54, 161,
        ];
        assert_eq!(upscale.pixels(), &expected_upscale);

        let downscale = resize_bicubic(&img, 2, 2)?;
        assert_eq!(
            downscale.pixels(),
            &[86, 229, 91, 164, 178, 117, 168, 95, 101, 110, 45, 127]
        );

        // same-size resample is the identity
        let same = resize_bicubic(&img, 5, 3)?;
        assert_eq!(same, img);
        Ok(())
    }

    #[test]
    fn bicubic_handles_wide_downscale_and_single_axis_changes() -> Result<(), Glm5VisionError> {
        let (w, h) = (64u32, 8u32);
        let rgb: Vec<u8> = (0..w * h * 3).map(|i| (i * 7 % 256) as u8).collect();
        let img = RgbImage::new(w, h, rgb)?;
        // 8x downscale in one axis only
        let narrow = resize_bicubic(&img, 8, 8)?;
        assert_eq!((narrow.width(), narrow.height()), (8, 8));
        // height-only resample keeps the width
        let taller = resize_bicubic(&img, 64, 16)?;
        assert_eq!((taller.width(), taller.height()), (64, 16));
        // width-only resample keeps the height
        let wider = resize_bicubic(&img, 32, 8)?;
        assert_eq!((wider.width(), wider.height()), (32, 8));
        Ok(())
    }

    #[test]
    fn resize_target_guard_rejects_absurd_sides() -> Result<(), Glm5VisionError> {
        let img = RgbImage::new(2, 2, vec![0; 12])?;
        let err = resize_bicubic(&img, 0, 4);
        assert!(matches!(err, Err(Glm5VisionError::ResizeTarget { .. })));
        let err = resize_bicubic(&img, 70_000, 4);
        assert!(matches!(err, Err(Glm5VisionError::ResizeTarget { .. })));
        Ok(())
    }

    #[test]
    fn planar_layout_and_positions_follow_the_reference_order() -> Result<(), Glm5VisionError> {
        let cfg = Glm5VisionConfig::new(
            2, 2, 8, 16, 8, 2, 4, 8, 8, 16, 1024, 1.0, 1e-5, 10_000.0, [0.0; 3], [1.0; 3],
        )?;
        // 4x4 red-green-blue gradient: canvas aligns to 4x4 exactly (16 px >= 16 min pixels).
        let rgb: Vec<u8> = (0..16usize)
            .flat_map(|i| {
                let v = i as u8 * 16;
                [v, v.wrapping_add(1), v.wrapping_add(2)]
            })
            .collect();
        let img = RgbImage::new(4, 4, rgb)?;
        let out = preprocess_glm5_image(&img, &cfg)?;
        assert_eq!((out.canvas_width(), out.canvas_height()), (4, 4));
        assert_eq!(out.n_patches_x(), 2);
        assert_eq!(out.n_patches_y(), 2);
        assert_eq!(out.n_output_tokens(), 1);
        let patches = u64::from(out.n_patches_x()) * u64::from(out.n_patches_y());
        assert_eq!(out.positions().len() as u64, 4 * patches);

        // Planes: channel 0 holds every red byte in row-major order.
        for (i, &v) in out.planar_rgb()[..16].iter().enumerate() {
            assert_eq!(v, f32::from(i as u8 * 16) / 255.0);
        }
        for (i, &v) in out.planar_rgb()[16..32].iter().enumerate() {
            assert_eq!(v, f32::from((i as u8 * 16).wrapping_add(1)) / 255.0);
        }
        for (i, &v) in out.planar_rgb()[32..48].iter().enumerate() {
            assert_eq!(v, f32::from((i as u8 * 16).wrapping_add(2)) / 255.0);
        }

        // One merge block: the four patches in row-major order, sections (y, x, y, x).
        assert_eq!(
            out.positions(),
            &[0, 0, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1]
        );
        Ok(())
    }

    #[test]
    fn positions_span_merge_blocks_block_major() -> Result<(), Glm5VisionError> {
        let cfg = Glm5VisionConfig::new(
            1, 2, 8, 16, 8, 2, 4, 8, 8, 16, 1024, 1.0, 1e-5, 10_000.0, [0.0; 3], [1.0; 3],
        )?;
        // 8x8 image, patch 1, merge 2: patch grid 8x8, merge blocks 4x4, 64 positions * 4.
        let img = RgbImage::new(8, 8, vec![0; 8 * 8 * 3])?;
        let out = preprocess_glm5_image(&img, &cfg)?;
        assert_eq!(out.n_patches_x(), 8);
        assert_eq!(out.n_patches_y(), 8);
        assert_eq!(out.n_output_tokens(), 16);
        let positions = out.positions();
        assert_eq!(positions.len(), 4 * 64);
        let n = 64usize;
        // First merge block (block row 0, block col 0): patches (0,0), (0,1), (1,0), (1,1).
        assert_eq!(&positions[..4], &[0, 0, 1, 1]);
        assert_eq!(&positions[n..n + 4], &[0, 1, 0, 1]);
        assert_eq!(&positions[2 * n..2 * n + 4], &[0, 0, 1, 1]);
        assert_eq!(&positions[3 * n..3 * n + 4], &[0, 1, 0, 1]);
        // Second merge block in the same block row: patches (0,2), (0,3), (1,2), (1,3).
        assert_eq!(&positions[4..8], &[0, 0, 1, 1]);
        assert_eq!(&positions[n + 4..n + 8], &[2, 3, 2, 3]);
        // First merge block of the second block row (block index 4): patches (2,0)..(3,1).
        assert_eq!(&positions[16..20], &[2, 2, 3, 3]);
        assert_eq!(&positions[2 * n + 16..2 * n + 20], &[2, 2, 3, 3]);
        Ok(())
    }
}
