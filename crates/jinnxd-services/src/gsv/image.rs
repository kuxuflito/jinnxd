//! Native image preferences: the 64-byte description of a block-linear GPU
//! image that the graphics server sizes and creates images from. Its storage
//! is the texture crate's block-linear layout with the Switch 2's GOB
//! arrangement, the layout the GPU's texture cache reads the image with.
use super::{GsvError, protocol::Fields};
use jinnxd_gpu::{DisplayFormat, GobArrangement};
use jinnxd_texture::{MemoryLayout, TextureDescriptor, TextureLayout};

/// The kind `MakeRgbaBlockImagePreference` writes.
const RGBA_BLOCK: u32 = 1;
/// The kind `MakeInterModuleBlockUserImagePreference` writes. Its layout
/// fields are those of `RGBA_BLOCK`, and jinnxd only sizes such images.
const INTER_MODULE_BLOCK: u32 = 2;
/// A block-linear GOB is 64 bytes wide and 8 rows high; a block is 1 to 32
/// GOBs high.
const GOB_WIDTH: u32 = 64;
const GOB_ROWS: u32 = 8;
const BLOCK_ROWS_LOG2: std::ops::RangeInclusive<u32> = 3..=8;
/// Bytes of the image descriptor 426 and 428 return.
const IMAGE_DESCRIPTOR_SIZE: usize = 0x80;

/// The layout fields of a preference: `{u32 0, u32 kind, u32 (width - 1) |
/// (height - 1) << 16, u32 0, u32 log2 block rows, u32 pitch in GOBs, u32
/// pixel format, u32 block format | u16 << 8, ...}`. The block format word
/// is not decoded.
#[derive(Clone, Copy, Debug)]
pub(super) struct ImagePreference {
    kind: u32,
    width: u32,
    height: u32,
    block_rows_log2: u32,
    pitch_gobs: u32,
    format: DisplayFormat,
}

impl ImagePreference {
    /// Bytes of a preference.
    pub(super) const SIZE: usize = 0x40;

    /// The RGBA block preference at the start of `fields`.
    pub(super) fn decode(fields: Fields<'_>) -> Result<Self, GsvError> {
        Self::decode_kind(fields, RGBA_BLOCK)
    }

    /// The inter-module block preference at the start of `fields`.
    pub(super) fn decode_inter_module(fields: Fields<'_>) -> Result<Self, GsvError> {
        Self::decode_kind(fields, INTER_MODULE_BLOCK)
    }

    fn decode_kind(fields: Fields<'_>, expected: u32) -> Result<Self, GsvError> {
        let kind = fields.u32(4);
        let block_rows_log2 = fields.u32(0x10);
        if kind != expected || !BLOCK_ROWS_LOG2.contains(&block_rows_log2) {
            return Err(GsvError::UnsupportedImagePreference {
                kind,
                block_rows_log2,
            });
        }
        let extent = fields.u32(8);
        let pixel_format = fields.u32(0x18);
        let preference = Self {
            kind,
            width: (extent & 0xffff) + 1,
            height: (extent >> 16) + 1,
            block_rows_log2,
            pitch_gobs: fields.u32(0x14),
            format: pixel_format_of(pixel_format)
                .ok_or(GsvError::UnsupportedImageFormat(pixel_format))?,
        };
        preference.layout()?;
        Ok(preference)
    }

    /// The image's storage. The layout's width is the pitch in pixels, which
    /// can exceed the image's width; the pitch must hold the width and a
    /// whole number of pixels.
    pub(super) fn layout(&self) -> Result<TextureLayout, GsvError> {
        let bytes_per_pixel = u32::from(self.format.bytes_per_pixel());
        let pitch = self
            .pitch_gobs
            .checked_mul(GOB_WIDTH)
            .filter(|&pitch| pitch % bytes_per_pixel == 0 && pitch / bytes_per_pixel >= self.width)
            .ok_or(GsvError::InvalidImagePitch(self.pitch_gobs))?;
        let gob_blocks_y = (1 << self.block_rows_log2) / GOB_ROWS;
        let layout = TextureLayout::new(TextureDescriptor {
            width: pitch / bytes_per_pixel,
            height: self.height,
            depth: 1,
            levels: 1,
            layers: 1,
            block_width: 1,
            block_height: 1,
            bytes_per_block: bytes_per_pixel,
            memory_layout: MemoryLayout::BlockLinear {
                gob_blocks_y,
                gob_blocks_z: 1,
                gob_blocks_x: 1,
                layer_stride: 0,
                gob: GobArrangement::Turing,
            },
        })
        .map_err(GsvError::ImageLayout)?;
        // The layout narrows blocks for images shorter than half a block; a
        // preference that names such a block is not one jinnxd can lay out.
        if layout.mips()[0].gob_blocks_y != gob_blocks_y {
            return Err(GsvError::UnsupportedImagePreference {
                kind: self.kind,
                block_rows_log2: self.block_rows_log2,
            });
        }
        Ok(layout)
    }

    /// The 128-byte image descriptor that 426 and 428 return: `{u32 1, u32
    /// kind, u32 (width - 1) | (height - 1) << 16, u32 0, u32 log2 block
    /// rows, u32 pitch in GOBs, ..., u32 1 at 0x20, u32 layout kind 1 at
    /// 0x24, u32 offset in the memory at 0x28, u32 size at 0x2c, ...}`, for
    /// an image at the start of its memory. The layout is observed, not
    /// documented.
    pub(super) fn descriptor(&self) -> Result<[u8; IMAGE_DESCRIPTOR_SIZE], GsvError> {
        let size = self.size()?;
        let size = u32::try_from(size).map_err(|_| GsvError::DescriptorImageTooLarge(size))?;
        let mut descriptor = [0; IMAGE_DESCRIPTOR_SIZE];
        for (offset, value) in [
            (0, 1),
            (4, RGBA_BLOCK),
            (8, (self.width - 1) | ((self.height - 1) << 16)),
            (0x10, self.block_rows_log2),
            (0x14, self.pitch_gobs),
            (0x20, 1),
            (0x24, RGBA_BLOCK),
            (0x2c, size),
        ] {
            descriptor[offset..offset + 4].copy_from_slice(&u32::to_le_bytes(value));
        }
        Ok(descriptor)
    }

    /// Bytes of one image.
    pub(super) fn size(&self) -> Result<u64, GsvError> {
        Ok(self.layout()?.guest_size() as u64)
    }

    pub(super) fn width(&self) -> u32 {
        self.width
    }
    pub(super) fn height(&self) -> u32 {
        self.height
    }
    pub(super) fn format(&self) -> DisplayFormat {
        self.format
    }
    /// The width of the image's storage in pixels.
    pub(super) fn pitch_pixels(&self) -> u32 {
        self.pitch_gobs * GOB_WIDTH / u32::from(self.format.bytes_per_pixel())
    }
    pub(super) fn gob_blocks_y(&self) -> u32 {
        (1 << self.block_rows_log2) / GOB_ROWS
    }
}

/// The display format of a preference's pixel format: 1 is RGBA8 and 4 is
/// RGB10A2. No public source documents the field, and the values are not
/// confirmed on a console.
fn pixel_format_of(value: u32) -> Option<DisplayFormat> {
    match value {
        1 => Some(DisplayFormat::Rgba8),
        4 => Some(DisplayFormat::Rgb10A2),
        _ => None,
    }
}
