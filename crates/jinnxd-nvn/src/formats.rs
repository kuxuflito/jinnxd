//! `NVNformat`: the storage geometry of each format. The format indices are API facts of 53.311
//! and 53.312 (`release::family`).
use ash::vk;
use jinnxd_vulkan::Format;

/// The bytes and texel extent of a format's storage block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Block {
    pub bytes: u32,
    pub width: u32,
    pub height: u32,
}
const fn texel(bytes: u32) -> Option<Block> {
    Some(Block {
        bytes,
        width: 1,
        height: 1,
    })
}
const fn compressed(bytes: u32, width: u32, height: u32) -> Option<Block> {
    Some(Block {
        bytes,
        width,
        height,
    })
}

/// ASTC footprints, first linear and then sRGB.
pub(crate) const ASTC: std::ops::RangeInclusive<u32> = 0x79..=0x94;

const ASTC_EXTENTS: [(u32, u32); 14] = [
    (4, 4),
    (5, 4),
    (5, 5),
    (6, 5),
    (6, 6),
    (8, 5),
    (8, 6),
    (8, 8),
    (10, 5),
    (10, 6),
    (10, 8),
    (10, 10),
    (12, 10),
    (12, 12),
];

/// The depth and stencil formats: `STENCIL8` through `DEPTH32F_STENCIL8`.
pub(crate) const DEPTH_STENCIL: std::ops::RangeInclusive<u32> = 0x31..=0x36;
/// The three-component 32-bit formats, which only texel buffers take on the host.
const RGB32_FLOAT: u32 = 0x22;
const RGB32_UINT: u32 = 0x23;
const RGB32_SINT: u32 = 0x24;
/// Packed 16-bit RGB5 without an alpha channel, stored with an opaque alpha swizzle.
const RGB5_UNORM: u32 = 0x3a;
/// The RGB form of BC1, whose decoded alpha channel is one.
const BC1_RGB_UNORM: u32 = 0x41;
/// The sRGB RGB form of BC1, whose decoded alpha channel is one.
const BC1_RGB_SRGB: u32 = 0x45;
/// Packed 16-bit BGR5 without an alpha channel, stored with an opaque alpha swizzle.
const BGR5_UNORM: u32 = 0x96;
/// Packed BGRX8 without an alpha channel, stored with an opaque alpha swizzle.
const BGRX8_UNORM: u32 = 0x99;
/// Packed sRGB BGRX8 without an alpha channel, stored with an opaque alpha swizzle.
const BGRX8_SRGB: u32 = 0x9b;
/// Packed 16-bit RGB565, which the host stores as B5G6R5.
const RGB565_UNORM: u32 = 0x3c;
/// Packed 16-bit BGR565, which the host stores as R5G6B5.
const BGR565_UNORM: u32 = 0x95;

/// Whether `format` has three components and no alpha channel but is stored in RGBA storage,
/// whose alpha channel reads one through the view's swizzle.
fn three_components_in_rgba(format: u32) -> bool {
    matches!(
        format,
        RGB5_UNORM | BGR5_UNORM | BC1_RGB_UNORM | BC1_RGB_SRGB
    )
}

/// Whether `format` has no alpha channel but is stored in RGBA storage, whose fourth
/// component reads one through the view's swizzle.
pub(crate) fn fourth_component_reads_one(format: u32) -> bool {
    three_components_in_rgba(format) || matches!(format, BGRX8_UNORM | BGRX8_SRGB)
}

/// The components format `format` stores.
pub(crate) fn components(format: u32) -> u8 {
    match format {
        0x01..=0x0c | 0x31..=0x34 => 1,
        0x0d..=0x18 | 0x35 | 0x36 => 2,
        0x19..=0x24 | RGB565_UNORM | BGR565_UNORM => 3,
        format if three_components_in_rgba(format) => 3,
        _ => 4,
    }
}

/// The block of format `format`, none for a value that names no format.
pub(crate) fn block(format: u32) -> Option<Block> {
    match format {
        // R8, R16, R32
        0x01..=0x04 => texel(1),
        0x05..=0x09 => texel(2),
        0x0a..=0x0c => texel(4),
        // RG8, RG16, RG32
        0x0d..=0x10 => texel(2),
        0x11..=0x15 => texel(4),
        0x16..=0x18 => texel(8),
        // RGB8, RGB16, RGB32
        0x19..=0x1c => texel(3),
        0x1d..=0x21 => texel(6),
        0x22..=0x24 => texel(12),
        // RGBA8, RGBA16, RGBA32
        0x25..=0x28 => texel(4),
        0x29..=0x2d => texel(8),
        0x2e..=0x30 => texel(16),
        // STENCIL8, DEPTH16, DEPTH24, DEPTH32F, DEPTH24_STENCIL8, DEPTH32F_STENCIL8
        0x31 => texel(1),
        0x32 => texel(2),
        0x33..=0x35 => texel(4),
        0x36 => texel(8),
        // RGBX8_SRGB, RGBA8_SRGB, then the packed 16-bit formats
        0x37 | 0x38 => texel(4),
        0x39..=0x3c => texel(2),
        // RGB10A2, RGB10A2UI, R11G11B10F, RGB9E5F
        0x3d..=0x40 => texel(4),
        // BC1, BC2, BC3 and their sRGB forms, BC4, BC5, BC6H, BC7
        BC1_RGB_UNORM | 0x42 | BC1_RGB_SRGB | 0x46 | 0x49 | 0x4a => compressed(8, 4, 4),
        0x43 | 0x44 | 0x47 | 0x48 | 0x4b..=0x50 => compressed(16, 4, 4),
        // Integer-to-float vertex formats
        0x51 | 0x52 => texel(1),
        0x53 | 0x54 | 0x57 | 0x58 => texel(2),
        0x55 | 0x56 | 0x59 | 0x5a => texel(4),
        0x5b | 0x5c => texel(8),
        0x5d | 0x5e => texel(3),
        0x5f | 0x60 => texel(6),
        0x61 | 0x62 => texel(12),
        0x63 | 0x64 => texel(4),
        0x65 | 0x66 => texel(8),
        0x67 | 0x68 => texel(16),
        // RGB10A2 SNORM and integer forms
        0x69..=0x6c => texel(4),
        // RGBX8, RGBX16, RGBX32
        0x6d..=0x70 => texel(4),
        0x71..=0x75 => texel(8),
        0x76..=0x78 => texel(16),
        // ASTC, linear then sRGB
        value if ASTC.contains(&value) => {
            let (width, height) =
                ASTC_EXTENTS[(format - ASTC.start()) as usize % ASTC_EXTENTS.len()];
            compressed(16, width, height)
        }
        // BGR565, BGR5, BGR5A1, A1BGR5, BGRX8, BGRA8 and their sRGB forms
        0x95..=0x98 => texel(2),
        0x99..=0x9c => texel(4),
        _ => None,
    }
}

/// The renderer format of format `format` as an image, none for a format the host path does not
/// store yet. Three-component formats have no image format the host renders to.
pub(crate) fn renderer(format: u32) -> Option<Format> {
    use Format as F;
    Some(match format {
        0x01 => F::R8Unorm,
        0x02 => F::R8Snorm,
        0x03 => F::R8Uint,
        0x04 => F::R8Sint,
        0x05 => F::R16Float,
        0x06 => F::R16Unorm,
        0x07 => F::R16Snorm,
        0x08 => F::R16Uint,
        0x09 => F::R16Sint,
        0x0a => F::R32Float,
        0x0b => F::R32Uint,
        0x0c => F::R32Sint,
        0x0d => F::R8G8Unorm,
        0x0e => F::R8G8Snorm,
        0x0f => F::R8G8Uint,
        0x10 => F::R8G8Sint,
        0x11 => F::R16G16Float,
        0x12 => F::R16G16Unorm,
        0x13 => F::R16G16Snorm,
        0x14 => F::R16G16Uint,
        0x15 => F::R16G16Sint,
        0x16 => F::R32G32Float,
        0x17 => F::R32G32Uint,
        0x18 => F::R32G32Sint,
        0x25 | 0x6d => F::R8G8B8A8Unorm,
        0x26 => F::R8G8B8A8Snorm,
        0x27 => F::R8G8B8A8Uint,
        0x28 => F::R8G8B8A8Sint,
        0x29 | 0x71 => F::R16G16B16A16Float,
        0x2a => F::R16G16B16A16Unorm,
        0x2b => F::R16G16B16A16Snorm,
        0x2c => F::R16G16B16A16Uint,
        0x2d => F::R16G16B16A16Sint,
        0x2e | 0x76 => F::R32G32B32A32Float,
        0x2f => F::R32G32B32A32Uint,
        0x30 => F::R32G32B32A32Sint,
        0x31 => F::S8Uint,
        0x32 => F::D16Unorm,
        0x33 => F::X8UintD24Unorm,
        0x34 => F::D32Float,
        0x35 => F::D24UnormS8Uint,
        0x36 => F::D32FloatS8Uint,
        0x37 | 0x38 => F::R8G8B8A8Srgb,
        // NVN names the packed 16-bit formats' components from the least significant bit and
        // Vulkan from the most: RGBA4 is A4B4G4R4, RGB565 is B5G6R5, and BGR565 is R5G6B5.
        0x39 => F::R4G4B4A4Unorm,
        RGB5_UNORM => F::R5G5B5X1Unorm,
        0x3b => F::R5G5B5A1Unorm,
        RGB565_UNORM => F::R5G6B5Unorm,
        0x3d => F::R10G10B10A2Unorm,
        0x3e => F::R10G10B10A2Uint,
        0x3f => F::R11G11B10Float,
        0x40 => F::R9G9B9E5Float,
        BC1_RGB_UNORM | 0x42 => F::Bc1RgbaUnorm,
        0x43 => F::Bc2Unorm,
        0x44 => F::Bc3Unorm,
        BC1_RGB_SRGB | 0x46 => F::Bc1RgbaSrgb,
        0x47 => F::Bc2Srgb,
        0x48 => F::Bc3Srgb,
        0x49 => F::Bc4Unorm,
        0x4a => F::Bc4Snorm,
        0x4b => F::Bc5Unorm,
        0x4c => F::Bc5Snorm,
        0x4d => F::Bc7Unorm,
        0x4e => F::Bc7Srgb,
        0x4f => F::Bc6HSfloat,
        0x50 => F::Bc6HUfloat,
        value if ASTC.contains(&value) => {
            let ordinal = (format - ASTC.start()) as usize;
            let footprint = ordinal % ASTC_EXTENTS.len();
            let color_space = ordinal / ASTC_EXTENTS.len();
            // Vulkan interleaves UNORM/sRGB; NVN groups each colour space's footprints.
            let vk_format = vk::Format::from_raw(
                vk::Format::ASTC_4X4_UNORM_BLOCK.as_raw()
                    + 2 * footprint as i32
                    + color_space as i32,
            );
            F::from_vulkan(vk_format)?
        }
        BGR565_UNORM => F::B5G6R5Unorm,
        BGR5_UNORM | 0x97 => F::B5G5R5A1Unorm,
        0x98 => F::A1B5G5R5Unorm,
        BGRX8_UNORM | 0x9a => F::B8G8R8A8Unorm,
        BGRX8_SRGB | 0x9c => F::B8G8R8A8Srgb,
        _ => return None,
    })
}

/// The host format of format `format` as an image, none for a format the host path does not
/// store yet.
pub(crate) fn vulkan(format: u32) -> Option<vk::Format> {
    renderer(format).map(Format::vulkan)
}

/// The host format of format `format` in a texel buffer: its image format, or the
/// three-component 32-bit format, which texel buffers take and images do not.
pub(crate) fn texel_buffer(format: u32) -> Option<vk::Format> {
    let format = match format {
        RGB32_FLOAT => Format::R32G32B32Float,
        RGB32_UINT => Format::R32G32B32Uint,
        RGB32_SINT => Format::R32G32B32Sint,
        format => renderer(format)?,
    };
    Some(format.vulkan())
}

/// The hardware vertex attribute's component sizes and type for vertex format `format`, as the
/// attribute word holds them (`SIZE_SHIFT`, `TYPE_SHIFT`); none for a format that is not a vertex
/// format. The sizes and types follow the formats' names: `UI2F` and `I2F` formats are scaled.
pub(crate) fn vertex_attribute(format: u32) -> Option<u32> {
    use vertex::*;
    // The four forms of a group of formats with one size: float or unsigned normalized first,
    // then signed normalized, unsigned and signed integer.
    let normalized = |size: u32, index: u32| {
        [(size, UNORM), (size, SNORM), (size, UINT), (size, SINT)][index as usize]
    };
    let float = |size: u32, index: u32| {
        [
            (size, FLOAT),
            (size, UNORM),
            (size, SNORM),
            (size, UINT),
            (size, SINT),
        ][index as usize]
    };
    let integer_float =
        |size: u32, index: u32| [(size, FLOAT), (size, UINT), (size, SINT)][index as usize];
    let (size, kind) = match format {
        0x01..=0x04 => normalized(R8, format - 0x01),
        0x05..=0x09 => float(R16, format - 0x05),
        0x0a..=0x0c => integer_float(R32, format - 0x0a),
        0x0d..=0x10 => normalized(R8G8, format - 0x0d),
        0x11..=0x15 => float(R16G16, format - 0x11),
        0x16..=0x18 => integer_float(R32G32, format - 0x16),
        0x19..=0x1c => normalized(R8G8B8, format - 0x19),
        0x1d..=0x21 => float(R16G16B16, format - 0x1d),
        0x22..=0x24 => integer_float(R32G32B32, format - 0x22),
        0x25..=0x28 => normalized(R8G8B8A8, format - 0x25),
        0x29..=0x2d => float(R16G16B16A16, format - 0x29),
        0x2e..=0x30 => integer_float(R32G32B32A32, format - 0x2e),
        0x3d => (A2B10G10R10, UNORM),
        0x3e => (A2B10G10R10, UINT),
        0x3f => (B10G11R11, FLOAT),
        // `R8_UI2F` to `RGBA32_I2F`: each size unsigned, then signed.
        0x51..=0x68 => {
            const SIZES: [u32; 12] = [
                R8,
                R16,
                R32,
                R8G8,
                R16G16,
                R32G32,
                R8G8B8,
                R16G16B16,
                R32G32B32,
                R8G8B8A8,
                R16G16B16A16,
                R32G32B32A32,
            ];
            let index = format - 0x51;
            let kind = if index.is_multiple_of(2) {
                USCALED
            } else {
                SSCALED
            };
            (SIZES[(index / 2) as usize], kind)
        }
        0x69 => (A2B10G10R10, SNORM),
        0x6a => (A2B10G10R10, SINT),
        0x6b => (A2B10G10R10, USCALED),
        0x6c => (A2B10G10R10, SSCALED),
        _ => return None,
    };
    Some(size << SIZE_SHIFT | kind << TYPE_SHIFT)
}
/// The hardware's vertex attribute component sizes and types.
mod vertex {
    pub(super) const SIZE_SHIFT: u32 = 21;
    pub(super) const TYPE_SHIFT: u32 = 27;
    pub(super) const R32G32B32A32: u32 = 0x01;
    pub(super) const R32G32B32: u32 = 0x02;
    pub(super) const R16G16B16A16: u32 = 0x03;
    pub(super) const R32G32: u32 = 0x04;
    pub(super) const R16G16B16: u32 = 0x05;
    pub(super) const R8G8B8A8: u32 = 0x0a;
    pub(super) const R16G16: u32 = 0x0f;
    pub(super) const R32: u32 = 0x12;
    pub(super) const R8G8B8: u32 = 0x13;
    pub(super) const R8G8: u32 = 0x18;
    pub(super) const R16: u32 = 0x1b;
    pub(super) const R8: u32 = 0x1d;
    pub(super) const A2B10G10R10: u32 = 0x30;
    pub(super) const B10G11R11: u32 = 0x31;
    pub(super) const SNORM: u32 = 1;
    pub(super) const UNORM: u32 = 2;
    pub(super) const SINT: u32 = 3;
    pub(super) const UINT: u32 = 4;
    pub(super) const USCALED: u32 = 5;
    pub(super) const SSCALED: u32 = 6;
    pub(super) const FLOAT: u32 = 7;
}
