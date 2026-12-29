//! Encoded guest texture formats.
//! Format identities remain separate from Vulkan capability substitutions.
use jinnxd_vulkan::Format;

/// Compression-block geometry and component interpretation of guest storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureFormatInfo {
    pub format: Format,
    pub block_width: u8,
    pub block_height: u8,
    pub bytes_per_block: u8,
    pub components: u8,
}

impl TextureFormatInfo {
    pub(crate) const DEFAULT: Self = Self {
        format: Format::R8G8B8A8Unorm,
        block_width: 1,
        block_height: 1,
        bytes_per_block: 4,
        components: 4,
    };

    pub fn is_compressed(self) -> bool {
        (self.block_width | self.block_height) != 1
    }
}

/// Look up an encoded format with optional sRGB and packed-register aliasing.
/// Unknown combinations return None; descriptor interpretation owns the RGBA8
/// fallback and diagnostic. The packed flag leaves depth/stencil formats intact.
pub fn lookup_texture_format(mut encoded: u32, srgb: bool) -> Option<TextureFormatInfo> {
    let packed = encoded & 0x8000_0000 != 0;
    encoded &= !0x8000_0000;
    encoded |= u32::from(srgb) << 19;
    let (format, block_width, block_height, bytes_per_block, components) = match encoded {
        0x2491d => (Format::R8Unorm, 1, 1, 1, 1),
        0x1249d => (Format::R8Snorm, 1, 1, 1, 1),
        0x4921d => (Format::R8Uint, 1, 1, 1, 1),
        0x36d9d => (Format::R8Sint, 1, 1, 1, 1),
        0x7ff9b => (Format::R16Float, 1, 1, 2, 1),
        0x2491b => (Format::R16Unorm, 1, 1, 2, 1),
        0x1249b => (Format::R16Snorm, 1, 1, 2, 1),
        0x4921b => (Format::R16Uint, 1, 1, 2, 1),
        0x36d9b => (Format::R16Sint, 1, 1, 2, 1),
        0x7ff8f => (Format::R32Float, 1, 1, 4, 1),
        0x4920f => (Format::R32Uint, 1, 1, 4, 1),
        0x36d8f => (Format::R32Sint, 1, 1, 4, 1),
        0x24918 => (Format::R8G8Unorm, 1, 1, 2, 2),
        0x12498 => (Format::R8G8Snorm, 1, 1, 2, 2),
        0x49218 => (Format::R8G8Uint, 1, 1, 2, 2),
        0x36d98 => (Format::R8G8Sint, 1, 1, 2, 2),
        0x7ff8c => (Format::R16G16Float, 1, 1, 4, 2),
        0x2490c => (Format::R16G16Unorm, 1, 1, 4, 2),
        0x1248c => (Format::R16G16Snorm, 1, 1, 4, 2),
        0x4920c => (Format::R16G16Uint, 1, 1, 4, 2),
        0x36d8c => (Format::R16G16Sint, 1, 1, 4, 2),
        0x7ff84 => (Format::R32G32Float, 1, 1, 8, 2),
        0x49204 => (Format::R32G32Uint, 1, 1, 8, 2),
        0x36d84 => (Format::R32G32Sint, 1, 1, 8, 2),
        0x7ff82 => (Format::R32G32B32Float, 1, 1, 12, 3),
        0x49202 => (Format::R32G32B32Uint, 1, 1, 12, 3),
        0x36d82 => (Format::R32G32B32Sint, 1, 1, 12, 3),
        0x24908 => (Format::R8G8B8A8Unorm, 1, 1, 4, 4),
        0x12488 => (Format::R8G8B8A8Snorm, 1, 1, 4, 4),
        0x49208 => (Format::R8G8B8A8Uint, 1, 1, 4, 4),
        0x36d88 => (Format::R8G8B8A8Sint, 1, 1, 4, 4),
        0x7ff83 => (Format::R16G16B16A16Float, 1, 1, 8, 4),
        0x24903 => (Format::R16G16B16A16Unorm, 1, 1, 8, 4),
        0x12483 => (Format::R16G16B16A16Snorm, 1, 1, 8, 4),
        0x49203 => (Format::R16G16B16A16Uint, 1, 1, 8, 4),
        0x36d83 => (Format::R16G16B16A16Sint, 1, 1, 8, 4),
        0x7ff81 => (Format::R32G32B32A32Float, 1, 1, 16, 4),
        0x49201 => (Format::R32G32B32A32Uint, 1, 1, 16, 4),
        0x36d81 => (Format::R32G32B32A32Sint, 1, 1, 16, 4),
        0x2493a => (Format::D16Unorm, 1, 1, 2, 1),
        0x4913a => (Format::D16Unorm, 1, 1, 2, 1),
        0x493af => (Format::D32Float, 1, 1, 4, 1),
        0x7ffaf => (Format::D32Float, 1, 1, 4, 1),
        0x24a0e => (Format::D24UnormS8Uint, 1, 1, 4, 2),
        0x24a29 => (Format::D24UnormS8Uint, 1, 1, 4, 2),
        0x48a29 => (Format::D24UnormS8Uint, 1, 1, 4, 2),
        0x4912a => (Format::X8UintD24Unorm, 1, 1, 4, 2),
        0x4912b => (Format::S8UintD24Unorm, 1, 1, 4, 2),
        // The component types of the absent third and fourth components
        // differ from the encoding above and do not change the format.
        0x2512b => (Format::S8UintD24Unorm, 1, 1, 4, 2),
        0x25385 => (Format::D32FloatS8Uint, 1, 1, 8, 2),
        0x253b0 => (Format::D32FloatS8Uint, 1, 1, 8, 2),
        0xa4908 => (Format::R8G8B8A8Srgb, 1, 1, 4, 4),
        0x2491e => (Format::R4G4Unorm, 1, 1, 1, 2),
        0x24912 => (Format::R4G4B4A4Unorm, 1, 1, 2, 4),
        0x24914 => (Format::R5G5B5A1Unorm, 1, 1, 2, 4),
        0x24915 => (Format::R5G6B5Unorm, 1, 1, 2, 3),
        0x24909 => (Format::R10G10B10A2Unorm, 1, 1, 4, 4),
        0x49209 => (Format::R10G10B10A2Uint, 1, 1, 4, 4),
        0x7ffa1 => (Format::R11G11B10Float, 1, 1, 4, 3),
        0x7ffa0 => (Format::R9G9B9E5Float, 1, 1, 4, 4),
        0x24924 => (Format::Bc1RgbaUnorm, 4, 4, 8, 4),
        0x24925 => (Format::Bc2Unorm, 4, 4, 16, 4),
        0x24926 => (Format::Bc3Unorm, 4, 4, 16, 4),
        0xa4924 => (Format::Bc1RgbaSrgb, 4, 4, 8, 4),
        0xa4925 => (Format::Bc2Srgb, 4, 4, 16, 4),
        0xa4926 => (Format::Bc3Srgb, 4, 4, 16, 4),
        0x24927 => (Format::Bc4Unorm, 4, 4, 8, 1),
        0x124a7 => (Format::Bc4Snorm, 4, 4, 8, 1),
        0x24928 => (Format::Bc5Unorm, 4, 4, 16, 2),
        0x124a8 => (Format::Bc5Snorm, 4, 4, 16, 2),
        0x24917 => (Format::Bc7Unorm, 4, 4, 16, 4),
        0xa4917 => (Format::Bc7Srgb, 4, 4, 16, 4),
        0x7ff90 => (Format::Bc6HSfloat, 4, 4, 16, 4),
        0x7ff91 => (Format::Bc6HUfloat, 4, 4, 16, 4),
        0x24906 => (Format::Etc2RgbUnorm, 4, 4, 8, 3),
        0x2490a => (Format::Etc2RgbPtaUnorm, 4, 4, 8, 4),
        0x2490b => (Format::Etc2RgbaUnorm, 4, 4, 16, 4),
        0xa4906 => (Format::Etc2RgbSrgb, 4, 4, 8, 3),
        0xa490a => (Format::Etc2RgbPtaSrgb, 4, 4, 8, 4),
        0xa490b => (Format::Etc2RgbaSrgb, 4, 4, 16, 4),
        0x24940 => (Format::Astc4x4Unorm, 4, 4, 16, 4),
        0x24950 => (Format::Astc5x4Unorm, 5, 4, 16, 4),
        0x24941 => (Format::Astc5x5Unorm, 5, 5, 16, 4),
        0x24951 => (Format::Astc6x5Unorm, 6, 5, 16, 4),
        0x24942 => (Format::Astc6x6Unorm, 6, 6, 16, 4),
        0x24955 => (Format::Astc8x5Unorm, 8, 5, 16, 4),
        0x24952 => (Format::Astc8x6Unorm, 8, 6, 16, 4),
        0x24944 => (Format::Astc8x8Unorm, 8, 8, 16, 4),
        0x24956 => (Format::Astc10x5Unorm, 10, 5, 16, 4),
        0x24957 => (Format::Astc10x6Unorm, 10, 6, 16, 4),
        0x24953 => (Format::Astc10x8Unorm, 10, 8, 16, 4),
        0x24945 => (Format::Astc10x10Unorm, 10, 10, 16, 4),
        0x24954 => (Format::Astc12x10Unorm, 12, 10, 16, 4),
        0x24946 => (Format::Astc12x12Unorm, 12, 12, 16, 4),
        0xa4940 => (Format::Astc4x4Srgb, 4, 4, 16, 4),
        0xa4950 => (Format::Astc5x4Srgb, 5, 4, 16, 4),
        0xa4941 => (Format::Astc5x5Srgb, 5, 5, 16, 4),
        0xa4951 => (Format::Astc6x5Srgb, 6, 5, 16, 4),
        0xa4942 => (Format::Astc6x6Srgb, 6, 6, 16, 4),
        0xa4955 => (Format::Astc8x5Srgb, 8, 5, 16, 4),
        0xa4952 => (Format::Astc8x6Srgb, 8, 6, 16, 4),
        0xa4944 => (Format::Astc8x8Srgb, 8, 8, 16, 4),
        0xa4956 => (Format::Astc10x5Srgb, 10, 5, 16, 4),
        0xa4957 => (Format::Astc10x6Srgb, 10, 6, 16, 4),
        0xa4953 => (Format::Astc10x8Srgb, 10, 8, 16, 4),
        0xa4945 => (Format::Astc10x10Srgb, 10, 10, 16, 4),
        0xa4954 => (Format::Astc12x10Srgb, 12, 10, 16, 4),
        0xa4946 => (Format::Astc12x12Srgb, 12, 12, 16, 4),
        0x24913 => (Format::A1B5G5R5Unorm, 1, 1, 2, 4),
        _ => return None,
    };
    let mut info = TextureFormatInfo {
        format,
        block_width,
        block_height,
        bytes_per_block,
        components,
    };
    if packed && !info.format.is_depth_or_stencil() {
        let alias = match bytes_per_block {
            1 => Some((Format::R8Unorm, 1)),
            2 => Some((Format::R16Unorm, 1)),
            4 => Some((Format::R32Uint, 1)),
            8 => Some((Format::R32G32Uint, 2)),
            16 => Some((Format::R32G32B32A32Uint, 4)),
            _ => None,
        };
        if let Some((format, components)) = alias {
            info.format = format;
            info.components = components;
            info.block_width = 1;
            info.block_height = 1;
        }
    }
    Some(info)
}
