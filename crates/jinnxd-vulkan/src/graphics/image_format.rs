use crate::{Error, Result};
use ash::vk;

#[derive(Clone, Copy, PartialEq, Eq)]
enum CompatibilityClass {
    ColorBits(u32),
    DepthStencil(vk::Format),
    Bc1Rgb,
    Bc1Rgba,
    Bc2,
    Bc3,
    Bc4,
    Bc5,
    Bc6,
    Bc7,
    EtcRgb,
    EtcRgba1,
    EtcRgba8,
    Astc(u32, u32),
}
struct FormatInfo {
    block: [u32; 3],
    class: CompatibilityClass,
}
fn color(bytes: u32) -> FormatInfo {
    FormatInfo {
        block: [1, 1, bytes],
        class: CompatibilityClass::ColorBits(bytes * 8),
    }
}
fn compressed(width: u32, height: u32, bytes: u32, class: CompatibilityClass) -> FormatInfo {
    FormatInfo {
        block: [width, height, bytes],
        class,
    }
}

// The named color groups and compressed classes follow Vulkan's format
// compatibility table. Equal block sizes do not establish compatibility.
fn info(format: vk::Format) -> Result<FormatInfo> {
    use CompatibilityClass as C;
    use vk::Format as F;
    Ok(match format {
        F::R8_UNORM
        | F::R8_SNORM
        | F::R8_UINT
        | F::R8_SINT
        | F::R8_SRGB
        | F::R8_USCALED
        | F::R8_SSCALED
        | F::R4G4_UNORM_PACK8 => color(1),
        F::R8G8_UNORM
        | F::R8G8_SNORM
        | F::R8G8_UINT
        | F::R8G8_SINT
        | F::R8G8_USCALED
        | F::R8G8_SSCALED
        | F::R16_UNORM
        | F::R16_SNORM
        | F::R16_UINT
        | F::R16_SINT
        | F::R16_SFLOAT
        | F::R16_USCALED
        | F::R16_SSCALED
        | F::R5G6B5_UNORM_PACK16
        | F::B5G6R5_UNORM_PACK16
        | F::A1R5G5B5_UNORM_PACK16
        | F::R5G5B5A1_UNORM_PACK16
        | F::R4G4B4A4_UNORM_PACK16
        | F::A4B4G4R4_UNORM_PACK16 => color(2),
        F::R8G8B8_UNORM
        | F::R8G8B8_SNORM
        | F::R8G8B8_UINT
        | F::R8G8B8_SINT
        | F::R8G8B8_SRGB
        | F::R8G8B8_USCALED
        | F::R8G8B8_SSCALED
        | F::B8G8R8_UNORM
        | F::B8G8R8_SRGB => color(3),
        F::R8G8B8A8_UNORM
        | F::R8G8B8A8_SNORM
        | F::R8G8B8A8_UINT
        | F::R8G8B8A8_SINT
        | F::R8G8B8A8_SRGB
        | F::R8G8B8A8_USCALED
        | F::R8G8B8A8_SSCALED
        | F::B8G8R8A8_UNORM
        | F::B8G8R8A8_SRGB
        | F::A8B8G8R8_UNORM_PACK32
        | F::A8B8G8R8_SRGB_PACK32
        | F::A2B10G10R10_UNORM_PACK32
        | F::A2B10G10R10_SNORM_PACK32
        | F::A2B10G10R10_UINT_PACK32
        | F::A2B10G10R10_SINT_PACK32
        | F::A2B10G10R10_USCALED_PACK32
        | F::A2B10G10R10_SSCALED_PACK32
        | F::A2R10G10B10_UNORM_PACK32
        | F::B10G11R11_UFLOAT_PACK32
        | F::E5B9G9R9_UFLOAT_PACK32
        | F::R16G16_UNORM
        | F::R16G16_SNORM
        | F::R16G16_UINT
        | F::R16G16_SINT
        | F::R16G16_SFLOAT
        | F::R16G16_USCALED
        | F::R16G16_SSCALED
        | F::R32_UINT
        | F::R32_SINT
        | F::R32_SFLOAT => color(4),
        F::R16G16B16_UNORM
        | F::R16G16B16_SNORM
        | F::R16G16B16_UINT
        | F::R16G16B16_SINT
        | F::R16G16B16_SFLOAT
        | F::R16G16B16_USCALED
        | F::R16G16B16_SSCALED => color(6),
        F::R16G16B16A16_UNORM
        | F::R16G16B16A16_SNORM
        | F::R16G16B16A16_UINT
        | F::R16G16B16A16_SINT
        | F::R16G16B16A16_SFLOAT
        | F::R16G16B16A16_USCALED
        | F::R16G16B16A16_SSCALED
        | F::R32G32_UINT
        | F::R32G32_SINT
        | F::R32G32_SFLOAT => color(8),
        F::R32G32B32_UINT | F::R32G32B32_SINT | F::R32G32B32_SFLOAT => color(12),
        F::R32G32B32A32_UINT | F::R32G32B32A32_SINT | F::R32G32B32A32_SFLOAT => color(16),
        F::D16_UNORM
        | F::D32_SFLOAT
        | F::X8_D24_UNORM_PACK32
        | F::S8_UINT
        | F::D16_UNORM_S8_UINT
        | F::D24_UNORM_S8_UINT
        | F::D32_SFLOAT_S8_UINT => FormatInfo {
            block: [
                1,
                1,
                match format {
                    F::D16_UNORM => 2,
                    F::S8_UINT => 1,
                    F::D16_UNORM_S8_UINT => 3,
                    F::D32_SFLOAT_S8_UINT => 5,
                    _ => 4,
                },
            ],
            class: C::DepthStencil(format),
        },
        F::BC1_RGB_UNORM_BLOCK | F::BC1_RGB_SRGB_BLOCK => compressed(4, 4, 8, C::Bc1Rgb),
        F::BC1_RGBA_UNORM_BLOCK | F::BC1_RGBA_SRGB_BLOCK => compressed(4, 4, 8, C::Bc1Rgba),
        F::BC2_UNORM_BLOCK | F::BC2_SRGB_BLOCK => compressed(4, 4, 16, C::Bc2),
        F::BC3_UNORM_BLOCK | F::BC3_SRGB_BLOCK => compressed(4, 4, 16, C::Bc3),
        F::BC4_UNORM_BLOCK | F::BC4_SNORM_BLOCK => compressed(4, 4, 8, C::Bc4),
        F::BC5_UNORM_BLOCK | F::BC5_SNORM_BLOCK => compressed(4, 4, 16, C::Bc5),
        F::BC6H_UFLOAT_BLOCK | F::BC6H_SFLOAT_BLOCK => compressed(4, 4, 16, C::Bc6),
        F::BC7_UNORM_BLOCK | F::BC7_SRGB_BLOCK => compressed(4, 4, 16, C::Bc7),
        F::ETC2_R8G8B8_UNORM_BLOCK | F::ETC2_R8G8B8_SRGB_BLOCK => compressed(4, 4, 8, C::EtcRgb),
        F::ETC2_R8G8B8A1_UNORM_BLOCK | F::ETC2_R8G8B8A1_SRGB_BLOCK => {
            compressed(4, 4, 8, C::EtcRgba1)
        }
        F::ETC2_R8G8B8A8_UNORM_BLOCK | F::ETC2_R8G8B8A8_SRGB_BLOCK => {
            compressed(4, 4, 16, C::EtcRgba8)
        }
        F::ASTC_4X4_UNORM_BLOCK | F::ASTC_4X4_SRGB_BLOCK => compressed(4, 4, 16, C::Astc(4, 4)),
        F::ASTC_5X4_UNORM_BLOCK | F::ASTC_5X4_SRGB_BLOCK => compressed(5, 4, 16, C::Astc(5, 4)),
        F::ASTC_5X5_UNORM_BLOCK | F::ASTC_5X5_SRGB_BLOCK => compressed(5, 5, 16, C::Astc(5, 5)),
        F::ASTC_6X5_UNORM_BLOCK | F::ASTC_6X5_SRGB_BLOCK => compressed(6, 5, 16, C::Astc(6, 5)),
        F::ASTC_6X6_UNORM_BLOCK | F::ASTC_6X6_SRGB_BLOCK => compressed(6, 6, 16, C::Astc(6, 6)),
        F::ASTC_8X5_UNORM_BLOCK | F::ASTC_8X5_SRGB_BLOCK => compressed(8, 5, 16, C::Astc(8, 5)),
        F::ASTC_8X6_UNORM_BLOCK | F::ASTC_8X6_SRGB_BLOCK => compressed(8, 6, 16, C::Astc(8, 6)),
        F::ASTC_8X8_UNORM_BLOCK | F::ASTC_8X8_SRGB_BLOCK => compressed(8, 8, 16, C::Astc(8, 8)),
        F::ASTC_10X5_UNORM_BLOCK | F::ASTC_10X5_SRGB_BLOCK => compressed(10, 5, 16, C::Astc(10, 5)),
        F::ASTC_10X6_UNORM_BLOCK | F::ASTC_10X6_SRGB_BLOCK => compressed(10, 6, 16, C::Astc(10, 6)),
        F::ASTC_10X8_UNORM_BLOCK | F::ASTC_10X8_SRGB_BLOCK => compressed(10, 8, 16, C::Astc(10, 8)),
        F::ASTC_10X10_UNORM_BLOCK | F::ASTC_10X10_SRGB_BLOCK => {
            compressed(10, 10, 16, C::Astc(10, 10))
        }
        F::ASTC_12X10_UNORM_BLOCK | F::ASTC_12X10_SRGB_BLOCK => {
            compressed(12, 10, 16, C::Astc(12, 10))
        }
        F::ASTC_12X12_UNORM_BLOCK | F::ASTC_12X12_SRGB_BLOCK => {
            compressed(12, 12, 16, C::Astc(12, 12))
        }
        _ => return Err(Error::Unsupported("native image format metadata")),
    })
}
pub(super) fn block(format: vk::Format) -> Result<[u32; 3]> {
    Ok(info(format)?.block)
}
pub(super) fn compatible(parent: vk::Format, view: vk::Format) -> Result<bool> {
    Ok(info(parent)?.class == info(view)?.class)
}

/// Float/sRGB color formats admitted by this image owner, for source logic-op policy.
pub(super) fn float_or_srgb(format: vk::Format) -> bool {
    use vk::Format as F;
    matches!(
        format,
        F::R8_SRGB
            | F::R8G8B8_SRGB
            | F::B8G8R8_SRGB
            | F::R8G8B8A8_SRGB
            | F::B8G8R8A8_SRGB
            | F::A8B8G8R8_SRGB_PACK32
            | F::R16_SFLOAT
            | F::R16G16_SFLOAT
            | F::R16G16B16_SFLOAT
            | F::R16G16B16A16_SFLOAT
            | F::R32_SFLOAT
            | F::R32G32_SFLOAT
            | F::R32G32B32_SFLOAT
            | F::R32G32B32A32_SFLOAT
            | F::B10G11R11_UFLOAT_PACK32
            | F::E5B9G9R9_UFLOAT_PACK32
    )
}
