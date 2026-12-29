use crate::TextureFormatInfo;
use jinnxd_vulkan::Format;

/// Decode the render-target format, falling back to RGBA8 for unknown values.
pub fn color_format(encoded: u32) -> TextureFormatInfo {
    let (format, bytes_per_block, components) = match encoded {
        0xc0 => (Format::R32G32B32A32Float, 16, 4),
        0xc1 => (Format::R32G32B32A32Sint, 16, 4),
        0xc2 => (Format::R32G32B32A32Uint, 16, 4),
        0xc3 => (Format::R32G32B32A32Float, 16, 4),
        0xc4 => (Format::R32G32B32A32Sint, 16, 4),
        0xc5 => (Format::R32G32B32A32Uint, 16, 4),
        0xc6 => (Format::R16G16B16A16Unorm, 8, 4),
        0xc7 => (Format::R16G16B16A16Snorm, 8, 4),
        0xc8 => (Format::R16G16B16A16Sint, 8, 4),
        0xc9 => (Format::R16G16B16A16Uint, 8, 4),
        0xca => (Format::R16G16B16A16Float, 8, 4),
        0xcb => (Format::R32G32Float, 8, 2),
        0xcc => (Format::R32G32Sint, 8, 2),
        0xcd => (Format::R32G32Uint, 8, 2),
        0xce => (Format::R16G16B16A16Float, 8, 4),
        0xcf => (Format::B8G8R8A8Unorm, 4, 4),
        0xd0 => (Format::B8G8R8A8Srgb, 4, 4),
        0xd1 => (Format::R10G10B10A2Unorm, 4, 4),
        0xd2 => (Format::R10G10B10A2Uint, 4, 4),
        0xd5 => (Format::R8G8B8A8Unorm, 4, 4),
        0xd6 => (Format::R8G8B8A8Srgb, 4, 4),
        0xd7 => (Format::R8G8B8A8Snorm, 4, 4),
        0xd8 => (Format::R8G8B8A8Sint, 4, 4),
        0xd9 => (Format::R8G8B8A8Uint, 4, 4),
        0xda => (Format::R16G16Unorm, 4, 2),
        0xdb => (Format::R16G16Snorm, 4, 2),
        0xdc => (Format::R16G16Sint, 4, 2),
        0xdd => (Format::R16G16Uint, 4, 2),
        0xde => (Format::R16G16Float, 4, 2),
        0xdf => (Format::B10G10R10A2Unorm, 4, 4),
        0xe0 => (Format::R11G11B10Float, 4, 3),
        0xe3 => (Format::R32Sint, 4, 1),
        0xe4 => (Format::R32Uint, 4, 1),
        0xe5 => (Format::R32Float, 4, 1),
        0xe6 => (Format::B8G8R8A8Unorm, 4, 4),
        0xe7 => (Format::B8G8R8A8Srgb, 4, 4),
        0xe8 => (Format::B5G6R5Unorm, 2, 3),
        0xe9 => (Format::B5G5R5A1Unorm, 2, 4),
        0xea => (Format::R8G8Unorm, 2, 2),
        0xeb => (Format::R8G8Snorm, 2, 2),
        0xec => (Format::R8G8Sint, 2, 2),
        0xed => (Format::R8G8Uint, 2, 2),
        0xee => (Format::R16Unorm, 2, 1),
        0xef => (Format::R16Snorm, 2, 1),
        0xf0 => (Format::R16Sint, 2, 1),
        0xf1 => (Format::R16Uint, 2, 1),
        0xf2 => (Format::R16Float, 2, 1),
        0xf3 => (Format::R8Unorm, 1, 1),
        0xf4 => (Format::R8Snorm, 1, 1),
        0xf5 => (Format::R8Sint, 1, 1),
        0xf6 => (Format::R8Uint, 1, 1),
        0xf8 => (Format::B5G5R5A1Unorm, 2, 4),
        0xf9 => (Format::R8G8B8A8Unorm, 4, 4),
        0xfa => (Format::R8G8B8A8Srgb, 4, 4),
        _ => (Format::R8G8B8A8Unorm, 4, 4),
    };
    TextureFormatInfo {
        format,
        block_width: 1,
        block_height: 1,
        bytes_per_block,
        components,
    }
}

/// Decode the render-target format, falling back to RGBA8 for unknown values.
pub fn depth_format(encoded: u32) -> TextureFormatInfo {
    let (format, bytes_per_block, components) = match encoded {
        0xa => (Format::D32Float, 4, 1),
        0x13 => (Format::D16Unorm, 2, 1),
        0x14 => (Format::D24UnormS8Uint, 4, 2),
        0x15 => (Format::X8UintD24Unorm, 4, 1),
        0x16 => (Format::S8UintD24Unorm, 4, 2),
        0x17 => (Format::S8Uint, 1, 1),
        0x19 => (Format::D32FloatS8Uint, 8, 2),
        _ => (Format::R8G8B8A8Unorm, 4, 4),
    };
    TextureFormatInfo {
        format,
        block_width: 1,
        block_height: 1,
        bytes_per_block,
        components,
    }
}

/// Encoded vertex widths/types used by the guest vertex binding caller.
pub fn vertex_format(encoded: u32) -> Option<Format> {
    Some(match encoded & 0x3fe0_0000 {
        0x13a00000 => Format::R8Unorm,
        0x0ba00000 => Format::R8Snorm,
        0x23a00000 => Format::R8Uint,
        0x1ba00000 => Format::R8Sint,
        0x3b600000 => Format::R16Float,
        0x13600000 => Format::R16Unorm,
        0x0b600000 => Format::R16Snorm,
        0x23600000 => Format::R16Uint,
        0x1b600000 => Format::R16Sint,
        0x3a400000 => Format::R32Float,
        0x22400000 => Format::R32Uint,
        0x1a400000 => Format::R32Sint,
        0x13000000 => Format::R8G8Unorm,
        0x0b000000 => Format::R8G8Snorm,
        0x23000000 => Format::R8G8Uint,
        0x1b000000 => Format::R8G8Sint,
        0x39e00000 => Format::R16G16Float,
        0x11e00000 => Format::R16G16Unorm,
        0x09e00000 => Format::R16G16Snorm,
        0x21e00000 => Format::R16G16Uint,
        0x19e00000 => Format::R16G16Sint,
        0x38800000 => Format::R32G32Float,
        0x20800000 => Format::R32G32Uint,
        0x18800000 => Format::R32G32Sint,
        0x12600000 => Format::R8G8B8Unorm,
        0x0a600000 => Format::R8G8B8Snorm,
        0x22600000 => Format::R8G8B8Uint,
        0x1a600000 => Format::R8G8B8Sint,
        0x38a00000 => Format::R16G16B16Float,
        0x10a00000 => Format::R16G16B16Unorm,
        0x08a00000 => Format::R16G16B16Snorm,
        0x20a00000 => Format::R16G16B16Uint,
        0x18a00000 => Format::R16G16B16Sint,
        0x38400000 => Format::R32G32B32Float,
        0x20400000 => Format::R32G32B32Uint,
        0x18400000 => Format::R32G32B32Sint,
        0x11400000 => Format::R8G8B8A8Unorm,
        0x09400000 => Format::R8G8B8A8Snorm,
        0x21400000 => Format::R8G8B8A8Uint,
        0x19400000 => Format::R8G8B8A8Sint,
        0x38600000 => Format::R16G16B16A16Float,
        0x10600000 => Format::R16G16B16A16Unorm,
        0x08600000 => Format::R16G16B16A16Snorm,
        0x20600000 => Format::R16G16B16A16Uint,
        0x18600000 => Format::R16G16B16A16Sint,
        0x38200000 => Format::R32G32B32A32Float,
        0x20200000 => Format::R32G32B32A32Uint,
        0x18200000 => Format::R32G32B32A32Sint,
        0x16000000 => Format::R10G10B10A2Unorm,
        0x26000000 => Format::R10G10B10A2Uint,
        0x3e200000 => Format::R11G11B10Float,
        0x2ba00000 => Format::R8Uscaled,
        0x33a00000 => Format::R8Sscaled,
        0x2b600000 => Format::R16Uscaled,
        0x33600000 => Format::R16Sscaled,
        0x2a400000 => Format::R32Uscaled,
        0x32400000 => Format::R32Sscaled,
        0x2b000000 => Format::R8G8Uscaled,
        0x33000000 => Format::R8G8Sscaled,
        0x29e00000 => Format::R16G16Uscaled,
        0x31e00000 => Format::R16G16Sscaled,
        0x28800000 => Format::R32G32Uscaled,
        0x30800000 => Format::R32G32Sscaled,
        0x2a600000 => Format::R8G8B8Uscaled,
        0x32600000 => Format::R8G8B8Sscaled,
        0x28a00000 => Format::R16G16B16Uscaled,
        0x30a00000 => Format::R16G16B16Sscaled,
        0x28400000 => Format::R32G32B32Uscaled,
        0x30400000 => Format::R32G32B32Sscaled,
        0x29400000 => Format::R8G8B8A8Uscaled,
        0x31400000 => Format::R8G8B8A8Sscaled,
        0x28600000 => Format::R16G16B16A16Uscaled,
        0x30600000 => Format::R16G16B16A16Sscaled,
        0x28200000 => Format::R32G32B32A32Uscaled,
        0x30200000 => Format::R32G32B32A32Sscaled,
        0x0e000000 => Format::R10G10B10A2Snorm,
        0x1e000000 => Format::R10G10B10A2Sint,
        0x2e000000 => Format::R10G10B10A2Uscaled,
        0x36000000 => Format::R10G10B10A2Sscaled,
        0x25e00000 => Format::A8B8G8R8Uint,
        _ => return None,
    })
}

/// The host fetch format of a hardware vertex attribute word and the attribute type its
/// translation converts the fetched value with, on a host with `host`'s capabilities. Without
/// vertex stores or geometry shaders, scaled formats are fetched as integers and converted.
pub fn vertex_input(attribute: u32, host: &jinnxd_shader::HostCapabilities) -> (Format, u8) {
    let converted = !host.vertex_store_and_atomics || !host.geometry_shaders;
    let scaled = host.scaled_vertex_formats && !converted;
    (
        vertex_fetch_format(attribute, scaled),
        vertex_attribute_type(attribute, scaled, converted),
    )
}

/// Select native vertex fetch formats, using integer fetch for 32-bit
/// normalized or scaled components and a fallback when scaled formats are unavailable.
fn vertex_fetch_format(attribute: u32, scaled: bool) -> Format {
    let kind = (attribute >> 27) & 7;
    let count = vertex32_components(attribute);
    let mut format = if count != 0 && matches!(kind, 1 | 2 | 5 | 6) {
        match (matches!(kind, 1 | 6), count) {
            (true, 1) => Format::R32Sint,
            (true, 2) => Format::R32G32Sint,
            (true, 3) => Format::R32G32B32Sint,
            (true, _) => Format::R32G32B32A32Sint,
            (false, 1) => Format::R32Uint,
            (false, 2) => Format::R32G32Uint,
            (false, 3) => Format::R32G32B32Uint,
            (false, _) => Format::R32G32B32A32Uint,
        }
    } else {
        let packed = if !scaled && matches!(kind, 5 | 6) {
            (attribute & (0x3f << 21)) | ((if kind == 5 { 4 } else { 3 }) << 27)
        } else {
            attribute
        };
        vertex_format(packed).unwrap_or(match kind {
            3 => Format::R32G32B32A32Sint,
            4 => Format::R32G32B32A32Uint,
            _ => Format::R32G32B32A32Float,
        })
    };
    if attribute & (1 << 31) != 0 {
        format = match format {
            Format::R8G8B8A8Unorm => Format::B8G8R8A8Unorm,
            Format::R10G10B10A2Unorm => Format::B10G10R10A2Unorm,
            _ => format,
        };
    }
    format
}

fn vertex_attribute_type(attribute: u32, scaled: bool, converted: bool) -> u8 {
    let kind = (attribute >> 27) & 7;
    let mut value = match kind {
        3 => 1,
        4 => 2,
        5 if !scaled => 4,
        6 if !scaled => 3,
        _ => 0,
    };
    let components = vertex32_components(attribute);
    if components != 0 && matches!(kind, 1 | 2 | 5 | 6) {
        value = match kind {
            1 => 6,
            2 => 5,
            5 => 4,
            _ => 3,
        } | 8
            | ((components as u8 - 1) << 4);
    }
    if converted && matches!((attribute >> 21) & 63, 0x30 | 0x31) {
        value |= 64;
        if matches!(kind, 1 | 3 | 6) {
            value |= 128;
        }
    }
    value
}

/// Select the scalar buffer-texture format for vertex-as-compute inputs.
/// Unknown formats use a typed RGBA fallback; 32-bit normalized or scaled
/// attributes are fetched as integers and converted by the shader.
pub fn vertex_scalar_format(attribute: u32) -> (ash::vk::Format, u32, u32) {
    let kind = (attribute >> 27) & 7;
    let components = vertex32_components(attribute);
    if components != 0 && matches!(kind, 1 | 2 | 5 | 6) {
        return (
            if matches!(kind, 1 | 6) {
                ash::vk::Format::R32_SINT
            } else {
                ash::vk::Format::R32_UINT
            },
            4,
            components,
        );
    }
    let (format, bytes, components) = match attribute & 0x3fe00000 {
        0x13a00000 => (Format::R8Unorm, 1, 1),
        0x0ba00000 => (Format::R8Snorm, 1, 1),
        0x23a00000 => (Format::R8Uint, 1, 1),
        0x1ba00000 => (Format::R8Sint, 1, 1),
        0x3b600000 => (Format::R16Float, 2, 1),
        0x13600000 => (Format::R16Unorm, 2, 1),
        0x0b600000 => (Format::R16Snorm, 2, 1),
        0x23600000 => (Format::R16Uint, 2, 1),
        0x1b600000 => (Format::R16Sint, 2, 1),
        0x3a400000 => (Format::R32Float, 4, 1),
        0x22400000 => (Format::R32Uint, 4, 1),
        0x1a400000 => (Format::R32Sint, 4, 1),
        0x13000000 => (Format::R8Unorm, 1, 2),
        0x0b000000 => (Format::R8Snorm, 1, 2),
        0x23000000 => (Format::R8Uint, 1, 2),
        0x1b000000 => (Format::R8Sint, 1, 2),
        0x39e00000 => (Format::R16Float, 2, 2),
        0x11e00000 => (Format::R16Unorm, 2, 2),
        0x09e00000 => (Format::R16Snorm, 2, 2),
        0x21e00000 => (Format::R16Uint, 2, 2),
        0x19e00000 => (Format::R16Sint, 2, 2),
        0x38800000 => (Format::R32Float, 4, 2),
        0x20800000 => (Format::R32Uint, 4, 2),
        0x18800000 => (Format::R32Sint, 4, 2),
        0x12600000 => (Format::R8Unorm, 1, 3),
        0x0a600000 => (Format::R8Snorm, 1, 3),
        0x22600000 => (Format::R8Uint, 1, 3),
        0x1a600000 => (Format::R8Sint, 1, 3),
        0x38a00000 => (Format::R16Float, 2, 3),
        0x10a00000 => (Format::R16Unorm, 2, 3),
        0x08a00000 => (Format::R16Snorm, 2, 3),
        0x20a00000 => (Format::R16Uint, 2, 3),
        0x18a00000 => (Format::R16Sint, 2, 3),
        0x38400000 => (Format::R32Float, 4, 3),
        0x20400000 => (Format::R32Uint, 4, 3),
        0x18400000 => (Format::R32Sint, 4, 3),
        0x11400000 => (Format::R8Unorm, 1, 4),
        0x09400000 => (Format::R8Snorm, 1, 4),
        0x21400000 => (Format::R8Uint, 1, 4),
        0x19400000 => (Format::R8Sint, 1, 4),
        0x38600000 => (Format::R16Float, 2, 4),
        0x10600000 => (Format::R16Unorm, 2, 4),
        0x08600000 => (Format::R16Snorm, 2, 4),
        0x20600000 => (Format::R16Uint, 2, 4),
        0x18600000 => (Format::R16Sint, 2, 4),
        0x38200000 => (Format::R32Float, 4, 4),
        0x20200000 => (Format::R32Uint, 4, 4),
        0x18200000 => (Format::R32Sint, 4, 4),
        0x16000000 => (Format::R10G10B10A2Unorm, 4, 4),
        0x26000000 => (Format::R10G10B10A2Uint, 4, 4),
        0x3e200000 => (Format::R11G11B10Float, 4, 3),
        0x2ba00000 => (Format::R8Uint, 1, 1),
        0x33a00000 => (Format::R8Sint, 1, 1),
        0x2b600000 => (Format::R16Uint, 2, 1),
        0x33600000 => (Format::R16Sint, 2, 1),
        0x2a400000 => (Format::R32Uint, 4, 1),
        0x32400000 => (Format::R32Sint, 4, 1),
        0x2b000000 => (Format::R8Uint, 1, 2),
        0x33000000 => (Format::R8Sint, 1, 2),
        0x29e00000 => (Format::R16Uint, 2, 2),
        0x31e00000 => (Format::R16Sint, 2, 2),
        0x28800000 => (Format::R32Uint, 4, 2),
        0x30800000 => (Format::R32Sint, 4, 2),
        0x2a600000 => (Format::R8Uint, 1, 3),
        0x32600000 => (Format::R8Sint, 1, 3),
        0x28a00000 => (Format::R16Uint, 2, 3),
        0x30a00000 => (Format::R16Sint, 2, 3),
        0x28400000 => (Format::R32Uint, 4, 3),
        0x30400000 => (Format::R32Sint, 4, 3),
        0x29400000 => (Format::R8Uint, 1, 4),
        0x31400000 => (Format::R8Sint, 1, 4),
        0x28600000 => (Format::R16Uint, 2, 4),
        0x30600000 => (Format::R16Sint, 2, 4),
        0x28200000 => (Format::R32Uint, 4, 4),
        0x30200000 => (Format::R32Sint, 4, 4),
        0x0e000000 => (Format::R10G10B10A2Uint, 4, 4),
        0x1e000000 => (Format::R10G10B10A2Uint, 4, 4),
        0x2e000000 => (Format::R10G10B10A2Uint, 4, 4),
        0x36000000 => (Format::R10G10B10A2Sint, 4, 4),
        _ => {
            return (
                match kind {
                    3 => ash::vk::Format::R32_SINT,
                    4 => ash::vk::Format::R32_UINT,
                    _ => ash::vk::Format::R32_SFLOAT,
                },
                4,
                4,
            );
        }
    };
    (format.vulkan(), bytes, components)
}
pub(crate) fn vertex32_components(attribute: u32) -> u32 {
    match (attribute >> 21) & 63 {
        0x12 => 1,
        4 => 2,
        2 => 3,
        1 => 4,
        _ => 0,
    }
}
