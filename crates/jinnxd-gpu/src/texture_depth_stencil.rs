use crate::{DepthStencilMode, TextureCacheError, texture_upload::upload_bytes};
use ash::vk;
use jinnxd_vulkan::{Format, gal::UploadBytes, graphics::*};

pub(crate) fn guest_aspect(format: Format, mode: Option<DepthStencilMode>) -> vk::ImageAspectFlags {
    match format {
        Format::S8Uint => vk::ImageAspectFlags::STENCIL,
        Format::D16Unorm | Format::D32Float | Format::X8UintD24Unorm => vk::ImageAspectFlags::DEPTH,
        Format::D24UnormS8Uint | Format::S8UintD24Unorm | Format::D32FloatS8Uint => match mode {
            Some(DepthStencilMode::Depth) => vk::ImageAspectFlags::DEPTH,
            Some(DepthStencilMode::Stencil) => vk::ImageAspectFlags::STENCIL,
            None => vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
        },
        _ => vk::ImageAspectFlags::COLOR,
    }
}

pub(crate) fn encoding(
    guest: Format,
    native: vk::Format,
) -> Result<Option<PlanarGuestMode>, TextureCacheError> {
    use Format::*;
    Ok(match (guest, native) {
        (D16Unorm, vk::Format::D16_UNORM)
        | (D32Float, vk::Format::D32_SFLOAT)
        | (S8Uint, vk::Format::S8_UINT) => None,
        (D24UnormS8Uint | S8UintD24Unorm, vk::Format::D24_UNORM_S8_UINT) => {
            Some(PlanarGuestMode::NativeD24S8)
        }
        (X8UintD24Unorm, vk::Format::X8_D24_UNORM_PACK32) => Some(PlanarGuestMode::NativeD24),
        (D24UnormS8Uint | S8UintD24Unorm | X8UintD24Unorm, vk::Format::D32_SFLOAT_S8_UINT) => {
            Some(PlanarGuestMode::EmulatedD24S8)
        }
        (D32FloatS8Uint, vk::Format::D32_SFLOAT_S8_UINT) => Some(PlanarGuestMode::Z32S8),
        _ => {
            return Err(TextureCacheError::Unsupported(
                "guest depth/stencil native encoding",
            ));
        }
    })
}

/// Up to two planes, each an aspect and its bytes.
type UploadPlanes = [Option<(vk::ImageAspectFlags, UploadBytes)>; 2];

pub(crate) fn upload_planes(
    input: &[u8],
    mode: PlanarGuestMode,
) -> Result<UploadPlanes, TextureCacheError> {
    let bytes = if mode == PlanarGuestMode::Z32S8 { 8 } else { 4 };
    let pixels = || input.chunks_exact(bytes);
    let depth = upload_bytes(pixels().len() * 4, |depth| {
        for (pixel, out) in pixels().zip(depth.chunks_exact_mut(4)) {
            let word = u32::from_le_bytes(pixel[..4].try_into().unwrap());
            let value = match mode {
                PlanarGuestMode::Z32S8 => word,
                PlanarGuestMode::EmulatedD24S8 => {
                    (((word >> 8) as f64 / 0xffffff as f64) as f32).to_bits()
                }
                PlanarGuestMode::NativeD24S8 | PlanarGuestMode::NativeD24 => word >> 8,
            };
            out.copy_from_slice(&value.to_le_bytes());
        }
        Ok(())
    })?;
    let stencil = (mode != PlanarGuestMode::NativeD24)
        .then(|| {
            upload_bytes(pixels().len(), |stencil| {
                for (pixel, out) in pixels().zip(stencil) {
                    *out = if bytes == 8 { pixel[4] } else { pixel[0] };
                }
                Ok(())
            })
        })
        .transpose()?;
    Ok([
        Some((vk::ImageAspectFlags::DEPTH, depth)),
        stencil.map(|stencil| (vk::ImageAspectFlags::STENCIL, stencil)),
    ])
}
