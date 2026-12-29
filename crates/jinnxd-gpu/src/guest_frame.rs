//! A display surface is CPU-addressed and shares the process's ordinary texture
//! cache.
use crate::*;
use jinnxd_texture::TextureLayout;
use jinnxd_vulkan::gal::{ImageCrop, TextureView};

/// Captures the surface's texture, synchronized with guest memory, and its crop.
pub(crate) fn capture_frame(
    info: &DisplayFrameInfo,
    textures: &mut TextureCache,
    owner: &crate::host_sync::SyncRegistry,
) -> Result<(TextureView, ImageCrop), ThreedError> {
    let surface = texture_info(info)?;
    let layout = TextureLayout::new(surface.layout_descriptor().map_err(ThreedError::backend)?)
        .map_err(ThreedError::backend)?;
    let range = jinnxd_memory::MultiRange::new(info.cpu_address, layout.guest_size() as u64);
    let texture = textures
        .find_or_create_texture(
            None,
            crate::image::TextureSearchFlags::WITH_UPSCALE,
            surface,
            None,
            Some(range),
            owner,
        )
        .map_err(ThreedError::backend)?
        .ok_or_else(|| ThreedError::Invalid("display surface has no storage"))?;
    textures.tick().map_err(ThreedError::backend)?;
    textures
        .synchronize_memory(texture, owner)
        .map_err(ThreedError::backend)?;
    let texture = textures.texture(texture).map_err(ThreedError::backend)?;
    let view = texture
        .host_texture()
        .cloned()
        .ok_or_else(|| ThreedError::Invalid("display surface has no host texture"))?;
    let size = [texture.info().width, texture.info().height];
    let crop = frame_crop(info, &view, texture.scale_factor(), size)?;
    Ok((view, crop))
}

/// The crop of `view`, a frame's texture of `size` texels drawn at `scale`, that the display
/// shows of `info`.
pub(crate) fn frame_crop(
    info: &DisplayFrameInfo,
    view: &TextureView,
    scale: f32,
    size: [i32; 2],
) -> Result<ImageCrop, ThreedError> {
    let crop = info.crop;
    let left = (crop.left as f32 * scale) as i32;
    let mut right = (crop.right as f32 * scale).ceil() as i32;
    let top = (crop.top as f32 * scale) as i32;
    let mut bottom = (crop.bottom as f32 * scale).ceil() as i32;
    // Clip an implicit full crop to the declared guest dimensions when the
    // texture is larger.
    if size[0] > info.width as i32 || size[1] > info.height as i32 {
        if top == 0 && bottom == 0 {
            bottom = size[1].min(info.height as i32);
        }
        if left == 0 && right == 0 {
            right = size[0].min(info.width as i32);
        }
    }
    let extent = view.extent();
    if left == 0 && right == 0 {
        right = extent[0] as i32;
    }
    if top == 0 && bottom == 0 {
        bottom = extent[1] as i32;
    }
    if left < 0 || top < 0 || right <= left || bottom <= top {
        return Err(ThreedError::Invalid("display crop"));
    }
    Ok(ImageCrop {
        left,
        right,
        top,
        bottom,
        flip_x: crop.flip_x,
        flip_y: crop.flip_y,
        is_stretched: crop.is_stretched,
        aspect_ratio_x: crop.aspect_ratio_x,
        aspect_ratio_y: crop.aspect_ratio_y,
    })
}

/// The texture the display reads a frame's surface as.
pub(crate) fn texture_info(info: &DisplayFrameInfo) -> Result<TextureInfo, ThreedError> {
    let width = i32::try_from(info.width).map_err(ThreedError::backend)?;
    let height = i32::try_from(info.height).map_err(ThreedError::backend)?;
    let format = match info.format {
        DisplayFormat::Rgba8 => jinnxd_vulkan::Format::R8G8B8A8Unorm,
        DisplayFormat::Bgra8 => jinnxd_vulkan::Format::B8G8R8A8Unorm,
        DisplayFormat::Rgb565 => jinnxd_vulkan::Format::B5G6R5Unorm,
        DisplayFormat::Rgba4 => jinnxd_vulkan::Format::R4G4B4A4Unorm,
        DisplayFormat::Rgb10A2 => jinnxd_vulkan::Format::R10G10B10A2Unorm,
    };
    Ok(TextureInfo {
        gpu_address: 0,
        width,
        height,
        depth_or_layers: 1,
        levels: 1,
        samples_in_x: 1,
        samples_in_y: 1,
        stride: info.stride,
        is_linear: info.is_linear,
        gob_blocks_y: info.gob_blocks_y,
        gob_blocks_z: 1,
        gob_blocks_tile_x: 1,
        gob: info.gob,
        target: TextureTarget::Texture2D,
        format: TextureFormatInfo {
            format,
            block_width: 1,
            block_height: 1,
            bytes_per_block: info.format.bytes_per_pixel(),
            components: 4,
        },
        depth_stencil_mode: DepthStencilMode::Depth,
        swizzle: [
            SwizzleComponent::Red,
            SwizzleComponent::Green,
            SwizzleComponent::Blue,
            SwizzleComponent::Alpha,
        ],
        layer_stride: 0,
        invalid_format: None,
    })
}
