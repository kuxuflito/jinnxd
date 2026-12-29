//! A texture as the GPU runtime describes guest textures (`TextureInfo`), from which the host
//! images (`images`) are created and their views made.
use super::{
    formats,
    texture::{self, Texture, View},
};
use jinnxd_gpu::{
    DepthStencilMode, SwizzleComponent, TextureFormatInfo, TextureInfo, TextureTarget,
};
use jinnxd_texture::MemoryLayout;

/// The cache's description of `view` of `texture`, the GPU address it starts at and the bytes
/// from there to the end of the texture's storage; none for a texture the host path cannot
/// store. A view of a range of levels or layers starts at its first level or layer and keeps
/// the texture's layer stride. A render target's view of a 3D texture selects depth slices
/// (`depth_slices`) and spans the whole storage, in which the slices interleave.
pub(crate) fn view_info(texture: &Texture, view: &View) -> Option<(TextureInfo, u64, u64)> {
    let (mut info, size) = info(texture)?;
    let description = &texture.description;
    if view.set & (texture::VIEW_FORMAT | texture::VIEW_SWIZZLE) != 0 {
        let format = if view.set & texture::VIEW_FORMAT != 0 {
            info.format = format_info(view.format)?;
            view.format
        } else {
            description.format
        };
        let components = if view.set & texture::VIEW_SWIZZLE != 0 {
            view.swizzle.map(u32::from)
        } else {
            description.swizzle
        };
        info.swizzle = texture_swizzle(format, components);
    }
    if view.set & texture::VIEW_DEPTH_STENCIL != 0 {
        info.depth_stencil_mode = depth_stencil_mode(view.depth_stencil_mode);
    }
    if view.set & texture::VIEW_TARGET != 0 {
        info.target = target(view.target)?;
    }
    let levels = description.levels.max(1);
    let layers = texture::layers(description);
    let (base, level_count) = match view.set & texture::VIEW_LEVELS {
        0 => (0, levels),
        _ => (u32::from(view.base_level), u32::from(view.level_count)),
    };
    if info.target == TextureTarget::Texture3D && view.set & texture::VIEW_ATTACHMENT != 0 {
        return Some((depth_slices(info, view, base), texture.address, size));
    }
    let (first, layer_count) = match view.set & texture::VIEW_LAYERS {
        0 => (0, layers),
        _ => (u32::from(view.first_layer), u32::from(view.layer_count)),
    };
    let level_count = if level_count == 0 {
        levels - base.min(levels)
    } else {
        level_count
    };
    let layer_count = if layer_count == 0 {
        layers - first.min(layers)
    } else {
        layer_count
    };
    let mut offset = 0;
    if base != 0 || level_count != levels || first != 0 || layer_count != layers {
        let layout = texture::layout(description)?;
        let mip = layout.mips().get(base as usize)?;
        info.layer_stride = layout.layer_stride() as u64;
        offset = u64::from(first) * info.layer_stride + mip.guest_offset as u64;
        info.width = (info.width >> base).max(1);
        info.height = (info.height >> base).max(1);
        if info.target == TextureTarget::Texture3D {
            info.depth_or_layers = (info.depth_or_layers >> base).max(1);
        }
        info.gob_blocks_y = mip.gob_blocks_y;
        info.gob_blocks_z = mip.gob_blocks_z;
        info.levels = level_count.max(1) as i32;
        info.limit_mip_levels();
    }
    if info.target != TextureTarget::Texture3D {
        info.depth_or_layers = array_depth(info.target, layer_count);
    }
    let size = size.checked_sub(offset)?;
    Some((info, texture.address + offset, size))
}

/// A render target's view of a 3D texture `info`: the depth slices of level `base` that the
/// view's layers select, all of them when it selects none, as a 2D array of one level, which
/// the host makes as a 2D array view of the 3D image as the texture cache's render targets do.
fn depth_slices(mut info: TextureInfo, view: &View, base: u32) -> TextureInfo {
    let level = |extent: i32| extent.checked_shr(base).unwrap_or(0).max(1);
    let depth = level(info.depth_or_layers);
    let (first, count) = match view.set & texture::VIEW_LAYERS {
        0 => (0, 0),
        _ => (i32::from(view.first_layer), i32::from(view.layer_count)),
    };
    info.target = TextureTarget::Texture2DArray;
    info.width = level(info.width);
    info.height = level(info.height);
    info.depth_or_layers = match count {
        0 => depth - first.min(depth),
        count => count,
    }
    .max(1);
    info.levels = 1;
    info
}

/// The faces of a cube map.
const CUBE_FACES: u32 = 6;

/// The cache's `depth_or_layers` of an array of `layers` layers viewed as `target`: a cube-map
/// array counts whole cubes, as NVN counts its layers in faces.
fn array_depth(target: TextureTarget, layers: u32) -> i32 {
    match target {
        TextureTarget::CubemapArray => layers / CUBE_FACES,
        _ => layers,
    }
    .max(1) as i32
}

/// The cache's description of `texture` and the bytes of its storage; none for a texture the
/// host path cannot store yet.
pub(crate) fn info(texture: &texture::Texture) -> Option<(TextureInfo, u64)> {
    let description = &texture.description;
    let layout = texture::layout(description)?;
    let descriptor = layout.descriptor();
    let (is_linear, stride, gob_blocks_y, gob_blocks_z, gob_blocks_tile_x) =
        match descriptor.memory_layout {
            MemoryLayout::Pitch { stride } => (true, stride, 1, 1, 1),
            MemoryLayout::BlockLinear {
                gob_blocks_y,
                gob_blocks_z,
                gob_blocks_x,
                ..
            } => (false, 0, gob_blocks_y, gob_blocks_z, gob_blocks_x),
        };
    let target = target(description.target)?;
    let (samples_in_x, samples_in_y) = texture::sample_extent(description.samples);
    let depth_or_layers = match target {
        TextureTarget::Texture3D => description.depth as i32,
        _ => array_depth(target, texture::layers(description)),
    };
    let mut info = TextureInfo {
        gpu_address: texture.address,
        width: i32::try_from(descriptor.width).ok()?,
        height: i32::try_from(descriptor.height).ok()?,
        depth_or_layers: depth_or_layers.max(1),
        levels: descriptor.levels as i32,
        samples_in_x,
        samples_in_y,
        stride,
        is_linear,
        gob_blocks_y,
        gob_blocks_z,
        gob_blocks_tile_x,
        gob: description.gob,
        target,
        format: format_info(description.format)?,
        depth_stencil_mode: depth_stencil_mode(description.depth_stencil_mode),
        swizzle: texture_swizzle(description.format, description.swizzle),
        layer_stride: 0,
        invalid_format: None,
    };
    info.limit_mip_levels();
    if info.levels != descriptor.levels as i32 && descriptor.layers > 1 {
        // The unused tail levels occupy space between layers in guest storage.
        info.layer_stride = layout.layer_stride() as u64;
    }
    Some((info, layout.guest_size() as u64))
}

/// The cache's format of an `NVNformat`.
pub(crate) fn format_info(format: u32) -> Option<TextureFormatInfo> {
    let block = formats::block(format)?;
    Some(TextureFormatInfo {
        format: formats::renderer(format)?,
        block_width: block.width as u8,
        block_height: block.height as u8,
        bytes_per_block: block.bytes as u8,
        components: formats::components(format),
    })
}
/// `NVNtextureDepthStencilMode`.
fn depth_stencil_mode(mode: u32) -> DepthStencilMode {
    match mode {
        1 => DepthStencilMode::Stencil,
        _ => DepthStencilMode::Depth,
    }
}
/// `NVNtextureTarget`; one-dimensional textures are two-dimensional with a height of one.
fn target(target: u32) -> Option<TextureTarget> {
    Some(match target {
        0 | 1 | 7 => TextureTarget::Texture2D,
        2 => TextureTarget::Texture3D,
        3 | 4 => TextureTarget::Texture2DArray,
        5 => TextureTarget::Texture2DMultisample,
        6 => TextureTarget::Texture2DMultisampleArray,
        8 => TextureTarget::Cubemap,
        9 => TextureTarget::CubemapArray,
        _ => return None,
    })
}
/// RGB BC1 and packed formats without an alpha channel use shared RGBA storage with an opaque
/// alpha channel in every component that reads it.
fn texture_swizzle(format: u32, components: [u32; 4]) -> [SwizzleComponent; 4] {
    components.map(|value| match value {
        1 => SwizzleComponent::One,
        2 => SwizzleComponent::Red,
        3 => SwizzleComponent::Green,
        4 => SwizzleComponent::Blue,
        5 if formats::fourth_component_reads_one(format) => SwizzleComponent::One,
        5 => SwizzleComponent::Alpha,
        _ => SwizzleComponent::Zero,
    })
}
