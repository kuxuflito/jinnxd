//! Host texture copies: multisample conversions, copies between texel sizes,
//! depth/color blits and plain image copies.
use super::texture_compatibility::is_multisample;
use super::{HostTexture, TextureContext};
use crate::{TextureCacheError, TextureInfo, TextureTarget};
use ash::vk;
use jinnxd_vulkan::{
    gal::TextureView,
    graphics::{ImageHelperKind, SampleCopy, ViewInfo},
};

/// One subresource range of a host texture, relative to the view.
#[derive(Clone, Copy)]
struct Selection {
    layer: u32,
    level: u32,
    layers: u32,
    levels: u32,
}

/// Copies `source` into `destination` from the given layer and level.
pub(crate) fn copy_to(
    context: &TextureContext,
    source: (&HostTexture, &TextureInfo),
    destination: (&HostTexture, &TextureInfo),
    first_layer: i32,
    first_level: i32,
) -> Result<(), TextureCacheError> {
    let (src, src_info) = source;
    let (dst, dst_info) = destination;
    // Depth slices of a 3D texture count as layers,
    // and a 3D destination has the depth of its first level.
    let dst_slices = if dst_info.target == TextureTarget::Texture3D {
        (dst_info.depth() >> first_level).max(1)
    } else {
        dst_info.layers()
    };
    let layers = (depth_or_layers(src_info) as u32)
        .min((dst_slices - first_layer).max(0) as u32)
        .max(1);
    let levels = (src_info.levels as u32).min((dst_info.levels - first_level).max(0) as u32);
    copy(
        context,
        (src, src_info),
        (dst, dst_info),
        Selection {
            layer: 0,
            level: 0,
            layers,
            levels,
        },
        Selection {
            layer: first_layer as u32,
            level: first_level as u32,
            layers,
            levels,
        },
    )
}

/// Copies one layer of one level. Each side names its texture, info and
/// `(layer, level)`.
pub(crate) fn copy_slice(
    context: &TextureContext,
    source: (&HostTexture, &TextureInfo, (i32, i32)),
    destination: (&HostTexture, &TextureInfo, (i32, i32)),
) -> Result<(), TextureCacheError> {
    let single = |(layer, level): (i32, i32)| Selection {
        layer: layer as u32,
        level: level as u32,
        layers: 1,
        levels: 1,
    };
    copy(
        context,
        (source.0, source.1),
        (destination.0, destination.1),
        single(source.2),
        single(destination.2),
    )
}

/// Copies whole textures with scaling when their dimensions differ.
pub(crate) fn copy_scaled(
    context: &TextureContext,
    source: &HostTexture,
    destination: &HostTexture,
) -> Result<(), TextureCacheError> {
    copy_scaled_with(&mut &context.renderer, source, destination)
}

pub(crate) fn copy_scaled_with(
    io: &mut impl jinnxd_vulkan::gal::TextureIo,
    source: &HostTexture,
    destination: &HostTexture,
) -> Result<(), TextureCacheError> {
    let whole = |view: &HostTexture| {
        let [width, height, _] = view.extent();
        [[0, 0], [width as i32, height as i32]]
    };
    io.copy_texture_scaled(source, destination, whole(source), whole(destination), true)?;
    Ok(())
}

fn volume(view: &TextureView) -> bool {
    view.texture_info().image.kind == vk::ImageType::TYPE_3D
}

/// A view of `selection` of `view`'s image. Layers of a 3D image are depth
/// slices, selected by copy offsets instead.
fn subview(
    context: &TextureContext,
    view: &TextureView,
    selection: Selection,
    aspect: vk::ImageAspectFlags,
) -> Result<TextureView, TextureCacheError> {
    let info = view.info();
    let level = info.mips.start + selection.level;
    let (kind, layers) = if volume(view) {
        (vk::ImageViewType::TYPE_3D, 0..1)
    } else {
        let layer = info.layers.start + selection.layer;
        (
            if selection.layers > 1 {
                vk::ImageViewType::TYPE_2D_ARRAY
            } else {
                vk::ImageViewType::TYPE_2D
            },
            layer..layer + selection.layers,
        )
    };
    Ok(context.renderer.create_texture_view_with_format(
        view.texture().clone(),
        ViewInfo {
            kind,
            mips: level..level + selection.levels,
            layers,
            aspect,
            components: vk::ComponentMapping::default(),
        },
        view.format(),
    )?)
}

fn helper(
    context: &TextureContext,
    kind: ImageHelperKind,
) -> Result<jinnxd_vulkan::gal::ImageHelper, TextureCacheError> {
    context
        .helper(kind)
        .ok_or(TextureCacheError::MissingImageHelper(kind))
}

fn copy(
    context: &TextureContext,
    source: (&HostTexture, &TextureInfo),
    destination: (&HostTexture, &TextureInfo),
    src_selection: Selection,
    dst_selection: Selection,
) -> Result<(), TextureCacheError> {
    let (src, src_info) = source;
    let (dst, dst_info) = destination;
    if src_selection.levels == 0 {
        return Ok(());
    }
    let src_aspect = src.texture_info().image.aspect();
    let dst_aspect = dst.texture_info().image.aspect();
    let src_ms = is_multisample(src_info.target);
    let dst_ms = is_multisample(dst_info.target);
    if src_ms != dst_ms {
        return copy_multisample(context, source, destination, src_selection, dst_selection);
    }
    if src_aspect != dst_aspect {
        return copy_aspects(context, (src, dst), src_selection, dst_selection);
    }
    let src_bytes = src
        .texture_info()
        .image
        .transfer_block(color_or(src_aspect))?[2];
    let dst_bytes = dst
        .texture_info()
        .image
        .transfer_block(color_or(dst_aspect))?[2];
    if src_bytes != dst_bytes {
        let kind = if src_bytes < dst_bytes {
            ImageHelperKind::ReinterpretWidening
        } else {
            ImageHelperKind::ReinterpretShortening
        };
        helper(context, kind)?.copy_incompatible(
            subview(context, src, src_selection, src_aspect)?.id(),
            subview(context, dst, dst_selection, dst_aspect)?.id(),
        )?;
        return Ok(());
    }
    if volume(src) || volume(dst) {
        return copy_volume(context, (src, dst), src_selection, dst_selection);
    }
    context.renderer.pipeline().copy_texture(
        subview(context, src, src_selection, src_aspect)?.id(),
        subview(context, dst, dst_selection, dst_aspect)?.id(),
    )?;
    Ok(())
}

/// Converts between multisample and single-sample textures using helpers
/// selected by the image aspects and physical sample count.
fn copy_multisample(
    context: &TextureContext,
    source: (&HostTexture, &TextureInfo),
    destination: (&HostTexture, &TextureInfo),
    src_selection: Selection,
    dst_selection: Selection,
) -> Result<(), TextureCacheError> {
    let (src, src_info) = source;
    let (dst, dst_info) = destination;
    let src_ms = is_multisample(src_info.target);
    let dst_ms = is_multisample(dst_info.target);
    let samples =
        crate::texture_multisample::requested_samples(if src_ms { src_info } else { dst_info })?;
    let direction = if dst_ms {
        SampleCopy::ToMultisample
    } else {
        SampleCopy::from_native(src.texture_info().image.samples)
    };
    let src_aspect = src.texture_info().image.aspect();
    let dst_aspect = dst.texture_info().image.aspect();
    let planes = src_aspect & dst_aspect;
    if planes.is_empty() {
        return Ok(());
    }
    let (first, stencil) = direction.helpers(planes);
    let stencil = stencil.map(|kind| helper(context, kind)).transpose()?;
    let from = subview(context, src, src_selection, src_aspect)?;
    let to = subview(context, dst, dst_selection, dst_aspect)?;
    let helper = helper(context, first)?;
    if dst_ms {
        helper.copy_to_ms(stencil.as_ref(), from.id(), to.id(), samples)?;
    } else {
        helper.copy_from_ms(stencil.as_ref(), from.id(), to.id(), samples)?;
    }
    Ok(())
}

/// Copies between depth and color textures.
fn copy_aspects(
    context: &TextureContext,
    (src, dst): (&HostTexture, &HostTexture),
    src_selection: Selection,
    dst_selection: Selection,
) -> Result<(), TextureCacheError> {
    let src_aspect = src.texture_info().image.aspect();
    let dst_aspect = dst.texture_info().image.aspect();
    let kind = if dst_aspect.contains(vk::ImageAspectFlags::DEPTH) {
        ImageHelperKind::DepthBlit
    } else {
        ImageHelperKind::ColorBlit
    };
    helper(context, kind)?.copy_color(
        subview(context, src, src_selection, src_aspect)?.id(),
        subview(context, dst, dst_selection, dst_aspect)?.id(),
    )?;
    Ok(())
}

/// Copies where either side is a 3D image, whose layers are depth slices.
/// Each level copies the slices, width and height that fit within both sides.
fn copy_volume(
    context: &TextureContext,
    (src, dst): (&HostTexture, &HostTexture),
    src_selection: Selection,
    dst_selection: Selection,
) -> Result<(), TextureCacheError> {
    let src_aspect = src.texture_info().image.aspect();
    let dst_aspect = dst.texture_info().image.aspect();
    let [src_block_width, src_block_height, _] = src
        .texture_info()
        .image
        .transfer_block(color_or(src_aspect))?;
    let [dst_block_width, dst_block_height, _] = dst
        .texture_info()
        .image
        .transfer_block(color_or(dst_aspect))?;
    let first_slice = |view: &TextureView, selection: Selection| {
        if volume(view) { selection.layer } else { 0 }
    };
    let (src_z, dst_z) = (
        first_slice(src, src_selection),
        first_slice(dst, dst_selection),
    );
    for level in 0..src_selection.levels {
        let at = |selection: Selection, layers: u32| Selection {
            layer: selection.layer,
            level: selection.level + level,
            layers,
            levels: 1,
        };
        let src_extent = mip_extent(src, src_selection.level + level);
        let dst_extent = mip_extent(dst, dst_selection.level + level);
        let slices = |view: &TextureView, extent: [u32; 3], z: u32, selection: Selection| {
            if volume(view) {
                extent[2].saturating_sub(z).min(selection.layers)
            } else {
                selection.layers
            }
        };
        let requested_depth = if volume(src) {
            (src_selection.layers >> level).max(1)
        } else {
            src_selection.layers
        };
        let depth = requested_depth
            .min(slices(src, src_extent, src_z, src_selection))
            .min(slices(dst, dst_extent, dst_z, dst_selection));
        if depth == 0 {
            break;
        }
        let width = clamp_copy_extent(
            src_extent[0],
            dst_extent[0],
            src_block_width,
            dst_block_width,
        );
        let height = clamp_copy_extent(
            src_extent[1],
            dst_extent[1],
            src_block_height,
            dst_block_height,
        );
        if width == 0 || height == 0 {
            break;
        }
        // The array side takes one layer per copied slice.
        let from = subview(context, src, at(src_selection, depth), src_aspect)?;
        let to = subview(context, dst, at(dst_selection, depth), dst_aspect)?;
        context.renderer.pipeline().copy_texture_region(
            from.id(),
            to.id(),
            [0, 0, src_z],
            [0, 0, dst_z],
            [width, height, depth],
        )?;
    }
    Ok(())
}

/// The texel extent of `level` of the view, depth included for a 3D image.
fn mip_extent(view: &TextureView, level: u32) -> [u32; 3] {
    let image = &view.texture_info().image;
    let level = view.info().mips.start + level;
    let mut extent = image.extent.map(|n| (n >> level).max(1));
    if !volume(view) {
        extent[2] = 1;
    }
    extent
}

/// A copy extent in source texels that fits in both mips. Between compressed
/// and uncompressed formats one block of the
/// compressed side is one texel of the other.
fn clamp_copy_extent(src: u32, dst: u32, src_block: u32, dst_block: u32) -> u32 {
    let dst_in_src = if src_block == dst_block {
        dst
    } else {
        dst.div_ceil(dst_block) * src_block
    };
    src.min(dst_in_src)
}

fn depth_or_layers(info: &TextureInfo) -> i32 {
    if info.target == TextureTarget::Texture3D {
        info.depth()
    } else {
        info.layers()
    }
}

fn color_or(aspect: vk::ImageAspectFlags) -> vk::ImageAspectFlags {
    if aspect.contains(vk::ImageAspectFlags::COLOR) {
        vk::ImageAspectFlags::COLOR
    } else if aspect.contains(vk::ImageAspectFlags::DEPTH) {
        vk::ImageAspectFlags::DEPTH
    } else {
        vk::ImageAspectFlags::STENCIL
    }
}
