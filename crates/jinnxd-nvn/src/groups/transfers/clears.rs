//! Bound-target and texture clears.
use super::region::{REGION_SIZE, Region};
use crate::{
    entries,
    executor::Executor,
    groups::targets::{self, TargetView, described, target_view},
    images::{Access, Reach},
    record::Command,
    texture::{self, RECORD_SIZE, VIEW_SIZE, View},
    unsupported::unsupported,
};
use ash::vk;
use jinnxd_gpu::{HostDriverContext, HostDriverError, TextureTarget};
use jinnxd_vulkan::gal::DepthStencilValues;
/// `NVNclearColorMask`: red through the alpha component.
const COLOR_MASK: u32 = 0xf;
/// The stencil bits a clear can write.
const STENCIL_MASK: u32 = 0xff;
/// `NVN_MAX_COLOR_TARGETS`.
const COLOR_TARGETS: u32 = 8;

/// `nvnCommandBufferClearColor{,i,ui}(cmd, index, color, mask)`: clears selected components
/// of a bound target within the first scissor.
pub(super) fn clear_color(
    executor: &mut Executor,
    command: &Command,
    data: &[u8],
    context: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    if !executor.draws.render_allowed(context)? {
        return Ok(());
    }
    let entry = entries::name(usize::from(command.entry()));
    let index = command.argument(0) as u32;
    let mask = command.argument(2) as u32;
    if index >= COLOR_TARGETS {
        return Err(unsupported(entry, format!("color target index {index}")));
    }
    if mask & !COLOR_MASK != 0 {
        return Err(unsupported(entry, format!("a color mask of {mask:#x}")));
    }
    if mask == 0 {
        return Ok(());
    }
    let reach = if mask == COLOR_MASK {
        Reach::Write
    } else {
        Reach::Used
    };
    targets::clear_use(executor, Some(index), reach)?;
    executor.rectangles.emit(executor.draws.recorder());
    let recorder = executor.draws.recorder();
    if mask == COLOR_MASK {
        recorder.clear_color(index, clear_value(data));
    } else {
        let mask = vk::ColorComponentFlags::from_raw(mask);
        recorder.clear_color_masked(index, clear_value(data), mask);
    }
    Ok(())
}
/// `nvnCommandBufferClearDepthStencil(cmd, depth, depthMask, stencil, stencilMask)`.
pub(super) fn clear_depth_stencil(
    executor: &mut Executor,
    command: &Command,
    _: &[u8],
    context: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    if !executor.draws.render_allowed(context)? {
        return Ok(());
    }
    let values = DepthStencilValues {
        depth: command.float(0),
        depth_mask: command.argument(0) as u8 != 0,
        stencil: command.argument(1) as u32,
        stencil_mask: command.argument(2) as u32,
    };
    let stencil_mask = values.stencil_mask & STENCIL_MASK;
    if !values.depth_mask && stencil_mask == 0 {
        return Ok(());
    }
    let native_clear = stencil_mask == 0 || stencil_mask == STENCIL_MASK;
    let reach = if targets::depth_clear_is_full_aspect(
        &executor.targets,
        values.depth_mask,
        stencil_mask,
        STENCIL_MASK,
    ) {
        Reach::Write
    } else {
        Reach::Used
    };
    targets::clear_use(executor, None, reach)?;
    executor.rectangles.emit(executor.draws.recorder());
    let recorder = executor.draws.recorder();
    if native_clear {
        recorder.clear_depth_stencil(
            values.depth_mask.then_some(values.depth),
            (stencil_mask != 0).then_some(values.stencil),
        );
    } else {
        recorder.clear_depth_stencil_masked(values);
    }
    Ok(())
}

/// `nvnCommandBufferClearTexture{,i,ui}(cmd, texture, view, region, color, mask)`: clears the
/// view's base level within the texel region, in the region's layers of a layered view. The
/// clear writes through a render target, so it ignores component swizzles as render targets do.
pub(super) fn clear_texture(
    executor: &mut Executor,
    command: &Command,
    data: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    let entry = entries::name(usize::from(command.entry()));
    let (texture, rest) = data.split_at(RECORD_SIZE);
    let Some(texture) = texture::read_record(texture.try_into().unwrap()) else {
        return Err(unsupported(entry, "a null texture"));
    };
    let mut view = View::from_bytes(rest[..VIEW_SIZE].try_into().unwrap());
    let region = Region::from_bytes(&rest[VIEW_SIZE..VIEW_SIZE + REGION_SIZE]);
    let mask = command.argument(4) as u32;
    if mask & !COLOR_MASK != 0 {
        return Err(unsupported(entry, format!("a color mask of {mask:#x}")));
    }
    let target = if view.set & texture::VIEW_TARGET == 0 {
        texture.description.target
    } else {
        view.target
    };
    view.set |= texture::VIEW_TARGET | texture::VIEW_ATTACHMENT;
    view.target = match target {
        texture::TARGET_CUBEMAP | texture::TARGET_CUBEMAP_ARRAY => texture::TARGET_2D_ARRAY,
        target => target,
    };
    let (info, _, _) = described(&texture, &view, entry)?;
    if !matches!(
        info.target,
        TextureTarget::Texture2D
            | TextureTarget::Texture2DArray
            | TextureTarget::Texture2DMultisample
            | TextureTarget::Texture2DMultisampleArray
    ) || !info.format.format.is_color_target()
    {
        return Err(unsupported(entry, format!("a texture clear of {info:?}")));
    }
    if region.x < 0
        || region.y < 0
        || region.z < 0
        || region.width <= 0
        || region.height <= 0
        || region.depth <= 0
        || i64::from(region.z) + i64::from(region.depth) > i64::from(info.depth_or_layers)
    {
        return Err(unsupported(
            entry,
            format!("a texture clear region of {region:?}"),
        ));
    }
    let layers = region.z as u32..(region.z + region.depth) as u32;
    let color = clear_value(&rest[VIEW_SIZE + REGION_SIZE..]);
    if mask != COLOR_MASK {
        executor.draws.sample_image_alias(texture.image, entry)?;
    }
    let mask = vk::ColorComponentFlags::from_raw(mask);
    let first_layer = match view.set & texture::VIEW_LAYERS {
        0 => 0,
        _ => view.first_layer,
    };
    for layer in layers {
        // Each layer clears through a 2D view of it, as a render target binds one.
        let mut layer_view = View {
            set: view.set | texture::VIEW_LAYERS | texture::VIEW_TARGET,
            first_layer: first_layer + layer as u16,
            layer_count: 1,
            target: match view.target {
                texture::TARGET_2D_MULTISAMPLE | texture::TARGET_2D_MULTISAMPLE_ARRAY => {
                    texture::TARGET_2D_MULTISAMPLE
                }
                _ => texture::TARGET_2D,
            },
            ..view
        };
        let TargetView {
            host: target,
            extent,
            ..
        } = target_view(
            &texture,
            &mut layer_view,
            Access::Written,
            Some([
                region.x as u32,
                region.y as u32,
                region.width as u32,
                region.height as u32,
            ]),
            entry,
            &mut executor.draws,
        )?;
        if i64::from(region.x) + i64::from(region.width) > i64::from(extent[0])
            || i64::from(region.y) + i64::from(region.height) > i64::from(extent[1])
        {
            return Err(unsupported(
                entry,
                format!("a texture clear region of {region:?}"),
            ));
        }
        if target.format() != info.format.format.vulkan()
            || target.subresources().aspect_mask != vk::ImageAspectFlags::COLOR
        {
            return Err(unsupported(
                entry,
                format!("a texture clear view the host cannot represent ({view:?})"),
            ));
        }
        executor
            .draws
            .recorder()
            .clear_view(&target, color, mask, region.texels());
    }
    executor.refresh_widened()
}

/// Keeps signed values and integers past float precision intact; the target format selects
/// how Vulkan interprets the four component words.
fn clear_value(data: &[u8]) -> vk::ClearColorValue {
    vk::ClearColorValue {
        uint32: std::array::from_fn(|index| {
            u32::from_le_bytes(data[index * 4..index * 4 + 4].try_into().unwrap())
        }),
    }
}
