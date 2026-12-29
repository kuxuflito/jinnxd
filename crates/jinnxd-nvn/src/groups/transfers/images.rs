//! Texture copies and shared checks for selected views and native storage representation.
use crate::{
    formats,
    texture::{self, View},
    unsupported::unsupported,
};
use ash::vk;
use jinnxd_gpu::HostDriverError;
use jinnxd_vulkan::graphics::ImageView;
use std::sync::Arc;
/// `NVN_TEXTURE_TARGET_2D_ARRAY`.
pub(super) const TARGET_2D_ARRAY: u32 = 4;

/// Checks the recorded view's ranges without constructing a storage layout, and selects its
/// base level. Zero layer count keeps the remainder for a copy's slice selection.
pub(super) fn copy_view(
    texture: &texture::Texture,
    mut view: View,
    entry: &'static str,
) -> Result<View, HostDriverError> {
    let fits = |first: u16, count: u16, limit: u32| {
        let first = u32::from(first);
        first < limit && (count == 0 || u32::from(count) <= limit - first)
    };
    if (view.set & texture::VIEW_LEVELS != 0
        && !fits(
            view.base_level,
            view.level_count,
            texture.description.levels.max(1),
        ))
        || (view.set & texture::VIEW_LAYERS != 0
            && !fits(
                view.first_layer,
                view.layer_count,
                texture::layers(&texture.description),
            ))
    {
        return Err(unsupported(
            entry,
            format!("a copy view outside its texture ({view:?})"),
        ));
    }
    let target = if view.set & texture::VIEW_TARGET == 0 {
        texture.description.target
    } else {
        view.target
    };
    if (target == texture::TARGET_3D) != (texture.description.target == texture::TARGET_3D) {
        return Err(unsupported(
            entry,
            "a copy view that changes the volume dimension",
        ));
    }
    if !matches!(target, 0..=9) {
        return Err(unsupported(
            entry,
            format!(
                "a copy of texture target {target} with {} samples",
                texture.description.samples
            ),
        ));
    }
    select_one_level(&mut view, &texture.description);
    Ok(view)
}

/// Selects the view's base level alone. Unset fields take the texture's whole range: the first
/// level, all layers from the first (a zero layer count) and the texture's target.
pub(super) fn select_one_level(view: &mut View, description: &texture::Description) {
    if view.set & texture::VIEW_LEVELS == 0 {
        view.base_level = 0;
    }
    if view.set & texture::VIEW_LAYERS == 0 {
        view.first_layer = 0;
        view.layer_count = 0;
    }
    if view.set & texture::VIEW_TARGET == 0 {
        view.target = description.target;
    }
    view.level_count = 1;
    view.set |= texture::VIEW_LEVELS | texture::VIEW_LAYERS | texture::VIEW_TARGET;
}

pub(super) struct CopyImage {
    pub(super) view: Arc<ImageView>,
    pub(super) block: [u32; 3],
    pub(super) converted_astc: bool,
}

/// Original guest storage geometry and the host view. A converted ASTC image transfers
/// its retained guest blocks separately from its sampled representation.
pub(super) fn copy_image(
    texture: &texture::Texture,
    view: &View,
    image: Arc<ImageView>,
    entry: &'static str,
) -> Result<CopyImage, HostDriverError> {
    let format = view.format_of(texture);
    let expected = crate::formats::vulkan(format)
        .ok_or_else(|| unsupported(entry, format!("copy format {format:#x}")))?;
    let block = crate::formats::block(format)
        .ok_or_else(|| unsupported(entry, format!("copy format {format:#x}")))?;
    if matches!(
        expected,
        vk::Format::D24_UNORM_S8_UINT | vk::Format::D32_SFLOAT_S8_UINT
    ) {
        return Err(unsupported(entry, "a combined depth/stencil copy"));
    }
    let block = [block.width, block.height, block.bytes];
    let converted_astc = image.format() != expected
        && formats::ASTC.contains(&format)
        && format == texture.description.format
        && view.target != texture::TARGET_3D;
    if (!converted_astc && (image.format() != expected || image.transfer_block()? != block))
        || image.subresources().aspect_mask.as_raw().count_ones() != 1
    {
        return Err(unsupported(
            entry,
            "a converted or reinterpreted copy format",
        ));
    }
    Ok(CopyImage {
        view: image,
        block,
        converted_astc,
    })
}
