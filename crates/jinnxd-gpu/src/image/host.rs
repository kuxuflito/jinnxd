//! Host image creation, format conversion and texture views.
use super::TextureContext;
use crate::{
    DepthStencilMode, SwizzleComponent, TextureCacheError, TextureInfo, TextureTarget,
    texture_upload::Conversion,
};
use ash::vk;
use jinnxd_texture::{GobArrangement, MemoryLayout, TextureLayout};
use jinnxd_vulkan::{
    Device,
    gal::TextureView,
    graphics::{ImageInfo, ImageResidency, NativeImage, ViewInfo},
};

/// A view of one native image. Storage textures cover the whole image;
/// views cover a range of their storage's image.
pub(crate) type HostTexture = TextureView;

/// The host format of a texture whose host image has `residency`.
pub(crate) fn host_format(
    context: &TextureContext,
    info: &TextureInfo,
    residency: ImageResidency,
) -> Result<(vk::Format, Conversion), TextureCacheError> {
    crate::texture_upload::select_format_with_recompression(
        context.renderer.device(),
        info,
        context.astc_recompression(),
        residency,
    )
}

/// Host images of this many bytes or more are sparse-resident where the
/// texture, its memory and the device allow it.
const SPARSE_RESIDENT_BYTES: u64 = 256 << 20;

/// The size from which a Switch 2 host image in a sparse reservation is
/// sparse-resident. The guest maps a reservation tile by tile, so most of
/// such an image holds no data and each map changes part of its range.
///
/// The value lies between two sizes in Mario Kart World's reservation: its
/// 170 MiB masks, which must load by page, and the 64 MiB copy surfaces of
/// its sparse arrays' first level, which must stay ordinary textures for a
/// new sparse-resident texture to adopt their blocks. Explicitly tiled images can
/// share physical pages below this threshold.
pub(super) const RESERVED_SPARSE_RESIDENT_BYTES: u64 = 128 << 20;

/// How the guest maps the range of a new texture.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum RangeMapping {
    /// Every page of the range is mapped.
    Whole,
    /// Part of the range is unmapped or sparse.
    WithHoles,
    /// The driver describes whole sparse tiles that can have several virtual names.
    SparseTiles,
}

/// How device memory backs the host image of a new storage texture: tile by
/// tile for eligible large images and explicitly tiled 2D textures when the
/// device admits their sparse format and usage, otherwise whole. A
/// sparse-resident texture loads page by page, so a mapping change or a
/// write over part of it loads that part alone, and its unmapped pages take no
/// device memory.
///
/// `mapping` is how the guest maps the texture's range, and `reserved`
/// says whether the range lies in a sparse reservation. A texture with
/// holes is large from [`SPARSE_RESIDENT_BYTES`]. A Switch 2 texture
/// is large from that size also when every page of it is mapped and it
/// converts directly, and from [`RESERVED_SPARSE_RESIDENT_BYTES`] in a
/// sparse reservation. A fully mapped ASTC texture binds all its memory:
/// its whole load converts through the conversion cache, which page loads
/// do not use.
pub(super) fn residency(
    context: &TextureContext,
    info: &TextureInfo,
    layout: &TextureLayout,
    mapping: RangeMapping,
    reserved: impl FnOnce() -> bool,
) -> Result<ImageResidency, TextureCacheError> {
    let device = context.renderer.device();
    let eligible = device.capabilities().sparse_resident_images
        && matches!(
            info.target,
            TextureTarget::Texture2D | TextureTarget::Texture2DArray
        )
        && (mapping == RangeMapping::SparseTiles || !info.format.format.is_depth_or_stencil())
        && matches!(
            layout.descriptor().memory_layout,
            MemoryLayout::BlockLinear { .. }
        )
        && !layout.is_3d();
    if !eligible {
        return Ok(ImageResidency::Full);
    }
    let (format, conversion) = host_format(context, info, ImageResidency::Sparse)?;
    // Turing GOBs are the Switch 2's.
    let switch_2 = info.gob == GobArrangement::Turing;
    let has_holes = mapping == RangeMapping::WithHoles;
    let by_page = match conversion {
        Conversion::Direct => has_holes || switch_2,
        Conversion::Astc(_) | Conversion::AstcBc7(_) => has_holes,
        _ => false,
    };
    let size = crate::texture_upload::converted_size(layout, conversion);
    // The reservations are asked only where they decide.
    let large = by_page
        && (size >= SPARSE_RESIDENT_BYTES
            || (switch_2 && size >= RESERVED_SPARSE_RESIDENT_BYTES && reserved()));
    let tiled = mapping == RangeMapping::SparseTiles && matches!(conversion, Conversion::Direct);
    // Preserve cube views when promoting a smaller array from full storage.
    if !large && (!tiled || cube_views(device, info, layout)) {
        return Ok(ImageResidency::Full);
    }
    let native = image_info(device, info, layout, format, ImageResidency::Sparse)?;
    match crate::texture_multisample::validate_storage(device, info, conversion, native) {
        Ok(()) => Ok(ImageResidency::Sparse),
        Err(TextureCacheError::Native(error))
            if matches!(
                *error,
                jinnxd_vulkan::Error::Unsupported(_)
                    | jinnxd_vulkan::Error::Vulkan(vk::Result::ERROR_FORMAT_NOT_SUPPORTED)
            ) =>
        {
            Ok(ImageResidency::Full)
        }
        Err(error) => Err(error),
    }
}

/// Whether the host image of a new storage texture of `residency` can fit
/// the device's local memory: a sparse-resident one binds only what it
/// loads, a full one needs all of it.
pub(crate) fn fits_device(
    context: &TextureContext,
    info: &TextureInfo,
    layout: &TextureLayout,
    residency: ImageResidency,
) -> Result<bool, TextureCacheError> {
    if residency == ImageResidency::Sparse {
        return Ok(true);
    }
    let (_, conversion) = host_format(context, info, residency)?;
    Ok(crate::texture_upload::converted_size(layout, conversion)
        <= context.renderer.device().capabilities().device_memory)
}

pub(crate) fn create_texture(
    context: &TextureContext,
    info: &TextureInfo,
    layout: &TextureLayout,
    (scale, residency): (f32, ImageResidency),
) -> Result<HostTexture, TextureCacheError> {
    create_texture_with(
        &mut &context.renderer,
        context,
        info,
        layout,
        (scale, residency),
    )
}

pub(crate) fn create_texture_with(
    io: &mut impl jinnxd_vulkan::gal::TextureIo,
    context: &TextureContext,
    info: &TextureInfo,
    layout: &TextureLayout,
    (scale, residency): (f32, ImageResidency),
) -> Result<HostTexture, TextureCacheError> {
    let device = io.device();
    let (format, conversion) = host_format(context, info, residency)?;
    let mut native = image_info(device, info, layout, format, residency)?;
    if scale != 1.0 {
        for axis in 0..2 {
            native.extent[axis] = crate::texture_scale::scaled_extent(native.extent[axis], scale)?;
        }
    }
    let image = crate::texture_multisample::create_storage(io, info, conversion, native)?;
    let view = storage_view(info, layout, &image.info().image, format, conversion);
    Ok(io.create_texture_view_with_format((*image).clone(), view, logical_format(format)?)?)
}

/// The view of a texture's whole storage `image`, of host format `format`.
pub(crate) fn storage_view(
    info: &TextureInfo,
    layout: &TextureLayout,
    image: &ImageInfo,
    format: vk::Format,
    conversion: Conversion,
) -> ViewInfo {
    let descriptor = layout.descriptor();
    ViewInfo {
        kind: view_kind(info.target),
        mips: 0..descriptor.levels,
        layers: 0..descriptor.layers,
        aspect: view_aspect(info, image),
        components: components(info.swizzle, info.format.format, format, conversion),
    }
}

/// Creates a view with its first layer and level relative to `parent`.
pub(crate) fn create_view(
    context: &TextureContext,
    parent: &HostTexture,
    parent_info: &TextureInfo,
    info: &TextureInfo,
    first_layer: i32,
    first_level: i32,
) -> Result<HostTexture, TextureCacheError> {
    let (view, format) = view_info(context, parent, parent_info, info, first_layer, first_level)?;
    Ok(context
        .renderer
        .create_texture_view_with_format(parent.texture().clone(), view, format)?)
}

/// Describes a view without creating its renderer resource.
pub(crate) fn view_info(
    context: &TextureContext,
    parent: &HostTexture,
    parent_info: &TextureInfo,
    info: &TextureInfo,
    first_layer: i32,
    first_level: i32,
) -> Result<(ViewInfo, jinnxd_vulkan::Format), TextureCacheError> {
    let (view, format) = native_view_info(
        context,
        (&parent.texture().info().image, parent.info()),
        parent_info,
        info,
        (first_layer, first_level),
    )?;
    Ok((view, logical_format(format)?))
}

/// The view of `info` in storage `image` whose texture `parent_info` shows `parent`, from its
/// layer and level `at` relative to `parent`, and the view's host format.
pub(crate) fn native_view_info(
    context: &TextureContext,
    (image, parent): (&ImageInfo, &ViewInfo),
    parent_info: &TextureInfo,
    info: &TextureInfo,
    (first_layer, first_level): (i32, i32),
) -> Result<(ViewInfo, vk::Format), TextureCacheError> {
    let descriptor = info.layout_descriptor()?;
    let (format, conversion) = view_format(context, parent_info, info, image)?;
    let level = parent.mips.start + first_level as u32;
    let layer = parent.layers.start + first_layer as u32;
    Ok((
        ViewInfo {
            kind: view_kind(info.target),
            mips: level..level + descriptor.levels,
            layers: layer..layer + descriptor.layers,
            aspect: view_aspect(info, image),
            components: components(info.swizzle, info.format.format, format, conversion),
        },
        format,
    ))
}

/// The host format of a view. A view of another format uses it only where
/// the storage allows it; otherwise it reads the storage format.
pub(crate) fn view_format(
    context: &TextureContext,
    parent_info: &TextureInfo,
    info: &TextureInfo,
    storage: &ImageInfo,
) -> Result<(vk::Format, Conversion), TextureCacheError> {
    let storage_format = storage.format;
    // A sparse-resident texture has no views.
    let (_, storage_conversion) = host_format(context, parent_info, ImageResidency::Full)?;
    if parent_info.format == info.format
        || info.format.format.is_depth_or_stencil()
        || !matches!(storage_conversion, Conversion::Direct)
    {
        return Ok((storage_format, storage_conversion));
    }
    match host_format(context, info, ImageResidency::Full)? {
        (format, Conversion::Direct)
            if NativeImage::validate_compatible_view(
                context.renderer.device(),
                *storage,
                format,
            )
            .is_ok() =>
        {
            Ok((format, Conversion::Direct))
        }
        _ => Ok((storage_format, storage_conversion)),
    }
}

fn view_aspect(info: &TextureInfo, image: &ImageInfo) -> vk::ImageAspectFlags {
    if info.format.format.is_depth_or_stencil() {
        crate::texture_depth_stencil::guest_aspect(
            info.format.format,
            Some(info.depth_stencil_mode),
        )
    } else {
        let aspect = image.aspect();
        if aspect == vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL {
            if info.depth_stencil_mode == DepthStencilMode::Depth {
                vk::ImageAspectFlags::DEPTH
            } else {
                vk::ImageAspectFlags::STENCIL
            }
        } else {
            aspect
        }
    }
}

fn cube_views(device: &Device, info: &TextureInfo, layout: &TextureLayout) -> bool {
    let descriptor = layout.descriptor();
    device.capabilities().cubemap_view
        && matches!(
            info.target,
            TextureTarget::Texture2D | TextureTarget::Texture2DArray
        )
        && descriptor.width == descriptor.height
        && descriptor.layers >= 6
}

/// Native image creation for guest storage at 1x scale.
pub(super) fn image_info(
    device: &Device,
    info: &TextureInfo,
    layout: &TextureLayout,
    format: vk::Format,
    residency: ImageResidency,
) -> Result<ImageInfo, TextureCacheError> {
    let descriptor = layout.descriptor();
    let multisample = crate::image::texture_compatibility::is_multisample(info.target);
    Ok(ImageInfo {
        kind: match info.target {
            TextureTarget::Texture3D => vk::ImageType::TYPE_3D,
            _ => vk::ImageType::TYPE_2D,
        },
        cube: matches!(
            info.target,
            TextureTarget::Cubemap | TextureTarget::CubemapArray
        ) || residency == ImageResidency::Full && cube_views(device, info, layout),
        format,
        extent: if multisample {
            [
                descriptor.width / info.samples_in_x,
                descriptor.height / info.samples_in_y,
                1,
            ]
        } else {
            [descriptor.width, descriptor.height, descriptor.depth]
        },
        mip_levels: descriptor.levels,
        layers: descriptor.layers,
        samples: if multisample {
            crate::texture_multisample::physical_samples(device, info)?
        } else {
            vk::SampleCountFlags::TYPE_1
        },
        usage: vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST
            | if info.format.format.is_depth_or_stencil() {
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
            } else {
                vk::ImageUsageFlags::empty()
            },
        residency,
    })
}

/// Adds supported attachment and storage usage to eligible converted formats.
pub(crate) fn converted_native_info(
    device: &Device,
    mut info: ImageInfo,
) -> Result<ImageInfo, TextureCacheError> {
    let storage = matches!(
        info.format,
        vk::Format::R8_UNORM
            | vk::Format::R8_SNORM
            | vk::Format::R8G8_UNORM
            | vk::Format::R8G8_SNORM
            | vk::Format::R8G8B8A8_UNORM
            | vk::Format::B8G8R8A8_UNORM
            | vk::Format::R16G16B16A16_SFLOAT
    );
    let attachment = storage
        || matches!(
            info.format,
            vk::Format::R8G8B8A8_SRGB | vk::Format::B8G8R8A8_SRGB
        );
    for usage in [
        if attachment {
            vk::ImageUsageFlags::COLOR_ATTACHMENT
        } else {
            vk::ImageUsageFlags::empty()
        },
        if storage {
            vk::ImageUsageFlags::STORAGE
        } else {
            vk::ImageUsageFlags::empty()
        },
    ] {
        let candidate = ImageInfo {
            usage: info.usage | usage,
            ..info
        };
        info = optional_image_info(device, info, candidate)?;
    }
    Ok(info)
}

fn optional_image_info(
    device: &Device,
    fallback: ImageInfo,
    candidate: ImageInfo,
) -> Result<ImageInfo, TextureCacheError> {
    match NativeImage::validate_info(device, candidate) {
        Ok(()) => Ok(candidate),
        Err(jinnxd_vulkan::Error::Unsupported(_))
        | Err(jinnxd_vulkan::Error::Vulkan(vk::Result::ERROR_FORMAT_NOT_SUPPORTED)) => Ok(fallback),
        Err(error) => Err(error.into()),
    }
}

fn view_kind(target: TextureTarget) -> vk::ImageViewType {
    match target {
        TextureTarget::Texture3D => vk::ImageViewType::TYPE_3D,
        TextureTarget::Texture2DArray | TextureTarget::Texture2DMultisampleArray => {
            vk::ImageViewType::TYPE_2D_ARRAY
        }
        TextureTarget::Cubemap => vk::ImageViewType::CUBE,
        TextureTarget::CubemapArray => vk::ImageViewType::CUBE_ARRAY,
        _ => vk::ImageViewType::TYPE_2D,
    }
}

fn components(
    mut swizzle: [SwizzleComponent; 4],
    original: jinnxd_vulkan::Format,
    native: vk::Format,
    conversion: Conversion,
) -> vk::ComponentMapping {
    if matches!(conversion, Conversion::Direct)
        && matches!(
            original,
            jinnxd_vulkan::Format::R5G5B5A1Unorm
                | jinnxd_vulkan::Format::R5G5B5X1Unorm
                | jinnxd_vulkan::Format::R5G6B5Unorm
        )
    {
        swizzle.swap(0, 2);
    } else if native == vk::Format::R4G4B4A4_UNORM_PACK16
        || matches!(conversion, Conversion::Direct)
            && original == jinnxd_vulkan::Format::A1B5G5R5Unorm
    {
        swizzle = [swizzle[3], swizzle[2], swizzle[1], swizzle[0]];
    }
    let mapped = swizzle.map(|s| match s {
        SwizzleComponent::Zero => vk::ComponentSwizzle::ZERO,
        SwizzleComponent::One => vk::ComponentSwizzle::ONE,
        SwizzleComponent::Red => vk::ComponentSwizzle::R,
        SwizzleComponent::Green => vk::ComponentSwizzle::G,
        SwizzleComponent::Blue => vk::ComponentSwizzle::B,
        SwizzleComponent::Alpha => vk::ComponentSwizzle::A,
    });
    vk::ComponentMapping {
        r: mapped[0],
        g: mapped[1],
        b: mapped[2],
        a: mapped[3],
    }
}

/// Native format selection runs before publishing an opaque renderer resource.
fn logical_format(format: vk::Format) -> Result<jinnxd_vulkan::Format, TextureCacheError> {
    jinnxd_vulkan::Format::from_vulkan(format)
        .ok_or(TextureCacheError::Unsupported("renderer texture format"))
}
