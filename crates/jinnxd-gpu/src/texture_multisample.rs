//! Multisample storage: guest sample grids on the host's sample counts,
//! and buffer uploads into physical 1x images.
use crate::{TextureCacheError, TextureInfo, image::texture_compatibility::is_multisample};
use ash::vk;
use jinnxd_vulkan::{
    Device,
    graphics::{ImageInfo, NativeImage, ViewFormats},
};
use std::sync::Arc;

pub(crate) fn requested_samples(
    info: &TextureInfo,
) -> Result<vk::SampleCountFlags, TextureCacheError> {
    let count = match (info.samples_in_x, info.samples_in_y) {
        (1, 1) => 1,
        (2, 1) => 2,
        (2, 2) => 4,
        (4, 2) => 8,
        (4, 4) => 16,
        _ => return Err(TextureCacheError::Unsupported("multisample sample grid")),
    };
    if info.levels != 1
        || info.width <= 0
        || info.height <= 0
        || !(info.width as u32).is_multiple_of(info.samples_in_x)
        || !(info.height as u32).is_multiple_of(info.samples_in_y)
        || info.format.block_width != 1
        || info.format.block_height != 1
    {
        return Err(TextureCacheError::Unsupported(
            "multisample storage geometry",
        ));
    }
    Ok(vk::SampleCountFlags::from_raw(count))
}

pub(crate) fn physical_samples(
    device: &Device,
    info: &TextureInfo,
) -> Result<vk::SampleCountFlags, TextureCacheError> {
    let mut count = requested_samples(info)?.as_raw();
    while count > 1
        && !device
            .capabilities()
            .sample_counts
            .contains(vk::SampleCountFlags::from_raw(count))
    {
        count >>= 1;
    }
    Ok(vk::SampleCountFlags::from_raw(count))
}

fn unsigned_format(bytes: u32) -> Option<vk::Format> {
    Some(match bytes {
        1 => vk::Format::R8_UINT,
        2 => vk::Format::R16_UINT,
        4 => vk::Format::R32_UINT,
        8 => vk::Format::R32G32_UINT,
        16 => vk::Format::R32G32B32A32_UINT,
        _ => return None,
    })
}

/// Adapts uploads to physical 1x images by taking the native dimensions from
/// the beginning of the requested-grid payload, rejecting reads of row padding.
pub(crate) fn adapt_1x_upload(
    upload: &mut crate::texture_upload::TextureUpload,
    image: &ImageInfo,
    layout: &jinnxd_texture::TextureLayout,
    layers: u32,
    conversion: crate::texture_upload::Conversion,
) -> Result<(), TextureCacheError> {
    let descriptor = layout.descriptor();
    for plane in &mut upload.planes {
        let crate::texture_upload::PlaneData::Host { bytes, .. } = &mut plane.data else {
            return Err(TextureCacheError::Unsupported(
                "multisampled GPU ASTC upload",
            ));
        };
        if image.samples != vk::SampleCountFlags::TYPE_1 {
            return Err(TextureCacheError::Unsupported(
                "multisampled guest buffer upload",
            ));
        }
        let [width, height, _] = image.view_extent(&plane.target);
        let [_, _, pixel_bytes] = image.transfer_block(plane.target.aspect)?;
        let row = (width as usize)
            .checked_mul(pixel_bytes as usize)
            .ok_or(TextureCacheError::HostLimit)?;
        let logical_row = (descriptor.width as usize)
            .checked_mul(pixel_bytes as usize)
            .ok_or(TextureCacheError::HostLimit)?;
        let rows = (height as usize)
            .checked_mul(layers as usize)
            .ok_or(TextureCacheError::HostLimit)?;
        let planar = matches!(
            conversion,
            crate::texture_upload::Conversion::DepthStencil(_)
        );
        let source_stride = if planar {
            logical_row
        } else {
            logical_row.next_multiple_of(4)
        };
        let native_stride = if planar { row } else { row.next_multiple_of(4) };
        let size = row.checked_mul(rows).ok_or(TextureCacheError::HostLimit)?;
        // Pooled source layout padding is not initialized. Reject a prefix that
        // would expose those unspecified bytes as active native texels.
        for y in 0..rows {
            let start = y
                .checked_mul(native_stride)
                .ok_or(TextureCacheError::HostLimit)?;
            let end = start.checked_add(row).ok_or(TextureCacheError::HostLimit)?;
            if source_stride != logical_row && start % source_stride + row > logical_row {
                return Err(TextureCacheError::Unsupported(
                    "physical 1x upload reads source row padding",
                ));
            }
            let input_start = start / source_stride * logical_row + start % source_stride;
            if input_start
                .checked_add(end - start)
                .is_none_or(|end| end > bytes.len())
            {
                return Err(TextureCacheError::Unsupported(
                    "physical 1x upload payload bounds",
                ));
            }
        }
        *bytes = crate::texture_upload::upload_bytes(size, |native| {
            for (y, native_row) in native.chunks_exact_mut(row).enumerate() {
                let start = y * native_stride;
                let input = start / source_stride * logical_row + start % source_stride;
                native_row.copy_from_slice(&bytes[input..input + row]);
            }
            Ok(())
        })?;
    }
    Ok(())
}

struct StoragePlan {
    native: ImageInfo,
    /// The formats beside the native one that views take.
    formats: Vec<vk::Format>,
    views: ViewFormats,
}

/// The views a host-driver image is created for.
#[derive(Clone, Copy, Debug)]
pub(crate) enum ImageViews<'a> {
    /// Image load and store, in any format of the image's texel size and in the unsigned format
    /// raw texel copies use, and views in any compatible format.
    Storage,
    /// Sampled, attachment and transfer views in the image's own format and these formats.
    Listed(&'a [vk::Format]),
}

/// Validates the native storage and its view formats before creation. Single-sample color
/// storage with one-texel blocks and direct texels takes the views `views` names; other storage
/// takes the views its conversion and samples need.
fn prepare_storage(
    device: &Device,
    info: &TextureInfo,
    conversion: crate::texture_upload::Conversion,
    mut native: ImageInfo,
    views: ImageViews<'_>,
) -> Result<StoragePlan, TextureCacheError> {
    let ms = is_multisample(info.target);
    if ms
        && !matches!(
            conversion,
            crate::texture_upload::Conversion::Direct
                | crate::texture_upload::Conversion::DepthStencil(_)
        )
    {
        return Err(TextureCacheError::Unsupported(
            "converted multisample storage",
        ));
    }
    let alias = (!info.format.format.is_depth_or_stencil()
        && info.format.block_width == 1
        && info.format.block_height == 1
        && matches!(conversion, crate::texture_upload::Conversion::Direct))
    .then(|| unsigned_format(u32::from(info.format.bytes_per_block)))
    .flatten();
    if let Some(alias) = alias {
        if !ms {
            return match views {
                ImageViews::Storage => storage_plan(device, native, alias),
                ImageViews::Listed(formats) => listed_plan(device, native, formats),
            };
        }
        let mut candidate = native;
        candidate.usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
        if device.features().shader_storage_image_multisample != 0 {
            candidate.usage |= vk::ImageUsageFlags::STORAGE;
        }
        NativeImage::validate_mutable_info(device, candidate, &[alias])?;
        return Ok(StoragePlan {
            native: candidate,
            formats: vec![alias],
            views: ViewFormats::Mutable,
        });
    }
    if ms {
        native.usage |= if info.format.format.is_depth_or_stencil() {
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
        } else {
            vk::ImageUsageFlags::COLOR_ATTACHMENT
        };
    }
    if !ms
        && !matches!(
            conversion,
            crate::texture_upload::Conversion::Direct
                | crate::texture_upload::Conversion::DepthStencil(_)
        )
    {
        native = crate::image::converted_native_info(device, native)?;
    }
    let mutable = !info.format.format.is_depth_or_stencil()
        && matches!(conversion, crate::texture_upload::Conversion::Direct);
    if mutable {
        NativeImage::validate_mutable_info(device, native, &[])?;
    } else {
        NativeImage::validate_info(device, native)?;
    }
    Ok(StoragePlan {
        native,
        formats: Vec::new(),
        views: if mutable {
            ViewFormats::Mutable
        } else {
            ViewFormats::Listed
        },
    })
}

/// Single-sample storage for image load and store: storage and attachment usage where the
/// device admits them, and views in any compatible format.
fn storage_plan(
    device: &Device,
    mut native: ImageInfo,
    alias: vk::Format,
) -> Result<StoragePlan, TextureCacheError> {
    // Storage shaders also use volume textures. Admit storage before
    // optional attachment usage so attachment limits cannot discard it.
    let mut accepted_alias = None;
    for usage in [
        vk::ImageUsageFlags::STORAGE,
        vk::ImageUsageFlags::COLOR_ATTACHMENT,
    ] {
        let candidate = ImageInfo {
            usage: native.usage | usage,
            ..native
        };
        if admitted(NativeImage::validate_mutable_info(
            device,
            candidate,
            &[alias],
        ))? {
            native = candidate;
            accepted_alias = Some(alias);
        }
    }
    NativeImage::validate_mutable_info(device, native, accepted_alias.as_slice())?;
    Ok(StoragePlan {
        native,
        formats: accepted_alias.into_iter().collect(),
        views: ViewFormats::Mutable,
    })
}

/// Single-sample storage viewed only in its own format and `formats`: attachment usage where
/// the device admits it, and no storage usage.
fn listed_plan(
    device: &Device,
    mut native: ImageInfo,
    formats: &[vk::Format],
) -> Result<StoragePlan, TextureCacheError> {
    let formats: Vec<vk::Format> = formats
        .iter()
        .copied()
        .filter(|&format| format != native.format)
        .collect();
    let candidate = ImageInfo {
        usage: native.usage | vk::ImageUsageFlags::COLOR_ATTACHMENT,
        ..native
    };
    if admitted(NativeImage::validate_listed_info(
        device, candidate, &formats,
    ))? {
        native = candidate;
    }
    NativeImage::validate_listed_info(device, native, &formats)?;
    Ok(StoragePlan {
        native,
        formats,
        views: ViewFormats::Listed,
    })
}

/// Whether the device admits a creation contract; an unsupported one is false.
fn admitted(validation: jinnxd_vulkan::Result<()>) -> Result<bool, TextureCacheError> {
    match validation {
        Ok(()) => Ok(true),
        Err(jinnxd_vulkan::Error::Unsupported(_))
        | Err(jinnxd_vulkan::Error::Vulkan(vk::Result::ERROR_FORMAT_NOT_SUPPORTED)) => Ok(false),
        Err(error) => Err(error.into()),
    }
}

/// Checks that the device creates the storage of `info` with `native`,
/// without creating it.
pub(crate) fn validate_storage(
    device: &Device,
    info: &TextureInfo,
    conversion: crate::texture_upload::Conversion,
    native: ImageInfo,
) -> Result<(), TextureCacheError> {
    prepare_storage(device, info, conversion, native, ImageViews::Storage).map(|_| ())
}

/// A native image of its own for the storage of `info`, taking `views`, outside the
/// renderer's tables.
pub(crate) fn create_native_storage(
    device: &Arc<Device>,
    info: &TextureInfo,
    (conversion, native): (crate::texture_upload::Conversion, ImageInfo),
    views: ImageViews<'_>,
    recorder: &mut jinnxd_vulkan::driver::DriverRecorder,
) -> Result<Arc<jinnxd_vulkan::graphics::NativeImage>, TextureCacheError> {
    let plan = prepare_storage(device, info, conversion, native, views)?;
    Ok(recorder.create_image(plan.native, &plan.formats, plan.views)?)
}

pub(crate) fn create_storage(
    renderer: &mut impl jinnxd_vulkan::gal::TextureIo,
    info: &TextureInfo,
    conversion: crate::texture_upload::Conversion,
    native: ImageInfo,
) -> Result<Arc<jinnxd_vulkan::gal::Texture>, TextureCacheError> {
    let plan = prepare_storage(
        renderer.device(),
        info,
        conversion,
        native,
        ImageViews::Storage,
    )?;
    Ok(Arc::new(renderer.create_texture_with_view_formats(
        jinnxd_vulkan::gal::TextureInfo {
            image: plan.native,
            format: info.format.format,
            samples: info.samples_in_x * info.samples_in_y,
        },
        &plan.formats,
        plan.views == ViewFormats::Mutable,
    )?))
}
