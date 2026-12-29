//! Whole-subresource scaled copies, with format and filtering constraints.
use super::images::{TARGET_2D_ARRAY, copy_image, copy_view};
use crate::{
    draw::DrawState,
    entries,
    executor::Executor,
    images::Access,
    record::Command,
    texture::{self, RECORD_SIZE, VIEW_SIZE, View},
    unsupported::unsupported,
};
use ash::vk;
use jinnxd_gpu::{HostDriverContext, HostDriverError};
use jinnxd_vulkan::Format;
use std::sync::Arc;

/// A whole level-zero copy with filtering for noninteger color formats.
pub(super) fn downsample(
    executor: &mut Executor,
    command: &Command,
    data: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    downsample_views(
        executor,
        command,
        [
            (&data[..RECORD_SIZE], View::default()),
            (&data[RECORD_SIZE..], View::default()),
        ],
    )
}

/// A whole copy of the first selected level and layer of each view.
pub(super) fn downsample_texture_view(
    executor: &mut Executor,
    command: &Command,
    data: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    let side = RECORD_SIZE + VIEW_SIZE;
    let parts = [&data[..side], &data[side..]].map(|part| {
        (
            &part[..RECORD_SIZE],
            View::from_bytes(part[RECORD_SIZE..].try_into().unwrap()),
        )
    });
    downsample_views(executor, command, parts)
}

fn downsample_views(
    executor: &mut Executor,
    command: &Command,
    [source, destination]: [(&[u8], View); 2],
) -> Result<(), HostDriverError> {
    let entry = entries::name(usize::from(command.entry()));
    let (source, source_region) =
        downsample_side(source, Side::Source, &mut executor.draws, entry)?;
    let (destination, destination_region) = downsample_side(
        destination,
        Side::Destination { source: &source },
        &mut executor.draws,
        entry,
    )?;
    let formats = [&source, &destination].map(|view| Format::from_vulkan(view.format()));
    let [Some(source_format), Some(destination_format)] = formats else {
        return Err(unsupported(
            entry,
            "a downsample format without a host format",
        ));
    };
    let kind = downsample_format(source_format);
    if kind != downsample_format(destination_format)
        || (kind == DownsampleFormat::DepthStencil && source_format != destination_format)
    {
        return Err(unsupported(
            entry,
            "incompatible source and destination downsample formats",
        ));
    }
    let (read, written) = (source.subresources(), destination.subresources());
    if Arc::ptr_eq(source.image(), destination.image())
        && read.base_mip_level < written.base_mip_level + written.level_count
        && written.base_mip_level < read.base_mip_level + read.level_count
        && read.base_array_layer < written.base_array_layer + written.layer_count
        && written.base_array_layer < read.base_array_layer + read.layer_count
    {
        return Err(unsupported(entry, "a downsample over the same subresource"));
    }
    let [source_samples, destination_samples] =
        [&source, &destination].map(|view| view.image().info().samples);
    let compatible_samples = match (source_samples, destination_samples) {
        (vk::SampleCountFlags::TYPE_1, vk::SampleCountFlags::TYPE_1) => true,
        (_, vk::SampleCountFlags::TYPE_1) => {
            source_region == destination_region
                && source_format == destination_format
                && source.format() == source.image().info().format
                && destination.format() == destination.image().info().format
        }
        _ => false,
    };
    if !compatible_samples {
        return Err(unsupported(
            entry,
            "a downsample with incompatible sample counts or resolve format",
        ));
    }
    if matches!(kind, DownsampleFormat::Signed | DownsampleFormat::Unsigned) {
        if source.format() != source.image().info().format
            || destination.format() != destination.image().info().format
        {
            return Err(unsupported(
                entry,
                "an integer downsample through a reinterpreted view",
            ));
        }
        let whole = source_region == destination_region && source_format == destination_format;
        let formats = source.image().device().formats();
        if !whole
            && (!formats.optimal(vk::FormatFeatureFlags::BLIT_SRC, &[source_format])
                || !formats.optimal(vk::FormatFeatureFlags::BLIT_DST, &[destination_format]))
        {
            return Err(unsupported(
                entry,
                "integer formats without native downsample blits",
            ));
        }
    }
    // At equal extents each sample lies at a texel centre, so filtering has no effect.
    let linear = kind == DownsampleFormat::Float && source_region[1] != destination_region[1];
    if linear
        && !source.image().device().formats().optimal(
            vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR,
            &[source_format],
        )
    {
        return Err(unsupported(
            entry,
            "a source format the host cannot filter linearly",
        ));
    }
    executor.draws.recorder().copy_image_scaled(
        &source,
        &destination,
        (source_region, destination_region),
        linear,
    )?;
    executor.refresh_widened()
}

/// Downsample filters floating-point and normalized colors; integer and depth/stencil
/// values use nearest sampling and keep their numeric class across the copy.
#[derive(Clone, Copy, PartialEq, Eq)]
enum DownsampleFormat {
    Float,
    Signed,
    Unsigned,
    DepthStencil,
}

fn downsample_format(format: Format) -> DownsampleFormat {
    if format.is_depth_or_stencil() {
        return DownsampleFormat::DepthStencil;
    }
    use vk::Format as F;
    match format.vulkan() {
        F::R8_SINT
        | F::R8G8_SINT
        | F::R8G8B8A8_SINT
        | F::R16_SINT
        | F::R16G16_SINT
        | F::R16G16B16A16_SINT
        | F::R32_SINT
        | F::R32G32_SINT
        | F::R32G32B32A32_SINT => DownsampleFormat::Signed,
        F::R8_UINT
        | F::R8G8_UINT
        | F::R8G8B8A8_UINT
        | F::R16_UINT
        | F::R16G16_UINT
        | F::R16G16B16A16_UINT
        | F::R32_UINT
        | F::R32G32_UINT
        | F::R32G32B32A32_UINT
        | F::A2B10G10R10_UINT_PACK32 => DownsampleFormat::Unsigned,
        _ => DownsampleFormat::Float,
    }
}

type CopySide = (Arc<jinnxd_vulkan::graphics::ImageView>, [[i32; 2]; 2]);

/// Which side of a downsample a texture is.
#[derive(Clone, Copy)]
enum Side<'a> {
    Source,
    /// The destination of the downsample of `source`.
    Destination {
        source: &'a jinnxd_vulkan::graphics::ImageView,
    },
}

fn downsample_side(
    (record, view): (&[u8], View),
    side: Side<'_>,
    draws: &mut DrawState,
    entry: &'static str,
) -> Result<CopySide, HostDriverError> {
    let Some(texture) = texture::read_record(record.try_into().unwrap()) else {
        return Err(unsupported(entry, "a null downsample texture"));
    };
    let mut view = copy_view(&texture, view, entry)?;
    if view.target == texture::TARGET_3D {
        return Err(unsupported(entry, "a volume downsample"));
    }
    view.layer_count = 1;
    if view.target == texture::TARGET_2D_MULTISAMPLE_ARRAY {
        view.target = texture::TARGET_2D_MULTISAMPLE;
    } else if matches!(view.target, 4 | 8 | 9) {
        view.target = TARGET_2D_ARRAY;
    }
    let access = match side {
        Side::Source => Access::Read,
        Side::Destination { source } => {
            draws.admit_resolve(source, texture.image)?;
            Access::Written
        }
    };
    let host = draws.image_view(&texture, &view, access, entry)?;
    let image = copy_image(&texture, &view, host, entry)?;
    let [width, height, _] = image.block;
    if width != 1 || height != 1 {
        return Err(unsupported(entry, "a compressed downsample"));
    }
    let extent = image.view.extent();
    let width = i32::try_from(extent[0])
        .map_err(|_| unsupported(entry, "a downsample width past the coordinate range"))?;
    let height = i32::try_from(extent[1])
        .map_err(|_| unsupported(entry, "a downsample height past the coordinate range"))?;
    Ok((image.view, [[0, 0], [width, height]]))
}
