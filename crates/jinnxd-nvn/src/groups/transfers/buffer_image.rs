//! Buffer-image copy pitches, uploads and readbacks, in recording and execution order.
use super::{
    images::{TARGET_2D_ARRAY, copy_image, copy_view},
    region::Region,
};
use crate::{
    commands,
    entries::{self, Driver},
    executor::Executor,
    guest,
    images::{Access, WrittenRegion},
    record::{ARGUMENTS, Command, FLOATS},
    texture::{self, RECORD_SIZE, VIEW_SIZE, View},
    unsupported::unsupported,
};
use ash::vk;
use jinnxd_cpu::guest::{HostCall, HostCallFailed};
use jinnxd_gpu::{HostDriverContext, HostDriverError};
use jinnxd_vulkan::driver::{BufferImageDirection, TransferBytes};
/// Vulkan depth/stencil buffer-image transfers require word-aligned buffer offsets.
const BUFFER_IMAGE_WORD_ALIGNMENT: u64 = 4;
/// The alignment of a copy's buffer range: it starts at the copy's first byte.
const BYTE_ALIGNMENT: u64 = 1;

/// Buffer row and image pitches in bytes, in execution order. Zero selects packed storage.
#[derive(Default)]
pub(crate) struct CopyStrides([u32; 2]);

#[derive(Clone, Copy)]
pub(super) enum Stride {
    Row,
    Image,
}

/// The Vulkan pitches in texels and the buffer span through the last copied byte.
struct CopyLayout {
    row_length: u32,
    image_height: u32,
    bytes: u64,
}

/// A setter keeps the immediate query value on its command buffer and records the state
/// change separately, so a later setter cannot change a copy already recorded before it.
pub(super) fn record_copy_stride(call: &mut HostCall<'_>, kind: Stride) -> guest::Result {
    let driver = Driver::enter(call);
    let [buffer, stride] = guest::arguments(call);
    let stride = u32::try_from(stride).map_err(|_| invalid_stride())?;
    let mut arguments = [0; ARGUMENTS];
    arguments[0] = kind as u64;
    arguments[1] = u64::from(stride);
    let entry = call.data() as u16;
    let out = commands::append(
        call,
        driver,
        buffer,
        entry,
        arguments,
        [0.0; FLOATS],
        |_, buffer| {
            buffer.copy_strides[kind as usize] = stride;
            Ok(())
        },
    )?;
    commands::call_back(call, buffer, out);
    Ok(())
}

#[cold]
fn invalid_stride() -> HostCallFailed {
    log::error!(target: "Nvn", "copy stride exceeds 32 bits");
    HostCallFailed
}

pub(super) fn copy_stride(call: &mut HostCall<'_>, kind: Stride) -> guest::Result {
    let stride = commands::with_buffer(call, |buffer| Ok(buffer.copy_strides[kind as usize]))?;
    guest::set_result(call, u64::from(stride));
    Ok(())
}

pub(super) fn set_copy_stride(
    executor: &mut Executor,
    command: &Command,
    _: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    let [kind, stride] = command.arguments();
    executor.copy_strides.0[kind as usize] = stride as u32;
    Ok(())
}

impl CopyStrides {
    fn layout(
        &self,
        extent: [u32; 3],
        [width, height, bytes]: [u32; 3],
        entry: &'static str,
    ) -> Result<CopyLayout, HostDriverError> {
        let overflow = || unsupported(entry, "a buffer copy span past the size range");
        let columns = u64::from(extent[0].div_ceil(width));
        let rows = u64::from(extent[1].div_ceil(height));
        let packed = columns.checked_mul(u64::from(bytes)).ok_or_else(overflow)?;
        let row = match self.0[Stride::Row as usize] {
            0 => packed,
            row => u64::from(row),
        };
        let packed_image = row.checked_mul(rows).ok_or_else(overflow)?;
        let image = match self.0[Stride::Image as usize] {
            0 => packed_image,
            image => u64::from(image),
        };
        if row < packed
            || !row.is_multiple_of(u64::from(bytes))
            || row > i32::MAX as u64
            || image < packed_image
            || !image.is_multiple_of(row)
        {
            return Err(unsupported(entry, format!("copy strides ({row}, {image})")));
        }
        let row_length = (row / u64::from(bytes))
            .checked_mul(u64::from(width))
            .and_then(|value| u32::try_from(value).ok())
            .ok_or_else(overflow)?;
        let image_height = (image / row)
            .checked_mul(u64::from(height))
            .and_then(|value| u32::try_from(value).ok())
            .ok_or_else(overflow)?;
        let bytes = image
            .checked_mul(u64::from(extent[2] - 1))
            .and_then(|span| {
                row.checked_mul(rows - 1)
                    .and_then(|tail| span.checked_add(tail))
            })
            .and_then(|span| span.checked_add(packed))
            .ok_or_else(overflow)?;
        Ok(CopyLayout {
            row_length,
            image_height,
            bytes,
        })
    }
}

/// Copies storage bytes from the selected base level to a pitched buffer. Array slices are
/// selected through the view; a volume keeps its physical Z offset and depth.
pub(super) fn copy_texture_to_buffer(
    executor: &mut Executor,
    command: &Command,
    data: &[u8],
    context: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    copy_buffer_image(executor, command, data, Direction::Readback, context)?;
    executor.refresh_widened()
}

/// Uploads a pitched pool buffer into the selected base level and region of a texture view.
pub(super) fn copy_buffer_to_texture(
    executor: &mut Executor,
    command: &Command,
    data: &[u8],
    context: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    copy_buffer_image(executor, command, data, Direction::Upload, context)?;
    executor.refresh_widened()
}

#[derive(Clone, Copy)]
enum Direction {
    Upload,
    Readback,
}

fn copy_buffer_image(
    executor: &mut Executor,
    command: &Command,
    data: &[u8],
    direction: Direction,
    context: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    let entry = entries::name(usize::from(command.entry()));
    let address = match direction {
        Direction::Upload => command.argument(0),
        Direction::Readback => command.argument(3),
    };
    let flags = command.argument(4);
    if flags != 0 {
        return Err(unsupported(entry, format!("copy flags {flags:#x}")));
    }
    let (texture, view, region) = buffer_image_selection(data, entry)?;
    let extent = [region.width, region.height, region.depth].map(|value| value as u32);
    let volume = view.target == texture::TARGET_3D;
    let host = match direction {
        Direction::Upload => executor.draws.attachment_view(&texture, &view, entry)?,
        Direction::Readback => executor
            .draws
            .image_view(&texture, &view, Access::Read, entry)?,
    };
    let image = copy_image(&texture, &view, host, entry)?;
    let bounds = image.view.extent();
    let offset = [
        region.x as u32,
        region.y as u32,
        if volume { region.z as u32 } else { 0 },
    ];
    let copied = [extent[0], extent[1], if volume { extent[2] } else { 1 }];
    if offset
        .into_iter()
        .zip(copied)
        .zip(bounds)
        .any(|((offset, size), bound)| u64::from(offset) + u64::from(size) > u64::from(bound))
    {
        return Err(unsupported(
            entry,
            format!(
                "a buffer copy region of {region:?} in a level of {bounds:?} texels ({:?})",
                texture.description
            ),
        ));
    }
    let block = image.block;
    let alignment = if image.view.subresources().aspect_mask == vk::ImageAspectFlags::COLOR {
        u64::from(block[2])
    } else {
        BUFFER_IMAGE_WORD_ALIGNMENT
    };
    if !offset[0].is_multiple_of(block[0])
        || !offset[1].is_multiple_of(block[1])
        || (!extent[0].is_multiple_of(block[0]) && offset[0] + extent[0] != bounds[0])
        || (!extent[1].is_multiple_of(block[1]) && offset[1] + extent[1] != bounds[1])
    {
        return Err(unsupported(
            entry,
            format!(
                "a buffer copy not aligned to its storage blocks (offset={offset:?}, extent={extent:?}, bounds={bounds:?}, block={block:?})"
            ),
        ));
    }
    let layout = executor.copy_strides.layout(extent, block, entry)?;
    let start = address & !(BYTE_ALIGNMENT - 1);
    let span =
        executor
            .draws
            .pools
            .resolve_range((address, layout.bytes), BYTE_ALIGNMENT, entry)?;
    executor.draws.save_buffer_storage(span)?;
    let rectangle = [offset[0], offset[1], copied[0], copied[1]];
    let slices = volume.then(|| offset[2]..offset[2] + copied[2]);
    if matches!(direction, Direction::Upload) {
        // Before the source is staged, so that this load does not add to staging it holds.
        executor.draws.load_before_write(
            texture.image,
            &WrittenRegion::replaced(&image.view, Some(rectangle), slices.clone()),
            entry,
        )?;
    }
    let one_shot_upload = matches!(direction, Direction::Upload)
        && layout.bytes <= crate::pools::UPLOAD_SLICE_BYTES
        && executor
            .draws
            .pools
            .is_unmaterialized_cpu_mappable(span, layout.bytes)
        && !executor
            .draws
            .pools
            .may_lack_writes(&(span.start..span.start + layout.bytes));
    let buffer: TransferBytes = if one_shot_upload {
        executor.draws.read_buffer_storage(span);
        let memory = executor.memory.clone();
        let src = span.start;
        executor
            .draws
            .recorder()
            .stage_with::<HostDriverError>(layout.bytes as usize, |out| {
                memory
                    .device_view()
                    .read_untracked(src, out)
                    .map_err(|error| Box::new(error) as HostDriverError)
            })?
            .into()
    } else {
        let buffer_access = match direction {
            Direction::Upload => {
                executor.draws.read_buffer_storage(span);
                Access::Read
            }
            Direction::Readback => Access::Written,
        };
        executor
            .draws
            .transfer_range(
                ((start, layout.bytes + (address - start)), span),
                buffer_access,
                entry,
                context,
            )?
            .into()
    };
    let raw = image
        .converted_astc
        .then(|| executor.draws.images.astc_buffer_storage(texture.image));
    let (view, transfer) = match direction {
        Direction::Upload => (
            executor.draws.image_region_view(
                &texture,
                &view,
                Access::Written,
                (Some(rectangle), slices.clone()),
                entry,
            )?,
            BufferImageDirection::IntoImage,
        ),
        Direction::Readback => (image.view, BufferImageDirection::OutOfImage),
    };
    // Vulkan buffer-image copies and ASTC buffer copies require bufferOffset to be
    // a multiple of the texel block size (or 4 for depth/stencil). A copy whose
    // guest address is not goes through a device transfer buffer allocated for
    // this copy and released after it, as pool placement allocates its staging.
    // Aligned copies use the guest buffer directly.
    let aligned_scratch = if !buffer.offset().is_multiple_of(alignment) {
        let scratch = executor
            .draws
            .recorder()
            .device_transfer_buffer(layout.bytes);
        if matches!(direction, Direction::Upload) {
            executor
                .draws
                .recorder()
                .copy_buffer(buffer.clone(), &scratch);
        }
        Some(scratch)
    } else {
        None
    };
    let transfer_buffer = aligned_scratch.map_or_else(|| buffer.clone(), TransferBytes::from);
    if let Some(surface) = raw {
        executor.draws.transfer_astc_buffer(
            surface,
            view.subresources(),
            rectangle,
            (
                transfer_buffer,
                [layout.row_length / block[0], layout.image_height / block[1]],
            ),
            transfer,
        )?;
    } else {
        executor.draws.recorder().copy_buffer_image(
            transfer_buffer,
            &view,
            (offset, copied),
            (layout.row_length, layout.image_height),
            transfer,
        );
    }
    if let Some(scratch) = aligned_scratch {
        if matches!(direction, Direction::Readback) {
            executor
                .draws
                .recorder()
                .copy_buffer(scratch, &buffer.written()?);
        }
        executor.draws.recorder().release_buffer(scratch.buffer);
    }
    match direction {
        Direction::Upload => {
            executor
                .draws
                .discard_unmapped_copy(texture.image, &view, (rectangle, slices))
        }
        Direction::Readback => executor.draws.buffer_storage_written(span, entry),
    }
}

/// Decodes a recorded texture copy and selects its base mip and array layers.
fn buffer_image_selection(
    data: &[u8],
    entry: &'static str,
) -> Result<(texture::Texture, View, Region), HostDriverError> {
    let Some(texture) = texture::read_record(data[..RECORD_SIZE].try_into().unwrap()) else {
        return Err(unsupported(entry, "a null texture"));
    };
    let view = View::from_bytes(
        data[RECORD_SIZE..RECORD_SIZE + VIEW_SIZE]
            .try_into()
            .unwrap(),
    );
    let mut view = copy_view(&texture, view, entry)?;
    if texture.description.samples > 1 {
        return Err(unsupported(
            entry,
            format!(
                "a buffer copy of a texture with {} samples",
                texture.description.samples
            ),
        ));
    }
    let mut region = Region::from_bytes(&data[RECORD_SIZE + VIEW_SIZE..]);
    if region.depth == 0 {
        region.depth = 1;
    }
    if [region.x, region.y, region.z]
        .into_iter()
        .any(|offset| offset < 0)
        || [region.width, region.height, region.depth]
            .into_iter()
            .any(|size| size <= 0)
    {
        return Err(unsupported(
            entry,
            format!("a buffer copy region of {region:?}"),
        ));
    }
    if view.target != texture::TARGET_3D {
        let layers = texture::layers(&texture.description) - u32::from(view.first_layer);
        let layers = if view.layer_count == 0 {
            layers
        } else {
            u32::from(view.layer_count)
        };
        if u64::from(region.z as u32) + u64::from(region.depth as u32) > u64::from(layers) {
            return Err(unsupported(
                entry,
                format!("a buffer copy layer range of {region:?}"),
            ));
        }
        view.first_layer = u16::try_from(u32::from(view.first_layer) + region.z as u32)
            .map_err(|_| unsupported(entry, "a copy layer past the view range"))?;
        view.layer_count = u16::try_from(region.depth)
            .map_err(|_| unsupported(entry, "a copy layer count past the view range"))?;
        if matches!(view.target, 4 | 8 | 9) {
            view.target = TARGET_2D_ARRAY;
        }
    }
    Ok((texture, view, region))
}
