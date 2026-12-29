//! The recording of the copies, blits, fills and clears that render commands ask for: each
//! function checks its command and records its Vulkan commands into a command buffer that is
//! recording outside rendering, with the images in the general layout. The renderer's recorder
//! and the host driver's recorder thread both record these commands through them.
//!
//! The functions are `unsafe` for one shared contract: the caller records `command` on its own
//! thread, outside rendering, and keeps every image and buffer it passes alive until the
//! command buffer has executed. Everything else is checked here.
use super::{
    BufferRange, ImageView, NativeBuffer, NativeImage,
    hazards::{self, BarrierState, TransferBarrier},
    submission::{copy_or_resolve, record_staged_copies},
    transfer::{self, BlitImage, ImageCopies},
};
use crate::{Device, Error, Result};
use ash::vk;

/// The dependencies a caller records around a transfer's access to an image range.
pub(crate) trait TransferHazards {
    /// Before the transfer reads `range` of `image`, or writes it when `write`.
    ///
    /// # Safety
    /// As the module's contract; `range` lies in `image`.
    unsafe fn before(
        &mut self,
        device: &Device,
        command: vk::CommandBuffer,
        image: &NativeImage,
        range: Option<vk::ImageSubresourceRange>,
        write: bool,
    );
    /// After the transfer read `range` of `image`, or wrote it when `write`.
    ///
    /// # Safety
    /// As for `before`.
    unsafe fn after(
        &mut self,
        device: &Device,
        command: vk::CommandBuffer,
        image: &NativeImage,
        range: Option<vk::ImageSubresourceRange>,
        write: bool,
    );
}
/// The renderer's queue-ordered image dependencies.
impl TransferHazards for BarrierState {
    unsafe fn before(
        &mut self,
        device: &Device,
        command: vk::CommandBuffer,
        image: &NativeImage,
        range: Option<vk::ImageSubresourceRange>,
        write: bool,
    ) {
        if let Some(range) = range {
            // SAFETY: The caller's contract.
            unsafe {
                hazards::image_storage_transfer(
                    device,
                    command,
                    self.queue,
                    image,
                    range,
                    write,
                    TransferBarrier::Before,
                );
            }
        }
    }
    unsafe fn after(
        &mut self,
        device: &Device,
        command: vk::CommandBuffer,
        image: &NativeImage,
        range: Option<vk::ImageSubresourceRange>,
        write: bool,
    ) {
        if let Some(range) = range {
            // SAFETY: The caller's contract.
            unsafe {
                hazards::image_storage_transfer(
                    device,
                    command,
                    self.queue,
                    image,
                    range,
                    write,
                    TransferBarrier::After,
                );
            }
        }
    }
}
/// The dependencies of a caller that records the barriers before and after each transfer
/// itself: the transfer has no hazards inside the call.
pub(crate) struct CallerBarriers;
impl TransferHazards for CallerBarriers {
    unsafe fn before(
        &mut self,
        _: &Device,
        _: vk::CommandBuffer,
        _: &NativeImage,
        _: Option<vk::ImageSubresourceRange>,
        _: bool,
    ) {
    }
    unsafe fn after(
        &mut self,
        _: &Device,
        _: vk::CommandBuffer,
        _: &NativeImage,
        _: Option<vk::ImageSubresourceRange>,
        _: bool,
    ) {
    }
}

/// Copies `regions` of `source` into `range` of `image`.
///
/// # Safety
/// The module's contract; the regions lie in `source` and in `range`.
pub(crate) unsafe fn buffer_into_image(
    device: &Device,
    command: vk::CommandBuffer,
    hazards: &mut impl TransferHazards,
    source: &NativeBuffer,
    image: &NativeImage,
    range: vk::ImageSubresourceRange,
    regions: &[vk::BufferImageCopy],
) {
    // SAFETY: The caller's contract.
    unsafe {
        hazards.before(device, command, image, Some(range), true);
        device.raw.cmd_copy_buffer_to_image(
            command,
            source.inner.handle,
            image.handle,
            vk::ImageLayout::GENERAL,
            regions,
        );
        hazards.after(device, command, image, Some(range), true);
    }
}

/// The copies of `source` into `destination` for an image copy command.
pub(crate) fn image_copies(
    device: &Device,
    source: &ImageView,
    destination: &ImageView,
) -> Result<ImageCopies> {
    if source.range.aspect_mask != destination.range.aspect_mask
        && !device.capabilities().maintenance8
    {
        return Err(Error::Unsupported("depth and colour image copies"));
    }
    transfer::image_copies(source, destination)
}

/// Records `copies` from `source` into `destination`, the staged ones through `staging`, which
/// holds `copies.staged.bytes`.
///
/// # Safety
/// The module's contract; `copies` were planned for these views, and `staging` is theirs alone.
pub(crate) unsafe fn copy_images(
    device: &Device,
    command: vk::CommandBuffer,
    hazards: &mut impl TransferHazards,
    source: &ImageView,
    destination: &ImageView,
    copies: &ImageCopies,
    staging: Option<&BufferRange>,
) {
    let read = hazards::transfer_range(copies.source_subresources());
    let written = hazards::transfer_range(copies.destination_subresources());
    // SAFETY: The caller's contract.
    unsafe {
        hazards.before(device, command, &source.image, read, false);
        if let Some(staging) = staging {
            record_staged_copies(
                device,
                command,
                source,
                destination,
                &copies.staged,
                staging,
            );
        }
        if !copies.direct.is_empty() {
            copy_or_resolve(device, command, source, destination, &copies.direct);
        }
        hazards.after(device, command, &destination.image, written, true);
    }
}

/// Blits `source_region` of `source` into `destination_region` of `destination`; records
/// nothing when the destination region clamps to nothing.
///
/// # Safety
/// The module's contract.
pub(crate) unsafe fn blit(
    device: &Device,
    command: vk::CommandBuffer,
    hazards: &mut impl TransferHazards,
    (source, destination): (&BlitImage<'_>, &BlitImage<'_>),
    (source_region, destination_region): ([[i32; 2]; 2], [[i32; 2]; 2]),
    linear: bool,
) -> Result<()> {
    let (regions, filter) = transfer::image_blits(
        source,
        destination,
        source_region,
        destination_region,
        linear,
    )?;
    if regions.is_empty() {
        return Ok(());
    }
    let read = hazards::transfer_range(regions.iter().map(|region| region.src_subresource));
    let written = hazards::transfer_range(regions.iter().map(|region| region.dst_subresource));
    // SAFETY: The caller's contract; the regions were checked for these images.
    unsafe {
        hazards.before(device, command, source.image, read, false);
        device.raw.cmd_blit_image(
            command,
            source.image.handle,
            vk::ImageLayout::GENERAL,
            destination.image.handle,
            vk::ImageLayout::GENERAL,
            &regions,
            filter,
        );
        hazards.after(device, command, destination.image, written, true);
    }
    Ok(())
}

/// Copies a region of `source` into `destination`.
///
/// # Safety
/// The module's contract.
pub(crate) unsafe fn image_into_buffer(
    device: &Device,
    command: vk::CommandBuffer,
    hazards: &mut impl TransferHazards,
    source: &ImageView,
    destination: &BufferRange,
    (offset, extent): ([u32; 3], [u32; 3]),
    (row_length, image_height): (u32, u32),
) -> Result<()> {
    let region = transfer::image_to_buffer(
        source,
        destination,
        offset,
        extent,
        row_length,
        image_height,
    )?;
    let read = hazards::transfer_range([region.image_subresource]);
    // SAFETY: The caller's contract; the region was checked against the view and the range.
    unsafe {
        hazards.before(device, command, &source.image, read, false);
        device.raw.cmd_copy_image_to_buffer(
            command,
            source.image.handle,
            vk::ImageLayout::GENERAL,
            destination.buffer.inner.handle,
            &[region],
        );
    }
    Ok(())
}

/// Copies `source` into a region of `destination`.
///
/// # Safety
/// The module's contract.
pub(crate) unsafe fn buffer_to_image(
    device: &Device,
    command: vk::CommandBuffer,
    source: &BufferRange,
    destination: &ImageView,
    (offset, extent): ([u32; 3], [u32; 3]),
    (row_length, image_height): (u32, u32),
) -> Result<()> {
    let region = transfer::buffer_to_image(
        source,
        destination,
        offset,
        extent,
        row_length,
        image_height,
    )?;
    // SAFETY: The caller's contract; the region was checked against the range and the view.
    unsafe {
        device.raw.cmd_copy_buffer_to_image(
            command,
            source.buffer.inner.handle,
            destination.image.handle,
            vk::ImageLayout::GENERAL,
            &[region],
        );
    }
    Ok(())
}

/// Copies `source` into `destination`, which has its size.
///
/// # Safety
/// The module's contract.
pub(crate) unsafe fn copy_buffer(
    device: &Device,
    command: vk::CommandBuffer,
    source: &BufferRange,
    destination: &BufferRange,
) -> Result<()> {
    if source.size != destination.size {
        return Err(Error::Message("invalid or overlapping buffer copy".into()));
    }
    let region = vk::BufferCopy::default()
        .src_offset(source.offset)
        .dst_offset(destination.offset)
        .size(source.size);
    // SAFETY: The caller's contract.
    unsafe { copy_buffer_regions(device, command, source, destination, &[region]) }
}

/// Copies `regions`, which lie within `source` and `destination`.
///
/// # Safety
/// The module's contract.
pub(crate) unsafe fn copy_buffer_regions(
    device: &Device,
    command: vk::CommandBuffer,
    source: &BufferRange,
    destination: &BufferRange,
    regions: &[vk::BufferCopy],
) -> Result<()> {
    source.buffer.range(source.offset, source.size)?;
    source
        .buffer
        .require_usage(vk::BufferUsageFlags::TRANSFER_SRC)?;
    destination
        .buffer
        .require_usage(vk::BufferUsageFlags::TRANSFER_DST)?;
    destination
        .buffer
        .range(destination.offset, destination.size)?;
    if source.buffer.overlaps_ranges(
        source.offset,
        source.size,
        &destination.buffer,
        destination.offset,
        destination.size,
    ) {
        return Err(Error::Message("invalid or overlapping buffer copy".into()));
    }
    // SAFETY: The caller's contract; the regions lie in the checked, disjoint ranges of buffers
    // with transfer usage.
    unsafe {
        device.raw.cmd_copy_buffer(
            command,
            source.buffer.inner.handle,
            destination.buffer.inner.handle,
            regions,
        );
    }
    Ok(())
}

/// Fills `range` with the repeated word `value`.
///
/// # Safety
/// The module's contract.
pub(crate) unsafe fn clear_buffer(
    device: &Device,
    command: vk::CommandBuffer,
    range: &BufferRange,
    value: u32,
) -> Result<()> {
    range.buffer.range(range.offset, range.size)?;
    range
        .buffer
        .require_usage(vk::BufferUsageFlags::TRANSFER_DST)?;
    if !range.offset.is_multiple_of(4) || !range.size.is_multiple_of(4) {
        return Err(Error::Message("buffer clear must be word aligned".into()));
    }
    // SAFETY: The caller's contract; the word-aligned range lies in a buffer with transfer
    // usage.
    unsafe {
        device.raw.cmd_fill_buffer(
            command,
            range.buffer.inner.handle,
            range.offset,
            range.size,
            value,
        );
    }
    Ok(())
}

/// Clears every texel `view` selects to `color`.
///
/// # Safety
/// The module's contract.
pub(crate) unsafe fn clear_color(
    device: &Device,
    command: vk::CommandBuffer,
    view: &ImageView,
    color: &vk::ClearColorValue,
) -> Result<()> {
    if view.depth_slices() {
        return Err(Error::Unsupported(
            "raw clear cannot select 3D depth slices",
        ));
    }
    if view.format() != view.image.info.format {
        return Err(Error::Unsupported(
            "raw color clear requires a storage-format view",
        ));
    }
    if view.range.aspect_mask != vk::ImageAspectFlags::COLOR
        || !view
            .image
            .info
            .usage
            .contains(vk::ImageUsageFlags::TRANSFER_DST)
    {
        return Err(Error::Message(
            "color clear requires a transfer color image".into(),
        ));
    }
    // SAFETY: The caller's contract; a color view of the storage format of an image with
    // transfer usage.
    unsafe {
        device.raw.cmd_clear_color_image(
            command,
            view.image.handle,
            vk::ImageLayout::GENERAL,
            color,
            &[view.range],
        );
    }
    Ok(())
}
