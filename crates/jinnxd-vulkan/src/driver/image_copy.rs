//! Copies between guest image names, through the device-local transfer scratch where Vulkan
//! cannot copy directly.
use super::{DriverRecorder, Recorder};
use crate::{
    Error, Result,
    graphics::{ImageView, NativeImage, transfer::image_region_copies},
};
use ash::vk;
use std::sync::Arc;

pub struct DriverImageCopy {
    source: Arc<NativeImage>,
    destination: Arc<NativeImage>,
    direct: Vec<vk::ImageCopy>,
    reads: Vec<vk::BufferImageCopy>,
    writes: Vec<vk::BufferImageCopy>,
    bytes: u64,
}

impl DriverImageCopy {
    pub fn new(source: &Arc<NativeImage>, destination: &Arc<NativeImage>) -> Self {
        Self {
            source: source.clone(),
            destination: destination.clone(),
            direct: Vec::new(),
            reads: Vec::new(),
            writes: Vec::new(),
            bytes: 0,
        }
    }

    /// Adds a copy of `extent` texels. The regions may have different texel blocks when each
    /// block row of the region holds the same bytes in both: the copy then goes through staging,
    /// which moves the bytes unchanged.
    pub fn add(
        &mut self,
        source: &ImageView,
        destination: &ImageView,
        offsets: [[u32; 3]; 2],
        extent: [u32; 3],
    ) -> Result<()> {
        let block = source.transfer_block()?;
        let destination_block = destination.transfer_block()?;
        let a = source.subresources().aspect_mask;
        let b = destination.subresources().aspect_mask;
        let color = vk::ImageAspectFlags::COLOR;
        let same_format = self.source.info().format == self.destination.info().format;
        if block == destination_block
            && !self.source.shares_memory(&self.destination)
            && a == b
            && (a == color || same_format)
            && self.source.info().kind == self.destination.info().kind
        {
            let copies = image_region_copies(source, destination, offsets[0], offsets[1], extent)?;
            if copies.staged.bytes == 0 {
                self.direct.extend(copies.direct);
                return Ok(());
            }
        }
        let [width, height, depth] = extent;
        let row_bytes = |[block_width, _, block_bytes]: [u32; 3]| {
            u64::from(width.div_ceil(block_width)) * u64::from(block_bytes)
        };
        let rows = |[_, block_height, _]: [u32; 3]| u64::from(height.div_ceil(block_height));
        if row_bytes(block) != row_bytes(destination_block)
            || rows(block) != rows(destination_block)
        {
            return Err(Error::Unsupported(
                "an image copy between texel blocks whose rows hold different bytes",
            ));
        }
        let bytes = row_bytes(block) * rows(block) * u64::from(depth);
        // Each buffer offset is a multiple of both texel block sizes and of four.
        let alignment = lcm(lcm(4, block[2]), destination_block[2]);
        let offset = self.bytes.next_multiple_of(u64::from(alignment));
        let region = |view: &ImageView, [x, y, z]: [u32; 3]| {
            let range = view.subresources();
            vk::BufferImageCopy::default()
                .buffer_offset(offset)
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: range.aspect_mask,
                    mip_level: range.base_mip_level,
                    base_array_layer: range.base_array_layer,
                    layer_count: 1,
                })
                .image_offset(vk::Offset3D {
                    x: x as i32,
                    y: y as i32,
                    z: z as i32,
                })
                .image_extent(vk::Extent3D {
                    width,
                    height,
                    depth,
                })
        };
        self.reads.push(region(source, offsets[0]));
        self.writes.push(region(destination, offsets[1]));
        self.bytes = offset + bytes;
        Ok(())
    }
}

fn lcm(a: u32, b: u32) -> u32 {
    let (mut x, mut y) = (a, b);
    while y != 0 {
        (x, y) = (y, x % y);
    }
    a / x * b
}

impl DriverRecorder {
    pub fn copy_mapped_image(&mut self, copy: DriverImageCopy) {
        if !copy.direct.is_empty() || !copy.reads.is_empty() {
            self.send(move |recorder| recorder.copy_mapped_image(copy));
        }
    }
}

impl Recorder {
    fn copy_mapped_image(&mut self, copy: DriverImageCopy) -> Result<()> {
        let command = self.transfer_command_before(super::images::Followers::Transfers)?;
        self.rates.image_written(&copy.destination);
        if copy.bytes != 0 {
            let staging = self.transfer_scratch(copy.bytes)?.inner.handle;
            // SAFETY: The images are in general layout outside rendering. The scratch holds
            // every planned byte, and the part retains all three resources.
            unsafe {
                self.device.raw.cmd_copy_image_to_buffer(
                    command,
                    copy.source.handle,
                    vk::ImageLayout::GENERAL,
                    staging,
                    &copy.reads,
                );
            }
            self.barrier_between(
                command,
                (
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE,
                ),
                (
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_READ,
                ),
            );
            // SAFETY: The barrier orders the buffer writes before these reads.
            unsafe {
                self.device.raw.cmd_copy_buffer_to_image(
                    command,
                    staging,
                    copy.destination.handle,
                    vk::ImageLayout::GENERAL,
                    &copy.writes,
                );
            }
        }
        if !copy.direct.is_empty() {
            // SAFETY: The planned direct regions use independent storage and are in general
            // layout. Their destination texels are distinct from the staged regions.
            unsafe {
                self.device.raw.cmd_copy_image(
                    command,
                    copy.source.handle,
                    vk::ImageLayout::GENERAL,
                    copy.destination.handle,
                    vk::ImageLayout::GENERAL,
                    &copy.direct,
                );
            }
        }
        self.kept().images.extend([copy.source, copy.destination]);
        Ok(())
    }
}
