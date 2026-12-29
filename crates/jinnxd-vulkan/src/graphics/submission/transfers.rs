use super::super::transfer_record;
use super::*;

/// Bounds the stack storage used to describe record copies.
const COPY_REGIONS_PER_COMMAND: usize = 64;

impl RenderRecorder {
    pub(super) fn upload_image(
        &mut self,
        view: &Arc<ImageView>,
        bytes: &[u8],
        staging: Option<&Arc<super::super::MemoryAllocationDomain>>,
    ) -> Result<()> {
        let device = &self.device;
        whole_upload(view, bytes.len() as u64)?;
        let staging = allocate_staging(
            device,
            staging,
            bytes.len() as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
        )?;
        staging.staging_buffer().write(bytes)?;
        self.record_image_upload(
            &view.image,
            view.range,
            &staging,
            &[transfer::copy_region(view)],
        )
    }
    /// The whole view from `source`, which earlier GPU commands wrote and no
    /// command writes again.
    pub(super) fn upload_image_from_buffer(
        &mut self,
        view: &Arc<ImageView>,
        source: &BufferRange,
    ) -> Result<()> {
        whole_upload(view, source.size)?;
        let region = transfer::copy_region(view).buffer_offset(source.offset);
        self.record_image_upload(&view.image, view.range, &source.buffer, &[region])
    }
    pub(super) fn upload_image_region(
        &mut self,
        view: &Arc<ImageView>,
        bytes: &[u8],
        offset: [u32; 3],
        extent: [u32; 3],
        row_length: u32,
        staging: Option<&Arc<super::super::MemoryAllocationDomain>>,
    ) -> Result<()> {
        let device = &self.device;

        let region =
            transfer::upload_image_region(view, bytes.len() as u64, offset, extent, row_length)?;
        let staging = allocate_staging(
            device,
            staging,
            bytes.len() as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
        )?;
        staging.staging_buffer().write(bytes)?;
        self.record_image_upload(&view.image, view.range, &staging, &[region])
    }
    /// Fills the released tiles of a sparse-resident image with zeros from
    /// `zeros`, a buffer of at least one tile of zeros, before the commands
    /// that follow. `range` covers every region.
    pub(crate) fn clear_sparse_tiles(
        &mut self,
        image: &Arc<NativeImage>,
        range: vk::ImageSubresourceRange,
        zeros: &Arc<NativeBuffer>,
        regions: &[vk::BufferImageCopy],
    ) -> Result<()> {
        self.record_image_upload(image, range, zeros, regions)
    }
    /// Retains `image`, whose sparse binds are queued, until this
    /// recording's submission, which waits for them, completes. An image the
    /// current commands do not use is retained by the preload command
    /// buffer, so the uploads that follow still record there.
    pub(crate) fn retain_sparse_image(&mut self, image: &Arc<NativeImage>) -> Result<()> {
        if self.resources.has_image(image) {
            return Ok(());
        }
        self.native
            .preload(&self.device)?
            .upload_parts()
            .1
            .image(image)
    }
    /// Copies `source` into the `range` of `image` in the preload command
    /// buffer, before the current commands, when neither is used by them;
    /// otherwise inline. Copies into one image keep their order either way:
    /// an image the preload holds is not in the current commands until one
    /// of them uses it, and from then on its copies are inline.
    /// A source the current commands use may have been written by them, so
    /// it cannot be read before them. A source written by earlier commands
    /// is visible to this copy: every GPU write of an upload source is
    /// followed by a dependency to transfer reads (the copy that consumed
    /// it), and this copy comes later in submission order.
    fn record_image_upload(
        &mut self,
        image: &Arc<NativeImage>,
        range: vk::ImageSubresourceRange,
        source: &Arc<NativeBuffer>,
        regions: &[vk::BufferImageCopy],
    ) -> Result<()> {
        let inline = self.resources.has_image(image) || self.resources.has_buffer(source);
        let (commands, retained) = if inline {
            // SAFETY: Main owns this rendering instance; an inline upload
            // follows prior image use after ending rendering.
            unsafe {
                self.scope.end(
                    &self.device,
                    self.native.commands.buffers[0],
                    self.render.access(),
                );
            }
            (&self.native.commands, &mut self.resources)
        } else {
            self.native.preload(&self.device)?.upload_parts()
        };
        retained.image(image)?;
        retained.buffer(source)?;
        let command = commands.buffers[0];
        // SAFETY: Main or the preload records outside rendering, and the regions lie in the
        // retained buffer and in `range` of the retained image.
        unsafe {
            transfer_record::buffer_into_image(
                &self.device,
                command,
                &mut self.scope.barriers,
                source,
                image,
                range,
                regions,
            );
        }
        Ok(())
    }
    pub(super) fn copy_image(
        &mut self,
        source: &Arc<ImageView>,
        destination: &Arc<ImageView>,
        staging: Option<&Arc<super::super::MemoryAllocationDomain>>,
    ) -> Result<()> {
        let copies = transfer_record::image_copies(&self.device, source, destination)?;
        self.record_image_copies(source, destination, &copies, staging)
    }
    /// Records `copies`, planned for `source` and `destination`, between the
    /// transfer barriers of both images.
    fn record_image_copies(
        &mut self,
        source: &ImageView,
        destination: &ImageView,
        copies: &transfer::ImageCopies,
        staging: Option<&Arc<super::super::MemoryAllocationDomain>>,
    ) -> Result<()> {
        let buffer = self.staged_copy_buffer(&copies.staged, staging)?;
        let command = self.native.commands.buffers[0];
        // SAFETY: Main records outside rendering; the copies were planned for these retained
        // views, and the staging buffer is this copy's alone.
        unsafe {
            transfer_record::copy_images(
                &self.device,
                command,
                &mut self.scope.barriers,
                source,
                destination,
                copies,
                buffer.as_ref(),
            );
        }
        Ok(())
    }
    /// A transfer buffer for the staged regions of one copy, retained by this
    /// recording; none when nothing is staged.
    fn staged_copy_buffer(
        &mut self,
        staged: &transfer::StagedCopies,
        staging: Option<&Arc<super::super::MemoryAllocationDomain>>,
    ) -> Result<Option<BufferRange>> {
        if staged.bytes == 0 {
            return Ok(None);
        }
        let buffer = allocate_staging(
            &self.device,
            staging,
            staged.bytes,
            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
        )?;
        self.resources.buffer(&buffer)?;
        BufferRange::new(buffer, 0, staged.bytes).map(Some)
    }
    pub(super) fn resolve_depth_stencil(
        &mut self,
        source: &Arc<ImageView>,
        destination: &Arc<ImageView>,
    ) -> Result<()> {
        record_depth_stencil_resolve(
            &self.device,
            self.native.commands.buffers[0],
            source,
            destination,
        )
    }
    pub(super) fn copy_image_region(
        &mut self,
        source: &Arc<ImageView>,
        destination: &Arc<ImageView>,
        source_offset: [u32; 3],
        destination_offset: [u32; 3],
        extent: [u32; 3],
        staging: Option<&Arc<super::super::MemoryAllocationDomain>>,
    ) -> Result<()> {
        let copies = transfer::image_region_copies(
            source,
            destination,
            source_offset,
            destination_offset,
            extent,
        )?;
        self.record_image_copies(source, destination, &copies, staging)
    }
    pub(super) fn copy_image_to_buffer(
        &mut self,
        source: &Arc<ImageView>,
        destination: &BufferRange,
        source_offset: [u32; 3],
        extent: [u32; 3],
        row_length: u32,
        image_height: u32,
    ) -> Result<()> {
        let command = self.native.commands.buffers[0];
        // SAFETY: Main records outside rendering and retains the view and the buffer.
        unsafe {
            transfer_record::image_into_buffer(
                &self.device,
                command,
                &mut self.scope.barriers,
                source,
                destination,
                (source_offset, extent),
                (row_length, image_height),
            )
        }
    }
    pub(super) fn copy_buffer_to_image(
        &mut self,
        source: &BufferRange,
        destination: &Arc<ImageView>,
        destination_offset: [u32; 3],
        extent: [u32; 3],
        row_length: u32,
        image_height: u32,
    ) -> Result<()> {
        let command = self.native.commands.buffers[0];
        // SAFETY: Main records outside rendering and retains the buffer and the view.
        unsafe {
            transfer_record::buffer_to_image(
                &self.device,
                command,
                source,
                destination,
                (destination_offset, extent),
                (row_length, image_height),
            )
        }
    }
    pub(super) fn blit_image(
        &mut self,
        source: &Arc<ImageView>,
        destination: &Arc<ImageView>,
        source_region: [[i32; 2]; 2],
        destination_region: [[i32; 2]; 2],
        linear: bool,
    ) -> Result<()> {
        self.blit_storage(
            transfer::BlitImage::ordinary(source)?,
            transfer::BlitImage::ordinary(destination)?,
            source_region,
            destination_region,
            linear,
        )
    }
    pub(super) fn blit_storage(
        &mut self,
        source: transfer::BlitImage<'_>,
        destination: transfer::BlitImage<'_>,
        source_region: [[i32; 2]; 2],
        destination_region: [[i32; 2]; 2],
        linear: bool,
    ) -> Result<()> {
        let command = self.native.commands.buffers[0];
        // SAFETY: Main records outside rendering and retains both native images. The caller
        // supplies compatible format interpretations and nonoverlapping sampled and written
        // regions; allocation identity alone does not establish those requirements.
        unsafe {
            transfer_record::blit(
                &self.device,
                command,
                &mut self.scope.barriers,
                (&source, &destination),
                (source_region, destination_region),
                linear,
            )
        }
    }
    pub(super) fn copy_buffer(
        &mut self,
        source: &BufferRange,
        destination: &BufferRange,
    ) -> Result<()> {
        let command = self.native.commands.buffers[0];
        // SAFETY: Main records outside rendering and retains both buffers.
        unsafe { transfer_record::copy_buffer(&self.device, command, source, destination) }
    }
    pub(super) fn copy_buffer_records(
        &mut self,
        source: &BufferRange,
        destination: &BufferRange,
        source_stride: u32,
        destination_stride: u32,
    ) -> Result<()> {
        let source_stride = u64::from(source_stride);
        let destination_stride = u64::from(destination_stride);
        if source_stride == 0 {
            return Err(Error::Message("invalid buffer record copy".into()));
        }
        let records = source.size.div_ceil(source_stride);
        if records == 0
            || destination_stride < source_stride
            || records
                .checked_mul(destination_stride)
                .is_none_or(|size| size > destination.size)
        {
            return Err(Error::Message("invalid buffer record copy".into()));
        }
        let mut regions = [vk::BufferCopy::default(); COPY_REGIONS_PER_COMMAND];
        let mut first = 0;
        while first < records {
            let count = (records - first).min(COPY_REGIONS_PER_COMMAND as u64) as usize;
            for (index, region) in regions[..count].iter_mut().enumerate() {
                let record = first + index as u64;
                *region = vk::BufferCopy::default()
                    .src_offset(source.offset + record * source_stride)
                    .dst_offset(destination.offset + record * destination_stride)
                    .size(source_stride.min(source.size - record * source_stride));
            }
            self.record_buffer_copy(source, destination, &regions[..count])?;
            first += count as u64;
        }
        Ok(())
    }
    /// Records `regions`, which lie within `source` and `destination`.
    fn record_buffer_copy(
        &mut self,
        source: &BufferRange,
        destination: &BufferRange,
        regions: &[vk::BufferCopy],
    ) -> Result<()> {
        let command = self.native.commands.buffers[0];
        // SAFETY: Main records outside rendering and retains both buffers.
        unsafe {
            transfer_record::copy_buffer_regions(
                &self.device,
                command,
                source,
                destination,
                regions,
            )
        }
    }
    pub(super) fn clear_buffer(&mut self, range: &BufferRange, value: u32) -> Result<()> {
        let command = self.native.commands.buffers[0];
        // SAFETY: Main records outside rendering and retains the buffer.
        unsafe { transfer_record::clear_buffer(&self.device, command, range, value) }
    }
    /// Writes loaded write pointers into their words of the four transform
    /// feedback counters, after earlier captures' counter writes, earlier
    /// loads and copies, and before later captures resume from them and
    /// byte count reports copy them.
    pub(super) fn load_feedback_positions(
        &mut self,
        counters: &BufferRange,
        positions: &[Option<u32>; 4],
    ) -> Result<()> {
        let device = &self.device;
        let command = self.native.commands.buffers[0];
        counters.buffer.range(counters.offset, counters.size)?;
        counters
            .buffer
            .require_usage(vk::BufferUsageFlags::TRANSFER_DST)?;
        if !counters.offset.is_multiple_of(4) || counters.size != 16 {
            return Err(Error::Message(
                "transform feedback counters are four aligned words".into(),
            ));
        }
        let barrier = |src_access, dst_access| {
            vk::BufferMemoryBarrier::default()
                .src_access_mask(src_access)
                .dst_access_mask(dst_access)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(counters.buffer.inner.handle)
                .offset(counters.offset)
                .size(16)
        };
        // SAFETY: Recording is outside rendering (the scope ended before this
        // transfer), the words are validated, and main retains their buffer.
        unsafe {
            device.raw.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::TRANSFORM_FEEDBACK_EXT | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[barrier(
                    vk::AccessFlags::TRANSFORM_FEEDBACK_COUNTER_WRITE_EXT
                        | vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::TRANSFER_WRITE,
                )],
                &[],
            );
            for (word, position) in (0..).zip(positions) {
                if let Some(position) = *position {
                    device.raw.cmd_fill_buffer(
                        command,
                        counters.buffer.inner.handle,
                        counters.offset + 4 * word,
                        4,
                        position,
                    );
                }
            }
            device.raw.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFORM_FEEDBACK_EXT
                    | vk::PipelineStageFlags::DRAW_INDIRECT
                    | vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[barrier(
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::TRANSFORM_FEEDBACK_COUNTER_READ_EXT
                        | vk::AccessFlags::TRANSFORM_FEEDBACK_COUNTER_WRITE_EXT
                        | vk::AccessFlags::TRANSFER_READ,
                )],
                &[],
            );
        }
        Ok(())
    }
    pub(super) fn clear_color(
        &mut self,
        view: &Arc<ImageView>,
        color: &vk::ClearColorValue,
    ) -> Result<()> {
        let command = self.native.commands.buffers[0];
        // SAFETY: Main records outside rendering and retains the view.
        unsafe { transfer_record::clear_color(&self.device, command, view, color) }
    }
}

/// Records a barrier from every earlier device and host write to every later device and host
/// access: the barrier that ends a submission.
///
/// # Safety
///
/// `command` is recording on the calling thread, outside rendering.
pub(crate) unsafe fn memory_barrier(device: &Device, command: vk::CommandBuffer) {
    // SAFETY: The caller records through the recorder's lease and has ended
    // rendering before this same-device command buffer's memory dependency.
    unsafe {
        device.raw.cmd_pipeline_barrier(
            command,
            vk::PipelineStageFlags::ALL_COMMANDS | vk::PipelineStageFlags::HOST,
            vk::PipelineStageFlags::ALL_COMMANDS | vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &[vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::MEMORY_WRITE | vk::AccessFlags::HOST_WRITE)
                .dst_access_mask(
                    vk::AccessFlags::MEMORY_READ
                        | if device.capabilities().advanced_blend.is_some()
                            && !device.enabled_features().advanced_blend_coherent_operations
                        {
                            vk::AccessFlags::COLOR_ATTACHMENT_READ_NONCOHERENT_EXT
                        } else {
                            vk::AccessFlags::empty()
                        }
                        | vk::AccessFlags::MEMORY_WRITE
                        | vk::AccessFlags::HOST_READ,
                )],
            &[],
            &[],
        );
    }
}

/// Copies the staged regions through `buffer`: whole blocks from the source
/// into the buffer, then the same bytes into the destination.
///
/// # Safety
///
/// The regions were validated for these retained same-device images, which
/// are in the GENERAL layout under the recorder's transfer barriers.
/// `buffer` is a retained transfer range of `staged.bytes` at buffer offset
/// zero that no other command accesses.
pub(crate) unsafe fn record_staged_copies(
    device: &crate::Device,
    command: vk::CommandBuffer,
    source: &ImageView,
    destination: &ImageView,
    staged: &transfer::StagedCopies,
    buffer: &BufferRange,
) {
    // SAFETY: the caller's contract above; the buffer dependency orders the
    // destination's reads after the source's writes.
    unsafe {
        device.raw.cmd_copy_image_to_buffer(
            command,
            source.image.handle,
            vk::ImageLayout::GENERAL,
            buffer.buffer.inner.handle,
            &staged.reads,
        );
        super::super::hazards::buffer_transfer(
            device,
            command,
            buffer,
            true,
            super::super::hazards::TransferBarrier::After,
        );
        device.raw.cmd_copy_buffer_to_image(
            command,
            buffer.buffer.inner.handle,
            destination.image.handle,
            vk::ImageLayout::GENERAL,
            &staged.writes,
        );
    }
}

/// Shared by whole and region copies: unequal sample counts resolve; equal
/// counts copy. `transfer::copy_blocks`
/// admits unequal counts only for a single-sample colour destination in the
/// source's format, which `vkCmdResolveImage` requires.
///
/// # Safety
///
/// The regions were validated for these retained same-device images, which
/// are in the GENERAL layout under the recorder's transfer barriers.
pub(crate) unsafe fn copy_or_resolve(
    device: &crate::Device,
    command: vk::CommandBuffer,
    source: &ImageView,
    destination: &ImageView,
    regions: &[vk::ImageCopy],
) {
    // SAFETY: the caller's contract above.
    unsafe {
        if source.image.info.samples == destination.image.info.samples {
            device.raw.cmd_copy_image(
                command,
                source.image.handle,
                vk::ImageLayout::GENERAL,
                destination.image.handle,
                vk::ImageLayout::GENERAL,
                regions,
            );
        } else {
            let resolves: Vec<_> = regions
                .iter()
                .map(|region| vk::ImageResolve {
                    src_subresource: region.src_subresource,
                    src_offset: region.src_offset,
                    dst_subresource: region.dst_subresource,
                    dst_offset: region.dst_offset,
                    extent: region.extent,
                })
                .collect();
            device.raw.cmd_resolve_image(
                command,
                source.image.handle,
                vk::ImageLayout::GENERAL,
                destination.image.handle,
                vk::ImageLayout::GENERAL,
                &resolves,
            );
        }
    }
}

/// Checks that `view` takes transfers and that `size` bytes are its whole
/// host data.
fn whole_upload(view: &ImageView, size: u64) -> Result<()> {
    if !view
        .image
        .info
        .usage
        .contains(vk::ImageUsageFlags::TRANSFER_DST)
        || transfer::copy_size(view)? != size
    {
        return Err(Error::Message(
            "image upload usage or byte count mismatch".into(),
        ));
    }
    Ok(())
}
