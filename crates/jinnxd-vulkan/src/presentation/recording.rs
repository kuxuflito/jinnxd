use super::effects::EffectOutput;
use super::*;

pub(super) trait FrameTarget {
    fn image_creation<'a>(
        &'a mut self,
        temporary: impl FnOnce() -> Result<crate::graphics::ImageCreation<'a>>,
    ) -> Result<crate::graphics::ImageCreation<'a>> {
        temporary()
    }
    fn ready(&mut self) -> Result<bool>;
    fn effect_capture(&mut self, queue: &mut Queue) -> Result<()>;
    fn record_effect(&mut self, queue: &mut Queue, output: EffectOutput<'_>) -> Result<()>;
}

pub(super) struct FrameRecording<'a, 'overlay, M> {
    pub(super) device: &'a Arc<Device>,
    pub(super) compositor: &'a mut Compositor,
    pub(super) staging: &'a Arc<crate::graphics::MemoryAllocationDomain>,
    pub(super) command: vk::CommandBuffer,
    pub(super) slot: &'a mut Slot,
    pub(super) image: &'a mut SwapImage,
    pub(super) image_index: usize,
    pub(super) tracking: &'a mut PresentTracking,
    pub(super) selection: &'a Selection,
    pub(super) slot_index: usize,
    pub(super) generation: u64,
    pub(super) capture: bool,
    pub(super) nonblocking: bool,
    pub(super) overlay: Option<&'overlay mut dyn Overlay>,
    pub(super) main: &'a mut M,
}
impl<M: crate::gal::PresentationCommands> FrameTarget for FrameRecording<'_, '_, M> {
    fn image_creation<'a>(
        &'a mut self,
        temporary: impl FnOnce() -> Result<crate::graphics::ImageCreation<'a>>,
    ) -> Result<crate::graphics::ImageCreation<'a>> {
        self.main.image_creation(temporary)
    }
    fn ready(&mut self) -> Result<bool> {
        self.tracking
            .image_ready(self.slot_index, self.image_index, self.nonblocking)
    }
    fn effect_capture(&mut self, queue: &mut Queue) -> Result<()> {
        self.main.effect_capture(queue)
    }
    fn record_effect(&mut self, queue: &mut Queue, output: EffectOutput<'_>) -> Result<()> {
        self.record(queue, output.frame())
    }
}
impl<M: crate::gal::PresentationCommands> FrameRecording<'_, '_, M> {
    pub(super) fn record_frame(&mut self, queue: &mut Queue, frame: &Frame) -> Result<()> {
        self.record(queue, frame)
    }
    fn record(&mut self, queue: &mut Queue, frame: &Frame) -> Result<()> {
        let command = self.command;
        let device = &self.device.raw;
        let extent = self.selection.extent;
        if self.capture {
            self.slot.capture = Some(self.staging.allocate_staging(
                u64::from(extent.width) * u64::from(extent.height) * 4,
                vk::BufferUsageFlags::TRANSFER_DST,
            )?);
        }
        self.slot.frame = Some(frame.clone());
        // SAFETY: Slot retirement completes this command buffer's prior submit.
        // The presenter's lease holds every slot of its own pool.
        unsafe {
            device.reset_command_buffer(command, vk::CommandBufferResetFlags::empty())?;
            device.begin_command_buffer(
                command,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
        }
        // SAFETY: The command buffer is recording. The slot
        // retains the source, and acquisition owns the destination image. Its
        // contents are discarded; the submit waits for acquire before color writes.
        unsafe {
            queue
                .recording
                .record_composition_read(self.device, command, &frame.view);
            barrier(
                device,
                command,
                self.image.handle,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags::empty(),
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
            );
        }
        self.slot.overlay = self.compositor.record(
            command,
            self.image.view,
            self.selection.format.format,
            extent,
            self.slot_index,
            self.generation,
            frame,
            self.overlay.take(),
        )?;
        self.finish_recording(command)?;
        self.main.before_submit(queue)
    }
    fn finish_recording(&mut self, command: vk::CommandBuffer) -> Result<()> {
        let device = &self.device.raw;
        let extent = self.selection.extent;
        // SAFETY: Composition has ended rendering on this acquired image. Capture
        // requires TRANSFER_SRC and owns extent.width * extent.height * 4 bytes.
        // The barriers order color writes, optional transfer reads and presentation.
        // Source and destination owners survive the submission fence. Recording
        // these commands does not publish an enqueued image layout.
        unsafe {
            if self.slot.capture.is_some() {
                barrier(
                    device,
                    command,
                    self.image.handle,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                );
            }
            if let Some(buffer) = &self.slot.capture {
                device.cmd_copy_image_to_buffer(
                    command,
                    self.image.handle,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    buffer.staging_buffer().handle,
                    &[vk::BufferImageCopy::default()
                        .image_subresource(color_layers())
                        .image_extent(vk::Extent3D {
                            width: extent.width,
                            height: extent.height,
                            depth: 1,
                        })],
                );
            }
            let (present_layout, present_stage, present_access) = if self.slot.capture.is_some() {
                (
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_READ,
                )
            } else {
                (
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                )
            };
            barrier(
                device,
                command,
                self.image.handle,
                present_layout,
                vk::ImageLayout::PRESENT_SRC_KHR,
                present_stage,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                present_access,
                vk::AccessFlags::empty(),
            );
            // Orders the reads of a host driver's image, which returns to the game once this
            // is submitted, before the driver's next writes: its parts start without a
            // dependency on work outside the driver. Writes to the renderer's own images
            // already wait for this read through the image history.
            device.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::FRAGMENT_SHADER | vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[],
            );
            device.end_command_buffer(command)?;
        }
        Ok(())
    }
    pub(super) fn submit(&mut self, queue: &mut Queue) -> Result<()> {
        self.slot
            .submit(queue, self.command, &self.image.finished)?;
        Ok(())
    }
}
