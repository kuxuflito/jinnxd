//! Copies, clears and conversions on the driver's images through the renderer's shared
//! operations: the copy selection (`graphics::copy_to`), the image helpers and the ASTC batch
//! record `RenderCommand`s, which the recorder thread records here into the part's main or
//! upload command buffer. Transfers are recorded by `graphics::transfer_record`, as the
//! renderer records them. Each command follows a full barrier and uses the general layout, in
//! which the driver keeps every image; the helpers' draws bind their own program, state and
//! descriptors, and the driver's next draw binds its own again.
use super::{
    DriverBinding, DriverDescriptor, DriverRange, Recorder, StagedBytes, TransferBytes,
    draw::{HELPER_BUFFERS, HELPER_SAMPLERS, HELPER_VIEWS},
    images::TransferTarget,
};
use crate::{
    Error, Result,
    gal::DepthStencilValues,
    graphics::{
        self, BufferMemoryClass, BufferRange, ConditionPredicate, CopyToRegions, HelperBinding,
        HelperCommands, HelperSubmissions, ImageHelperKind, ImageView, NativeCopyCommands,
        RenderAccess, RenderCommand, RenderPass, ShaderBlit,
        transfer::{self, BlitImage},
        transfer_record::{self, CallerBarriers},
    },
};
use ash::vk;
use std::sync::Arc;

/// The view of layer `layer` of bound target `target`: the clear helpers render one layer.
fn target_layer(target: &Arc<ImageView>, layer: u32) -> Result<Arc<ImageView>> {
    if target.range.layer_count == 1 {
        return Ok(target.clone());
    }
    graphics::single_layer_view(target, 0, layer, target.range.aspect_mask)
}

impl Recorder {
    /// Copies `regions` of `source` into `destination`, scaled and converted as their formats
    /// and sample counts need, in command order.
    pub(super) fn copy_scaled(
        &mut self,
        source: Arc<ImageView>,
        destination: Arc<ImageView>,
        regions: CopyToRegions,
    ) -> Result<()> {
        let helpers = self.helpers.clone();
        self.with_transfers(TransferTarget::Main, |recorder| {
            // A shader interpolates over the original destination, then the framebuffer clips it.
            // Clamping the native blit's endpoints independently would change the sample step.
            let clipped = |view: &ImageView, corners: [[i32; 2]; 2]| {
                let size = view.extent();
                corners
                    .iter()
                    .any(|p| (0..2).any(|i| p[i] < 0 || p[i] as u32 > size[i]))
            };
            if clipped(&source, regions.source) || clipped(&destination, regions.destination) {
                return ShaderBlit::new(source, destination, regions)
                    .record(recorder, |kind| helpers.native(kind));
            }
            graphics::copy_to(recorder, source, destination, regions, |kind| {
                helpers.native(kind)
            })
        })
    }
    /// Records the FSR evaluation of `images` with `parameters` in command order.
    pub(super) fn evaluate_fsr3(
        &mut self,
        images: graphics::Fsr3Images,
        parameters: &graphics::Fsr3Parameters,
    ) -> Result<()> {
        let mut upscaler = match self.fsr3.take() {
            Some(upscaler) => upscaler,
            None => graphics::Fsr3Upscaler::new(self.device.clone())?,
        };
        let recorded = self.with_transfers(TransferTarget::Main, |recorder| {
            upscaler.record(recorder, &images, parameters)
        });
        self.fsr3 = Some(upscaler);
        recorded
    }
    /// Drops the FSR history of every evaluation index of `network_instance`.
    pub(super) fn drop_fsr3_network(&mut self, network_instance: u32) {
        if let Some(upscaler) = &mut self.fsr3 {
            upscaler.drop_network(network_instance);
        }
    }
    /// Starts the FSR history of every evaluation index of `network_instance` afresh.
    pub(super) fn reset_fsr3_network(&mut self, network_instance: u32) {
        if let Some(upscaler) = &mut self.fsr3 {
            upscaler.reset_network(network_instance);
        }
    }
    /// Copies `extent` texels of `source` at the first offset into `destination` at the second,
    /// one level of each, in command order.
    pub(super) fn copy_region(
        &mut self,
        source: Arc<ImageView>,
        destination: Arc<ImageView>,
        (source_offset, destination_offset): ([u32; 3], [u32; 3]),
        extent: [u32; 3],
    ) -> Result<()> {
        self.with_transfers(TransferTarget::Main, |recorder| {
            recorder.record_transfer(RenderCommand::CopyImageRegion {
                source,
                destination,
                source_offset,
                destination_offset,
                extent,
            })
        })
    }
    /// Copies `regions` of `source`'s image into `destination`'s, which have one format and
    /// sample count, in command order.
    pub(super) fn copy_levels(
        &mut self,
        source: Arc<ImageView>,
        destination: Arc<ImageView>,
        regions: &[vk::ImageCopy],
    ) -> Result<()> {
        self.with_transfers(TransferTarget::Main, |recorder| {
            let command = recorder.transfer_command_before(super::images::Followers::Any)?;
            recorder.rates.image_written(&destination.image);
            let copies = transfer::ImageCopies {
                direct: regions.to_vec(),
                staged: transfer::StagedCopies::default(),
            };
            recorder.record_image_copies(command, &source, &destination, &copies)
        })
    }
    /// Clears the components `mask` of every layer of color target `slot` to `color` within the
    /// first scissor, under the render condition. A slot without a target clears nothing.
    pub(super) fn clear_target_color_masked(
        &mut self,
        slot: u32,
        color: vk::ClearColorValue,
        mask: vk::ColorComponentFlags,
    ) -> Result<()> {
        let Some(Some(target)) = self.targets.colors.get(slot as usize).cloned() else {
            return Ok(());
        };
        let Some(scissor) = self.masked_clear_rect() else {
            return Ok(());
        };
        self.under_render_condition(|recorder| {
            for layer in 0..target.range.layer_count {
                let view = target_layer(&target, layer)?;
                recorder.clear_color_masked(view, color, mask, scissor)?;
            }
            Ok(())
        })
    }
    /// Clears the components `mask` of `view` to `color` within `scissor`, in command order.
    pub(super) fn clear_color_masked(
        &mut self,
        view: Arc<ImageView>,
        color: vk::ClearColorValue,
        mask: vk::ColorComponentFlags,
        scissor: vk::Rect2D,
    ) -> Result<()> {
        let helpers = self.helpers.clone();
        let helper = helpers.native(ImageHelperKind::color_clear(&view))?;
        self.with_transfers(TransferTarget::Main, |recorder| {
            helper.clear_color(recorder, view, color, mask, scissor)
        })
    }
    /// Clears the depth and the stencil bits of `values` in every layer of the depth target
    /// within the first scissor, under the render condition.
    pub(super) fn clear_target_depth_stencil_masked(
        &mut self,
        values: DepthStencilValues,
    ) -> Result<()> {
        let Some(target) = self.targets.depth.clone() else {
            return Ok(());
        };
        let Some(scissor) = self.masked_clear_rect() else {
            return Ok(());
        };
        let helpers = self.helpers.clone();
        let helper = helpers.native(ImageHelperKind::ClearDepthStencil)?;
        self.under_render_condition(|recorder| {
            for layer in 0..target.range.layer_count {
                let view = target_layer(&target, layer)?;
                recorder.with_transfers(TransferTarget::Main, |recorder| {
                    helper.clear_depth_stencil(recorder, view, values, scissor)
                })?;
            }
            Ok(())
        })
    }
    /// Runs `record`, a helper pass of a bound-target clear in the main command buffer, inside
    /// a conditional scope on the predicate a draw at this point would read, when the GPU
    /// decides the render condition. The driver gates only draws and bound-target clears on the
    /// render condition, so texture clears, copies and downsamples record without this scope.
    fn under_render_condition(
        &mut self,
        record: impl FnOnce(&mut Self) -> Result<()>,
    ) -> Result<()> {
        let Some(predicate) = self
            .reports
            .as_ref()
            .and_then(super::reports::Reports::predicate)
        else {
            return record(self);
        };
        self.end_rendering_without_buffer_writes()?;
        let command = self.command()?;
        // SAFETY: Only devices with conditional rendering make predicates. Rendering has ended,
        // which closes the instance's scope, and the helper pass begins and ends its own
        // rendering instance inside this scope, which ends outside rendering below in the same
        // open part. The predicate's word is ordered as for a draw here: its copy or sum and
        // barrier record when the condition begins or its instance ends.
        unsafe { predicate.begin_scope(&self.device, command) };
        let result = record(self);
        // SAFETY: The scope above is open on `command` and recording is outside rendering.
        unsafe { ConditionPredicate::end_scope(&self.device, command) };
        result
    }
    /// The rectangle a masked clear of the bound targets covers; none when the render
    /// condition skips it or the rectangle is empty.
    fn masked_clear_rect(&self) -> Option<vk::Rect2D> {
        if self
            .reports
            .as_ref()
            .is_some_and(super::reports::Reports::skips)
        {
            return None;
        }
        self.clear_rect().map(|rect| rect.rect)
    }
    /// Copies between `buffer` and the region of `view` at `offset` of `extent` texels, with
    /// the buffer's row length and image height in texels (zero for tight packing), in command
    /// order: into the image when `into_image`, out of it otherwise.
    pub(super) fn copy_buffer_image(
        &mut self,
        buffer: TransferBytes,
        view: Arc<ImageView>,
        (offset, extent): ([u32; 3], [u32; 3]),
        (row_length, image_height): (u32, u32),
        direction: BufferImageDirection,
    ) -> Result<()> {
        match direction {
            BufferImageDirection::IntoImage => {
                self.texture_work_point()?;
                let range = self.source_range(&buffer);
                let command = RenderCommand::CopyBufferToImage {
                    source: range,
                    destination: view.clone(),
                    destination_offset: offset,
                    extent,
                    row_length,
                    image_height,
                };
                self.with_transfers(TransferTarget::Main, |recorder| {
                    recorder.record_upload(buffer.buffer_range(), view, &command)
                })?;
                self.keep_source(buffer);
                Ok(())
            }
            BufferImageDirection::OutOfImage => {
                let range = self.native_range(&buffer.written()?);
                let command = RenderCommand::CopyImageToBuffer {
                    source: view,
                    destination: range,
                    source_offset: offset,
                    extent,
                    row_length,
                    image_height,
                };
                self.with_transfers(TransferTarget::Main, |recorder| {
                    recorder.record_transfer(command)
                })
            }
        }
    }
    /// Copies `texels`, which do not overlap, from `source` into `view` in command order.
    pub(super) fn load_packed_texels(
        &mut self,
        source: StagedBytes,
        view: Arc<ImageView>,
        texels: &[PackedTexels],
    ) -> Result<()> {
        self.texture_work_point()?;
        let staged = TransferBytes::from(source);
        let source = self.source_range(&staged);
        let copies = texels
            .iter()
            .map(|texels| {
                let range = graphics::BufferRange {
                    buffer: source.buffer.clone(),
                    offset: source.offset + texels.start,
                    size: source.size - texels.start,
                };
                transfer::buffer_to_image(&range, &view, texels.offset, texels.extent, 0, 0)
            })
            .collect::<Result<Vec<_>>>()?;
        self.with_transfers(TransferTarget::Main, |recorder| {
            let command = recorder.begin_upload(None, view.clone())?;
            // SAFETY: Outside rendering, between barriers; the copies were checked against the
            // view and the buffer, which the part keeps.
            unsafe {
                transfer_record::buffer_into_image(
                    &recorder.device,
                    command,
                    &mut CallerBarriers,
                    &source.buffer,
                    &view.image,
                    view.range,
                    &copies,
                );
            }
            recorder.rates.image_written(&view.image);
            recorder.keep_views([&view]);
            recorder.keep_source(staged);
            Ok(())
        })
    }
    /// Records `command` into the transfer target after a barrier from every command before it;
    /// an upload of driver bytes joins the run of transfers instead (`record_upload`).
    pub(super) fn record_transfer(&mut self, command: RenderCommand) -> Result<()> {
        if let RenderCommand::UploadImageRegion { view, .. } = &command {
            return self.record_upload(None, view.clone(), &command);
        }
        let followers = if command.is_buffer_transfer() {
            super::images::Followers::Transfers
        } else {
            super::images::Followers::Any
        };
        let buffer = self.transfer_command_before(followers)?;
        self.record_native(buffer, &command)
    }
    /// Records `upload`, a copy into `destination` from `source` or, when none, from staging,
    /// into the transfer target after the barrier `begin_upload` orders.
    fn record_upload(
        &mut self,
        source: Option<&DriverRange>,
        destination: Arc<ImageView>,
        upload: &RenderCommand,
    ) -> Result<()> {
        let command = self.begin_upload(source, destination)?;
        self.record_native(command, upload)
    }
    /// Records `render` into `command`, outside rendering, with the images in the general
    /// layout; the part keeps what it uses.
    pub(super) fn record_native(
        &mut self,
        command: vk::CommandBuffer,
        render: &RenderCommand,
    ) -> Result<()> {
        self.note_image_writes(render);
        if render.is_buffer_transfer() {
            return self.record_buffer_transfer(command, render);
        }
        let device = self.device.clone();
        match render {
            RenderCommand::Dispatch(dispatch) => return self.record_dispatch(command, dispatch),
            RenderCommand::HelperRender { pass, .. } => {
                return self.record_helper_pass(command, pass);
            }
            RenderCommand::CopyImage {
                source,
                destination,
            } => {
                let copies = transfer_record::image_copies(&device, source, destination)?;
                self.record_image_copies(command, source, destination, &copies)?;
            }
            RenderCommand::ResolveDepthStencil {
                source,
                destination,
            } => {
                graphics::record_depth_stencil_resolve(&device, command, source, destination)?;
                self.keep_views([source, destination]);
            }
            RenderCommand::CopyImageRegion {
                source,
                destination,
                source_offset,
                destination_offset,
                extent,
            } => {
                let copies = transfer::image_region_copies(
                    source,
                    destination,
                    *source_offset,
                    *destination_offset,
                    *extent,
                )?;
                self.record_image_copies(command, source, destination, &copies)?;
            }
            RenderCommand::BlitImage {
                source,
                destination,
                source_region,
                destination_region,
                linear,
            } => {
                // SAFETY: Outside rendering, between full barriers; the part keeps both views.
                unsafe {
                    transfer_record::blit(
                        &device,
                        command,
                        &mut CallerBarriers,
                        (
                            &BlitImage::ordinary(source)?,
                            &BlitImage::ordinary(destination)?,
                        ),
                        (*source_region, *destination_region),
                        *linear,
                    )?;
                }
                self.keep_views([source, destination]);
            }
            RenderCommand::ClearColor { view, color } => {
                // SAFETY: Outside rendering, between full barriers; the part keeps the view.
                unsafe { transfer_record::clear_color(&device, command, view, color)? };
                self.keep_views([view]);
            }
            _ => {
                return Err(Error::Unsupported(
                    "a renderer command the host driver does not record",
                ));
            }
        }
        Ok(())
    }
    /// Tells the shading rates which image `render` writes.
    fn note_image_writes(&mut self, render: &RenderCommand) {
        let written = match render {
            RenderCommand::UploadImage { view, .. }
            | RenderCommand::UploadImageFromBuffer { view, .. }
            | RenderCommand::UploadImageRegion { view, .. }
            | RenderCommand::ClearColor { view, .. } => view,
            RenderCommand::CopyImage { destination, .. }
            | RenderCommand::ResolveDepthStencil { destination, .. }
            | RenderCommand::CopyImageRegion { destination, .. }
            | RenderCommand::CopyBufferToImage { destination, .. }
            | RenderCommand::BlitImage { destination, .. } => destination,
            RenderCommand::CopyImageToBuffer { .. }
            | RenderCommand::CopyBuffer { .. }
            | RenderCommand::CopyBufferRecords { .. }
            | RenderCommand::ClearBuffer { .. }
            | RenderCommand::LoadFeedbackPositions { .. }
            | RenderCommand::GuestBarrier(_)
            | RenderCommand::ComputeBarrier
            | RenderCommand::RetainBuffer(_) => return,
            // A helper pass or dispatch may write any image its bindings name.
            RenderCommand::HelperRender { .. } | RenderCommand::Dispatch(_) => {
                self.rates.source_may_change();
                return;
            }
        };
        self.rates.image_written(&written.image);
    }
    /// Records `render`, a transfer that reads or writes a buffer, into `command` as
    /// `record_native` does.
    fn record_buffer_transfer(
        &mut self,
        command: vk::CommandBuffer,
        render: &RenderCommand,
    ) -> Result<()> {
        let device = self.device.clone();
        match render {
            RenderCommand::UploadImageRegion {
                view,
                bytes,
                offset,
                extent,
                row_length,
            } => {
                let mut region = transfer::upload_image_region(
                    view,
                    bytes.len() as u64,
                    *offset,
                    *extent,
                    *row_length,
                )?;
                let staged = self.stage(bytes)?;
                region.buffer_offset += staged.offset;
                // SAFETY: Outside rendering, between barriers; the region was checked against
                // the view, and the part keeps the staging and the view.
                unsafe {
                    transfer_record::buffer_into_image(
                        &device,
                        command,
                        &mut CallerBarriers,
                        &staged.buffer,
                        &view.image,
                        view.range,
                        &[region],
                    );
                }
                self.keep_views([view]);
            }
            RenderCommand::CopyImageToBuffer {
                source,
                destination,
                source_offset,
                extent,
                row_length,
                image_height,
            } => {
                // SAFETY: Outside rendering, between barriers; the part keeps the view and
                // the buffer.
                unsafe {
                    transfer_record::image_into_buffer(
                        &device,
                        command,
                        &mut CallerBarriers,
                        source,
                        destination,
                        (*source_offset, *extent),
                        (*row_length, *image_height),
                    )?;
                }
                self.keep_views([source]);
                self.keep_buffer(&destination.buffer);
            }
            RenderCommand::CopyBufferToImage {
                source,
                destination,
                destination_offset,
                extent,
                row_length,
                image_height,
            } => {
                // SAFETY: As above.
                unsafe {
                    transfer_record::buffer_to_image(
                        &device,
                        command,
                        source,
                        destination,
                        (*destination_offset, *extent),
                        (*row_length, *image_height),
                    )?;
                }
                self.keep_views([destination]);
                self.keep_buffer(&source.buffer);
            }
            RenderCommand::CopyBuffer {
                source,
                destination,
            } => {
                // SAFETY: Outside rendering, between barriers; the part keeps both buffers.
                unsafe { transfer_record::copy_buffer(&device, command, source, destination)? };
                self.keep_buffer(&source.buffer);
                self.keep_buffer(&destination.buffer);
            }
            RenderCommand::ClearBuffer { range, value } => {
                // SAFETY: As above; the part keeps the buffer.
                unsafe { transfer_record::clear_buffer(&device, command, range, *value)? };
                self.keep_buffer(&range.buffer);
            }
            _ => unreachable!("record_native passes only buffer transfers here"),
        }
        Ok(())
    }
    /// Records `copies` from `source` into `destination`, through staging for the regions a
    /// direct copy cannot take.
    fn record_image_copies(
        &mut self,
        command: vk::CommandBuffer,
        source: &Arc<ImageView>,
        destination: &Arc<ImageView>,
        copies: &transfer::ImageCopies,
    ) -> Result<()> {
        let staging = match copies.staged.bytes {
            0 => None,
            bytes => {
                let buffer = self
                    .domain
                    .allocate(bytes, BufferMemoryClass::DeviceLocal)?;
                self.keep_buffer(&buffer);
                Some(BufferRange::new(buffer, 0, bytes)?)
            }
        };
        // SAFETY: The regions were planned for these images, in the general layout; the staging
        // buffer is this copy's alone, and the part keeps it and the views.
        unsafe {
            transfer_record::copy_images(
                &self.device,
                command,
                &mut CallerBarriers,
                source,
                destination,
                copies,
                staging.as_ref(),
            );
        }
        self.keep_views([source, destination]);
        Ok(())
    }
    fn keep_views<'a>(&mut self, views: impl IntoIterator<Item = &'a Arc<ImageView>>) {
        let kept = &mut self.kept().views;
        kept.extend(views.into_iter().cloned());
    }
    pub(super) fn keep_buffer(&mut self, buffer: &Arc<graphics::NativeBuffer>) {
        self.kept().buffers.push(buffer.clone());
    }

    /// Records one of the renderer's helper dispatches, outside rendering.
    pub(super) fn record_dispatch(
        &mut self,
        command: vk::CommandBuffer,
        dispatch: &graphics::Dispatch,
    ) -> Result<()> {
        let bindings = dispatch
            .descriptors
            .iter()
            .map(|(set, binding, elements)| (set, binding, HelperBinding::of(elements)));
        self.record_bound_dispatch(command, &dispatch.program, bindings, &dispatch.command)
    }
    /// Records a dispatch of `program` with `bindings` into `command`, outside rendering.
    fn record_bound_dispatch<'a>(
        &mut self,
        command: vk::CommandBuffer,
        program: &Arc<graphics::ShaderProgram>,
        bindings: impl Iterator<Item = (u32, u32, Option<HelperBinding<'a>>)>,
        dispatch: &graphics::DispatchCommand<BufferRange>,
    ) -> Result<()> {
        // SAFETY: Outside rendering; the program is kept with the part below.
        unsafe { program.bind(command) };
        self.emitted.reset();
        self.bind_helper_descriptors(command, program, bindings, vk::PipelineBindPoint::COMPUTE)?;
        // SAFETY: As above.
        unsafe {
            match dispatch {
                graphics::DispatchCommand::Direct { groups } => self
                    .device
                    .raw
                    .cmd_dispatch(command, groups[0], groups[1], groups[2]),
                graphics::DispatchCommand::Indirect { commands } => {
                    self.device.raw.cmd_dispatch_indirect(
                        command,
                        commands.buffer.inner.handle,
                        commands.offset,
                    );
                    self.keep_buffer(&commands.buffer);
                }
            }
            self.device.unbind_compute_shader(command);
        }
        self.keep_program(program);
        Ok(())
    }
    /// Records a dispatch of a helper's `program` with `bindings` of set 0 into the transfer
    /// target, after a full barrier.
    pub(super) fn helper_dispatch(
        &mut self,
        program: &Arc<graphics::ShaderProgram>,
        bindings: &[(u32, HelperBinding<'_>)],
        groups: [u32; 3],
    ) -> Result<()> {
        let command = self.transfer_command_before(super::images::Followers::Any)?;
        // A dispatch may write any image its bindings name.
        self.rates.source_may_change();
        let bindings = bindings
            .iter()
            .map(|&(binding, value)| (0, binding, Some(value)));
        let dispatch = graphics::DispatchCommand::Direct { groups };
        self.record_bound_dispatch(command, program, bindings, &dispatch)
    }
    /// Records a helper's render pass into `command`, outside the driver's rendering: its own
    /// attachments, program, state and descriptors. The driver's next draw begins its own
    /// rendering and binds its own program, sets and vertex input again.
    fn record_helper_pass(&mut self, command: vk::CommandBuffer, pass: &RenderPass) -> Result<()> {
        let mut colors = [vk::RenderingAttachmentInfo::default(); super::draw::MAX_TARGETS];
        for attachment in &pass.colors {
            let slot = attachment.slot as usize;
            if slot >= colors.len() {
                return Err(Error::Unsupported(
                    "a helper attachment past eight color slots",
                ));
            }
            colors[slot] = rendering_attachment(
                &attachment.view,
                attachment.clear.map(|color| vk::ClearValue { color }),
            );
        }
        let depth = pass.depth_stencil.as_ref().map(|depth| {
            let clear = (depth.clear_depth.is_some() || depth.clear_stencil.is_some()).then(|| {
                vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue {
                        depth: depth.clear_depth.unwrap_or(0.0),
                        stencil: depth.clear_stencil.unwrap_or(0),
                    },
                }
            });
            rendering_attachment(&depth.view, clear)
        });
        let aspects = pass
            .depth_stencil
            .as_ref()
            .map_or(vk::ImageAspectFlags::empty(), |depth| {
                depth.view.range.aspect_mask
            });
        let mut info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D::default(),
                extent: vk::Extent2D {
                    width: pass.extent[0],
                    height: pass.extent[1],
                },
            })
            .layer_count(pass.layers)
            .color_attachments(&colors[..pass.color_slots]);
        if let Some(depth) = &depth {
            if aspects.contains(vk::ImageAspectFlags::DEPTH) {
                info = info.depth_attachment(depth);
            }
            if aspects.contains(vk::ImageAspectFlags::STENCIL) {
                info = info.stencil_attachment(depth);
            }
        }
        let samples = pass
            .colors
            .first()
            .map(|color| &color.view)
            .or(pass.depth_stencil.as_ref().map(|depth| &depth.view))
            .map_or(vk::SampleCountFlags::TYPE_1, |view| view.image.info.samples);
        // SAFETY: Outside rendering; the part keeps the attachments.
        unsafe { self.device.raw.cmd_begin_rendering(command, &info) };
        let recorded = self.record_helper_draws(command, pass, samples);
        // SAFETY: The helper's rendering instance is open in `command`.
        unsafe { self.device.raw.cmd_end_rendering(command) };
        self.keep_views(pass.colors.iter().map(|color| &color.view));
        if let Some(depth) = &pass.depth_stencil {
            self.keep_views([&depth.view]);
        }
        self.bound = super::draw::Bound::default();
        self.vertices.input_overwritten();
        recorded
    }
    fn record_helper_draws(
        &mut self,
        command: vk::CommandBuffer,
        pass: &RenderPass,
        samples: vk::SampleCountFlags,
    ) -> Result<()> {
        for draw in &pass.draws {
            let graphics::DrawCommand::Direct {
                vertices,
                instances,
                first_vertex,
                first_instance,
            } = draw.command
            else {
                return Err(Error::Unsupported("a helper draw other than a direct one"));
            };
            if !draw.vertex_buffers.is_empty() || !draw.push_constants.is_empty() {
                return Err(Error::Unsupported(
                    "a helper draw with vertex buffers or push constants",
                ));
            }
            let program = &draw.program;
            // SAFETY: The helper's rendering instance is open in `command`; the program is kept
            // with the part.
            unsafe {
                self.emitted.bind_program(command, program);
                let state = draw.state.borrow().adjusted(
                    &self.device,
                    graphics::DrawState {
                        topology: draw.state.topology,
                        colors: pass.color_slots,
                        depth: pass.depth_stencil.is_some(),
                    },
                );
                state.emit(
                    &self.device,
                    command,
                    graphics::EffectiveState {
                        samples,
                        tessellation: false,
                        logic_op: false,
                        feedback_aspects: vk::ImageAspectFlags::empty(),
                        fragment_rate: crate::device::FragmentRate::Attachment,
                    },
                    &mut self.emitted,
                )?;
                self.emitted.emit_vertex_input(
                    &self.device,
                    command,
                    program,
                    graphics::VertexBindingsRef::Descriptions(&[]),
                    &[],
                );
            }
            let bindings = draw
                .descriptors
                .iter()
                .map(|(set, binding, elements)| (set, binding, HelperBinding::of(elements)));
            self.bind_helper_descriptors(
                command,
                program,
                bindings,
                vk::PipelineBindPoint::GRAPHICS,
            )?;
            // SAFETY: As above.
            unsafe {
                self.device.raw.cmd_draw(
                    command,
                    vertices,
                    instances,
                    first_vertex,
                    first_instance,
                );
            }
            self.keep_program(program);
        }
        Ok(())
    }
    /// Binds a helper's descriptors: its buffers, views and samplers take the recorder thread's
    /// helper slots of the driver's tables for this part.
    fn bind_helper_descriptors<'a>(
        &mut self,
        command: vk::CommandBuffer,
        program: &Arc<graphics::ShaderProgram>,
        bindings: impl Iterator<Item = (u32, u32, Option<HelperBinding<'a>>)>,
        point: vk::PipelineBindPoint,
    ) -> Result<()> {
        let mut descriptors = std::mem::take(&mut self.scratch.descriptors);
        descriptors.clear();
        let mapped = self.helper_descriptors(bindings, &mut descriptors);
        let result = mapped
            .and_then(|()| self.bind_descriptors_at(command, program, &descriptors, &[], point));
        self.scratch.descriptors = descriptors;
        result
    }
    /// Places each of `bindings` in a helper slot of its kind and appends its descriptor;
    /// a binding of a kind no helper binds is an error.
    fn helper_descriptors<'a>(
        &mut self,
        bindings: impl Iterator<Item = (u32, u32, Option<HelperBinding<'a>>)>,
        descriptors: &mut Vec<DriverDescriptor>,
    ) -> Result<()> {
        let mut slots = HelperSlots::default();
        for (set, binding, value) in bindings {
            let value = match value {
                Some(HelperBinding::Buffer(range)) => DriverBinding::Buffer(DriverRange {
                    buffer: self.helper_buffer(slots.take(SlotKind::Buffer)?, &range.buffer),
                    offset: range.offset,
                    size: range.size,
                }),
                Some(HelperBinding::Image { view, sampler }) => DriverBinding::Image {
                    view: self.helper_view(slots.take(SlotKind::View)?, view),
                    sampler: match sampler {
                        Some(sampler) => {
                            Some(self.helper_sampler(slots.take(SlotKind::Sampler)?, sampler))
                        }
                        None => None,
                    },
                },
                Some(HelperBinding::Sampler(sampler)) => DriverBinding::Sampler(
                    self.helper_sampler(slots.take(SlotKind::Sampler)?, sampler),
                ),
                None => {
                    return Err(Error::Unsupported(
                        "a helper binding the host driver does not bind",
                    ));
                }
            };
            descriptors.push(DriverDescriptor {
                set,
                binding,
                value,
            });
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum SlotKind {
    Buffer,
    View,
    Sampler,
}
/// The helper slots one helper command's bindings took, by kind.
#[derive(Default)]
struct HelperSlots([u32; 3]);
impl HelperSlots {
    /// The next free helper slot of `kind`.
    fn take(&mut self, kind: SlotKind) -> Result<u32> {
        let limit = match kind {
            SlotKind::Buffer => HELPER_BUFFERS,
            SlotKind::View => HELPER_VIEWS,
            SlotKind::Sampler => HELPER_SAMPLERS,
        };
        let taken = &mut self.0[kind as usize];
        if *taken == limit {
            return Err(Error::Unsupported(
                "a helper with more bindings than helper slots",
            ));
        }
        *taken += 1;
        Ok(*taken - 1)
    }
}

/// The attachment of `view` in the general layout, loaded or cleared to `clear`, and stored.
fn rendering_attachment(
    view: &ImageView,
    clear: Option<vk::ClearValue>,
) -> vk::RenderingAttachmentInfo<'static> {
    let info = vk::RenderingAttachmentInfo::default()
        .image_view(view.handle)
        .image_layout(vk::ImageLayout::GENERAL)
        .store_op(vk::AttachmentStoreOp::STORE);
    match clear {
        Some(value) => info.load_op(vk::AttachmentLoadOp::CLEAR).clear_value(value),
        None => info.load_op(vk::AttachmentLoadOp::LOAD),
    }
}

/// Texels that lie tightly packed in a buffer, and the texels of an image view they load.
#[derive(Clone, Copy)]
pub struct PackedTexels {
    /// Their first byte, from the start of the buffer range.
    pub start: u64,
    pub offset: [u32; 3],
    pub extent: [u32; 3],
}

/// Which way a buffer-image copy goes.
#[derive(Clone, Copy)]
pub enum BufferImageDirection {
    IntoImage,
    OutOfImage,
}

/// The helpers record through the recorder thread: each command into the transfer target.
impl HelperCommands for Recorder {
    fn device(&self) -> &Arc<crate::Device> {
        &self.device
    }
    fn record(&mut self, command: RenderCommand) -> Result<()> {
        self.record_transfer(command)
    }
    fn finish_helper(&mut self) {}
    fn parameters(&mut self, words: &[u32]) -> Result<BufferRange> {
        self.stage_words(words)
    }
    fn render_access(&mut self) -> Option<&mut RenderAccess> {
        None
    }
}
/// The recorder thread submits nothing itself: its full barriers order a helper's commands
/// against the commands before and after it.
impl HelperSubmissions for Recorder {
    fn flush(&mut self) -> Result<()> {
        Ok(())
    }
    fn with_helper(
        &mut self,
        record: impl FnOnce(&mut dyn HelperCommands) -> Result<()>,
    ) -> Result<()> {
        record(self)
    }
}
/// Driver images own dedicated allocations, which take no aliases: the copy records as the
/// shader blit the other devices select.
impl NativeCopyCommands for Recorder {
    fn aliased_blit(
        &mut self,
        source: Arc<ImageView>,
        destination: Arc<ImageView>,
        regions: CopyToRegions,
    ) -> Result<()> {
        let helpers = self.helpers.clone();
        ShaderBlit::new(source, destination, regions).record(self, |kind| helpers.native(kind))
    }
}
impl graphics::Fsr3Commands for Recorder {
    fn image_domain(&self) -> &Arc<graphics::MemoryAllocationDomain> {
        &self.images
    }
    fn initialize_image(&mut self, image: Arc<graphics::NativeImage>) -> Result<()> {
        Recorder::initialize_image(self, image)
    }
    fn copy_scaled(
        &mut self,
        source: Arc<ImageView>,
        destination: Arc<ImageView>,
        regions: CopyToRegions,
    ) -> Result<()> {
        Recorder::copy_scaled(self, source, destination, regions)
    }
    fn dispatch(
        &mut self,
        program: &Arc<graphics::ShaderProgram>,
        bindings: &[(u32, HelperBinding<'_>)],
        groups: [u32; 3],
    ) -> Result<()> {
        self.helper_dispatch(program, bindings, groups)
    }
}
