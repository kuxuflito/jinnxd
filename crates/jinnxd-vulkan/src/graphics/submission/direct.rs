use super::super::{buffer_uses::Access, draw::RenderPassRef};
use super::*;

impl RenderRecorder {
    /// Identical targets keep rendering unless its feedback or depth/stencil
    /// history requires the target binding's native boundary.
    pub(crate) fn bind_render_targets(&mut self, changed: bool) {
        if changed || self.scope.target_boundary_needed() {
            self.end_rendering();
        } else {
            // SAFETY: Target bindings execute on the renderer pipeline's owner.
            self.scope
                .store_target_writes(unsafe { self.render.shader() });
        }
    }
    fn end_rendering(&mut self) {
        let command = self.native.commands.buffers[0];
        // SAFETY: This recorder owns the rendering scope on its native lease.
        // Main queries span scopes and remain open until their own boundary.
        unsafe {
            self.scope.end(&self.device, command, self.render.access());
        }
    }
    /// Replaying the renderer pipeline after a helper or changing the command
    /// buffer dirties retained guest vertex buffers independently of native emitted state.
    pub(crate) fn dirty_guest_vertex_buffers(&mut self) {
        self.render.dirty_guest_vertex_buffers();
    }
    pub(crate) fn dirty_guest_vertex_input(&mut self) {
        self.scope.emitted.dirty_guest_vertex_input();
    }
    /// A guest binding event prepares and records these ranges once; guest
    /// draws subsequently carry only compact native input descriptions.
    pub(crate) fn bind_guest_vertex_buffers(
        &mut self,
        bindings: &[super::super::draw::VertexBufferState],
        staging: &Arc<super::super::MemoryAllocationDomain>,
    ) -> Result<()> {
        let bindings = crate::graphics::VertexBindingsRef::Resolved(bindings);
        self.prepare_vertex_buffers(bindings, staging)?;
        let command = self.native.commands.buffers[0];
        // SAFETY: preparation retains each actual native range on this lease.
        unsafe {
            self.scope
                .emitted
                .emit_vertex_buffers(&self.device, command, bindings)
        }
    }
    pub(super) fn rebind_vertex_buffers(
        &mut self,
        buffer: &NativeBuffer,
        offset: u64,
        size: u64,
    ) -> bool {
        let vertices = self.render.access().map(|access| &mut access.vertices);
        self.scope
            .emitted
            .rebind_buffer(buffer, offset, size, vertices)
    }
    /// The vertex buffers bound over a range a binding writes are selected
    /// again so the next draw recreates any converted copy of the range.
    pub(crate) fn reselect_written_vertex_buffers(
        &mut self,
        buffer: &Arc<NativeBuffer>,
        offset: u64,
        size: u64,
    ) {
        buffer.visit_write_targets(offset, size, &mut |target, start, bytes| {
            self.rebind_vertex_buffers(target, start, bytes);
        });
    }
    /// Records the single draw of `pass` with general renderer pipeline state.
    pub(crate) fn draw(
        &mut self,
        pass: RenderPassRef<'_>,
        staging: &Arc<super::super::MemoryAllocationDomain>,
    ) -> Result<()> {
        self.draw_resolving(pass, staging, None, PassPipeline::Renderer)
    }
    /// The ordinary GAL draw borrows the renderer's retained vertex layout.
    /// Its binding events and native stride selection invalidate that layout.
    pub(crate) fn draw_guest(
        &mut self,
        pass: RenderPassRef<'_>,
        staging: &Arc<super::super::MemoryAllocationDomain>,
        texels: &mut crate::gal::buffer_texture::TexelResolver<'_>,
    ) -> Result<()> {
        self.draw_resolving(pass, staging, Some(texels), PassPipeline::RendererGuest)
    }
    fn draw_resolving(
        &mut self,
        pass: RenderPassRef<'_>,
        staging: &Arc<super::super::MemoryAllocationDomain>,
        texels: Option<&mut crate::gal::buffer_texture::TexelResolver<'_>>,
        pipeline: PassPipeline,
    ) -> Result<()> {
        if pass.draws.len() != 1 {
            return Err(Error::Unsupported("direct draw input cardinality"));
        }
        let draw = pass.draws.at(0);
        let pipeline = match pipeline {
            PassPipeline::RendererGuest if !draw.program.guest_barriers => PassPipeline::Renderer,
            pipeline => pipeline,
        };
        // Transform feedback writes its buffers and counters.
        for span in pass.transform_feedback {
            if span.recorded_draws(&pass).is_some() {
                // The bound buffers once for each binding on this recording,
                // their counter also when it starts a new session.
                let rebind = self.feedback_binding != Some(span.binding);
                let bound = if rebind { &span.buffers[..] } else { &[] };
                let counter = span
                    .cursor
                    .iter()
                    .filter(|cursor| rebind || !cursor.resumes())
                    .map(|cursor| &cursor.range);
                for range in bound.iter().flatten().chain(counter) {
                    self.with_buffer_access(Some(staging), |_, upload| {
                        upload.acquire_written_range(range)
                    })?;
                }
                self.feedback_binding = Some(span.binding);
            }
        }
        self.retain_attachments(&pass)?;
        self.descriptors.prepared.clear();
        if draw.command.skips_recording() {
            self.descriptors.prepared.skip()?;
        } else {
            self.prepare_descriptors_resolving(
                draw.program,
                draw.descriptors,
                buffer_upload::DescriptorPipeline::Graphics,
                Some(staging),
                texels,
            )?;
        }
        let indices = [self.prepare_draw_buffers(draw, staging)?];
        let command = self.native.commands.buffers[0];
        // SAFETY: This recorder records through its lease and retains every
        // prepared native set, attachment and buffer use through completion.
        let recorded = record_pass_in_scope(
            &self.device,
            command,
            &pass,
            &self.descriptors.prepared,
            &self.descriptors.graphics,
            &indices,
            &mut self.resources.buffers,
            Some(staging),
            &mut self.scope,
            pipeline,
            Some(super::super::counter::CountedRendering {
                plan: &mut self.native.plan,
                arena: &mut self.native.queries,
            }),
            // SAFETY: Direct renderer pipeline entry is owned by RenderLoop.
            unsafe { self.render.shader() },
        );
        self.descriptors.prepared.recorded(recorded)
    }
    /// Clears attachments inside the rendering of `pass`.
    /// An opening full-area, all-layer clear uses the attachment load operation.
    pub(crate) fn clear_attachments(
        &mut self,
        pass: RenderPassRef<'_>,
        attachment: vk::ClearAttachment,
        rect: vk::ClearRect,
        staging: &Arc<super::super::MemoryAllocationDomain>,
    ) -> Result<()> {
        if pass.draws.len() != 0 {
            return Err(Error::Unsupported("attachment clear with draws"));
        }
        let mut colors: smallvec::SmallVec<[super::super::ColorAttachment; 8]> =
            smallvec::SmallVec::new();
        let opening_clear = !self.scope.is_active()
            && rect.rect.offset == vk::Offset2D::default()
            && rect.rect.extent.width == pass.extent[0]
            && rect.rect.extent.height == pass.extent[1]
            && rect.base_array_layer == 0
            && rect.layer_count == pass.layers;
        let load_color = if opening_clear && attachment.aspect_mask == vk::ImageAspectFlags::COLOR {
            colors.extend(pass.colors.iter().cloned());
            if let Some(color) = colors
                .iter_mut()
                .find(|color| color.slot == attachment.color_attachment)
            {
                // SAFETY: A color clear carries the color member of ClearValue.
                color.clear = Some(unsafe { attachment.clear_value.color });
                true
            } else {
                false
            }
        } else {
            false
        };
        let mut pass = RenderPassRef {
            colors: if load_color { &colors } else { pass.colors },
            ..pass
        };
        let load_clear =
            load_color || opening_clear && clear_depth_stencil_load(&mut pass, attachment);
        self.retain_attachments(&pass)?;
        let command = self.native.commands.buffers[0];
        // SAFETY: This recorder records through its lease and retains every
        // attachment through completion; the pass records no draws.
        let recorded = record_pass_in_scope(
            &self.device,
            command,
            &pass,
            &self.descriptors.prepared,
            &self.descriptors.graphics,
            &[],
            &mut self.resources.buffers,
            Some(staging),
            &mut self.scope,
            PassPipeline::Renderer,
            Some(super::super::counter::CountedRendering {
                plan: &mut self.native.plan,
                arena: &mut self.native.queries,
            }),
            // SAFETY: Direct renderer pipeline entry is owned by RenderLoop.
            unsafe { self.render.shader() },
        );
        self.descriptors.prepared.recorded(recorded)?;
        if !load_clear {
            // SAFETY: Rendering of `pass` is active on this command buffer
            // and the rectangle lies within its render area and layers.
            unsafe {
                self.device
                    .raw
                    .cmd_clear_attachments(command, &[attachment], &[rect]);
            }
        }
        Ok(())
    }
    /// Retains the attachments of a pass that begins a new rendering.
    fn retain_attachments(&mut self, pass: &RenderPassRef<'_>) -> Result<()> {
        if !self.scope.can_continue(pass) {
            for color in pass.colors {
                self.resources.view(&color.view)?;
            }
            if let Some(depth) = pass.depth_stencil {
                self.resources.view(depth.view)?;
            }
        }

        Ok(())
    }
    fn prepare_vertex_buffers(
        &mut self,
        bindings: crate::graphics::VertexBindingsRef<'_>,
        staging: &Arc<super::super::MemoryAllocationDomain>,
    ) -> Result<()> {
        for vertex in bindings.iter() {
            vertex.range.buffer.require_ready()?;
            if !self.scope.emitted.vertex_needs_access(vertex) {
                continue;
            }
            self.with_buffer_access(Some(staging), |_, upload| {
                if vertex.range.size == 0 {
                    vertex.range.buffer.range(vertex.range.offset, 1)?;
                    upload.retained.buffer(&vertex.range.buffer)
                } else {
                    upload.acquire_range(&vertex.range)
                }
            })?;
        }
        Ok(())
    }
    fn prepare_draw_buffers(
        &mut self,
        draw: super::super::draw::DrawRef<'_>,
        staging: &Arc<super::super::MemoryAllocationDomain>,
    ) -> Result<Option<BufferRange>> {
        if !draw.command.skips_recording() {
            self.prepare_vertex_buffers(draw.vertex_buffers, staging)?;
        }
        let index = match draw.command {
            DrawCommand::Indexed { indices, .. }
            | DrawCommand::IndexedIndirect { indices, .. }
            | DrawCommand::IndexedIndirectCount { indices, .. }
                if !draw.command.skips_recording() =>
            {
                self.with_buffer_access(Some(staging), |_, upload| {
                    let range = if indices.size < buffer_upload::MAX_MIRRORABLE_INDEX {
                        upload.mirrorable(indices)?
                    } else {
                        upload.ordinary(&indices.buffer, indices.offset, indices.size)?;
                        indices.clone()
                    };
                    upload.retained.range(&range)?;
                    Ok(Some(range))
                })?
            }
            _ => None,
        };
        match draw.command {
            DrawCommand::Indirect { commands, .. }
            | DrawCommand::MeshTasksIndirect { commands }
            | DrawCommand::IndexedIndirect { commands, .. } => {
                self.with_buffer_access(Some(staging), |_, upload| upload.acquire_range(commands))?;
            }
            DrawCommand::IndirectCount {
                commands, count, ..
            }
            | DrawCommand::IndexedIndirectCount {
                commands, count, ..
            } => {
                self.with_buffer_access(Some(staging), |_, upload| {
                    upload.acquire_range(commands)?;
                    upload.acquire_range(count)
                })?;
            }
            _ => {}
        }
        Ok(index)
    }

    /// Records `dispatch`, whose bindings are those of the pipeline at `point`.
    pub(crate) fn dispatch_resolving(
        &mut self,
        dispatch: super::super::dispatch::DispatchRef<'_>,
        point: crate::gal::BindPoint,
        staging: &Arc<super::super::MemoryAllocationDomain>,
        texels: Option<&mut crate::gal::buffer_texture::TexelResolver<'_>>,
    ) -> Result<()> {
        let pipeline = match point {
            crate::gal::BindPoint::Graphics => buffer_upload::DescriptorPipeline::Graphics,
            crate::gal::BindPoint::Compute => buffer_upload::DescriptorPipeline::Compute,
        };
        self.dispatch_on(dispatch, pipeline, staging, texels)
    }

    pub(super) fn dispatch_on(
        &mut self,
        dispatch: super::super::dispatch::DispatchRef<'_>,
        pipeline: buffer_upload::DescriptorPipeline,
        staging: &Arc<super::super::MemoryAllocationDomain>,
        texels: Option<&mut crate::gal::buffer_texture::TexelResolver<'_>>,
    ) -> Result<()> {
        self.end_helper();
        if let DispatchCommand::Indirect { commands } = dispatch.command {
            self.with_buffer_access(Some(staging), |_, upload| upload.acquire_range(commands))?;
        }
        self.descriptors.prepared.clear();
        self.descriptors.bind_compute(pipeline);
        self.prepare_descriptors_resolving(
            dispatch.program,
            dispatch.descriptors,
            pipeline,
            Some(staging),
            texels,
        )?;
        let command = self.native.commands.buffers[0];
        // SAFETY: Main's rendering shares this lease; compute begins after
        // rendering ends. Query copies record at their outside report boundary.
        unsafe {
            self.scope.end(&self.device, command, self.render.access());
        }
        let recorded = record_dispatch(
            &self.device,
            command,
            &dispatch,
            &self.descriptors.prepared,
            &mut self.scope.barriers,
            // SAFETY: The renderer pipeline is owned by RenderLoop.
            unsafe { self.render.shader() },
        );
        self.descriptors.prepared.recorded(recorded)
    }
}

fn clear_depth_stencil_load(pass: &mut RenderPassRef<'_>, attachment: vk::ClearAttachment) -> bool {
    let Some(depth) = &mut pass.depth_stencil else {
        return false;
    };
    let aspects = attachment.aspect_mask;
    if aspects.is_empty()
        || !(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL).contains(aspects)
        || !depth.view.range.aspect_mask.contains(aspects)
    {
        return false;
    }
    // SAFETY: A depth/stencil clear carries this member of ClearValue.
    let value = unsafe { attachment.clear_value.depth_stencil };
    if aspects.contains(vk::ImageAspectFlags::DEPTH) {
        if !value.depth.is_finite() || !(0.0..=1.0).contains(&value.depth) {
            return false;
        }
        depth.clear_depth = Some(value.depth);
    }
    if aspects.contains(vk::ImageAspectFlags::STENCIL) {
        depth.clear_stencil = Some(value.stencil);
    }
    true
}
impl buffer_upload::UploadContext<'_> {
    pub(super) fn acquire_range(&mut self, range: &BufferRange) -> Result<()> {
        self.acquire(range, Access::Read)
    }
    pub(super) fn acquire_written_range(&mut self, range: &BufferRange) -> Result<()> {
        self.acquire(range, Access::Write)
    }
    /// Flushes pending data over the range and records its command buffer use.
    fn acquire(&mut self, range: &BufferRange, access: Access) -> Result<()> {
        range.buffer.require_ready()?;
        self.ordinary(&range.buffer, range.offset, range.size)?;
        self.retained
            .used_range(&range.buffer, range.offset, range.size, access)
    }
}
