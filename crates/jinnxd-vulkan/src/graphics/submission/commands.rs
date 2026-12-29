use super::*;

impl RenderRecorder {
    pub(super) fn record_commands(
        &mut self,
        commands: &[RenderCommand],
        readbacks: &[Arc<ImageView>],
        staging: Option<&Arc<super::super::MemoryAllocationDomain>>,
    ) -> Result<()> {
        let device = self.device.clone();
        let recorder = self;
        let mut retained =
            NativeResources::new(device.clone(), recorder.native.commands.use_token());
        let command = recorder.native.commands.buffers[0];
        recorder
            .results
            .readbacks
            .try_reserve_exact(readbacks.len())
            .map_err(|_| Error::Message("render readback metadata allocation failed".into()))?;
        // The command inputs live through recording. Native dependencies move
        // to the recording owner before any input is released.
        let mut remaining = commands;
        while !remaining.is_empty() {
            // Transfers that need no order among themselves record between
            // one pair of barriers, and such dispatches after one dependency;
            // any other command is a group of its own.
            let (group, rest) =
                remaining.split_at(super::super::hazards::barrier_group_len(remaining));
            remaining = rest;
            for input in group {
                recorder
                    .with_buffer_access(staging, |_, upload| retained.command(input, upload))?;
            }
            if !matches!(
                group[0],
                RenderCommand::HelperRender { .. }
                    | RenderCommand::GuestBarrier(_)
                    | RenderCommand::RetainBuffer(_)
                    | RenderCommand::UploadImage { .. }
                    | RenderCommand::UploadImageRegion { .. }
                    | RenderCommand::UploadImageFromBuffer { .. }
            ) {
                // SAFETY: The recorder invariant retains the active main scope
                // and command dependencies while rendering ends for transfer.
                unsafe {
                    recorder
                        .scope
                        .end(&device, command, recorder.render.access());
                }
            }
            // SAFETY: Main's lease and acquired command resources satisfy the
            // recorder invariant for the group's access dependencies.
            unsafe {
                recorder
                    .scope
                    .barriers
                    .before_transfer(&device, command, group);
            }
            for (index, input) in group.iter().enumerate() {
                // A dispatch after the first of its group orders only after
                // the commands before the group, which the first one waited
                // for, not after the group's dispatches.
                let earlier = (index > 0 && matches!(input, RenderCommand::Dispatch(_)))
                    .then(|| recorder.scope.barriers.take_helper_writes());
                let recorded = recorder.record_one_shot(&device, input, staging);
                if let Some(earlier) = earlier {
                    recorder.scope.barriers.restore_helper_writes(earlier);
                }
                recorded?;
            }
            let mut access = recorder.render.access();
            let mut recorded = Ok(());
            for input in group {
                input.buffer_writes(&mut |buffer, offset, size| {
                    buffer.visit_write_targets(offset, size, &mut |target, start, bytes| {
                        if recorded.is_ok() {
                            recorded = target.uses.record_write(
                                recorder.native.commands.command_use(),
                                start,
                                bytes,
                            );
                        }
                        if let Some(access) = access.as_deref_mut() {
                            target.pending.invalidate(access, start, bytes);
                        }
                        recorder.scope.emitted.rebind_buffer(
                            target,
                            start,
                            bytes,
                            access.as_deref_mut().map(|access| &mut access.vertices),
                        );
                    });
                });
            }
            recorded?;
            // SAFETY: The recorder invariant retains the completed group's
            // resources while recording its destination visibility dependency.
            unsafe {
                recorder
                    .scope
                    .barriers
                    .after_transfer(&device, command, group);
            }
        }
        if !readbacks.is_empty() {
            for view in readbacks {
                retained.view(view)?;
            }
            recorder.record_readbacks(readbacks, staging)?;
        }
        if let Some(access) = recorder.render.access() {
            for command in commands.iter() {
                command.signal_buffer_writes(access);
            }
        }
        recorder.resources.absorb(retained)?;
        Ok(())
    }
    fn record_one_shot(
        &mut self,
        device: &Arc<Device>,
        input: &RenderCommand,
        staging: Option<&Arc<super::super::MemoryAllocationDomain>>,
    ) -> Result<()> {
        let command = self.native.commands.buffers[0];
        let recorder = self;
        match input {
            RenderCommand::Dispatch(dispatch) => recorder.record_compute(dispatch, staging)?,
            RenderCommand::HelperRender { pass, queries } => {
                recorder.record_pass(pass, *queries, staging)?;
            }
            RenderCommand::UploadImage { view, bytes } => {
                recorder.upload_image(view, bytes, staging)?
            }
            RenderCommand::UploadImageFromBuffer { view, source } => {
                recorder.upload_image_from_buffer(view, source)?
            }
            RenderCommand::UploadImageRegion {
                view,
                bytes,
                offset,
                extent,
                row_length,
            } => {
                recorder.upload_image_region(view, bytes, *offset, *extent, *row_length, staging)?
            }
            RenderCommand::CopyImage {
                source,
                destination,
            } => recorder.copy_image(source, destination, staging)?,
            RenderCommand::ResolveDepthStencil {
                source,
                destination,
            } => recorder.resolve_depth_stencil(source, destination)?,
            RenderCommand::CopyImageRegion {
                source,
                destination,
                source_offset,
                destination_offset,
                extent,
            } => recorder.copy_image_region(
                source,
                destination,
                *source_offset,
                *destination_offset,
                *extent,
                staging,
            )?,
            RenderCommand::CopyImageToBuffer {
                source,
                destination,
                source_offset,
                extent,
                row_length,
                image_height,
            } => recorder.copy_image_to_buffer(
                source,
                destination,
                *source_offset,
                *extent,
                *row_length,
                *image_height,
            )?,
            RenderCommand::CopyBufferToImage {
                source,
                destination,
                destination_offset,
                extent,
                row_length,
                image_height,
            } => recorder.copy_buffer_to_image(
                source,
                destination,
                *destination_offset,
                *extent,
                *row_length,
                *image_height,
            )?,
            RenderCommand::BlitImage {
                source,
                destination,
                source_region,
                destination_region,
                linear,
            } => recorder.blit_image(
                source,
                destination,
                *source_region,
                *destination_region,
                *linear,
            )?,
            RenderCommand::CopyBuffer {
                source,
                destination,
            } => recorder.copy_buffer(source, destination)?,
            RenderCommand::CopyBufferRecords {
                source,
                destination,
                source_stride,
                destination_stride,
            } => recorder.copy_buffer_records(
                source,
                destination,
                *source_stride,
                *destination_stride,
            )?,
            RenderCommand::ClearBuffer { range, value } => recorder.clear_buffer(range, *value)?,
            RenderCommand::LoadFeedbackPositions {
                counters,
                positions,
            } => recorder.load_feedback_positions(counters, positions)?,
            RenderCommand::ClearColor { view, color } => recorder.clear_color(view, color)?,
            RenderCommand::GuestBarrier(kind) => recorder.scope.barriers.queue_guest(*kind),
            RenderCommand::RetainBuffer(_) => {}
            // SAFETY: Main is recording and outside rendering; its retained
            // command dependencies cover this compute memory dependency.
            RenderCommand::ComputeBarrier => unsafe {
                recorder.scope.barriers.compute(device, command);
            },
        }
        Ok(())
    }
    pub(super) fn record_compute(
        &mut self,
        dispatch: &Dispatch,
        staging: Option<&Arc<super::super::MemoryAllocationDomain>>,
    ) -> Result<()> {
        let recorder = self;
        recorder.end_helper();
        recorder.descriptors.prepared.clear();
        recorder.signal_helper();
        recorder
            .descriptors
            .bind_compute(buffer_upload::DescriptorPipeline::Helper);
        recorder.prepare_descriptors(
            &dispatch.program,
            super::super::BindingsRef::Table(&dispatch.descriptors),
            buffer_upload::DescriptorPipeline::Helper,
            staging,
        )?;
        let recorded = record_dispatch(
            &recorder.device,
            recorder.native.commands.buffers[0],
            &dispatch.borrow(),
            &recorder.descriptors.prepared,
            &mut recorder.scope.barriers,
            // SAFETY: The helper producers require a render-capable queue.
            unsafe { recorder.render.shader() },
        );
        recorder.descriptors.prepared.recorded(recorded)?;
        Ok(())
    }
    pub(crate) fn report_counter(
        &mut self,
        kind: super::super::CounterKind,
        draw: u64,
        read: &super::super::CounterRead,
        prediction: impl FnMut() -> usize,
    ) -> Result<bool> {
        self.native.plan.append(
            &mut self.native.queries,
            [(kind, super::super::counter::CounterOperation::Report, draw)],
            prediction,
        )?;
        let copy = self.native.plan.initialize_counter(read);
        self.record_counter()?;
        Ok(copy)
    }
    /// Records a transform feedback byte count report; see
    /// `QueryPlan::report_feedback_count`.
    pub(crate) fn report_feedback_count(
        &mut self,
        kind: super::super::CounterKind,
        counter: Option<super::super::BufferRange>,
        read: &super::super::CounterRead,
        prediction: impl FnMut() -> usize,
    ) -> Result<bool> {
        self.native.plan.report_feedback_count(
            &mut self.native.queries,
            kind,
            counter,
            prediction,
        )?;
        let copy = self.native.plan.initialize_counter(read);
        self.record_counter()?;
        Ok(copy)
    }
    pub(crate) fn start_counter(
        &mut self,
        kind: super::super::CounterKind,
        prediction: impl FnMut() -> usize,
    ) -> Result<()> {
        self.native.plan.append(
            &mut self.native.queries,
            [(kind, super::super::counter::CounterOperation::Start, 0)],
            prediction,
        )?;
        self.record_counter()?;
        Ok(())
    }
    pub(crate) fn reset_counter(
        &mut self,
        kind: super::super::CounterKind,
        draw: u64,
        prediction: impl FnMut() -> usize,
    ) -> Result<()> {
        self.native.plan.append(
            &mut self.native.queries,
            [(kind, super::super::counter::CounterOperation::Reset, draw)],
            prediction,
        )?;
        self.record_counter()?;
        Ok(())
    }
    /// Records the native boundary of the counter command appended last. It
    /// records inside active rendering when it can; otherwise rendering ends
    /// first and the pending query resets record before it.
    pub(super) fn record_counter(&mut self) -> Result<()> {
        let plan = &mut self.native.plan;
        if !plan.has_boundary(0) && !plan.needs_reset() {
            return Ok(());
        }
        let inside = self.scope.is_active() && plan.boundary_fits_rendering(0);
        if inside {
            plan.reserve_rendering_copies(0, &mut self.scope.queries)?;
        }
        let device = &self.device;
        let command = self.native.commands.buffers[0];
        // SAFETY: The plan and the rendering scope belong to this lease; the
        // scope's queries are those of its active rendering instance.
        unsafe {
            if inside {
                plan.boundary(device, command, 0, Some(&mut self.scope.queries));
            } else {
                self.scope.end(device, command, self.render.access());
                if plan.needs_reset() {
                    plan.reset(command);
                }
                plan.boundary(device, command, 0, None);
            }
        }
        Ok(())
    }
    /// Selects the guest vertex buffers and the graphics updater's sets again
    /// after a helper operation, which binds its own in the same command
    /// buffer.
    fn restore_graphics_pipeline(&mut self) {
        self.dirty_guest_vertex_buffers();
        self.descriptors.graphics.signal_command_buffer_change();
        self.feedback_binding = None;
    }
    pub(crate) fn end_helper(&mut self) {
        // SAFETY: The helper's retained lease/attachments cover its scope until
        // ending rendering records the operation's attachment store usage.
        unsafe {
            self.scope.end(
                &self.device,
                self.native.commands.buffers[0],
                self.render.access(),
            );
        }
    }
    pub(crate) fn finish_helper(&mut self) {
        self.end_helper();
        self.restore_graphics_pipeline();
    }
    /// Invalidates helper descriptor bindings before an operation: another
    /// pipeline may have bound its sets since the last helper operation.
    fn signal_helper(&mut self) {
        self.descriptors.helper.signal_command_buffer_change();
    }
    fn record_pass(
        &mut self,
        pass: &RenderPass,
        queries: HelperQueryParticipation,
        staging: Option<&Arc<super::super::MemoryAllocationDomain>>,
    ) -> Result<()> {
        let recorder = self;
        let device = recorder.device.clone();
        let command = recorder.native.commands.buffers[0];
        if pass.draws.is_empty() {
            return Ok(());
        }
        recorder.signal_helper();
        let excluded = matches!(queries, HelperQueryParticipation::Excluded);
        // Rendering instances count active guest intervals from their start,
        // so an excluded helper records in instances of its own.
        let pause_queries = excluded && recorder.native.plan.has_active();
        if pause_queries {
            // SAFETY: Main's lease and retained query/scope owners
            // satisfy the recorder invariant at this helper boundary.
            unsafe {
                recorder
                    .scope
                    .end(&device, command, recorder.render.access());
            }
        }
        recorder.descriptors.prepared.clear();
        let mut indices = Vec::new();
        for (draw_index, draw) in pass.draws.iter().enumerate() {
            if draw.command.skips_recording() {
                recorder.descriptors.prepared.skip()?;
            } else {
                recorder.prepare_descriptors(
                    &draw.program,
                    super::super::BindingsRef::Table(&draw.descriptors),
                    buffer_upload::DescriptorPipeline::Helper,
                    staging,
                )?;
            }
            let range = match &draw.command {
                DrawCommand::Indexed { indices, .. }
                | DrawCommand::IndexedIndirect { indices, .. }
                | DrawCommand::IndexedIndirectCount { indices, .. }
                    if !draw.command.skips_recording() =>
                {
                    recorder.with_buffer_access(staging, |_, upload| {
                        let resolved = if indices.size < buffer_upload::MAX_MIRRORABLE_INDEX {
                            upload.mirrorable(indices)?
                        } else {
                            upload.ordinary(&indices.buffer, indices.offset, indices.size)?;
                            indices.clone()
                        };
                        upload.retained.range(&resolved)?;
                        Ok(Some(resolved))
                    })?
                }
                _ => None,
            };
            if range.is_some() {
                indices
                    .try_reserve(draw_index + 1 - indices.len())
                    .map_err(|_| Error::Unsupported("draw index metadata"))?;
                indices.resize_with(draw_index, || None);
                indices.push(range);
            } else if !indices.is_empty() {
                indices
                    .try_reserve(1)
                    .map_err(|_| Error::Unsupported("draw index metadata"))?;
                indices.push(None);
            }
        }
        // SAFETY: The recorder invariant supplies this lease
        // and retained validated pass/descriptors/index slices
        // required by record_pass_in_scope's emission contract.
        let recorded = record_pass_in_scope(
            &device,
            command,
            &pass.borrow(),
            &recorder.descriptors.prepared,
            &recorder.descriptors.graphics,
            &indices,
            &mut recorder.resources.buffers,
            staging,
            &mut recorder.scope,
            PassPipeline::Helper,
            (!excluded).then_some(super::super::counter::CountedRendering {
                plan: &mut recorder.native.plan,
                arena: &mut recorder.native.queries,
            }),
            // SAFETY: Helper/dispatch producers record only on render-capable
            // queues; background entry points emit native transfer commands.
            unsafe { recorder.render.shader() },
        );
        recorder.descriptors.prepared.recorded(recorded)?;
        if pause_queries {
            // SAFETY: Main's lease and retained query/scope owners
            // satisfy the recorder invariant at this helper boundary.
            unsafe {
                recorder
                    .scope
                    .end(&device, command, recorder.render.access());
            }
        }
        Ok(())
    }
}
