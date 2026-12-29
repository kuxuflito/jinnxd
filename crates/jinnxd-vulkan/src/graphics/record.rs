use super::{BufferRange, DrawCommand, ImageView, descriptor::PreparedDescriptors};
use crate::{Device, Error, Result};
use ash::vk;
use std::sync::Arc;

pub(super) fn validate_depth_stencil_resolve(
    device: &Arc<Device>,
    source: &Arc<ImageView>,
    destination: &Arc<ImageView>,
) -> Result<()> {
    let aspects = source.image.info.aspect();
    let extent = source.extent();
    let layers = source.range.layer_count;
    if Arc::ptr_eq(&source.image, &destination.image)
        || source.format() != destination.format()
        || source.format() != source.image.info.format
        || destination.format() != destination.image.info.format
        || !aspects.intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
        || source.range.aspect_mask != aspects
        || destination.range.aspect_mask != aspects
        || source.image.info.samples == vk::SampleCountFlags::TYPE_1
        || destination.image.info.samples != vk::SampleCountFlags::TYPE_1
        || extent != destination.extent()
        || extent[0] > device.limits().max_framebuffer_width
        || extent[1] > device.limits().max_framebuffer_height
        || layers > device.limits().max_framebuffer_layers
        || destination.range.layer_count < layers
    {
        return Err(Error::Unsupported(
            "depth/stencil resolve format, samples or bounds",
        ));
    }
    for view in [source, destination] {
        if !view.identity_components()
            || !matches!(
                view.kind,
                vk::ImageViewType::TYPE_2D | vk::ImageViewType::TYPE_2D_ARRAY
            )
            || view.range.level_count != 1
            || !view
                .image
                .info
                .usage
                .contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
        {
            return Err(Error::Unsupported("depth/stencil resolve attachment view"));
        }
    }
    let mut modes = vk::PhysicalDeviceDepthStencilResolveProperties::default();
    let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut modes);
    let format = unsafe {
        device
            .instance
            .raw
            .get_physical_device_properties2(device.physical, &mut properties);
        device
            .instance
            .raw
            .get_physical_device_format_properties(device.physical, source.format())
    };
    if !format
        .optimal_tiling_features
        .contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
        || (aspects.contains(vk::ImageAspectFlags::DEPTH)
            && !modes
                .supported_depth_resolve_modes
                .contains(vk::ResolveModeFlags::SAMPLE_ZERO))
        || (aspects.contains(vk::ImageAspectFlags::STENCIL)
            && !modes
                .supported_stencil_resolve_modes
                .contains(vk::ResolveModeFlags::SAMPLE_ZERO))
    {
        return Err(Error::Unsupported(
            "depth/stencil sample-zero resolve support",
        ));
    }
    Ok(())
}

pub(crate) fn record_depth_stencil_resolve(
    device: &Arc<Device>,
    command: vk::CommandBuffer,
    source: &Arc<ImageView>,
    destination: &Arc<ImageView>,
) -> Result<()> {
    validate_depth_stencil_resolve(device, source, destination)?;
    let aspects = source.image.info.aspect();
    let extent = source.extent();
    let layers = source.range.layer_count;
    // Dynamic rendering selects aspects from the format, not the view aspect mask.
    // Combined attachments use identical views and modes for both aspects.
    let attachment = vk::RenderingAttachmentInfo::default()
        .image_view(source.handle)
        .image_layout(vk::ImageLayout::GENERAL)
        .load_op(vk::AttachmentLoadOp::LOAD)
        .store_op(vk::AttachmentStoreOp::STORE)
        .resolve_mode(vk::ResolveModeFlags::SAMPLE_ZERO)
        .resolve_image_view(destination.handle)
        .resolve_image_layout(vk::ImageLayout::GENERAL);
    let mut rendering = vk::RenderingInfo::default()
        .render_area(vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: vk::Extent2D {
                width: extent[0],
                height: extent[1],
            },
        })
        .layer_count(layers);
    if aspects.contains(vk::ImageAspectFlags::DEPTH) {
        rendering = rendering.depth_attachment(&attachment);
    }
    if aspects.contains(vk::ImageAspectFlags::STENCIL) {
        rendering = rendering.stencil_attachment(&attachment);
    }
    // Resolve applies to the render area at end even when no draws were recorded.
    unsafe {
        device.raw.cmd_begin_rendering(command, &rendering);
        device.raw.cmd_end_rendering(command);
    }
    Ok(())
}

/// Attachment metadata retained while dynamic rendering remains open.
/// Beginning rendering fills it in place, continuing draws borrow it, and
/// ending rendering empties it.
#[derive(Default)]
struct RenderingAttachments {
    active: bool,
    extent: [u32; 2],
    layers: u32,
    colors: smallvec::SmallVec<[super::ColorAttachment; 8]>,
    color_slots: usize,
    depth_stencil: Option<super::DepthAttachment>,
}
impl RenderingAttachments {
    /// Records the attachments of `pass` as the open rendering's.
    fn begin(&mut self, pass: &super::draw::RenderPassRef<'_>) {
        self.active = true;
        self.extent = pass.extent;
        self.layers = pass.layers;
        self.colors.clear();
        self.colors.extend(pass.colors.iter().cloned());
        self.color_slots = pass.color_slots;
        self.depth_stencil = pass.depth_stencil.map(|depth| super::DepthAttachment {
            view: depth.view.clone(),
            clear_depth: depth.clear_depth,
            clear_stencil: depth.clear_stencil,
        });
    }
    /// Releases the attachment views of a rendering that ended.
    fn end(&mut self) {
        self.active = false;
        self.colors.clear();
        self.depth_stencil = None;
    }
    fn borrow(&self) -> super::draw::RenderPassRef<'_> {
        super::draw::RenderPassRef {
            extent: self.extent,
            layers: self.layers,
            colors: &self.colors,
            color_slots: self.color_slots,
            depth_stencil: self.depth_stencil.as_ref().map(|depth| {
                super::draw::DepthAttachmentRef {
                    view: &depth.view,
                    clear_depth: depth.clear_depth,
                    clear_stencil: depth.clear_stencil,
                }
            }),
            draws: super::draw::DrawsRef::Borrowed(&[]),
            transform_feedback: &[],
        }
    }
}

/// State needed to continue or close the active native rendering instance.
/// The recorder retains native dependencies independently of these attachments
/// and transform-feedback bindings.
#[derive(Default)]
pub(super) struct RenderingScope {
    pub(super) barriers: super::hazards::BarrierState,
    pub(super) emitted: super::state::EmittedState,
    attachments: RenderingAttachments,
    // An unchanged guest draw keeps native feedback active; ending rendering
    // pauses it with null counters so the next begin restarts at zero.
    transform_feedback: Option<(super::TransformFeedbackSpan, Arc<super::ShaderProgram>)>,
    guest_barriers: Option<bool>,
    /// Depth or stencil state set since rendering began can write depth/stencil.
    writes_depth_stencil: bool,
    noncoherent: bool,
    /// Guest counter queries open in this rendering instance.
    pub(super) queries: super::counter::RenderingQueries,
}
impl RenderingScope {
    /// Ends the active rendering instance and its queries.
    ///
    /// # Safety
    ///
    /// A rendering instance is active on `command`, and these are its queries.
    unsafe fn end_instance(&mut self, device: &Device, command: vk::CommandBuffer) {
        // SAFETY: Forwarded from this function's contract.
        unsafe { self.queries.end_rendering(device, command) };
    }
    pub(super) fn can_continue(&self, pass: &super::draw::RenderPassRef<'_>) -> bool {
        self.attachments.active
            && self.attachments.borrow().same_rendering(pass)
            && self.can_continue_feedback(pass)
            && pass.can_keep_rendering()
            && self
                .guest_barriers
                .zip(pass.draws.first().map(|draw| draw.program.guest_barriers))
                .is_none_or(|(previous, next)| previous == next)
    }
    fn can_continue_feedback(&self, pass: &super::draw::RenderPassRef<'_>) -> bool {
        pass.transform_feedback
            .iter()
            .filter(|span| span.recorded_draws(pass).is_some())
            .all(|span| {
                // A capture that resumes from the counters begins outside
                // rendering, after the barrier on the previous end's writes,
                // unless it continues the retained capture.
                !span
                    .cursor
                    .as_ref()
                    .is_some_and(super::feedback::TransformFeedbackCursor::resumes)
                    || self
                        .transform_feedback
                        .as_ref()
                        .is_some_and(|(previous, program)| {
                            span.resumes(previous)
                                && span.recorded_draws(pass).is_some_and(|range| {
                                    pass.draws
                                        .range(0..range.start)
                                        .all(|draw| draw.command.skips_recording())
                                        && Arc::ptr_eq(program, pass.draws.at(range.start).program)
                                })
                        })
            })
    }

    /// Forgets the rendering instance an error left in the command buffer,
    /// which the recording then abandons, with its open queries and pending
    /// result copies.
    pub(super) fn abandon_rendering(&mut self) {
        self.attachments.end();
        self.queries.discard();
    }
    pub(super) fn is_active(&self) -> bool {
        self.attachments.active
    }
    pub(super) fn target_boundary_needed(&self) -> bool {
        self.transform_feedback.is_some()
            || self.noncoherent
            || self.attachments.active
                && self.attachments.depth_stencil.is_some()
                && self.writes_depth_stencil
    }
    pub(super) fn store_target_writes(&mut self, owner: &mut super::RenderAccess) {
        if self.attachments.active {
            // Binding targets publishes attachment writes before prepared
            // shader images consume their storage history, even when native
            // rendering continues across the binding.
            self.barriers
                .store_attachments(&self.attachments.borrow(), owner);
        }
    }
    /// Accumulates depth/stencil writes for the rendering scope, resetting
    /// them on a target change or before rendering begins. An enabled stencil
    /// test counts as a write.
    pub(super) fn pass_depth_stencil(&mut self, writes: bool, targets: bool) {
        if targets || !self.is_active() {
            self.writes_depth_stencil = false;
        }
        self.writes_depth_stencil |= writes;
    }

    /// Call before a non-rendering command, an outside dependency, or submission.
    pub(super) unsafe fn end(
        &mut self,
        device: &Device,
        command: vk::CommandBuffer,
        owner: Option<&mut super::RenderAccess>,
    ) {
        if let Some((span, _)) = self.transform_feedback.take() {
            unsafe {
                super::feedback::end(device, command, &span);
            }
        }
        if self.attachments.active {
            // SAFETY: Only a render-capable recorder creates shader attachments.
            let owner = unsafe { owner.unwrap_unchecked() };
            self.barriers
                .store_attachments(&self.attachments.borrow(), owner);
            // SAFETY: The instance is active on `command`, and these are its queries.
            unsafe { self.end_instance(device, command) };
            self.attachments.end();
        }
        self.guest_barriers = None;
        self.noncoherent = false;
    }
}

/// The pipeline a pass records on. The renderer pipeline derives feedback
/// loops from the graphics updater's hazard list. Helper draws enable no
/// feedback loop and do not read the renderer pipeline's accumulated
/// depth/stencil writes.
#[derive(Clone, Copy)]
pub(super) enum PassPipeline {
    Renderer,
    /// One guest-barrier draw borrowing the renderer's retained vertex layout.
    RendererGuest,
    Helper,
}

/// Native emission contract: the caller records this same-device command
/// buffer through its lease (see `Commands`) and retains the selected native dependencies
/// through completion or unsubmitted abort. The pass is borrowed for recording.
/// Resolved index slices preserve the logical span length and index addressing.
/// BufferRange::new bounds every logical range to its buffer and ordinary
/// buffers carry index and indirect usage. The index offset is the guest index
/// buffer address relative to its backing, passed through unchanged. The
/// recorder relies on the guest aligning it to the index size; only a mirrored
/// small span moves to an aligned reservation. Guest counts, strides and first
/// indices are not checked against those ranges; the recorder retains the
/// selected backing.
#[expect(
    clippy::too_many_arguments,
    reason = "pass recording coordinates native command state with descriptor, upload and rendering ownership"
)]
pub(super) fn record_pass_in_scope(
    device: &Arc<Device>,
    command: vk::CommandBuffer,
    pass: &super::draw::RenderPassRef<'_>,
    descriptors: &PreparedDescriptors,
    graphics: &super::descriptor::DescriptorSetUpdater,
    indices: &[Option<super::BufferRange>],
    uploads: &mut Vec<Arc<super::NativeBuffer>>,
    staging: Option<&Arc<super::MemoryAllocationDomain>>,
    scope: &mut RenderingScope,
    pipeline: PassPipeline,
    mut counted: Option<super::counter::CountedRendering<'_>>,
    owner: &mut super::RenderAccess,
) -> Result<()> {
    super::feedback::validate(pass, device, graphics)?;
    let continues_scope = scope.can_continue(pass);
    let samples = if continues_scope {
        pass.samples()
    } else {
        validate_attachments(device, pass)?
    };
    let mut single_feedback = [super::attachment_feedback::AttachmentFeedback::default(); 1];
    let mut multiple_feedbacks = Vec::new();
    let feedbacks = if pass.draws.len() == 1 {
        &mut single_feedback[..]
    } else {
        multiple_feedbacks
            .try_reserve_exact(pass.draws.len())
            .map_err(|_| Error::Message("draw feedback allocation failed".into()))?;
        multiple_feedbacks.resize(
            pass.draws.len(),
            super::attachment_feedback::AttachmentFeedback::default(),
        );
        &mut multiple_feedbacks[..]
    };
    if !matches!(pipeline, PassPipeline::Helper) {
        for (index, (draw, feedback)) in pass.draws.iter().zip(feedbacks.iter_mut()).enumerate() {
            *feedback = super::attachment_feedback::AttachmentFeedback::prepare(
                device,
                draw,
                descriptors.hazards(index),
                scope.writes_depth_stencil,
            );
        }
    }
    let counter = if super::feedback::needs_transform_feedback_counters(pass) {
        uploads
            .try_reserve(1)
            .map_err(|_| Error::Message("feedback counter owner allocation failed".into()))?;
        let index = uploads.len();
        uploads.push(super::submission::allocate_staging(
            device,
            staging,
            16,
            vk::BufferUsageFlags::TRANSFORM_FEEDBACK_COUNTER_BUFFER_EXT,
        )?);
        Some(index)
    } else {
        None
    };
    let placeholder = if super::feedback::needs_binding_placeholder(pass) {
        uploads
            .try_reserve(1)
            .map_err(|_| Error::Message("feedback placeholder owner allocation failed".into()))?;
        let index = uploads.len();
        uploads.push(super::submission::allocate_staging(
            device,
            staging,
            super::feedback::PLACEHOLDER_BYTES,
            vk::BufferUsageFlags::TRANSFORM_FEEDBACK_BUFFER_EXT,
        )?);
        Some(index)
    } else {
        None
    };
    let initial_clear = (pass.colors.iter().any(|color| color.clear.is_some())
        || pass
            .depth_stencil
            .as_ref()
            .is_some_and(|d| d.clear_depth.is_some() || d.clear_stencil.is_some()))
        && pass.draws.iter().any(|draw| {
            super::attachment_feedback::has_attachment_reads(pass, draw, graphics)
                || super::attachment_feedback::noncoherent_blend(device, draw)
        });
    if !continues_scope {
        // SAFETY: The emission contract provides the recording lease and live
        // scope/query owners on this command buffer.
        unsafe {
            scope.end(device, command, Some(owner));
        }
    }
    let keep_open = pass.can_keep_rendering();
    let mut retained_feedback = scope.transform_feedback.take();
    let continues_feedback = retained_feedback.as_ref().is_some_and(|(old, program)| {
        pass.transform_feedback
            .iter()
            .find_map(|span| span.recorded_draws(pass).map(|range| (span, range)))
            .is_some_and(|(span, range)| {
                span.resumes(old)
                    && pass
                        .draws
                        .range(0..range.start)
                        .all(|draw| draw.command.skips_recording())
                    && Arc::ptr_eq(program, pass.draws.at(range.start).program)
            })
    });
    if !continues_feedback
        && pass
            .draws
            .iter()
            .any(|draw| !draw.command.skips_recording())
        && let Some((span, _)) = retained_feedback.take()
    {
        // SAFETY: The emission contract retains this active feedback span and
        // program on the same command buffer.
        unsafe {
            super::feedback::end(device, command, &span);
        }
    }
    let continuing = scope.attachments.active;
    let previous_origin = scope.guest_barriers.take();
    let mut previous_noncoherent = scope.noncoherent;
    let mut rendering_active = continuing;
    let mut cleared = continuing;
    // SAFETY: The emission contract retains validated native inputs for this
    // command buffer. Rendering begins before each emitted draw and
    // query/feedback transitions follow that same scope's active state.
    unsafe {
        super::feedback::cursor_barriers(
            device,
            command,
            pass,
            retained_feedback.as_ref().map(|(span, _)| span),
            continuing,
        );
        if initial_clear {
            scope.barriers.load_attachments(pass, owner);
            scope.barriers.emit(device, command);
            begin_rendering(device, command, pass, true);
            device.raw.cmd_end_rendering(command);
            scope.barriers.store_attachments(pass, owner);
            super::attachment_feedback::barrier(
                device,
                command,
                pass.draws
                    .iter()
                    .any(|draw| super::attachment_feedback::noncoherent_blend(device, draw)),
            );
            cleared = true;
        }
        let mut feedback_spans = pass
            .transform_feedback
            .iter()
            .filter_map(|span| span.recorded_draws(pass).map(|range| (span, range)))
            .peekable();
        let mut feedback_end = None;
        let mut active_span = retained_feedback.as_ref().map(|(span, _)| span);
        let mut retained_program = retained_feedback.as_ref().map(|(_, program)| program);
        for (index, (draw, current)) in pass.draws.iter().zip(feedbacks.iter().copied()).enumerate()
        {
            if draw.command.skips_recording() {
                continue;
            }
            let noncoherent = super::attachment_feedback::noncoherent_blend(device, draw);
            scope.barriers.program(
                draw.program,
                current.active(),
                !pass.transform_feedback.is_empty(),
            );
            scope.barriers.bindings(descriptors.images(index), owner);
            // A feedback loop alone keeps rendering active; noncoherent
            // feedback or a pending barrier can split it.
            let feedback_split = previous_noncoherent || noncoherent;
            let split = rendering_active && (feedback_split || scope.barriers.needed());
            if split {
                if let Some(span) = active_span {
                    super::feedback::pause_or_resume(
                        device,
                        command,
                        span,
                        span.cursor.as_ref().map_or_else(
                            || uploads[counter.unwrap()].staging_buffer(),
                            |cursor| &cursor.range.buffer.inner,
                        ),
                        span.cursor.as_ref().map_or(0, |cursor| cursor.range.offset),
                        super::feedback::Counters::Pause,
                    );
                }
                scope.end_instance(device, command);
                if let Some(cursor) = active_span.and_then(|span| span.cursor.as_ref()) {
                    // The capture resumed below ends by writing these counters again.
                    super::feedback::counter_barrier(device, command, cursor);
                }
                scope.barriers.store_attachments(pass, owner);
                if feedback_split {
                    super::attachment_feedback::barrier(
                        device,
                        command,
                        previous_noncoherent || noncoherent,
                    );
                }
                rendering_active = false;
            }
            if !rendering_active {
                scope.barriers.load_attachments(pass, owner);
                scope.barriers.emit(device, command);
                begin_counted_rendering(
                    device,
                    command,
                    pass,
                    !cleared,
                    counted.as_mut(),
                    &mut scope.queries,
                )
                .inspect_err(|_| scope.abandon_rendering())?;
                rendering_active = true;
                cleared = true;
                if split && let Some(span) = active_span {
                    // The pause above wrote every bound buffer's position.
                    super::feedback::pause_or_resume(
                        device,
                        command,
                        span,
                        span.cursor.as_ref().map_or_else(
                            || uploads[counter.unwrap()].staging_buffer(),
                            |cursor| &cursor.range.buffer.inner,
                        ),
                        span.cursor.as_ref().map_or(0, |cursor| cursor.range.offset),
                        super::feedback::Counters::Resume(u8::MAX),
                    );
                }
            }
            scope.emitted.bind_program(command, draw.program);
            let emitted = draw.state.emit(
                device,
                command,
                super::state::EffectiveState {
                    samples,
                    tessellation: draw.program.tessellation(),
                    logic_op: effective_logic_op(device, pass, draw),
                    feedback_aspects: current.enabled_aspects(device),
                    fragment_rate: crate::device::FragmentRate::Attachment,
                },
                &mut scope.emitted,
            );
            if let Err(error) = emitted {
                scope.abandon_rendering();
                return Err(error);
            }
            if matches!(pipeline, PassPipeline::RendererGuest) {
                scope.emitted.emit_guest_vertex_input(
                    device,
                    command,
                    draw.program,
                    draw.vertex_buffers,
                    draw.attributes,
                );
            } else {
                scope.emitted.emit_vertex_input(
                    device,
                    command,
                    draw.program,
                    draw.vertex_buffers,
                    draw.attributes,
                );
            }
            if let Err(error) =
                scope
                    .emitted
                    .emit_vertex_buffers(device, command, draw.vertex_buffers)
            {
                scope.abandon_rendering();
                return Err(error);
            }
            descriptors.bind(
                index,
                command,
                vk::PipelineBindPoint::GRAPHICS,
                draw.program,
            );
            for p in draw.push_constants {
                device.raw.cmd_push_constants(
                    command,
                    draw.program.layout,
                    p.stages,
                    p.offset,
                    &p.bytes,
                );
            }
            if feedback_spans
                .peek()
                .is_some_and(|(_, range)| range.start == index)
            {
                let (span, range) = feedback_spans.next().unwrap();
                if active_span.is_none() {
                    super::feedback::begin(
                        device,
                        command,
                        pass,
                        span,
                        placeholder.map(|index| uploads[index].staging_buffer()),
                    );
                }
                retained_program = Some(draw.program);
                active_span = Some(span);
                feedback_end = Some(range.end);
            }
            if active_span.is_some()
                && let Some(counted) = counted.as_mut()
            {
                // SAFETY: The draw captures in the active rendering instance
                // of these queries, which began after `prepare_segments`, and
                // the counter boundaries before it recorded their resets.
                counted
                    .plan
                    .begin_capture_segment(device, command, &mut scope.queries);
            }
            // SAFETY: The emission contract above establishes the bound ranges
            // and their usage; the selected native index slice preserves their span.
            // This scope has active rendering and the draw's native state bound.
            record_draw(
                device,
                command,
                draw.command,
                indices.get(index).and_then(Option::as_ref),
                &mut scope.emitted,
            );
            if feedback_end == Some(index + 1) {
                let keep_feedback = keep_open
                    && active_span.unwrap().cursor.is_some()
                    && pass
                        .draws
                        .range(index + 1..pass.draws.len())
                        .all(|draw| draw.command.skips_recording());
                if !keep_feedback {
                    super::feedback::end(device, command, active_span.unwrap());
                    active_span = None;
                    retained_program = None;
                }
                feedback_end = None;
            }
            previous_noncoherent = noncoherent;
        }
        if !rendering_active && !cleared {
            scope.barriers.load_attachments(pass, owner);
            scope.barriers.emit(device, command);
            begin_counted_rendering(
                device,
                command,
                pass,
                true,
                counted.as_mut(),
                &mut scope.queries,
            )
            .inspect_err(|_| scope.abandon_rendering())?;
            rendering_active = true;
        }
        if rendering_active && keep_open {
            let continues = active_span.is_some_and(|span| {
                retained_feedback.as_ref().is_some_and(|(old, program)| {
                    span.resumes(old) && Arc::ptr_eq(program, retained_program.unwrap())
                })
            });
            scope.transform_feedback = if continues {
                retained_feedback.take()
            } else {
                active_span.map(|span| (span.clone(), retained_program.unwrap().clone()))
            };
            if !continuing {
                scope.attachments.begin(pass);
            }
            scope.noncoherent = previous_noncoherent;
            scope.guest_barriers = pass
                .draws
                .first()
                .map(|draw| draw.program.guest_barriers)
                .or(previous_origin);
        } else {
            if rendering_active {
                if let Some(span) = active_span {
                    super::feedback::end(device, command, span);
                }
                scope.end_instance(device, command);
                scope.barriers.store_attachments(pass, owner);
            }
            scope.attachments.end();
        }
    }
    Ok(())
}

fn validate_attachment(
    view: &ImageView,
    pass: &super::draw::RenderPassRef<'_>,
    usage: vk::ImageUsageFlags,
    aspect: vk::ImageAspectFlags,
) -> Result<()> {
    if !view.usage().contains(usage)
        || !view.range.aspect_mask.contains(aspect)
        || !view.identity_components()
        || view.range.level_count != 1
        || view.range.layer_count < pass.layers
        || view.extent()[0] < pass.extent[0]
        || view.extent()[1] < pass.extent[1]
        || !matches!(
            view.kind,
            vk::ImageViewType::TYPE_1D
                | vk::ImageViewType::TYPE_1D_ARRAY
                | vk::ImageViewType::TYPE_2D
                | vk::ImageViewType::TYPE_2D_ARRAY
        )
    {
        return Err(invalid_attachment(view, pass, usage, aspect));
    }
    Ok(())
}

#[cold]
fn invalid_attachment(
    view: &ImageView,
    pass: &super::draw::RenderPassRef<'_>,
    usage: vk::ImageUsageFlags,
    aspect: vk::ImageAspectFlags,
) -> Error {
    Error::Message(format!(
        "invalid graphics attachment view/usage/extent: format {:?}, usage {:?} (required {usage:?}), extent {:?} (required {:?}), layers base {} count {} (required {}), levels base {} count {}, aspect {:?} (required {aspect:?}), kind {:?}, components {:?}",
        view.format(),
        view.usage(),
        view.extent(),
        pass.extent,
        view.range.base_array_layer,
        view.range.layer_count,
        pass.layers,
        view.range.base_mip_level,
        view.range.level_count,
        view.range.aspect_mask,
        view.kind,
        view.component_mapping(),
    ))
}

fn validate_attachments<'a>(
    device: &Device,
    pass: &super::draw::RenderPassRef<'a>,
) -> Result<vk::SampleCountFlags> {
    if pass.extent.contains(&0)
        || pass.layers == 0
        || pass.color_slot_count() > device.limits().max_color_attachments as usize
        || pass.extent[0] > device.limits().max_framebuffer_width
        || pass.extent[1] > device.limits().max_framebuffer_height
        || pass.layers > device.limits().max_framebuffer_layers
    {
        return Err(Error::Message(
            "invalid graphics rendering area/attachments".into(),
        ));
    }
    let mut samples = None;
    let mut color_slots: smallvec::SmallVec<[bool; 8]> =
        smallvec::smallvec![false; pass.color_slot_count()];
    for (index, color) in pass.colors.iter().enumerate() {
        if std::mem::replace(&mut color_slots[color.slot as usize], true) {
            return Err(Error::Message(
                "duplicate graphics color attachment slot".into(),
            ));
        }
        validate_attachment(
            &color.view,
            pass,
            vk::ImageUsageFlags::COLOR_ATTACHMENT,
            vk::ImageAspectFlags::COLOR,
        )?;
        if let Some(previous) = pass.colors[..index]
            .iter()
            .find(|previous| previous.view.overlaps_attachment(&color.view, pass.layers))
        {
            let write_masks = [previous.slot, color.slot].map(|slot| {
                pass.draws
                    .iter()
                    .fold(vk::ColorComponentFlags::empty(), |mask, draw| {
                        mask | draw
                            .state
                            .source
                            .blend
                            .get(slot as usize)
                            .map_or(vk::ColorComponentFlags::RGBA, |blend| blend.write_mask)
                    })
            });
            return Err(Error::Message(format!(
                "graphics attachments alias one image: color slots {} and {}, same view {}, draws {}, draw write mask bits [0x{:x}, 0x{:x}], subresources {:?} and {:?}, rendering layers {}",
                previous.slot,
                color.slot,
                Arc::ptr_eq(&previous.view, &color.view),
                pass.draws.len(),
                write_masks[0].as_raw(),
                write_masks[1].as_raw(),
                previous.view.range,
                color.view.range,
                pass.layers,
            )));
        }
        if let Some(previous) = samples
            && previous != color.view.image.info.samples
        {
            return Err(Error::Message(
                "graphics attachment sample counts differ".into(),
            ));
        }
        samples = Some(color.view.image.info.samples);
    }
    if let Some(depth) = &pass.depth_stencil {
        validate_attachment(
            depth.view,
            pass,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            depth.view.range.aspect_mask,
        )?;
        if !depth
            .view
            .range
            .aspect_mask
            .intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
            || pass
                .colors
                .iter()
                .any(|previous| previous.view.overlaps_attachment(depth.view, pass.layers))
            || depth
                .clear_depth
                .is_some_and(|v| !v.is_finite() || !(0.0..=1.0).contains(&v))
        {
            return Err(Error::Message(
                "invalid graphics depth/stencil attachment".into(),
            ));
        }
        if let Some(previous) = samples
            && previous != depth.view.image.info.samples
        {
            return Err(Error::Message(
                "graphics attachment sample counts differ".into(),
            ));
        }
        samples = Some(depth.view.image.info.samples);
    }
    Ok(samples.unwrap_or(vk::SampleCountFlags::TYPE_1))
}

/// Begins rendering for `pass` and, with `counted`, the guest counter
/// segments of the new instance.
///
/// # Safety
///
/// As `begin_rendering`; `counted` belongs to the lease of `command` and
/// `queries` are the open queries of its rendering scope, none open now.
unsafe fn begin_counted_rendering(
    device: &Device,
    command: vk::CommandBuffer,
    pass: &super::draw::RenderPassRef<'_>,
    clear: bool,
    counted: Option<&mut super::counter::CountedRendering<'_>>,
    queries: &mut super::counter::RenderingQueries,
) -> Result<()> {
    // SAFETY: Forwarded from this function's contract; segments prepare
    // outside rendering and begin inside the instance that just began.
    unsafe {
        if let Some(counted) = counted {
            counted.plan.prepare_segments(counted.arena, command)?;
            begin_rendering(device, command, pass, clear);
            counted.plan.begin_segments(device, command, queries);
        } else {
            begin_rendering(device, command, pass, clear);
        }
    }
    Ok(())
}

unsafe fn begin_rendering(
    device: &Device,
    command: vk::CommandBuffer,
    pass: &super::draw::RenderPassRef<'_>,
    clear: bool,
) {
    // Native attachment indices are fragment output locations. A null slot
    // preserves an unbound guest slot without a dummy image or remapped outputs.
    let mut attachments: smallvec::SmallVec<[vk::RenderingAttachmentInfo<'_>; 8]> = smallvec::smallvec![
        vk::RenderingAttachmentInfo::default()
            .load_op(vk::AttachmentLoadOp::DONT_CARE)
            .store_op(vk::AttachmentStoreOp::DONT_CARE);
        pass.color_slot_count()
    ];
    for color in pass.colors {
        let mut info = vk::RenderingAttachmentInfo::default()
            .image_view(color.view.handle)
            .image_layout(vk::ImageLayout::GENERAL)
            .load_op(if clear && color.clear.is_some() {
                vk::AttachmentLoadOp::CLEAR
            } else {
                vk::AttachmentLoadOp::LOAD
            })
            .store_op(vk::AttachmentStoreOp::STORE);
        if let Some(value) = color.clear {
            info = info.clear_value(vk::ClearValue { color: value });
        }
        attachments[color.slot as usize] = info;
    }
    let mut depth_info = None;
    let mut stencil_info = None;
    if let Some(depth) = &pass.depth_stencil {
        let base = vk::RenderingAttachmentInfo::default()
            .image_view(depth.view.handle)
            .image_layout(vk::ImageLayout::GENERAL)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: depth.clear_depth.unwrap_or(0.0),
                    stencil: depth.clear_stencil.unwrap_or(0),
                },
            });
        if depth
            .view
            .range
            .aspect_mask
            .contains(vk::ImageAspectFlags::DEPTH)
        {
            depth_info = Some(base.load_op(if clear && depth.clear_depth.is_some() {
                vk::AttachmentLoadOp::CLEAR
            } else {
                vk::AttachmentLoadOp::LOAD
            }));
        }
        if depth
            .view
            .range
            .aspect_mask
            .contains(vk::ImageAspectFlags::STENCIL)
        {
            stencil_info = Some(base.load_op(if clear && depth.clear_stencil.is_some() {
                vk::AttachmentLoadOp::CLEAR
            } else {
                vk::AttachmentLoadOp::LOAD
            }));
        }
    }
    let mut rendering = vk::RenderingInfo::default()
        .render_area(vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: vk::Extent2D {
                width: pass.extent[0],
                height: pass.extent[1],
            },
        })
        .layer_count(pass.layers)
        .color_attachments(&attachments);
    if let Some(ref depth) = depth_info {
        rendering = rendering.depth_attachment(depth);
    }
    if let Some(ref stencil) = stencil_info {
        rendering = rendering.stencil_attachment(stencil);
    }
    unsafe {
        device.raw.cmd_begin_rendering(command, &rendering);
    }
}
/// # Safety
/// The record_pass_in_scope emission contract applies: command records on device
/// through its lease, rendering is active, and validated native draw state is
/// bound. Index and indirect ranges are bounded by BufferRange::new and carry
/// their usage; a resolved index slice preserves logical size/addressing, and
/// its offset alignment is the guest's. Every selected backing
/// stays retained through completion.
pub(crate) unsafe fn record_draw(
    device: &Device,
    command: vk::CommandBuffer,
    draw: &DrawCommand<BufferRange>,
    resolved_indices: Option<&super::BufferRange>,
    emitted: &mut super::state::EmittedState,
) {
    // SAFETY: The caller establishes the record_pass_in_scope emission contract
    // for these logical arguments and their optional resolved index backing.
    unsafe {
        if let DrawCommand::Indexed {
            indices,
            index_type,
            ..
        }
        | DrawCommand::IndexedIndirect {
            indices,
            index_type,
            ..
        }
        | DrawCommand::IndexedIndirectCount {
            indices,
            index_type,
            ..
        } = draw
        {
            emitted.bind_index_buffer(
                device,
                command,
                resolved_indices.unwrap_or(indices),
                *index_type,
            );
        }
        match draw {
            DrawCommand::MeshTasks { groups } => device
                .mesh_shader
                .as_ref()
                .expect("mesh programs are created only with VK_EXT_mesh_shader")
                .cmd_draw_mesh_tasks(command, *groups, 1, 1),
            DrawCommand::MeshTasksIndirect { commands } => device
                .mesh_shader
                .as_ref()
                .expect("mesh programs are created only with VK_EXT_mesh_shader")
                .cmd_draw_mesh_tasks_indirect(
                    command,
                    commands.buffer.inner.handle,
                    commands.offset,
                    1,
                    size_of::<vk::DrawMeshTasksIndirectCommandEXT>() as u32,
                ),
            DrawCommand::Direct {
                vertices,
                instances,
                first_vertex,
                first_instance,
            } => device.raw.cmd_draw(
                command,
                *vertices,
                *instances,
                *first_vertex,
                *first_instance,
            ),
            DrawCommand::Indexed {
                count,
                instances,
                first_index,
                vertex_offset,
                first_instance,
                ..
            } => {
                device.raw.cmd_draw_indexed(
                    command,
                    *count,
                    *instances,
                    *first_index,
                    *vertex_offset,
                    *first_instance,
                );
            }
            DrawCommand::Indirect {
                commands,
                count,
                stride,
            } => device.raw.cmd_draw_indirect(
                command,
                commands.buffer.inner.handle,
                commands.offset,
                *count,
                *stride,
            ),
            DrawCommand::IndexedIndirect {
                commands,
                count,
                stride,
                ..
            } => {
                device.raw.cmd_draw_indexed_indirect(
                    command,
                    commands.buffer.inner.handle,
                    commands.offset,
                    *count,
                    *stride,
                );
            }
            DrawCommand::IndirectCount {
                commands,
                count,
                max_count,
                stride,
            } => {
                device.raw.cmd_draw_indirect_count(
                    command,
                    commands.buffer.inner.handle,
                    commands.offset,
                    count.buffer.inner.handle,
                    count.offset,
                    *max_count,
                    *stride,
                );
            }
            DrawCommand::IndexedIndirectCount {
                commands,
                count,
                max_count,
                stride,
                ..
            } => {
                device.raw.cmd_draw_indexed_indirect_count(
                    command,
                    commands.buffer.inner.handle,
                    commands.offset,
                    count.buffer.inner.handle,
                    count.offset,
                    *max_count,
                    *stride,
                );
            }
        }
    }
}

fn effective_logic_op(
    device: &Device,
    pass: &super::draw::RenderPassRef<'_>,
    draw: super::draw::DrawRef<'_>,
) -> bool {
    // Disable requested logic operations when every active color format
    // is float or sRGB, except on NVIDIA. Inactive MRT slots do not affect this.
    draw.state.logic_op.is_some()
        && (device.capabilities().vendor == crate::capabilities::Vendor::Nvidia
            || pass.colors.is_empty()
            || pass
                .colors
                .iter()
                .any(|color| !super::image_format::float_or_srgb(color.view.format())))
}

#[cfg(test)]
mod continuation_tests {
    use super::*;
    use crate::graphics::RenderPass;
    use crate::{
        Instance, command_trace,
        graphics::*,
        resources::{Commands, Fence, FencePurpose},
    };
    use descriptor::{
        DescriptorResolver, DescriptorSetUpdater, PreparedDescriptors, TemplateElement,
    };

    /// Resolves elements in place; the fixtures retain every owner until
    /// their fence.
    struct Retained;
    impl DescriptorResolver for Retained {
        fn retain_program(&mut self, _: &Arc<ShaderProgram>) -> Result<()> {
            Ok(())
        }
        fn retain_array(
            &mut self,
            _: &DescriptorDeclaration,
            _: &Arc<descriptor::RetainedArray>,
            _: buffer_uses::Access,
        ) -> Result<()> {
            Ok(())
        }
        fn resolve(
            &mut self,
            _: &DescriptorDeclaration,
            element: descriptor::ElementRef<'_>,
            _: buffer_uses::Access,
        ) -> Result<TemplateElement> {
            Ok(TemplateElement::of(element))
        }
    }

    #[test]
    #[ignore = "requires Vulkan shader objects and synchronization validation"]
    fn recording_calls_share_rendering_and_transfer_visibility() {
        let instance = Instance::new(&[], true).unwrap();
        let log = instance.validation_log();
        let (device, mut queue) = Device::headless(&instance).unwrap();
        let upload_domain = crate::graphics::MemoryAllocationDomain::new(
            device.clone(),
            crate::graphics::MemoryPoolClass::Buffer,
            Default::default(),
        );
        let source = |stage, bytes: &[u8]| {
            // Maintained fullscreen shaders have no descriptor accesses.
            unsafe {
                StageSource::new(
                    stage,
                    bytes
                        .chunks_exact(4)
                        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                        .collect(),
                )
            }
            .unwrap()
        };
        let program = ShaderProgram::new(
            device.clone(),
            vec![
                source(
                    vk::ShaderStageFlags::VERTEX,
                    include_bytes!("../../shaders/fullscreen.vert.spv"),
                ),
                source(
                    vk::ShaderStageFlags::FRAGMENT,
                    include_bytes!("../../shaders/overlay.frag.spv"),
                ),
            ],
            ShaderLayout {
                descriptors: vec![],
                push_constants: vec![
                    vk::PushConstantRange::default()
                        .stage_flags(vk::ShaderStageFlags::FRAGMENT)
                        .size(16),
                ],
            },
        )
        .unwrap();
        let view = crate::image_fixture::create(&queue, ImageInfo::color([2, 1]), &[], false)
            .unwrap()
            .full_view()
            .unwrap();
        let make_pass = |color: [f32; 4], clear| RenderPass {
            extent: [2, 1],
            layers: 1,
            color_slots: 1,
            colors: vec![ColorAttachment {
                slot: 0,
                view: view.clone(),
                clear,
            }],
            depth_stencil: None,
            transform_feedback: vec![],
            draws: vec![Draw {
                program: program.clone(),
                state: RenderState::new([2, 1], 1),
                descriptors: vec![].into(),
                vertex_buffers: vec![],
                attributes: vec![],
                push_constants: vec![PushConstants {
                    stages: vk::ShaderStageFlags::FRAGMENT,
                    offset: 0,
                    bytes: color.into_iter().flat_map(f32::to_le_bytes).collect(),
                }],
                command: DrawCommand::Direct {
                    vertices: 3,
                    instances: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
            }],
        };
        let first = make_pass(
            [1., 0., 0., 1.],
            Some(vk::ClearColorValue { float32: [0.; 4] }),
        );
        let mut second = make_pass([0., 0., 1., 1.], None);
        second.draws[0].state.scissors[0].offset.x = 1;
        second.draws[0].state.scissors[0].extent.width = 1;
        let parameters = upload_domain
            .upload(
                &[3u32, 1, 0, 0]
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let indirect = upload_domain.upload(&[0; 16]).unwrap();
        let copy = RenderCommand::CopyBuffer {
            source: BufferRange::new(parameters, 0, 16).unwrap(),
            destination: BufferRange::new(indirect.clone(), 0, 16).unwrap(),
        };
        second.draws[0].command = DrawCommand::Indirect {
            commands: BufferRange::new(indirect, 0, 16).unwrap(),
            count: 1,
            stride: 16,
        };
        let commands = Commands::new(&queue, 1).unwrap();
        let command = commands.buffers[0];
        let output = upload_domain.upload(&[0; 8]).unwrap();
        let fence = Fence::new(device.clone(), false, FencePurpose::Render).unwrap();
        let mut descriptors = PreparedDescriptors::default();
        let mut updater = DescriptorSetUpdater::default();
        let mut sets = crate::descriptor_pool::DescriptorSetCache::default();
        let mut uploads = Vec::new();
        let mut scope = RenderingScope::default();
        unsafe {
            device
                .raw
                .begin_command_buffer(command, &vk::CommandBufferBeginInfo::default())
                .unwrap();
        }
        unsafe {
            scope
                .barriers
                .before_transfer(&device, command, std::slice::from_ref(&copy));
            if let RenderCommand::CopyBuffer {
                source,
                destination,
            } = &copy
            {
                device.raw.cmd_copy_buffer(
                    command,
                    source.buffer.inner.handle,
                    destination.buffer.inner.handle,
                    &[vk::BufferCopy::default().size(16)],
                );
            }
            scope
                .barriers
                .after_transfer(&device, command, std::slice::from_ref(&copy));
        }
        let mut helper = make_pass([0., 1., 0., 1.], None);
        helper.draws[0].state.cull = vk::CullModeFlags::FRONT_AND_BACK;
        // A helper changes dynamic state, then an ordinary draw restores it.
        // Repeating the final draw must also preserve the unchanged state.
        for pass in [&first, &helper, &second, &second] {
            descriptors.clear();
            for draw in &pass.draws {
                updater.set_table(&draw.descriptors).unwrap();
                updater.signal_all();
                updater
                    .update(
                        &draw.program,
                        &commands,
                        &mut sets,
                        &mut Retained,
                        &mut descriptors,
                    )
                    .unwrap();
            }
            // SAFETY: The emission contract holds under recording; this fixture
            // retains its validated inputs and native owners until the fence.
            record_pass_in_scope(
                &device,
                command,
                &pass.borrow(),
                &descriptors,
                &updater,
                &vec![None; pass.draws.len()],
                &mut uploads,
                None,
                &mut scope,
                PassPipeline::Renderer,
                None,
                // SAFETY: The fixture owns the canonical main queue.
                crate::graphics::render_access(None, &mut queue).unwrap(),
            )
            .unwrap();
            assert!(
                scope.is_active(),
                "native rendering remains open between recording calls"
            );
        }
        let mut clear_boundary = second;
        clear_boundary.colors[0].clear = Some(vk::ClearColorValue { float32: [0.; 4] });
        assert!(!scope.can_continue(&clear_boundary.borrow()));
        let read = RenderCommand::CopyImageToBuffer {
            source: view.clone(),
            destination: BufferRange::new(output.clone(), 0, 8).unwrap(),
            source_offset: [0; 3],
            extent: [2, 1, 1],
            row_length: 0,
            image_height: 0,
        };
        unsafe {
            scope.end(
                &device,
                command,
                crate::graphics::render_access(None, &mut queue),
            );
            scope
                .barriers
                .before_transfer(&device, command, std::slice::from_ref(&read));
            super::super::transfer_record::TransferHazards::before(
                &mut scope.barriers,
                &device,
                command,
                &view.image,
                super::super::hazards::transfer_range([
                    super::super::transfer::copy_region(&view).image_subresource
                ]),
                false,
            );
            device.raw.cmd_copy_image_to_buffer(
                command,
                view.image.handle,
                vk::ImageLayout::GENERAL,
                output.inner.handle,
                &[super::super::transfer::copy_region(&view)],
            );
            device.raw.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ)],
                &[],
                &[],
            );
            device.raw.end_command_buffer(command).unwrap();
            device
                .raw
                .queue_submit(
                    *queue.lock(),
                    &[vk::SubmitInfo::default().command_buffers(&[command])],
                    fence.handle,
                )
                .unwrap();
        }
        fence.wait().unwrap();
        assert_eq!(
            output.inner.read().unwrap(),
            [255, 0, 0, 255, 0, 0, 255, 255]
        );
        drop((
            read,
            copy,
            clear_boundary,
            descriptors,
            uploads,
            commands,
            fence,
            output,
            upload_domain,
            first,
            view,
            program,
            queue,
            device,
            instance,
        ));
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }
    #[test]
    #[ignore = "requires Vulkan shader objects and synchronization validation"]
    fn feedback_captures_append_across_rendering_ends() {
        feedback_capture_case(true, false);
    }
    #[test]
    #[ignore = "requires Vulkan shader objects and synchronization validation"]
    fn trusted_feedback_output_is_visible_to_a_shader_consumer() {
        feedback_capture_case(false, false);
    }
    #[test]
    #[ignore = "requires Vulkan shader objects and synchronization validation"]
    fn guest_feedback_split_resumes_without_rebinding_buffers() {
        feedback_capture_case(true, true);
    }
    /// One command buffer recording render passes whose transform feedback
    /// the host reads once `submit` returns.
    struct FeedbackRecording {
        commands: Commands,
        fence: Fence,
        scope: RenderingScope,
        descriptors: PreparedDescriptors,
        updater: DescriptorSetUpdater,
        sets: crate::descriptor_pool::DescriptorSetCache,
        uploads: Vec<Arc<NativeBuffer>>,
    }
    impl FeedbackRecording {
        fn begin(device: &Arc<Device>, queue: &crate::Queue) -> Self {
            let commands = Commands::new(queue, 1).unwrap();
            // SAFETY: The leased command buffer is initial.
            unsafe {
                device
                    .raw
                    .begin_command_buffer(
                        commands.buffers[0],
                        &vk::CommandBufferBeginInfo::default(),
                    )
                    .unwrap();
            }
            Self {
                commands,
                fence: Fence::new(device.clone(), false, FencePurpose::Render).unwrap(),
                scope: RenderingScope::default(),
                descriptors: PreparedDescriptors::default(),
                updater: DescriptorSetUpdater::default(),
                sets: Default::default(),
                uploads: Vec::new(),
            }
        }
        /// Prepares the descriptors of `pass` and records it in the current
        /// rendering scope.
        fn record(&mut self, device: &Arc<Device>, queue: &mut crate::Queue, pass: &RenderPass) {
            self.descriptors.clear();
            for draw in &pass.draws {
                self.updater.set_table(&draw.descriptors).unwrap();
                self.updater.signal_all();
                self.updater
                    .update(
                        &draw.program,
                        &self.commands,
                        &mut self.sets,
                        &mut Retained,
                        &mut self.descriptors,
                    )
                    .unwrap();
            }
            // SAFETY: The emission contract holds under recording; the
            // fixtures retain their inputs and native owners until the fence.
            record_pass_in_scope(
                device,
                self.commands.buffers[0],
                &pass.borrow(),
                &self.descriptors,
                &self.updater,
                &vec![None; pass.draws.len()],
                &mut self.uploads,
                None,
                &mut self.scope,
                PassPipeline::Renderer,
                None,
                // SAFETY: The fixture owns the canonical main queue.
                crate::graphics::render_access(None, queue).unwrap(),
            )
            .unwrap();
        }
        fn end_rendering(&mut self, device: &Arc<Device>, queue: &mut crate::Queue) {
            // SAFETY: The command buffer is recording on this device.
            unsafe {
                self.scope.end(
                    device,
                    self.commands.buffers[0],
                    crate::graphics::render_access(None, queue),
                );
            }
        }
        /// Makes feedback writes visible to the host, submits and waits.
        fn submit(self, device: &Arc<Device>, queue: &crate::Queue) {
            let command = self.commands.buffers[0];
            // SAFETY: The recording ended rendering; the fixture retains every
            // recorded owner until the fence.
            unsafe {
                device.raw.cmd_pipeline_barrier(
                    command,
                    vk::PipelineStageFlags::TRANSFORM_FEEDBACK_EXT,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &[vk::MemoryBarrier::default()
                        .src_access_mask(
                            vk::AccessFlags::TRANSFORM_FEEDBACK_WRITE_EXT
                                | vk::AccessFlags::TRANSFORM_FEEDBACK_COUNTER_WRITE_EXT,
                        )
                        .dst_access_mask(vk::AccessFlags::HOST_READ)],
                    &[],
                    &[],
                );
                device.raw.end_command_buffer(command).unwrap();
                device
                    .raw
                    .queue_submit(
                        *queue.lock(),
                        &[vk::SubmitInfo::default().command_buffers(&[command])],
                        self.fence.handle,
                    )
                    .unwrap();
            }
            self.fence.wait().unwrap();
        }
    }
    /// A vertex shader reading guest attribute 30 sees that attribute's data
    /// once its inputs are packed to host locations 0 and 1.
    #[test]
    #[ignore = "requires Vulkan shader objects and transform feedback"]
    fn packed_vertex_inputs_read_their_guest_attributes() {
        use rspirv::{
            binary::Assemble,
            dr::{Builder, Operand},
            spirv::*,
        };
        let instance = Instance::new(&[], true).unwrap();
        let log = instance.validation_log();
        let (device, mut queue) = Device::headless(&instance).unwrap();
        let upload_domain = crate::graphics::MemoryAllocationDomain::new(
            device.clone(),
            crate::graphics::MemoryPoolClass::Buffer,
            Default::default(),
        );
        // Guest attributes 0 and 30 are inputs; the position captures 30.
        let mut b = Builder::new();
        b.set_version(1, 3);
        b.capability(Capability::Shader);
        b.capability(Capability::TransformFeedback);
        b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
        let void = b.type_void();
        let float = b.type_float(32, None);
        let vector = b.type_vector(float, 4);
        let input = b.type_pointer(None, StorageClass::Input, vector);
        let inputs = [0, 30].map(|location| {
            let variable = b.variable(input, None, StorageClass::Input, None);
            b.decorate(
                variable,
                Decoration::Location,
                [Operand::LiteralBit32(location)],
            );
            variable
        });
        let output = b.type_pointer(None, StorageClass::Output, vector);
        let position = b.variable(output, None, StorageClass::Output, None);
        b.decorate(
            position,
            Decoration::BuiltIn,
            [Operand::BuiltIn(BuiltIn::Position)],
        );
        for (decoration, value) in [
            (Decoration::XfbBuffer, 0),
            (Decoration::XfbStride, 16),
            (Decoration::Offset, 0),
        ] {
            b.decorate(position, decoration, [Operand::LiteralBit32(value)]);
        }
        let function = b.type_function(void, []);
        let main = b
            .begin_function(void, None, FunctionControl::NONE, function)
            .unwrap();
        b.entry_point(
            ExecutionModel::Vertex,
            main,
            "main",
            [inputs[0], inputs[1], position],
        );
        b.execution_mode(main, ExecutionMode::Xfb, []);
        b.begin_block(None).unwrap();
        let value = b.load(vector, None, inputs[1], None, []).unwrap();
        b.store(position, value, None, []).unwrap();
        b.ret().unwrap();
        b.end_function().unwrap();
        // SAFETY: The module reads two vertex inputs and declares no resources.
        let vertex = unsafe {
            StageSource::new(vk::ShaderStageFlags::VERTEX, b.module().assemble().into())
                .unwrap()
                .with_transform_feedback(vec![TransformFeedbackBufferDeclaration {
                    buffer: 0,
                    stride: 16,
                    data_size: 16,
                }])
                .unwrap()
        };
        let program = ShaderProgram::new(
            device.clone(),
            vec![vertex],
            ShaderLayout {
                descriptors: vec![],
                push_constants: vec![],
            },
        )
        .unwrap();
        let attribute = |values: [f32; 4]| values.into_iter().flat_map(f32::to_le_bytes);
        let vertices = upload_domain
            .upload(
                &attribute([9.; 4])
                    .chain(attribute([1., 2., 3., 4.]))
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let output = upload_domain.upload(&[0xa5; 48]).unwrap();
        let cursor = super::super::submission::allocate_staging(
            &device,
            None,
            16,
            vk::BufferUsageFlags::TRANSFORM_FEEDBACK_COUNTER_BUFFER_EXT,
        )
        .unwrap();
        let mut state = RenderState::new([1, 1], 0);
        state.discard = true;
        let pass = RenderPass {
            extent: [1, 1],
            layers: 1,
            color_slots: 0,
            colors: vec![],
            depth_stencil: None,
            draws: vec![Draw {
                program,
                state,
                descriptors: vec![].into(),
                // Every vertex reads the same two attributes.
                vertex_buffers: vec![VertexBinding {
                    binding: 0,
                    range: BufferRange::new(vertices, 0, 32).unwrap(),
                    stride: 0,
                    rate: vk::VertexInputRate::VERTEX,
                    divisor: 1,
                }],
                attributes: [0, 30]
                    .into_iter()
                    .enumerate()
                    .map(|(index, location)| VertexAttribute {
                        location,
                        binding: 0,
                        format: vk::Format::R32G32B32A32_SFLOAT,
                        offset: index as u32 * 16,
                    })
                    .collect(),
                push_constants: vec![],
                command: DrawCommand::Direct {
                    vertices: 3,
                    instances: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
            }],
            transform_feedback: vec![TransformFeedbackSpan {
                draws: 0..1,
                buffers: [
                    Some(BufferRange::new(output.clone(), 0, 48).unwrap()),
                    None,
                    None,
                    None,
                ],
                binding: 0,
                cursor: Some(TransformFeedbackCursor {
                    range: BufferRange::new(cursor.clone(), 0, 16).unwrap(),
                    written: 0,
                }),
            }],
        };
        let mut recording = FeedbackRecording::begin(&device, &queue);
        recording.record(&device, &mut queue, &pass);
        recording.end_rendering(&device, &mut queue);
        recording.submit(&device, &queue);
        let expected: Vec<_> = attribute([1., 2., 3., 4.]).collect();
        assert_eq!(output.inner.read().unwrap(), expected.repeat(3));
        drop((pass, cursor, output, queue, device));
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }
    fn feedback_capture_case(guest: bool, split: bool) {
        use rspirv::{
            binary::Assemble,
            dr::{Builder, Operand},
            spirv::*,
        };
        let mut instance = Instance::new(&[], true).unwrap();
        if split {
            command_trace::install(&mut instance, command_trace::Calls::TransformFeedback);
        }
        let log = instance.validation_log();
        let (device, mut queue) = Device::headless(&instance).unwrap();
        let upload_domain = crate::graphics::MemoryAllocationDomain::new(
            device.clone(),
            crate::graphics::MemoryPoolClass::Buffer,
            Default::default(),
        );
        let mut b = Builder::new();
        b.set_version(1, 3);
        b.capability(Capability::Shader);
        b.capability(Capability::TransformFeedback);
        b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
        let void = b.type_void();
        let float = b.type_float(32, None);
        let vector = b.type_vector(float, 4);
        let pointer = b.type_pointer(None, StorageClass::Output, vector);
        let position = b.variable(pointer, None, StorageClass::Output, None);
        b.decorate(
            position,
            Decoration::BuiltIn,
            [Operand::BuiltIn(BuiltIn::Position)],
        );
        for (decoration, value) in [
            (Decoration::XfbBuffer, 0),
            (Decoration::XfbStride, 16),
            (Decoration::Offset, 0),
        ] {
            b.decorate(position, decoration, [Operand::LiteralBit32(value)]);
        }
        let one = b.constant_bit32(float, 1f32.to_bits());
        let value = b.constant_composite(vector, [one; 4]);
        let function = b.type_function(void, []);
        let main = b
            .begin_function(void, None, FunctionControl::NONE, function)
            .unwrap();
        b.entry_point(ExecutionModel::Vertex, main, "main", [position]);
        b.execution_mode(main, ExecutionMode::Xfb, []);
        b.begin_block(None).unwrap();
        b.store(position, value, None, []).unwrap();
        b.ret().unwrap();
        b.end_function().unwrap();
        let vertex = unsafe {
            StageSource::new(vk::ShaderStageFlags::VERTEX, b.module().assemble().into())
                .unwrap()
                .with_transform_feedback(vec![TransformFeedbackBufferDeclaration {
                    buffer: 0,
                    stride: 16,
                    data_size: 16,
                }])
                .unwrap()
        };
        let mut program = ShaderProgram::new(
            device.clone(),
            vec![vertex],
            ShaderLayout {
                descriptors: vec![],
                push_constants: vec![],
            },
        )
        .unwrap();
        Arc::get_mut(&mut program).unwrap().guest_barriers = guest;
        let output = upload_domain.upload(&[0xa5; 160]).unwrap();
        let cursor = super::super::submission::allocate_staging(
            &device,
            None,
            16,
            vk::BufferUsageFlags::TRANSFORM_FEEDBACK_COUNTER_BUFFER_EXT,
        )
        .unwrap();
        let mut state = RenderState::new([1, 1], 0);
        state.discard = true;
        let mut pass = RenderPass {
            extent: [1, 1],
            layers: 1,
            color_slots: 0,
            colors: vec![],
            depth_stencil: None,
            draws: vec![Draw {
                program,
                state,
                descriptors: vec![].into(),
                vertex_buffers: vec![],
                attributes: vec![],
                push_constants: vec![],
                command: DrawCommand::Direct {
                    vertices: 3,
                    instances: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
            }],
            transform_feedback: vec![TransformFeedbackSpan {
                draws: 0..1,
                buffers: [
                    Some(BufferRange::new(output.clone(), 0, 160).unwrap()),
                    None,
                    None,
                    None,
                ],
                binding: 0,
                cursor: Some(TransformFeedbackCursor {
                    range: BufferRange::new(cursor.clone(), 0, 16).unwrap(),
                    written: 0,
                }),
            }],
        };
        let mut recording = FeedbackRecording::begin(&device, &queue);
        let command = recording.commands.buffers[0];
        for capture in 0..if guest { 3 } else { 1 } {
            if capture != 0 {
                pass.transform_feedback[0].cursor.as_mut().unwrap().written = 1;
            }
            if capture == 1 {
                assert!(recording.scope.can_continue(&pass.borrow()));
                if split {
                    recording
                        .scope
                        .barriers
                        .queue_guest(super::super::hazards::GuestBarrier::All);
                }
            }
            if capture == 2 {
                recording.end_rendering(&device, &mut queue);
                assert!(recording.scope.transform_feedback.is_none());
                assert!(!recording.scope.can_continue(&pass.borrow()));
            }
            recording.record(&device, &mut queue, &pass);
            assert!(recording.scope.is_active());
            assert!(recording.scope.transform_feedback.is_some());
        }
        recording.end_rendering(&device, &mut queue);
        if !guest {
            let source = unsafe {
                StageSource::new(
                    vk::ShaderStageFlags::COMPUTE,
                    include_bytes!("../../shaders/compute-add.spv")
                        .chunks_exact(4)
                        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                        .collect::<Vec<_>>()
                        .into(),
                )
            }
            .unwrap();
            let program = ShaderProgram::new(
                device.clone(),
                vec![source],
                ShaderLayout {
                    descriptors: vec![DescriptorDeclaration {
                        set: 0,
                        binding: 0,
                        kind: vk::DescriptorType::STORAGE_BUFFER,
                        count: 1,
                        stages: vk::ShaderStageFlags::COMPUTE,
                        min_size: 160,
                    }],
                    push_constants: vec![],
                },
            )
            .unwrap();
            let dispatch = Dispatch {
                program,
                descriptors: vec![DescriptorBinding {
                    set: 0,
                    binding: 0,
                    elements: vec![DescriptorElement::Buffer(
                        BufferRange::new(output.clone(), 0, 160).unwrap(),
                    )],
                }]
                .into(),
                push_constants: vec![],
                command: DispatchCommand::Direct { groups: [40, 1, 1] },
            };
            let FeedbackRecording {
                commands,
                scope,
                descriptors,
                updater,
                sets,
                ..
            } = &mut recording;
            descriptors.clear();
            updater.set_table(&dispatch.descriptors).unwrap();
            updater.signal_all();
            updater
                .update(
                    &dispatch.program,
                    commands,
                    sets,
                    &mut Retained,
                    descriptors,
                )
                .unwrap();
            super::super::dispatch::record_dispatch(
                &device,
                command,
                &dispatch.borrow(),
                descriptors,
                &mut scope.barriers,
                // SAFETY: The fixture owns the canonical main queue.
                crate::graphics::render_access(None, &mut queue).unwrap(),
            )
            .unwrap();
            unsafe {
                scope.barriers.host_read(&device, command);
            }
        }
        recording.submit(&device, &queue);
        let bytes = output.inner.read().unwrap();
        // Each capture writes 48 bytes, and each appends to the previous one:
        // within rendering, across a split inside it and across its end. Every
        // end also writes the byte position that later captures and byte count
        // reports read.
        if guest {
            assert_eq!(&bytes[..144], &1f32.to_le_bytes().repeat(36));
            assert_eq!(&bytes[144..], &[0xa5; 16]);
        }
        if split {
            use command_trace::Event::{Begin, Bind, End};
            assert_eq!(
                command_trace::take(),
                [
                    Bind(0, 1),
                    Begin(0),
                    End(1),
                    Begin(1),
                    End(1),
                    Bind(0, 1),
                    Begin(1),
                    End(1)
                ]
            );
        } else if !guest {
            assert_eq!(
                &bytes[..48],
                &(1f32.to_bits() + 11).to_le_bytes().repeat(12)
            );
            assert_eq!(&bytes[48..], &(0xa5a5a5a5u32 + 11).to_le_bytes().repeat(28));
        }
        drop((pass, cursor, output, upload_domain, queue, device, instance));
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }
}
