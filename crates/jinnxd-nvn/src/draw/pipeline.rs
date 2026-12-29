//! A draw's fixed-function state: depth, stencil, rasterization and blending from the bound
//! state objects, the support data translated programs read, the vertex input, and the
//! graphics state translation depends on.
use super::{
    COLOR_TARGETS, Draw, DrawState, Pending, ResolvedRange, Scratch, VERTEX_ATTRIBUTES,
    VERTEX_STREAMS, known, word,
};
use crate::{
    pools::{Containment, PoolSpan, RangeAccess},
    rectangles::Origin,
    state,
    unsupported::unsupported,
};
use ash::vk;
use jinnxd_gpu::{HostDriverContext, HostDriverError};
use jinnxd_shader::{AlphaTest, GraphicsState, HostCapabilities, InputTopology, Tessellation};
use jinnxd_vulkan::{
    Format,
    driver::{DriverRange, DriverRecorder, DriverVertexBuffer, PushedValues, VertexChange},
    gal::{BlendDescriptor, PolygonModeMask, VertexAttribute},
    graphics::DepthMode,
};

/// The bound multisample object's flags and the independently set sample mask.
#[derive(Clone, Copy, PartialEq)]
pub(super) struct Multisample {
    flags: u32,
    mask: u32,
}
impl Default for Multisample {
    fn default() -> Self {
        Self {
            flags: state::multisample::DEFAULT_FLAGS as u32,
            mask: u32::MAX,
        }
    }
}
impl Multisample {
    pub(super) fn bind(&mut self, data: &[u8]) {
        self.flags = word(data, 0);
    }
    pub(super) fn flags(&self) -> u32 {
        self.flags
    }
    fn apply(&self, samples: u32, recorder: &mut DriverRecorder) -> Result<(), HostDriverError> {
        use state::multisample;
        let flags = self.flags;
        let color_samples = multisample::SAMPLES.of(flags);
        let raster_samples = multisample::RASTER_SAMPLES.of(flags);
        if (color_samples != samples && (samples > 1 || color_samples > 1))
            || (raster_samples != 0 && raster_samples != samples)
            || (samples > 1 && multisample::ENABLE.of(flags) == 0)
            || multisample::COVERAGE_TO_COLOR.of(flags) != 0
            || multisample::COVERAGE_MODULATION.of(flags) != 0
            || multisample::SAMPLE_LOCATIONS.of(flags) != 0
            || multisample::SAMPLE_LOCATIONS_GRID.of(flags) != 0
        {
            return Err(unsupported(
                "nvnCommandBufferBindMultisampleState",
                format!("multisampling ({flags:#x})"),
            ));
        }
        // The multisample object cannot force the alpha channel to one. The sample mask has
        // sixteen bits.
        recorder.set_multisample(
            jinnxd_shader::host_alpha_to_coverage(
                multisample::ALPHA_TO_COVERAGE.of(flags) != 0,
                multisample::ALPHA_TO_COVERAGE_DITHER.of(flags) != 0,
            ),
            false,
            u64::from(self.mask & u32::from(u16::MAX)),
        );
        Ok(())
    }
}

impl DrawState {
    /// Sets the depth bounds test's bounds, none when the test is disabled.
    ///
    /// # Errors
    /// Returns the unsupported error for an enabled test on a device without it.
    pub(crate) fn set_depth_bounds(
        &mut self,
        bounds: Option<[f32; 2]>,
    ) -> Result<(), HostDriverError> {
        if bounds.is_some() && !self.depth_bounds {
            return Err(unsupported(
                "nvnCommandBufferSetDepthBounds",
                "the depth bounds test",
            ));
        }
        let bits = |bounds: [f32; 2]| bounds.map(f32::to_bits);
        if self.queue.depth_bounds.map(bits) != bounds.map(bits) {
            self.queue.depth_bounds = bounds;
            self.sent.pending.insert(Pending::DEPTH_STENCIL);
        }
        Ok(())
    }
    pub(crate) fn set_patch_size(&mut self, size: u32) {
        if self.queue.patch_size != size {
            self.queue.patch_size = size;
            self.sent.pending.insert(Pending::RASTER);
        }
    }
    pub(crate) fn set_sample_mask(&mut self, mask: u32) {
        if self.queue.states.multisample.mask != mask {
            self.queue.states.multisample.mask = mask;
            self.sent.pending.insert(Pending::MULTISAMPLE);
        }
    }
    /// The support data of a draw: the bound targets' formats and blending, the window offset
    /// fragment coordinates count from, and the first instance.
    pub(super) fn set_support(&self, context: &mut HostDriverContext<'_>) {
        context.set_color_targets(std::array::from_fn(|target| {
            (self.queue.target_formats[target], self.blends(target))
        }));
        context.set_window_offset([0, 0]);
        context.set_first_instance_id(0);
        context.set_alpha_to_coverage_samples(self.queue.target_samples);
    }
    fn blends(&self, target: usize) -> bool {
        self.queue.states.color >> (state::color::BLEND_ENABLE_SHIFT + target as u32) & 1 != 0
    }

    /// Sends the draw's vertex buffers, and their vertex input, where a command or a pool
    /// change changed them since the last draw sent them.
    pub(super) fn send_vertices(
        &mut self,
        entry: &'static str,
        scratch: &mut Scratch,
        context: &mut HostDriverContext<'_>,
    ) -> Result<(), HostDriverError> {
        if self.pools.uses_segments() {
            self.note_segment_attention(scratch.vertex_input.streams);
        } else {
            self.note_pool_changes();
        }
        let input = self.sent.pending.take(Pending::VERTEX_INPUT);
        if !self.sent.pending.take(Pending::VERTEX_BUFFERS) && !input {
            if self.pools.is_resident() && !self.pools.uses_segments() {
                self.sync_vertex_buffers(scratch.vertex_input.streams)?;
            }
            return if scratch.gathered_vertices.is_empty() {
                Ok(())
            } else {
                self.refresh_gathered_vertices(entry, scratch, context)
            };
        }
        let translated = match input {
            true => {
                let host = self.shader_host();
                let bindings = self
                    .recorder
                    .as_ref()
                    .expect("the executor starts before drawing")
                    .device()
                    .limits()
                    .max_vertex_input_bindings;
                scratch
                    .vertex_input
                    .translate(&self.queue.attributes, &host, bindings)
            }
            false => Ok(()),
        };
        if let Err(error) = translated.and_then(|()| self.vertex_buffers(entry, scratch, context)) {
            self.sent.pending.insert(Pending::VERTEX_INPUT);
            return Err(error);
        }
        let change = if input {
            VertexChange::Input
        } else {
            VertexChange::Ranges
        };
        self.recorder().set_vertices(
            &scratch.vertex_buffers,
            &scratch.vertex_input.attributes,
            change,
        );
        Ok(())
    }

    fn refresh_gathered_vertices(
        &mut self,
        entry: &'static str,
        scratch: &mut Scratch,
        context: &mut HostDriverContext<'_>,
    ) -> Result<(), HostDriverError> {
        let mut changed = false;
        for &(binding, span) in &scratch.gathered_vertices {
            let range = match self.place_draw_buffer(span, entry, context) {
                Ok(range) => range,
                Err(error) => {
                    self.sent.pending.insert(Pending::VERTEX_BUFFERS);
                    return Err(error);
                }
            };
            let index = scratch
                .vertex_buffers
                .binary_search_by_key(&binding, |buffer| buffer.binding)
                .expect("a sent vertex binding");
            let buffer = &mut scratch.vertex_buffers[index];
            changed |= buffer.range != range;
            buffer.range = range;
        }
        if changed {
            self.recorder().set_vertices(
                &scratch.vertex_buffers,
                &scratch.vertex_input.attributes,
                VertexChange::Ranges,
            );
        }
        Ok(())
    }

    /// The buffers of the streams the vertex input reads, and the zero buffer its disabled
    /// attributes read. A stream without a buffer has no entry: the recorder refuses only a
    /// program that reads one of its attributes.
    fn vertex_buffers(
        &mut self,
        entry: &'static str,
        scratch: &mut Scratch,
        context: &mut HostDriverContext<'_>,
    ) -> Result<(), HostDriverError> {
        let Scratch {
            vertex_input,
            vertex_buffers,
            gathered_vertices,
            ..
        } = scratch;
        vertex_buffers.clear();
        gathered_vertices.clear();
        for stream in streams_of(vertex_input.streams) {
            let Some(span) = self.queue.vertex_buffers[stream] else {
                continue;
            };
            let (range, gathered) = self.vertex_range((stream, span), entry, context)?;
            let binding = stream as u32;
            if let Some(span) = gathered {
                gathered_vertices.push((binding, span));
            }
            let (stride, divisor) = self.queue.streams[stream];
            vertex_buffers.push(DriverVertexBuffer {
                binding,
                range,
                stride,
                rate: match divisor {
                    0 => vk::VertexInputRate::VERTEX,
                    _ => vk::VertexInputRate::INSTANCE,
                },
                divisor: divisor.max(1),
            });
        }
        if let Some(binding) = vertex_input.zero_binding {
            let position = vertex_buffers.partition_point(|buffer| buffer.binding < binding);
            vertex_buffers.insert(
                position,
                DriverVertexBuffer {
                    binding,
                    range: self.zero_buffer(context)?,
                    stride: 0,
                    rate: vk::VertexInputRate::VERTEX,
                    divisor: 1,
                },
            );
        }
        Ok(())
    }

    /// Resolves the vertex buffers again after a pool change or an update waiting over their
    /// bytes, which the ranges resolved through the pools follow.
    fn note_pool_changes(&mut self) {
        let generation = self.pools.generation();
        if self.sent.vertex_generation != generation {
            self.sent.vertex_generation = generation;
            self.sent.pending.insert(Pending::VERTEX_BUFFERS);
        }
        let updates = self.pools.updates();
        if self.sent.vertex_updates != updates {
            if self.vertex_buffers_updated(self.sent.vertex_updates) {
                self.sent.pending.insert(Pending::VERTEX_BUFFERS);
            }
            self.sent.vertex_updates = updates;
        }
    }

    /// Resolves the vertex buffers of the `used` streams again once attention was set on a unit
    /// of one of them since they were read. Segment ranges follow no pool change. A stream joins
    /// `used` only when the vertex input is translated again, which resolves every used stream
    /// through its units' attention bits, so attention set on a stream outside `used` is not
    /// missed.
    fn note_segment_attention(&mut self, used: u32) {
        let epoch = self.recording_epoch();
        if self.sent.vertex_read_epoch != epoch {
            self.sent.vertex_read_epoch = epoch;
            for stream in streams_of(used) {
                if let Some(span) = self.queue.vertex_buffers[stream] {
                    self.pools.record_segment_read(span, epoch);
                }
            }
        }
        let now = self.pools.attention_stamp();
        let since = std::mem::replace(&mut self.sent.vertex_attention, now);
        if since == now {
            return;
        }
        let attended = streams_of(used).any(|stream| {
            self.queue.vertex_buffers[stream]
                .is_some_and(|span| !self.pools.segment_unchanged_since(span, since))
        });
        if attended {
            self.sent.pending.insert(Pending::VERTEX_BUFFERS);
        }
    }

    /// Uploads the resident CPU writes to the vertex buffers of the `used` streams, which a draw
    /// reuses from an earlier one without resolving them again.
    fn sync_vertex_buffers(&mut self, used: u32) -> Result<(), HostDriverError> {
        let Some(recorder) = &mut self.recorder else {
            return Ok(());
        };
        for stream in streams_of(used) {
            if let Some(resolved) = &self.queue.vertex_ranges[stream] {
                resolved.sync_resident(&mut self.pools, recorder)?;
            }
        }
        Ok(())
    }

    /// The range of vertex stream `stream`'s buffer at `span`: resolved at the first draw after
    /// its bind, or again once it no longer stands (`ResolvedRange::stands`).
    fn vertex_range(
        &mut self,
        (stream, span): (usize, (u64, u64)),
        entry: &'static str,
        context: &mut HostDriverContext<'_>,
    ) -> Result<(DriverRange, Option<PoolSpan>), HostDriverError> {
        if let Some(range) =
            self.segment_buffer_range(span, Containment::Whole, RangeAccess::Read, entry, context)?
        {
            return Ok((range, None));
        }
        if let Some(resolved) = self.queue.vertex_ranges[stream].as_mut()
            && resolved.stands(&self.pools)
        {
            let recorder = self
                .recorder
                .as_mut()
                .expect("the executor starts before drawing");
            resolved.sync_resident(&mut self.pools, recorder)?;
            return Ok((resolved.range, None));
        }
        let span = self.pools.resolve_range(span, 1, entry)?;
        if span.is_composite() {
            let range = self.place_draw_buffer(span, entry, context)?;
            if self.pools.gathers(span) {
                return Ok((range, Some(span)));
            }
            self.queue.vertex_ranges[stream] =
                Some(ResolvedRange::composite(range, span, &self.pools));
            return Ok((range, None));
        }
        let range = self.place_buffer(span, RangeAccess::Read, entry, context)?;
        self.queue.vertex_ranges[stream] = Some(ResolvedRange::new(
            range,
            span.storage(),
            span.id,
            None,
            &self.pools,
        ));
        Ok((range, None))
    }
    /// Whether an update after the first `updates`, waiting for its commit, writes a bound
    /// vertex buffer's bytes: the draw resolves its range again, which commits the update.
    fn vertex_buffers_updated(&self, updates: u64) -> bool {
        self.queue
            .vertex_ranges
            .iter()
            .flatten()
            .any(|range| range.updated_since(&self.pools, updates))
    }

    /// Sends the pending pipeline state groups (`DEPTH_STENCIL`, `RASTER`, `MULTISAMPLE`,
    /// `COLOR_BLEND`) from the bound state objects and the command buffer's values.
    pub(super) fn set_pipeline_state(&mut self, pending: Pending) -> Result<(), HostDriverError> {
        use state::{depth_stencil, polygon};
        if pending.intersects(Pending::DEPTH_STENCIL) {
            let depth = word(&self.queue.states.depth_stencil, 0);
            let stencil = match depth_stencil::STENCIL_TEST.of(depth) {
                0 => None,
                _ => Some(self.stencil_faces()?),
            };
            let queue = &self.queue;
            let pipeline = self
                .recorder
                .as_mut()
                .expect("the executor starts before drawing");
            pipeline.set_depth_mode(queue.depth_mode);
            pipeline.set_depth_test(
                depth_stencil::DEPTH_TEST.of(depth) != 0,
                depth_stencil::DEPTH_WRITE.of(depth) != 0,
                known(
                    compare(depth_stencil::DEPTH_FUNCTION.of(depth)),
                    DEPTH_STENCIL,
                    "depth function",
                    depth_stencil::DEPTH_FUNCTION.of(depth),
                )?,
            );
            pipeline.set_depth_bounds(queue.depth_bounds);
            pipeline.set_stencil_test(stencil);
        }
        if pending.intersects(Pending::RASTER) {
            let queue = &self.queue;
            let pipeline = self
                .recorder
                .as_mut()
                .expect("the executor starts before drawing");
            pipeline.set_patch_size(queue.patch_size);
            pipeline.set_provoking_vertex(queue.provoking);
            let polygon = queue.states.polygon;
            pipeline.set_face_culling(match polygon::CULL_FACE.of(polygon) {
                0 => vk::CullModeFlags::NONE,
                1 => vk::CullModeFlags::FRONT,
                2 => vk::CullModeFlags::BACK,
                _ => vk::CullModeFlags::FRONT_AND_BACK,
            });
            // The native screen-Y control reverses front-face winding in upper-left mode.
            let clockwise =
                (polygon::FRONT_FACE.of(polygon) == 0) == (queue.origin == Origin::UpperLeft);
            pipeline.set_front_face(match clockwise {
                true => vk::FrontFace::CLOCKWISE,
                false => vk::FrontFace::COUNTER_CLOCKWISE,
            });
            let mode = match polygon::POLYGON_MODE.of(polygon) {
                0 => vk::PolygonMode::POINT,
                1 => vk::PolygonMode::LINE,
                2 => vk::PolygonMode::FILL,
                mode => return Err(unsupported(POLYGON, format!("polygon mode {mode}"))),
            };
            pipeline.set_polygon_mode(mode, mode);
            let offsets = polygon::OFFSET_ENABLES.of(polygon);
            pipeline.set_depth_bias(
                PolygonModeMask {
                    point: offsets & 1 != 0,
                    line: offsets & 2 != 0,
                    fill: offsets & 4 != 0,
                },
                queue.polygon_offset,
            );
        }
        if pending.intersects(Pending::MULTISAMPLE) {
            let queue = &self.queue;
            let pipeline = self
                .recorder
                .as_mut()
                .expect("the executor starts before drawing");
            queue
                .states
                .multisample
                .apply(queue.target_samples, pipeline)?;
        }
        if pending.intersects(Pending::COLOR_BLEND) {
            let blends: [bool; COLOR_TARGETS] = std::array::from_fn(|target| self.blends(target));
            let dirty_blends = self.sent.dirty_blends;
            let queue = &self.queue;
            let pipeline = self
                .recorder
                .as_mut()
                .expect("the executor starts before drawing");
            let mut masks = [vk::ColorComponentFlags::empty(); COLOR_TARGETS];
            for (target, mask) in masks.iter_mut().enumerate() {
                let bits = (queue.states.channel_mask >> (target * 4)) & 0xf;
                *mask = vk::ColorComponentFlags::from_raw(bits);
            }
            pipeline.set_color_masks(masks);
            pipeline.set_logic_op(logic_op(state::color::LOGIC_OP.of(queue.states.color)));
            let mut targets = dirty_blends;
            while targets != 0 {
                let target = targets.trailing_zeros() as usize;
                targets &= targets - 1;
                let blend = &queue.states.blend[target];
                if state::blend::ADVANCED_MODE.of(word(blend, 0)) != 0 {
                    return Err(unsupported(
                        "nvnCommandBufferBindBlendState",
                        "advanced blend equations",
                    ));
                }
                pipeline.set_blend_state(target, blend_descriptor(blends[target], blend))?;
            }
            self.sent.dirty_blends = 0;
        }
        Ok(())
    }
    /// The stencil test of the front and back faces from the depth-stencil state and the
    /// command buffer's reference and masks.
    fn stencil_faces(&self) -> Result<[vk::StencilOpState; 2], HostDriverError> {
        use state::depth_stencil::*;
        let operations = word(&self.queue.states.depth_stencil, STENCIL_WORD as usize);
        let [reference, write, compare_mask] = self.queue.stencil;
        let face = |face: usize| {
            let bits = operations >> (BACK_SHIFT * face as u32);
            let field = |shift: u32| (bits >> shift) & 0xf;
            let operation = |shift: u32| {
                known(
                    stencil_op(field(shift)),
                    DEPTH_STENCIL,
                    "stencil operation",
                    field(shift),
                )
            };
            Ok::<_, HostDriverError>(vk::StencilOpState {
                fail_op: operation(FAIL_SHIFT)?,
                pass_op: operation(DEPTH_PASS_SHIFT)?,
                depth_fail_op: operation(DEPTH_FAIL_SHIFT)?,
                compare_op: known(
                    compare(field(FUNCTION_SHIFT)),
                    DEPTH_STENCIL,
                    "stencil function",
                    field(FUNCTION_SHIFT),
                )?,
                compare_mask: compare_mask[face],
                write_mask: write[face],
                reference: reference[face],
            })
        };
        Ok([face(0)?, face(1)?])
    }
    /// The values a draw of primitive `mode` pushes beside its block addresses.
    pub(super) fn pushed_values(&self, mode: u64) -> PushedValues {
        // Quads and quad strips are drawn as pairs of triangles; a geometry stage sees the
        // quads' own ids.
        let halve = matches!(mode, 7 | 8) && self.queue.programs.shaders[2].is_none();
        PushedValues {
            point_size: self.queue.point_size.to_bits(),
            alpha_test_value: self.queue.alpha_test_value.to_bits(),
            flags: if halve {
                jinnxd_shader::blocks::HALVE_PRIMITIVE_ID
            } else {
                0
            },
        }
    }
}

/// The translation-visible graphics state maintained incrementally by state-binding commands.
/// Per-draw fields (`topology`, indirect draw parameters, `mesh`) are updated in place by
/// `prepare_draw`.
pub(super) struct IncrementalGraphics {
    pub(super) state: GraphicsState,
    /// Invalid raw alpha test function if `bind_color` bound an unsupported value.
    invalid_alpha_test: Option<u32>,
    /// Color targets whose bound blend state uses a dual-source blend factor, one bit each.
    dual_source_targets: u8,
    /// Color targets with blending enabled in the bound color state, one bit each.
    blend_enables: u8,
    /// Whether `attribute_types` must be computed once host capabilities are available.
    attributes_pending: bool,
    /// Generation of `state`, zero when modified since the last draw assigned one.
    pub(super) generation: u64,
}
impl IncrementalGraphics {
    /// The graphics state of bound `states`, depth mode `depth_mode` and color target formats
    /// `target_formats`, as the binds of each would set it. The attribute types follow at the
    /// first draw, which knows the host's capabilities.
    pub(super) fn new(
        states: &super::States,
        depth_mode: DepthMode,
        target_formats: &[Option<Format>; COLOR_TARGETS],
    ) -> Self {
        let mut graphics = Self {
            state: jinnxd_gpu::host_driver_initial_state(),
            invalid_alpha_test: None,
            dual_source_targets: 0,
            blend_enables: 0,
            attributes_pending: true,
            generation: 0,
        };
        graphics.set_depth_mode(depth_mode);
        graphics.set_multisample(states.multisample.flags);
        graphics.set_color(states.color);
        for (target, blend) in states.blend.iter().enumerate() {
            graphics.set_blend(target, blend);
        }
        graphics.set_target_formats(target_formats);
        graphics.generation = 0;
        graphics
    }
    pub(super) fn set_depth_mode(&mut self, mode: DepthMode) -> bool {
        let depth_mode = mode == DepthMode::MinusOneToOne;
        if self.state.depth_mode != depth_mode {
            self.state.depth_mode = depth_mode;
            self.generation = 0;
            return true;
        }
        false
    }
    pub(super) fn set_viewport_swizzle(&mut self, swizzle: u32) -> bool {
        if self.state.viewport_swizzle != swizzle {
            self.state.viewport_swizzle = swizzle;
            self.generation = 0;
            return true;
        }
        false
    }
    pub(super) fn set_multisample(&mut self, flags: u32) -> bool {
        use state::multisample;
        let alpha_to_coverage = multisample::ALPHA_TO_COVERAGE.of(flags) != 0;
        let alpha_to_coverage_dither = multisample::ALPHA_TO_COVERAGE_DITHER.of(flags) != 0;
        if self.state.alpha_to_coverage != alpha_to_coverage
            || self.state.alpha_to_coverage_dither != alpha_to_coverage_dither
        {
            self.state.alpha_to_coverage = alpha_to_coverage;
            self.state.alpha_to_coverage_dither = alpha_to_coverage_dither;
            self.generation = 0;
            return true;
        }
        false
    }
    pub(super) fn set_color(&mut self, color: u32) -> bool {
        use state::color;
        let mut changed = false;
        let raw = color::ALPHA_TEST.of(color);
        match alpha_test(raw) {
            Some(func) => {
                if self.invalid_alpha_test.is_some() || self.state.alpha_test != func {
                    self.invalid_alpha_test = None;
                    self.state.alpha_test = func;
                    changed = true;
                }
            }
            None => {
                if self.invalid_alpha_test != Some(raw) {
                    self.invalid_alpha_test = Some(raw);
                    changed = true;
                }
            }
        }
        self.blend_enables = ((color >> color::BLEND_ENABLE_SHIFT) & 0xff) as u8;
        let dual = (self.blend_enables & self.dual_source_targets) != 0;
        if self.state.dual_source_blend != dual {
            self.state.dual_source_blend = dual;
            changed = true;
        }
        if changed {
            self.generation = 0;
        }
        changed
    }
    pub(super) fn set_blend(&mut self, target: usize, bytes: &[u8; state::blend::SIZE]) -> bool {
        use state::blend::*;
        let factors = word(bytes, 4);
        let is_dual = [
            SOURCE_COLOR,
            DESTINATION_COLOR,
            SOURCE_ALPHA,
            DESTINATION_ALPHA,
        ]
        .iter()
        .any(|field| (0x10..=0x13).contains(&field.of(factors)));
        let bit = 1u8 << target;
        if is_dual {
            self.dual_source_targets |= bit;
        } else {
            self.dual_source_targets &= !bit;
        }
        let dual = (self.blend_enables & self.dual_source_targets) != 0;
        if self.state.dual_source_blend != dual {
            self.state.dual_source_blend = dual;
            self.generation = 0;
            return true;
        }
        false
    }
    pub(super) fn set_target_formats(&mut self, formats: &[Option<Format>; COLOR_TARGETS]) -> bool {
        let mut changed = false;
        for (output_type_at, &format) in self.state.fragment_output_types.iter_mut().zip(formats) {
            let next = output_type(format);
            if *output_type_at != next {
                *output_type_at = next;
                changed = true;
            }
        }
        if changed {
            self.generation = 0;
        }
        changed
    }
    pub(super) fn set_attributes(
        &mut self,
        old: &[u32; VERTEX_ATTRIBUTES],
        new: &[u32; VERTEX_ATTRIBUTES],
        host: Option<&HostCapabilities>,
    ) -> bool {
        let Some(host) = host else {
            self.attributes_pending = true;
            self.generation = 0;
            return true;
        };
        if self.attributes_pending {
            return self.recompute_attributes(new, host);
        }
        let mut changed = false;
        for ((attribute_type_at, &previous), &attribute) in
            self.state.attribute_types.iter_mut().zip(old).zip(new)
        {
            if previous != attribute {
                let next = attribute_type(attribute, host);
                if *attribute_type_at != next {
                    *attribute_type_at = next;
                    changed = true;
                }
            }
        }
        if changed {
            self.generation = 0;
        }
        changed
    }
    /// Sets the type of every attribute of `attributes` for `host`; returns whether one changed.
    fn recompute_attributes(
        &mut self,
        attributes: &[u32; VERTEX_ATTRIBUTES],
        host: &HostCapabilities,
    ) -> bool {
        let mut changed = false;
        for (attribute_type_at, &attribute) in self.state.attribute_types.iter_mut().zip(attributes)
        {
            let next = attribute_type(attribute, host);
            if *attribute_type_at != next {
                *attribute_type_at = next;
                changed = true;
            }
        }
        self.attributes_pending = false;
        if changed {
            self.generation = 0;
        }
        changed
    }
    /// Applies per-draw fields (`topology`, indirect draw parameters, `mesh`) and validates the
    /// alpha test function. Returns whether `generation` is zero and needs a fresh value.
    pub(super) fn prepare_draw(
        &mut self,
        attributes: &[u32; VERTEX_ATTRIBUTES],
        host: &HostCapabilities,
        topology: InputTopology,
        draw: Draw,
        mesh: Option<jinnxd_shader::MeshState>,
    ) -> Result<bool, HostDriverError> {
        if self.attributes_pending {
            self.recompute_attributes(attributes, host);
        }
        if let Some(raw) = self.invalid_alpha_test {
            return Err(unsupported(COLOR, format!("alpha test function {raw:?}")));
        }
        let constant_buffer_parameters = matches!(
            draw,
            Draw::Indirect {
                gpu_count: Some(_),
                ..
            }
        );
        let indirect_parameters = matches!(draw, Draw::Indirect { .. });
        if self.state.topology != topology
            || self.state.constant_buffer_draw_parameters != constant_buffer_parameters
            || self.state.indirect_draw_parameters != indirect_parameters
            || self.state.mesh != mesh
        {
            self.state.topology = topology;
            self.state.constant_buffer_draw_parameters = constant_buffer_parameters;
            self.state.indirect_draw_parameters = indirect_parameters;
            self.state.mesh = mesh;
            self.generation = 0;
        }
        Ok(self.generation == 0)
    }
}

/// The scalar kind a fragment output stores to a target of `format`: signed or unsigned
/// integer, else float.
fn output_type(format: Option<Format>) -> u8 {
    let Some(format) = format else {
        return 0;
    };
    use vk::Format as F;
    match format.vulkan() {
        F::R8_UINT
        | F::R8G8_UINT
        | F::R8G8B8A8_UINT
        | F::R16_UINT
        | F::R16G16_UINT
        | F::R16G16B16A16_UINT
        | F::R32_UINT
        | F::R32G32_UINT
        | F::R32G32B32A32_UINT => 2,
        F::R8_SINT
        | F::R8G8_SINT
        | F::R8G8B8A8_SINT
        | F::R16_SINT
        | F::R16G16_SINT
        | F::R16G16B16A16_SINT
        | F::R32_SINT
        | F::R32G32_SINT
        | F::R32G32B32A32_SINT => 1,
        _ => 0,
    }
}
/// The entries whose state objects the draws read, which a fault over their values names.
const DEPTH_STENCIL: &str = "nvnCommandBufferBindDepthStencilState";
const POLYGON: &str = "nvnCommandBufferBindPolygonState";
const COLOR: &str = "nvnCommandBufferBindColorState";
/// `NVNstencilOp`.
fn stencil_op(operation: u32) -> Option<vk::StencilOp> {
    Some(match operation {
        1 => vk::StencilOp::KEEP,
        2 => vk::StencilOp::ZERO,
        3 => vk::StencilOp::REPLACE,
        4 => vk::StencilOp::INCREMENT_AND_CLAMP,
        5 => vk::StencilOp::DECREMENT_AND_CLAMP,
        6 => vk::StencilOp::INVERT,
        7 => vk::StencilOp::INCREMENT_AND_WRAP,
        8 => vk::StencilOp::DECREMENT_AND_WRAP,
        _ => return None,
    })
}
/// `NVNlogicOp`; copy disables the logic operation.
fn logic_op(operation: u32) -> Option<vk::LogicOp> {
    Some(match operation {
        0 => vk::LogicOp::CLEAR,
        1 => vk::LogicOp::AND,
        2 => vk::LogicOp::AND_REVERSE,
        3 => return None,
        4 => vk::LogicOp::AND_INVERTED,
        5 => vk::LogicOp::NO_OP,
        6 => vk::LogicOp::XOR,
        7 => vk::LogicOp::OR,
        8 => vk::LogicOp::NOR,
        9 => vk::LogicOp::EQUIVALENT,
        10 => vk::LogicOp::INVERT,
        11 => vk::LogicOp::OR_REVERSE,
        12 => vk::LogicOp::COPY_INVERTED,
        13 => vk::LogicOp::OR_INVERTED,
        14 => vk::LogicOp::NAND,
        _ => vk::LogicOp::SET,
    })
}
/// `NVNdrawPrimitive`.
pub(super) fn topology(mode: u64) -> Option<jinnxd_vulkan::gal::PrimitiveTopology> {
    use jinnxd_vulkan::gal::PrimitiveTopology;
    Some(PrimitiveTopology::Native(match mode {
        0 => vk::PrimitiveTopology::POINT_LIST,
        1 => vk::PrimitiveTopology::LINE_LIST,
        2 => return Some(PrimitiveTopology::LineLoop),
        3 => vk::PrimitiveTopology::LINE_STRIP,
        5 => vk::PrimitiveTopology::TRIANGLE_STRIP,
        4 => vk::PrimitiveTopology::TRIANGLE_LIST,
        6 | 9 => vk::PrimitiveTopology::TRIANGLE_FAN,
        7 => return Some(PrimitiveTopology::Quads),
        8 => return Some(PrimitiveTopology::QuadStrip),
        10 => vk::PrimitiveTopology::LINE_LIST_WITH_ADJACENCY,
        11 => vk::PrimitiveTopology::LINE_STRIP_WITH_ADJACENCY,
        12 => vk::PrimitiveTopology::TRIANGLE_LIST_WITH_ADJACENCY,
        13 => vk::PrimitiveTopology::TRIANGLE_STRIP_WITH_ADJACENCY,
        14 => vk::PrimitiveTopology::PATCH_LIST,
        _ => return None,
    }))
}
/// `NVNdepthFunc` and the other comparisons, one-based from never.
pub(super) fn compare(function: u32) -> Option<vk::CompareOp> {
    Some(match function {
        1 => vk::CompareOp::NEVER,
        2 => vk::CompareOp::LESS,
        3 => vk::CompareOp::EQUAL,
        4 => vk::CompareOp::LESS_OR_EQUAL,
        5 => vk::CompareOp::GREATER,
        6 => vk::CompareOp::NOT_EQUAL,
        7 => vk::CompareOp::GREATER_OR_EQUAL,
        8 => vk::CompareOp::ALWAYS,
        _ => return None,
    })
}
fn alpha_test(function: u32) -> Option<AlphaTest> {
    Some(match function {
        1 => AlphaTest::Never,
        2 => AlphaTest::Less,
        3 => AlphaTest::Equal,
        4 => AlphaTest::LessOrEqual,
        5 => AlphaTest::Greater,
        6 => AlphaTest::NotEqual,
        7 => AlphaTest::GreaterOrEqual,
        8 => AlphaTest::Always,
        _ => return None,
    })
}
/// `NVNblendFunc`.
fn blend_factor(factor: u32) -> vk::BlendFactor {
    match factor {
        1 => vk::BlendFactor::ZERO,
        3 => vk::BlendFactor::SRC_COLOR,
        4 => vk::BlendFactor::ONE_MINUS_SRC_COLOR,
        5 => vk::BlendFactor::SRC_ALPHA,
        6 => vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        7 => vk::BlendFactor::DST_ALPHA,
        8 => vk::BlendFactor::ONE_MINUS_DST_ALPHA,
        9 => vk::BlendFactor::DST_COLOR,
        10 => vk::BlendFactor::ONE_MINUS_DST_COLOR,
        11 => vk::BlendFactor::SRC_ALPHA_SATURATE,
        0x10 => vk::BlendFactor::SRC1_COLOR,
        0x11 => vk::BlendFactor::ONE_MINUS_SRC1_COLOR,
        0x12 => vk::BlendFactor::SRC1_ALPHA,
        0x13 => vk::BlendFactor::ONE_MINUS_SRC1_ALPHA,
        0x61 => vk::BlendFactor::CONSTANT_COLOR,
        0x62 => vk::BlendFactor::ONE_MINUS_CONSTANT_COLOR,
        0x63 => vk::BlendFactor::CONSTANT_ALPHA,
        0x64 => vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA,
        _ => vk::BlendFactor::ONE,
    }
}
/// `NVNblendEquation`.
fn blend_op(equation: u32) -> vk::BlendOp {
    match equation {
        2 => vk::BlendOp::SUBTRACT,
        3 => vk::BlendOp::REVERSE_SUBTRACT,
        4 => vk::BlendOp::MIN,
        5 => vk::BlendOp::MAX,
        _ => vk::BlendOp::ADD,
    }
}
fn blend_descriptor(enable: bool, blend: &[u8; state::blend::SIZE]) -> BlendDescriptor {
    use state::blend::*;
    let (equations, factors) = (word(blend, 0), word(blend, 4));
    BlendDescriptor {
        enable,
        equation: vk::ColorBlendEquationEXT {
            src_color_blend_factor: blend_factor(SOURCE_COLOR.of(factors)),
            dst_color_blend_factor: blend_factor(DESTINATION_COLOR.of(factors)),
            color_blend_op: blend_op(COLOR_EQUATION.of(equations)),
            src_alpha_blend_factor: blend_factor(SOURCE_ALPHA.of(factors)),
            dst_alpha_blend_factor: blend_factor(DESTINATION_ALPHA.of(factors)),
            alpha_blend_op: blend_op(ALPHA_EQUATION.of(equations)),
        },
    }
}
/// The attribute type translation converts an enabled attribute's fetched value with.
fn attribute_type(word: u32, host: &HostCapabilities) -> u8 {
    use state::vertex_attribute::{ENABLED, FORMAT};
    if ENABLED.of(word) == 0 {
        return 0;
    }
    crate::formats::vertex_attribute(FORMAT.of(word))
        .map_or(0, |hardware| jinnxd_gpu::vertex_input(hardware, host).1)
}

/// The vertex attributes as translated at the last change of the bound attribute states;
/// draws that send only new buffer ranges reuse them.
#[derive(Default)]
pub(super) struct VertexInput {
    attributes: Vec<VertexAttribute>,
    /// The streams an enabled attribute reads, one bit each.
    streams: u32,
    /// The binding of the zero buffer the disabled attributes read, when one is disabled and the
    /// device has a binding for it.
    zero_binding: Option<u32>,
}
impl VertexInput {
    /// Translates the attribute states `words`, including defaults for omitted attributes, for
    /// a device with `bindings` vertex input bindings.
    fn translate(
        &mut self,
        words: &[u32; VERTEX_ATTRIBUTES],
        host: &HostCapabilities,
        bindings: u32,
    ) -> Result<(), HostDriverError> {
        use state::vertex_attribute::{ENABLED, FORMAT, OFFSET, STREAM};
        const ENTRY: &str = "nvnCommandBufferBindVertexAttribState";
        let beyond_device = |binding: u32| {
            unsupported(
                ENTRY,
                format!("vertex binding {binding}, beyond the device's {bindings}"),
            )
        };
        self.attributes.clear();
        self.streams = 0;
        self.zero_binding = None;
        for (location, &word) in words.iter().enumerate() {
            if ENABLED.of(word) == 0 {
                continue;
            }
            let hardware = known(
                crate::formats::vertex_attribute(FORMAT.of(word)),
                ENTRY,
                "vertex attribute format",
                FORMAT.of(word),
            )?;
            let (format, _) = jinnxd_gpu::vertex_input(hardware, host);
            let stream = STREAM.of(word) as usize;
            if stream >= VERTEX_STREAMS {
                return Err(unsupported(ENTRY, format!("vertex stream {stream}")));
            }
            if stream as u32 >= bindings {
                return Err(beyond_device(stream as u32));
            }
            self.streams |= 1 << stream;
            self.attributes.push(VertexAttribute {
                location: location as u32,
                binding: stream as u32,
                format,
                offset: OFFSET.of(word),
            });
        }
        if self.attributes.len() < words.len() {
            // At most thirty-one enabled attributes can use streams when one is omitted. Where
            // the enabled attributes use every binding of the device, the disabled ones name a
            // binding no buffer is bound at, and the recorder refuses a program that reads one.
            let binding = self.streams.trailing_ones();
            self.zero_binding = (binding < bindings).then_some(binding);
            for (location, &word) in words.iter().enumerate() {
                if ENABLED.of(word) == 0 {
                    self.attributes.push(VertexAttribute {
                        location: location as u32,
                        binding,
                        format: Format::R32Float,
                        offset: 0,
                    });
                }
            }
        }
        Ok(())
    }
}

/// The streams whose bits `mask` sets, in order.
fn streams_of(mut mask: u32) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        let stream = (mask != 0).then(|| mask.trailing_zeros() as usize)?;
        mask &= mask - 1;
        Some(stream)
    })
}

/// The primitives `NVNdrawPrimitive` `mode` gives a geometry stage; `tessellation` makes those of
/// patches.
pub(super) fn input_topology(mode: u64, tessellation: Tessellation) -> InputTopology {
    match mode {
        0 => InputTopology::Points,
        1..=3 => InputTopology::Lines,
        10 | 11 => InputTopology::LinesAdjacency,
        12 | 13 => InputTopology::TrianglesAdjacency,
        14 => tessellation.output_topology(),
        _ => InputTopology::Triangles,
    }
}
