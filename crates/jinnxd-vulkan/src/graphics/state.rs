use crate::{Error, Result, device::FragmentRate};
use ash::vk;
use smallvec::{SmallVec, smallvec};
use std::cell::Cell;
mod borrowed;
pub(crate) use borrowed::RenderStateRef;
use borrowed::ResolvedRenderState;
mod changes;
mod vertex_buffers;
use changes::StateArrayChanges;
use changes::viewports_equal;
pub(crate) use changes::{EffectiveState, EmittedState, equation_equal};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DepthMode {
    #[default]
    ZeroToOne,
    MinusOneToOne,
}

/// Advanced blending targets attachment zero and keeps the
/// destination premultiplied. Other attachments retain disabled blending.
/// Without enabled coherence, captures must not access a sample repeatedly
/// within one draw. The recorder orders separate captures without splitting
/// primitives or changing draw builtins.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdvancedBlendState {
    pub operation: vk::BlendOp,
    pub src_premultiplied: bool,
    pub overlap: vk::BlendOverlapEXT,
}

#[derive(Clone, Copy)]
pub(crate) struct SampleLocationProperties {
    pub counts: vk::SampleCountFlags,
    pub grid: [u32; 2],
    pub variable: bool,
}

/// Dynamic state captured by a graphics draw. The recorder retains emitted
/// values within each command buffer and restores changed state after helpers.
#[derive(Debug)]
pub(crate) struct RenderState {
    values: RenderStateValues,
    dirty: Cell<bool>,
}

impl std::ops::Deref for RenderState {
    type Target = RenderStateValues;
    fn deref(&self) -> &Self::Target {
        &self.values
    }
}
impl std::ops::DerefMut for RenderState {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.dirty.set(true);
        &mut self.values
    }
}

/// Scalar state and the arrays its render owner retains.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RenderStateValues<
    V = SmallVec<[vk::Viewport; 16]>,
    S = SmallVec<[vk::Rect2D; 16]>,
    B = SmallVec<[BlendAttachment; 8]>,
> {
    pub viewports: V,
    pub scissors: S,
    pub topology: vk::PrimitiveTopology,
    pub restart: bool,
    pub provoking: vk::ProvokingVertexModeEXT,
    pub cull: vk::CullModeFlags,
    pub front_face: vk::FrontFace,
    pub discard: bool,
    pub polygon: vk::PolygonMode,
    pub line_width: f32,
    pub depth_clamp: bool,
    pub depth_mode: DepthMode,
    pub depth_bias: Option<[f32; 3]>,
    pub depth_test: bool,
    pub depth_write: bool,
    pub depth_compare: vk::CompareOp,
    pub depth_bounds: Option<[f32; 2]>,
    pub stencil: Option<[vk::StencilOpState; 2]>,
    pub alpha_to_coverage: bool,
    pub alpha_to_one: bool,
    pub sample_mask: u64,
    pub sample_locations: [u64; 2],
    /// Requested operation; attachment formats and vendor policy determine enablement.
    pub logic_op: Option<vk::LogicOp>,
    pub blend: B,
    pub blend_constants: [f32; 4],
    pub advanced_blend: Option<AdvancedBlendState>,
    pub patch_control_points: u32,
}
impl<V, S, B> RenderStateValues<V, S, B> {
    /// Selects the front polygon mode, or the back mode when only front faces
    /// are culled, falling back to fill if non-solid modes are unavailable.
    /// Depth bias follows the topology for points and lines, and the selected
    /// polygon mode for triangles.
    pub(crate) fn update_polygon_mode_and_depth_bias(
        &mut self,
        polygon_modes: [ash::vk::PolygonMode; 2],
        depth_bias: (crate::gal::PolygonModeMask, [f32; 3]),
        fill_mode_non_solid: bool,
    ) {
        use ash::vk::{CullModeFlags, PolygonMode, PrimitiveTopology};
        let [front, back] = polygon_modes;
        let mut mode = if self.cull == CullModeFlags::FRONT {
            back
        } else {
            front
        };
        if !fill_mode_non_solid {
            mode = PolygonMode::FILL;
        }
        self.polygon = mode;
        let (enables, values) = depth_bias;
        let enabled = match self.topology {
            PrimitiveTopology::POINT_LIST => enables.point,
            PrimitiveTopology::LINE_LIST
            | PrimitiveTopology::LINE_STRIP
            | PrimitiveTopology::LINE_LIST_WITH_ADJACENCY
            | PrimitiveTopology::LINE_STRIP_WITH_ADJACENCY => enables.line,
            _ if mode == PolygonMode::POINT => enables.point,
            _ if mode == PolygonMode::LINE => enables.line,
            _ => enables.fill,
        };
        self.depth_bias = enabled.then_some(values);
    }
    fn with_arrays<V2, S2, B2>(
        &self,
        viewports: V2,
        scissors: S2,
        blend: B2,
    ) -> RenderStateValues<V2, S2, B2> {
        RenderStateValues {
            viewports,
            scissors,
            topology: self.topology,
            restart: self.restart,
            provoking: self.provoking,
            cull: self.cull,
            front_face: self.front_face,
            discard: self.discard,
            polygon: self.polygon,
            line_width: self.line_width,
            depth_clamp: self.depth_clamp,
            depth_mode: self.depth_mode,
            depth_bias: self.depth_bias,
            depth_test: self.depth_test,
            depth_write: self.depth_write,
            depth_compare: self.depth_compare,
            depth_bounds: self.depth_bounds,
            stencil: self.stencil,
            alpha_to_coverage: self.alpha_to_coverage,
            alpha_to_one: self.alpha_to_one,
            sample_mask: self.sample_mask,
            sample_locations: self.sample_locations,
            logic_op: self.logic_op,
            blend,
            blend_constants: self.blend_constants,
            advanced_blend: self.advanced_blend,
            patch_control_points: self.patch_control_points,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct BlendAttachment {
    pub enable: bool,
    pub equation: vk::ColorBlendEquationEXT,
    pub write_mask: vk::ColorComponentFlags,
}
impl BlendAttachment {
    const NEUTRAL: Self = Self {
        enable: false,
        equation: vk::ColorBlendEquationEXT {
            src_color_blend_factor: vk::BlendFactor::ONE,
            dst_color_blend_factor: vk::BlendFactor::ZERO,
            color_blend_op: vk::BlendOp::ADD,
            src_alpha_blend_factor: vk::BlendFactor::ONE,
            dst_alpha_blend_factor: vk::BlendFactor::ZERO,
            alpha_blend_op: vk::BlendOp::ADD,
        },
        write_mask: vk::ColorComponentFlags::RGBA,
    };
}
impl Default for BlendAttachment {
    fn default() -> Self {
        Self::NEUTRAL
    }
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct DrawState {
    pub topology: vk::PrimitiveTopology,
    pub colors: usize,
    pub depth: bool,
}
#[derive(Clone, Copy)]
pub(crate) struct BlendAttachments<'a> {
    values: &'a [BlendAttachment],
    count: usize,
}
impl<'a> BlendAttachments<'a> {
    pub(super) fn len(self) -> usize {
        self.count
    }
    fn is_empty(self) -> bool {
        self.count == 0
    }
    fn iter(self) -> impl ExactSizeIterator<Item = &'a BlendAttachment> + Clone {
        (0..self.count).map(move |i| self.values.get(i).unwrap_or(&BlendAttachment::NEUTRAL))
    }
}
impl std::ops::Index<usize> for BlendAttachments<'_> {
    type Output = BlendAttachment;
    fn index(&self, index: usize) -> &Self::Output {
        assert!(index < self.count);
        self.values.get(index).unwrap_or(&BlendAttachment::NEUTRAL)
    }
}
impl RenderState {
    pub(crate) fn borrow(&self) -> RenderStateRef<'_> {
        RenderStateRef::new(self)
    }
}

impl RenderState {
    pub fn new(extent: [u32; 2], colors: usize) -> Self {
        Self {
            dirty: Cell::new(true),
            values: RenderStateValues {
                viewports: smallvec![vk::Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: extent[0] as f32,
                    height: extent[1] as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }],
                scissors: smallvec![vk::Rect2D {
                    offset: vk::Offset2D::default(),
                    extent: vk::Extent2D {
                        width: extent[0],
                        height: extent[1],
                    },
                }],
                topology: vk::PrimitiveTopology::TRIANGLE_LIST,
                restart: false,
                provoking: vk::ProvokingVertexModeEXT::FIRST_VERTEX,
                cull: vk::CullModeFlags::NONE,
                front_face: vk::FrontFace::COUNTER_CLOCKWISE,
                discard: false,
                polygon: vk::PolygonMode::FILL,
                line_width: 1.0,
                depth_clamp: false,
                depth_mode: DepthMode::ZeroToOne,
                depth_bias: None,
                depth_test: false,
                depth_write: false,
                depth_compare: vk::CompareOp::ALWAYS,
                depth_bounds: None,
                stencil: None,
                alpha_to_coverage: false,
                alpha_to_one: false,
                sample_mask: u64::MAX,
                sample_locations: [0; 2],
                logic_op: None,
                blend: smallvec![BlendAttachment::default(); colors],
                blend_constants: [0.0; 4],
                advanced_blend: None,
                patch_control_points: 3,
            },
        }
    }
}

impl ResolvedRenderState<'_> {
    /// Decodes the guest's fixed 1x1 sample grid. A zero pattern or unsupported
    /// count uses default locations; custom patterns must be legal dynamic state.
    fn custom_sample_locations(
        &self,
        samples: vk::SampleCountFlags,
        properties: Option<&SampleLocationProperties>,
        decoded: &mut [vk::SampleLocationEXT; 16],
    ) -> Result<bool> {
        let Some(properties) = properties else {
            return Ok(false);
        };
        let count = samples.as_raw() as usize;
        if !matches!(count, 2 | 4 | 8 | 16)
            || !properties.counts.contains(samples)
            || self.sample_locations == [0; 2]
        {
            return Ok(false);
        }
        let standard: Option<&[u8]> = match count {
            2 => Some(&[0xcc, 0x44]),
            4 => Some(&[0x26, 0x6e, 0xa2, 0xea]),
            8 => Some(&[0x59, 0xb7, 0x9d, 0x35, 0xd3, 0x71, 0xfb, 0x1f]),
            _ => None,
        };
        let mut is_standard = standard.is_some();
        for (index, location) in decoded[..count].iter_mut().enumerate() {
            let packed = (self.sample_locations[index / 8] >> ((index % 8) * 8)) as u8;
            is_standard &= standard.is_some_and(|locations| locations[index] == packed);
            *location = vk::SampleLocationEXT {
                x: f32::from(packed & 15) / 16.0,
                y: f32::from(packed >> 4) / 16.0,
            };
        }
        if is_standard {
            return Ok(false);
        }
        // Fixed locations require legacy render-pass sample-location begin info,
        // which is not available in this full dynamic-rendering backend.
        if !properties.variable || properties.grid.contains(&0) {
            return Err(Error::Unsupported("dynamic custom sample locations"));
        }
        // Pass guest coordinates unchanged; Vulkan applies its coordinate
        // range and precision.
        Ok(true)
    }
    fn validate(&self, limits: &vk::PhysicalDeviceLimits) -> Result<()> {
        let invalid = |message: &str| Error::Message(message.into());
        if self.viewports.is_empty()
            || self.viewports.len() != self.scissors.len()
            || self.viewports.len() > limits.max_viewports as usize
            || self.blend.len() > limits.max_color_attachments as usize
        {
            return Err(invalid(
                "invalid graphics viewport/scissor/attachment count",
            ));
        }
        for v in self.viewports {
            if ![v.x, v.y, v.width, v.height, v.min_depth, v.max_depth]
                .iter()
                .all(|n| n.is_finite())
                || v.width <= 0.0
                || v.height == 0.0
                || v.width > limits.max_viewport_dimensions[0] as f32
                || v.height.abs() > limits.max_viewport_dimensions[1] as f32
                || v.x < limits.viewport_bounds_range[0]
                || v.x + v.width > limits.viewport_bounds_range[1]
                || v.y.min(v.y + v.height) < limits.viewport_bounds_range[0]
                || v.y.max(v.y + v.height) > limits.viewport_bounds_range[1]
                || !(0.0..=1.0).contains(&v.min_depth)
                || !(0.0..=1.0).contains(&v.max_depth)
            {
                return Err(invalid("invalid graphics viewport"));
            }
        }
        for s in self.scissors {
            if s.offset.x < 0
                || s.offset.y < 0
                || (s.offset.x as u32)
                    .checked_add(s.extent.width)
                    .is_none_or(|n| n > i32::MAX as u32)
                || (s.offset.y as u32)
                    .checked_add(s.extent.height)
                    .is_none_or(|n| n > i32::MAX as u32)
            {
                return Err(invalid("invalid graphics scissor"));
            }
        }
        if !self.line_width.is_finite()
            || self.line_width < limits.line_width_range[0]
            || self.line_width > limits.line_width_range[1]
            || self
                .depth_bias
                .is_some_and(|v| v.iter().any(|n| !n.is_finite()))
            || self.blend_constants.iter().any(|n| !n.is_finite())
            || (self.topology == vk::PrimitiveTopology::PATCH_LIST
                && (self.patch_control_points == 0
                    || self.patch_control_points > limits.max_tessellation_patch_size))
        {
            return Err(invalid("invalid graphics rasterizer state"));
        }
        Ok(())
    }
    unsafe fn emit(
        &self,
        device: &crate::Device,
        command: vk::CommandBuffer,
        effective: EffectiveState,
        emitted: &mut EmittedState,
    ) -> Result<()> {
        let previous = emitted.previous();
        let old = previous.as_ref().map(|(state, _)| state);
        let EffectiveState {
            samples,
            tessellation,
            logic_op: logic_op_enable,
            feedback_aspects,
            fragment_rate,
        } = effective;
        let sample_changed = previous
            .as_ref()
            .is_none_or(|(_, previous)| previous.samples != samples);
        let tessellation_changed = previous
            .as_ref()
            .is_none_or(|(_, previous)| previous.tessellation != tessellation);
        let logic_changed = previous
            .as_ref()
            .is_none_or(|(_, previous)| previous.logic_op != logic_op_enable);
        macro_rules! changed {
            ($field:ident) => {
                old.is_none_or(|old| old.$field != self.$field)
            };
        }
        let arrays = StateArrayChanges {
            viewports: old.is_none_or(|old| !viewports_equal(old.viewports, self.viewports)),
            scissors: changed!(scissors),
        };
        let api = &device.shaders;
        let raw = &device.raw;
        unsafe {
            if old.is_none() {
                device.set_optional_draw_state(command, self.depth_clamp, self.provoking);
            } else {
                if device.capabilities().depth_clip_enable && changed!(depth_clamp) {
                    api.cmd_set_depth_clip_enable(command, !self.depth_clamp);
                }
                if changed!(provoking) && device.enabled_features().provoking_vertex_last {
                    api.cmd_set_provoking_vertex_mode(command, self.provoking);
                }
            }
            // `set_optional_draw_state` sets the attachment rate.
            let emitted_rate = previous
                .as_ref()
                .map_or(FragmentRate::Attachment, |(_, previous)| {
                    previous.fragment_rate
                });
            if emitted_rate != fragment_rate {
                device.set_fragment_rate(command, fragment_rate);
            }
            if previous
                .as_ref()
                .is_none_or(|(_, previous)| previous.feedback_aspects != feedback_aspects)
            {
                device.set_attachment_feedback_loop(command, feedback_aspects);
            }
            if arrays.viewports {
                api.cmd_set_viewport_with_count(command, self.viewports);
            }
            if arrays.scissors {
                api.cmd_set_scissor_with_count(command, self.scissors);
            }
            if changed!(cull) {
                api.cmd_set_cull_mode(command, self.cull);
            }
            if changed!(front_face) {
                api.cmd_set_front_face(command, self.front_face);
            }
            if changed!(topology) {
                api.cmd_set_primitive_topology(command, self.topology);
            }
            let supports_restart = |topology| {
                if device.capabilities().primitive_restart_list {
                    topology != vk::PrimitiveTopology::PATCH_LIST
                        || device.capabilities().primitive_restart_patch_list
                } else {
                    matches!(
                        topology,
                        vk::PrimitiveTopology::LINE_STRIP
                            | vk::PrimitiveTopology::TRIANGLE_STRIP
                            | vk::PrimitiveTopology::TRIANGLE_FAN
                            | vk::PrimitiveTopology::LINE_STRIP_WITH_ADJACENCY
                            | vk::PrimitiveTopology::TRIANGLE_STRIP_WITH_ADJACENCY
                    )
                }
            };
            let restart = self.restart && supports_restart(self.topology);
            let previous_restart = old.map(|old| old.restart && supports_restart(old.topology));
            if previous_restart != Some(restart) {
                api.cmd_set_primitive_restart_enable(command, restart);
            }
            if changed!(discard) {
                api.cmd_set_rasterizer_discard_enable(command, self.discard);
            }
            if old.is_none_or(|old| old.depth_bias.is_some() != self.depth_bias.is_some()) {
                api.cmd_set_depth_bias_enable(command, self.depth_bias.is_some());
            }
            if old.is_none_or(|old| {
                old.depth_bias.map(|values| values.map(f32::to_bits))
                    != self.depth_bias.map(|values| values.map(f32::to_bits))
            }) && let Some([constant, clamp, slope]) = self.depth_bias
            {
                raw.cmd_set_depth_bias(command, constant, clamp, slope);
            }
            if changed!(depth_clamp) {
                api.cmd_set_depth_clamp_enable(command, self.depth_clamp);
            }
            if device.capabilities().depth_clip_control && changed!(depth_mode) {
                api.cmd_set_depth_clip_negative_one_to_one(
                    command,
                    self.depth_mode == DepthMode::MinusOneToOne,
                );
            }
            if changed!(polygon) {
                api.cmd_set_polygon_mode(command, self.polygon);
            }
            if old.is_none_or(|old| old.line_width.to_bits() != self.line_width.to_bits()) {
                raw.cmd_set_line_width(command, self.line_width);
            }
            if sample_changed {
                api.cmd_set_rasterization_samples(command, samples);
            }
            let mask = [self.sample_mask as u32, (self.sample_mask >> 32) as u32];
            if sample_changed || changed!(sample_mask) {
                api.cmd_set_sample_mask(
                    command,
                    samples,
                    &mask[..if samples == vk::SampleCountFlags::TYPE_64 {
                        2
                    } else {
                        1
                    }],
                );
            }
            if (sample_changed || changed!(sample_locations))
                && let Some(sample_api) = &device.sample_location_api
            {
                let mut decoded = [vk::SampleLocationEXT::default(); 16];
                let custom = self.custom_sample_locations(
                    samples,
                    device.sample_location_properties.as_ref(),
                    &mut decoded,
                )?;
                api.cmd_set_sample_locations_enable(command, custom);
                if custom {
                    sample_api.cmd_set_sample_locations(
                        command,
                        &vk::SampleLocationsInfoEXT::default()
                            .sample_locations_per_pixel(samples)
                            .sample_location_grid_size(vk::Extent2D {
                                width: 1,
                                height: 1,
                            })
                            .sample_locations(&decoded[..samples.as_raw() as usize]),
                    );
                }
            }
            if changed!(alpha_to_coverage) {
                api.cmd_set_alpha_to_coverage_enable(command, self.alpha_to_coverage);
            }
            if changed!(alpha_to_one) {
                api.cmd_set_alpha_to_one_enable(command, self.alpha_to_one);
            }
            if changed!(depth_test) {
                api.cmd_set_depth_test_enable(command, self.depth_test);
            }
            if changed!(depth_write) {
                api.cmd_set_depth_write_enable(command, self.depth_write);
            }
            if changed!(depth_compare) {
                api.cmd_set_depth_compare_op(command, self.depth_compare);
            }
            if old.is_none_or(|old| old.depth_bounds.is_some() != self.depth_bounds.is_some()) {
                api.cmd_set_depth_bounds_test_enable(command, self.depth_bounds.is_some());
            }
            if let Some([min, max]) = self.depth_bounds
                && old
                    .and_then(|old| old.depth_bounds)
                    .is_none_or(|bounds| bounds.map(f32::to_bits) != [min.to_bits(), max.to_bits()])
            {
                raw.cmd_set_depth_bounds(command, min, max);
            }
            if old.is_none_or(|old| old.stencil.is_some() != self.stencil.is_some()) {
                api.cmd_set_stencil_test_enable(command, self.stencil.is_some());
            }
            if let Some(states) = self.stencil {
                for (index, face) in [vk::StencilFaceFlags::FRONT, vk::StencilFaceFlags::BACK]
                    .into_iter()
                    .enumerate()
                {
                    let state = states[index];
                    let previous = old.and_then(|old| old.stencil).map(|states| states[index]);
                    if previous.as_ref().is_none_or(|old| {
                        (old.fail_op, old.pass_op, old.depth_fail_op, old.compare_op)
                            != (
                                state.fail_op,
                                state.pass_op,
                                state.depth_fail_op,
                                state.compare_op,
                            )
                    }) {
                        api.cmd_set_stencil_op(
                            command,
                            face,
                            state.fail_op,
                            state.pass_op,
                            state.depth_fail_op,
                            state.compare_op,
                        );
                    }
                    if previous
                        .as_ref()
                        .is_none_or(|old| old.compare_mask != state.compare_mask)
                    {
                        raw.cmd_set_stencil_compare_mask(command, face, state.compare_mask);
                    }
                    if previous
                        .as_ref()
                        .is_none_or(|old| old.write_mask != state.write_mask)
                    {
                        raw.cmd_set_stencil_write_mask(command, face, state.write_mask);
                    }
                    if previous
                        .as_ref()
                        .is_none_or(|old| old.reference != state.reference)
                    {
                        raw.cmd_set_stencil_reference(command, face, state.reference);
                    }
                }
            }
            if logic_changed {
                api.cmd_set_logic_op_enable(command, logic_op_enable);
            }
            if logic_op_enable
                && (logic_changed || changed!(logic_op))
                && let Some(op) = self.logic_op
            {
                api.cmd_set_logic_op(command, op);
            }
            if tessellation && (tessellation_changed || changed!(patch_control_points)) {
                api.cmd_set_patch_control_points(command, self.patch_control_points);
            }
            if tessellation && tessellation_changed {
                api.cmd_set_tessellation_domain_origin(
                    command,
                    vk::TessellationDomainOrigin::UPPER_LEFT,
                );
            }
            if old.is_none_or(|old| {
                old.blend_constants.map(f32::to_bits) != self.blend_constants.map(f32::to_bits)
            }) {
                raw.cmd_set_blend_constants(command, &self.blend_constants);
            }
            if !self.blend.is_empty() {
                let resized = old.is_none_or(|old| old.blend.len() != self.blend.len());
                let advanced_changed = changed!(advanced_blend);
                let enable_changed = resized
                    || old.is_some_and(|old| {
                        old.blend
                            .iter()
                            .zip(self.blend.iter())
                            .any(|(a, b)| a.enable != b.enable)
                    });
                let equation_changed = resized
                    || advanced_changed
                    || old.is_some_and(|old| {
                        old.blend
                            .iter()
                            .zip(self.blend.iter())
                            .any(|(a, b)| !equation_equal(&a.equation, &b.equation))
                    });
                let mask_changed = resized
                    || old.is_some_and(|old| {
                        old.blend
                            .iter()
                            .zip(self.blend.iter())
                            .any(|(a, b)| a.write_mask != b.write_mask)
                    });
                if enable_changed {
                    let mut stack = [vk::FALSE; 8];
                    let mut extra = Vec::new();
                    let values = if self.blend.len() <= stack.len() {
                        &mut stack[..self.blend.len()]
                    } else {
                        extra.resize(self.blend.len(), vk::FALSE);
                        &mut extra
                    };
                    for (out, blend) in values.iter_mut().zip(self.blend.iter()) {
                        *out = u32::from(blend.enable);
                    }
                    api.cmd_set_color_blend_enable(command, 0, values);
                }
                if equation_changed {
                    let mut stack = [vk::ColorBlendEquationEXT::default(); 8];
                    let mut extra = Vec::new();
                    let values = if self.blend.len() <= stack.len() {
                        &mut stack[..self.blend.len()]
                    } else {
                        extra.resize(self.blend.len(), vk::ColorBlendEquationEXT::default());
                        &mut extra
                    };
                    for (out, blend) in values.iter_mut().zip(self.blend.iter()) {
                        *out = blend.equation;
                    }
                    api.cmd_set_color_blend_equation(command, 0, values);
                }
                if mask_changed {
                    let mut stack = [vk::ColorComponentFlags::empty(); 8];
                    let mut extra = Vec::new();
                    let values = if self.blend.len() <= stack.len() {
                        &mut stack[..self.blend.len()]
                    } else {
                        extra.resize(self.blend.len(), vk::ColorComponentFlags::empty());
                        &mut extra
                    };
                    for (out, blend) in values.iter_mut().zip(self.blend.iter()) {
                        *out = blend.write_mask;
                    }
                    api.cmd_set_color_write_mask(command, 0, values);
                }
                if (resized || advanced_changed || equation_changed)
                    && let Some(advanced) = self.advanced_blend
                {
                    let state = vk::ColorBlendAdvancedEXT::default()
                        .advanced_blend_op(advanced.operation)
                        .src_premultiplied(advanced.src_premultiplied)
                        .dst_premultiplied(true)
                        .blend_overlap(advanced.overlap)
                        .clamp_results(false);
                    for attachment in 0..self.blend.len() {
                        api.cmd_set_color_blend_advanced(
                            command,
                            attachment as u32,
                            std::slice::from_ref(&state),
                        );
                    }
                }
            }
        }
        emitted.record(&self.values, effective, arrays);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sample_properties() -> SampleLocationProperties {
        SampleLocationProperties {
            counts: vk::SampleCountFlags::TYPE_2
                | vk::SampleCountFlags::TYPE_4
                | vk::SampleCountFlags::TYPE_8
                | vk::SampleCountFlags::TYPE_16,
            grid: [1, 1],
            variable: true,
        }
    }
    #[test]
    fn packed_samples_keep_disable_rules_and_coordinates() {
        let mut state = RenderState::new([4, 4], 1);
        let mut decoded = [vk::SampleLocationEXT::default(); 16];
        let properties = sample_properties();
        assert!(
            !ResolvedRenderState::new(&state)
                .custom_sample_locations(
                    vk::SampleCountFlags::TYPE_4,
                    Some(&properties),
                    &mut decoded
                )
                .unwrap()
        );
        state.sample_locations = [0xeaa2_6e26, 0];
        assert!(
            !ResolvedRenderState::new(&state)
                .custom_sample_locations(
                    vk::SampleCountFlags::TYPE_4,
                    Some(&properties),
                    &mut decoded
                )
                .unwrap()
        );
        state.sample_locations = [0x8888_8888, 0];
        assert!(
            !ResolvedRenderState::new(&state)
                .custom_sample_locations(vk::SampleCountFlags::TYPE_4, None, &mut decoded)
                .unwrap()
        );
        assert!(
            ResolvedRenderState::new(&state)
                .custom_sample_locations(
                    vk::SampleCountFlags::TYPE_4,
                    Some(&properties),
                    &mut decoded
                )
                .unwrap()
        );
        assert!(
            decoded[..4]
                .iter()
                .all(|sample| sample.x == 0.5 && sample.y == 0.5)
        );
        state.sample_locations = [0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210];
        assert!(
            ResolvedRenderState::new(&state)
                .custom_sample_locations(
                    vk::SampleCountFlags::TYPE_16,
                    Some(&properties),
                    &mut decoded
                )
                .unwrap()
        );
        assert_eq!(
            [decoded[0].x, decoded[0].y, decoded[8].x, decoded[8].y],
            [15.0 / 16.0, 14.0 / 16.0, 0.0, 1.0 / 16.0]
        );
    }
    #[test]
    fn custom_samples_keep_coordinates_and_check_dynamic_state() {
        let mut state = RenderState::new([4, 4], 1);
        state.sample_locations = [0x9999_ffff, 0];
        let mut decoded = [vk::SampleLocationEXT::default(); 16];
        let mut properties = sample_properties();
        properties.counts = vk::SampleCountFlags::TYPE_2;
        assert!(
            !ResolvedRenderState::new(&state)
                .custom_sample_locations(
                    vk::SampleCountFlags::TYPE_4,
                    Some(&properties),
                    &mut decoded
                )
                .unwrap()
        );
        properties = sample_properties();
        properties.variable = false;
        assert!(
            ResolvedRenderState::new(&state)
                .custom_sample_locations(
                    vk::SampleCountFlags::TYPE_4,
                    Some(&properties),
                    &mut decoded
                )
                .is_err()
        );
        properties.variable = true;
        assert!(
            ResolvedRenderState::new(&state)
                .custom_sample_locations(
                    vk::SampleCountFlags::TYPE_4,
                    Some(&properties),
                    &mut decoded
                )
                .unwrap()
        );
        assert_eq!(
            [decoded[0].x, decoded[0].y, decoded[2].x, decoded[2].y],
            [15.0 / 16.0, 15.0 / 16.0, 9.0 / 16.0, 9.0 / 16.0]
        );
        properties.grid = [0, 1];
        assert!(
            ResolvedRenderState::new(&state)
                .custom_sample_locations(
                    vk::SampleCountFlags::TYPE_4,
                    Some(&properties),
                    &mut decoded
                )
                .is_err()
        );
    }
    fn limits() -> vk::PhysicalDeviceLimits {
        vk::PhysicalDeviceLimits {
            max_viewports: 2,
            max_color_attachments: 8,
            max_viewport_dimensions: [4096; 2],
            viewport_bounds_range: [-4096.0, 4096.0],
            max_tessellation_patch_size: 32,
            line_width_range: [1.0, 8.0],
            ..Default::default()
        }
    }
    #[test]
    fn rejects_invalid_viewport_without_rejecting_flipped_y() {
        let mut state = RenderState::new([16, 16], 1);
        assert!(state.borrow().validate(&limits()).is_ok());
        state.viewports[0].y = 16.0;
        state.viewports[0].height = -16.0;
        assert!(state.borrow().validate(&limits()).is_ok());
        state.viewports[0].width = f32::NAN;
        assert!(state.borrow().validate(&limits()).is_err());
        state.viewports[0].width = 8192.0;
        assert!(state.borrow().validate(&limits()).is_err());
    }
    #[test]
    fn rejects_mismatched_scissors_and_attachment_limits() {
        let mut state = RenderState::new([16, 16], 1);
        state.scissors.clear();
        assert!(state.borrow().validate(&limits()).is_err());
        state.scissors.push(vk::Rect2D::default());
        state.blend.resize(9, BlendAttachment::default());
        assert!(state.borrow().validate(&limits()).is_err());
    }
    #[test]
    fn validates_rasterizer_floats_and_patch_size() {
        let mut state = RenderState::new([16, 16], 1);
        state.depth_bias = Some([0.0, f32::INFINITY, 0.0]);
        assert!(state.borrow().validate(&limits()).is_err());
        state.depth_bias = None;
        state.line_width = 0.0;
        assert!(state.borrow().validate(&limits()).is_err());
        state.line_width = 1.0;
        state.patch_control_points = 33;
        state.topology = vk::PrimitiveTopology::PATCH_LIST;
        assert!(state.borrow().validate(&limits()).is_err());
    }
}
