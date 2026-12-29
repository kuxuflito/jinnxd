//! The fixed-function state of the following draws, which each draw emits where it differs
//! from what the part last emitted. The executor sends a setter only when its value changed
//! (`encode::SentState`), so a draw after setters that changed nothing emits nothing.
use super::Recorder;
use crate::{
    Result,
    gal::{BlendDescriptor, PolygonModeMask, PrimitiveTopology},
    graphics::DepthMode,
};
use ash::vk;

impl Recorder {
    fn polygon_changed(&mut self) {
        let fill_mode_non_solid = self.device.enabled_features().fill_mode_non_solid;
        self.state.update_polygon_mode_and_depth_bias(
            self.polygon_modes,
            self.depth_bias,
            fill_mode_non_solid,
        );
    }
    pub(super) fn set_topology(&mut self, topology: PrimitiveTopology) {
        self.index_pattern = match topology {
            PrimitiveTopology::LineLoop => Some(crate::graphics::IndexPattern::LineLoop),
            other => other
                .pattern(&self.device)
                .map(|pattern| pattern.provoking(self.state.provoking)),
        };
        self.state.topology = if topology == PrimitiveTopology::LineLoop {
            vk::PrimitiveTopology::LINE_LIST
        } else if self.index_pattern.is_some() {
            vk::PrimitiveTopology::TRIANGLE_LIST
        } else {
            topology.native()
        };
        self.polygon_changed();
    }
    pub(super) fn set_provoking_vertex(&mut self, mode: vk::ProvokingVertexModeEXT) {
        self.index_pattern = self.index_pattern.map(|pattern| pattern.provoking(mode));
        self.state.provoking = mode;
    }
    pub(super) fn set_primitive_restart(&mut self, enable: bool) {
        self.state.restart = enable;
    }
    pub(super) fn set_face_culling(&mut self, cull: vk::CullModeFlags) {
        self.state.cull = cull;
        self.polygon_changed();
    }
    pub(super) fn set_front_face(&mut self, face: vk::FrontFace) {
        self.state.front_face = face;
    }
    pub(super) fn set_rasterizer_discard(&mut self, discard: bool) {
        self.state.discard = discard;
    }
    pub(super) fn set_polygon_mode(&mut self, front: vk::PolygonMode, back: vk::PolygonMode) {
        self.polygon_modes = [front, back];
        self.polygon_changed();
    }
    pub(super) fn set_line_width(&mut self, width: f32) {
        self.state.line_width = width;
    }
    pub(super) fn set_depth_clamp(&mut self, enable: bool) {
        self.state.depth_clamp = enable;
    }
    pub(super) fn set_depth_mode(&mut self, mode: DepthMode) {
        self.state.depth_mode = mode;
    }
    /// The constant factor, clamp and slope factor, enabled for the polygon modes in `enables`.
    pub(super) fn set_depth_bias(&mut self, enables: PolygonModeMask, values: [f32; 3]) {
        self.depth_bias = (enables, values);
        self.polygon_changed();
    }
    pub(super) fn set_depth_test(&mut self, enable: bool, write: bool, compare: vk::CompareOp) {
        self.state.depth_test = enable;
        self.state.depth_write = write;
        self.state.depth_compare = compare;
        self.target_writes_changed();
    }
    pub(super) fn set_depth_bounds(&mut self, bounds: Option<[f32; 2]>) {
        self.state.depth_bounds = bounds;
    }
    /// The front and back stencil state; none disables the test.
    pub(super) fn set_stencil_test(&mut self, stencil: Option<[vk::StencilOpState; 2]>) {
        self.state.stencil = stencil;
        self.target_writes_changed();
    }
    pub(super) fn set_multisample(
        &mut self,
        alpha_to_coverage: bool,
        alpha_to_one: bool,
        mask: u64,
    ) {
        self.state.alpha_to_coverage = alpha_to_coverage;
        self.state.alpha_to_one = alpha_to_one;
        self.state.sample_mask = mask;
    }
    pub(super) fn set_logic_op(&mut self, op: Option<vk::LogicOp>) {
        self.state.logic_op = op;
    }
    /// Sets the blend state of color target `index`, below eight.
    pub(super) fn set_blend_state(&mut self, index: usize, value: BlendDescriptor) {
        if self.state.blend.len() <= index {
            self.state.blend.resize_with(index + 1, Default::default);
        }
        let blend = &mut self.state.blend[index];
        blend.enable = value.enable;
        blend.equation = value.equation;
    }
    pub(super) fn set_blend_constants(&mut self, constants: [f32; 4]) {
        self.state.blend_constants = constants;
    }
    pub(super) fn set_color_masks(&mut self, masks: [vk::ColorComponentFlags; 8]) {
        if self.state.blend.len() < masks.len() {
            self.state.blend.resize_with(masks.len(), Default::default);
        }
        for (blend, mask) in self.state.blend.iter_mut().zip(masks) {
            blend.write_mask = mask;
        }
        self.target_writes_changed();
    }
    pub(super) fn set_viewports(&mut self, viewports: &[vk::Viewport]) -> Result<()> {
        let same = self.state.viewports.len() == viewports.len()
            && self
                .state
                .viewports
                .iter()
                .zip(viewports)
                .all(|(a, b)| viewport_equal(a, b));
        if same {
            return Ok(());
        }
        // Single-viewport rate conversion ignores the viewport rectangle.
        let affects_rates = self.state.viewports.len() != viewports.len() || viewports.len() > 1;
        if affects_rates && self.rates.viewport_changed() {
            self.end_rendering_without_buffer_writes()?;
        }
        self.state.viewports.clear();
        self.state.viewports.extend_from_slice(viewports);
        Ok(())
    }
    pub(super) fn set_scissors(&mut self, scissors: &[vk::Rect2D]) {
        self.state.scissors.clear();
        self.state.scissors.extend_from_slice(scissors);
    }
}

pub(super) fn stencil_equal(old: &vk::StencilOpState, new: &vk::StencilOpState) -> bool {
    (
        old.fail_op,
        old.pass_op,
        old.depth_fail_op,
        old.compare_op,
        old.compare_mask,
        old.write_mask,
        old.reference,
    ) == (
        new.fail_op,
        new.pass_op,
        new.depth_fail_op,
        new.compare_op,
        new.compare_mask,
        new.write_mask,
        new.reference,
    )
}

fn viewport_equal(old: &vk::Viewport, new: &vk::Viewport) -> bool {
    old.x.to_bits() == new.x.to_bits()
        && old.y.to_bits() == new.y.to_bits()
        && old.width.to_bits() == new.width.to_bits()
        && old.height.to_bits() == new.height.to_bits()
        && old.min_depth.to_bits() == new.min_depth.to_bits()
        && old.max_depth.to_bits() == new.max_depth.to_bits()
}
