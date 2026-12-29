use super::{
    BlendAttachments, DrawState, EffectiveState, EmittedState, RenderState, RenderStateValues,
};
use crate::{Device, Result};
use ash::vk;

/// A draw borrows its state; scalar values are resolved only for native emission.
#[derive(Clone, Copy)]
pub(crate) struct RenderStateRef<'a> {
    pub(in crate::graphics) source: &'a RenderState,
    origin: StateOrigin<'a>,
    pub(in crate::graphics) logic_op: Option<vk::LogicOp>,
}
#[derive(Clone, Copy)]
enum StateOrigin<'a> {
    Owned,
    Main(DrawState),
    Texture(&'a vk::Viewport),
}
impl<'a> RenderStateRef<'a> {
    pub(super) fn new(source: &'a RenderState) -> Self {
        Self {
            source,
            origin: StateOrigin::Owned,
            logic_op: source.logic_op,
        }
    }
    pub(crate) fn for_texture(mut self, viewport: &'a vk::Viewport) -> Self {
        self.origin = StateOrigin::Texture(viewport);
        self
    }
    fn base(self) -> ResolvedRenderState<'a> {
        let mut values = ResolvedRenderState::new(self.source);
        values.values.logic_op = self.logic_op;
        if let StateOrigin::Texture(viewport) = self.origin {
            values.values.cull = vk::CullModeFlags::NONE;
            values.values.stencil = None;
            values.values.depth_test = false;
            values.values.depth_write = false;
            values.values.topology = vk::PrimitiveTopology::TRIANGLE_STRIP;
            values.values.viewports = std::slice::from_ref(viewport);
            values.values.scissors = &values.values.scissors[..values.values.scissors.len().min(1)];
        }
        values
    }
    pub(crate) fn adjusted(mut self, device: &Device, state: DrawState) -> Self {
        self.origin = StateOrigin::Main(state);
        if device.features().logic_op == 0 {
            self.logic_op = None;
        }
        self
    }
    pub(super) fn resolved(self, device: &Device) -> ResolvedRenderState<'a> {
        let values = self.base();
        match self.origin {
            StateOrigin::Main(draw) => values.adjusted(device, draw),
            _ => values,
        }
    }
    pub(crate) fn validate(self, limits: &vk::PhysicalDeviceLimits) -> Result<()> {
        self.base().validate(limits)
    }
    pub(crate) unsafe fn emit(
        self,
        device: &Device,
        command: vk::CommandBuffer,
        effective: EffectiveState,
        emitted: &mut EmittedState,
    ) -> Result<()> {
        if let StateOrigin::Main(draw) = self.origin
            && !self.source.dirty.get()
            && emitted.matches(draw, effective)
        {
            return Ok(());
        }
        // SAFETY: The caller records this command buffer and retains the state
        // and native dependencies through the recorder's emission contract.
        unsafe {
            self.resolved(device)
                .emit(device, command, effective, emitted)?;
        }
        emitted.main_recorded(match self.origin {
            StateOrigin::Main(draw) => {
                self.source.dirty.set(false);
                Some(draw)
            }
            _ => None,
        });
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub(super) struct ResolvedRenderState<'a> {
    pub(super) values:
        RenderStateValues<&'a [vk::Viewport], &'a [vk::Rect2D], BlendAttachments<'a>>,
}
impl<'a> std::ops::Deref for ResolvedRenderState<'a> {
    type Target = RenderStateValues<&'a [vk::Viewport], &'a [vk::Rect2D], BlendAttachments<'a>>;
    fn deref(&self) -> &Self::Target {
        &self.values
    }
}
impl<'a> ResolvedRenderState<'a> {
    pub(super) fn new(source: &'a RenderState) -> Self {
        let values = &source.values;
        Self {
            values: values.with_arrays(
                &values.viewports,
                &values.scissors,
                BlendAttachments {
                    values: &values.blend,
                    count: values.blend.len(),
                },
            ),
        }
    }
    fn adjusted(mut self, device: &crate::Device, state: DrawState) -> Self {
        self.values.topology = state.topology;
        self.values.blend.count = state.colors;
        if !state.depth {
            self.values.depth_test = false;
            self.values.depth_write = false;
            self.values.stencil = None;
        }
        let features = device.features();
        if features.depth_clamp == 0 {
            self.values.depth_clamp = false;
        }
        if features.wide_lines == 0 {
            self.values.line_width = 1.0;
        }
        if features.fill_mode_non_solid == 0 {
            self.values.polygon = vk::PolygonMode::FILL;
        }
        if features.alpha_to_one == 0 {
            self.values.alpha_to_one = false;
        }
        if features.multi_viewport == 0 {
            self.values.viewports = &self.values.viewports[..self.values.viewports.len().min(1)];
            self.values.scissors = &self.values.scissors[..self.values.scissors.len().min(1)];
        }
        if features.depth_bias_clamp == 0
            && let Some(bias) = self.values.depth_bias
        {
            self.values.depth_bias = Some([bias[0], 0.0, bias[2]]);
        }
        self
    }
}
