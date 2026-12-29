//! The frequent commands the executor's command walk names (`record::Dispatch::Direct`): their
//! group functions are called directly and inlined into the walk, so the commands most
//! recordings repeat run without an indirect call.
use super::Executor;
use crate::{
    draw::Stencil,
    groups::{binds, compute, draws, state, targets},
    record::{Command, Dispatch, Execute, Run},
    release::family::HandleBinding,
};
use jinnxd_gpu::{HostDriverContext, HostDriverError};

/// A frequent state update (`record::Run::State`).
#[derive(Clone, Copy)]
pub(crate) enum StateCommand {
    BindProgram,
    BindUniformBuffer,
    BindUniformBuffers,
    BindStorageBuffer,
    BindStorageBuffers,
    BindVertexBuffer,
    BindVertexBuffers,
    BindVertexAttribState,
    BindVertexStreamState,
    BindHandle(HandleBinding),
    BindHandles(HandleBinding),
    PushGraphicsConstants,
    PushComputeConstants,
    BindBlendState,
    BindChannelMaskState,
    BindColorState,
    BindDepthStencilState,
    BindMultisampleState,
    BindPolygonState,
    SetBlendColor,
    SetStencil(Stencil),
    SetPrimitiveRestart,
    SetPolygonOffsetClamp,
    SetDepthClamp,
    SetRasterizerDiscard,
    SetSampleMask,
    SetRenderEnable,
    SetRenderEnableConditional,
    SetViewport,
    SetViewports,
    SetViewportSwizzles,
    SetScissor,
    SetScissors,
    SetDepthRange,
    SetDepthRanges,
}

/// A frequent draw (`record::Run::Gated`).
#[derive(Clone, Copy)]
pub(crate) enum DrawCommand {
    Arrays,
    ArraysInstanced,
    Elements,
    ElementsBaseVertex,
    ElementsInstanced,
    ElementsIndirect,
    MeshTasks,
    MeshTasksIndirect,
}

/// Flat command dispatch table entry so `Executor::execute_slice` branches in one jump table
/// instead of two nested indirect jumps for direct state updates and draws.
#[derive(Clone, Copy)]
pub(super) enum Op {
    BindProgram,
    BindUniformBuffer,
    BindUniformBuffers,
    BindStorageBuffer,
    BindStorageBuffers,
    BindVertexBuffer,
    BindVertexBuffers,
    BindVertexAttribState,
    BindVertexStreamState,
    BindHandle(HandleBinding),
    BindHandles(HandleBinding),
    PushGraphicsConstants,
    PushComputeConstants,
    BindBlendState,
    BindChannelMaskState,
    BindColorState,
    BindDepthStencilState,
    BindMultisampleState,
    BindPolygonState,
    SetBlendColor,
    SetStencil(Stencil),
    SetPrimitiveRestart,
    SetPolygonOffsetClamp,
    SetDepthClamp,
    SetRasterizerDiscard,
    SetSampleMask,
    SetRenderEnable,
    SetRenderEnableConditional,
    SetViewport,
    SetViewports,
    SetViewportSwizzles,
    SetScissor,
    SetScissors,
    SetDepthRange,
    SetDepthRanges,
    DrawArrays,
    DrawArraysInstanced,
    DrawElements,
    DrawElementsBaseVertex,
    DrawElementsInstanced,
    DrawElementsIndirect,
    DrawMeshTasks,
    DrawMeshTasksIndirect,
    /// A `Run::State` command.
    CallState(Execute),
    /// A `Run::Gated` or `Run::Write` command.
    CallGated(Execute),
    /// A `Run::Execute` command.
    CallEnding(Execute),
}

impl Op {
    pub(super) fn new(run: &Option<Run>, fallback: Execute) -> Self {
        use DrawCommand as D;
        use StateCommand as S;
        match *run {
            Some(Run::State(Dispatch::Direct(state))) => match state {
                S::BindProgram => Self::BindProgram,
                S::BindUniformBuffer => Self::BindUniformBuffer,
                S::BindUniformBuffers => Self::BindUniformBuffers,
                S::BindStorageBuffer => Self::BindStorageBuffer,
                S::BindStorageBuffers => Self::BindStorageBuffers,
                S::BindVertexBuffer => Self::BindVertexBuffer,
                S::BindVertexBuffers => Self::BindVertexBuffers,
                S::BindVertexAttribState => Self::BindVertexAttribState,
                S::BindVertexStreamState => Self::BindVertexStreamState,
                S::BindHandle(binding) => Self::BindHandle(binding),
                S::BindHandles(binding) => Self::BindHandles(binding),
                S::PushGraphicsConstants => Self::PushGraphicsConstants,
                S::PushComputeConstants => Self::PushComputeConstants,
                S::BindBlendState => Self::BindBlendState,
                S::BindChannelMaskState => Self::BindChannelMaskState,
                S::BindColorState => Self::BindColorState,
                S::BindDepthStencilState => Self::BindDepthStencilState,
                S::BindMultisampleState => Self::BindMultisampleState,
                S::BindPolygonState => Self::BindPolygonState,
                S::SetBlendColor => Self::SetBlendColor,
                S::SetStencil(stencil) => Self::SetStencil(stencil),
                S::SetPrimitiveRestart => Self::SetPrimitiveRestart,
                S::SetPolygonOffsetClamp => Self::SetPolygonOffsetClamp,
                S::SetDepthClamp => Self::SetDepthClamp,
                S::SetRasterizerDiscard => Self::SetRasterizerDiscard,
                S::SetSampleMask => Self::SetSampleMask,
                S::SetRenderEnable => Self::SetRenderEnable,
                S::SetRenderEnableConditional => Self::SetRenderEnableConditional,
                S::SetViewport => Self::SetViewport,
                S::SetViewports => Self::SetViewports,
                S::SetViewportSwizzles => Self::SetViewportSwizzles,
                S::SetScissor => Self::SetScissor,
                S::SetScissors => Self::SetScissors,
                S::SetDepthRange => Self::SetDepthRange,
                S::SetDepthRanges => Self::SetDepthRanges,
            },
            Some(Run::State(Dispatch::Call(execute))) => Self::CallState(execute),
            Some(Run::Gated(Dispatch::Direct(draw))) => match draw {
                D::Arrays => Self::DrawArrays,
                D::ArraysInstanced => Self::DrawArraysInstanced,
                D::Elements => Self::DrawElements,
                D::ElementsBaseVertex => Self::DrawElementsBaseVertex,
                D::ElementsInstanced => Self::DrawElementsInstanced,
                D::ElementsIndirect => Self::DrawElementsIndirect,
                D::MeshTasks => Self::DrawMeshTasks,
                D::MeshTasksIndirect => Self::DrawMeshTasksIndirect,
            },
            Some(Run::Gated(Dispatch::Call(execute)) | Run::Write(execute)) => {
                Self::CallGated(execute)
            }
            Some(Run::Execute(execute)) => Self::CallEnding(execute),
            _ => Self::CallEnding(fallback),
        }
    }
}

impl Executor {
    /// Runs `op`, recorded as `command` with copied `data`, through a single flat dispatch.
    #[inline(always)]
    pub(super) fn run_op(
        &mut self,
        op: Op,
        command: &Command,
        data: &[u8],
        context: &mut HostDriverContext<'_>,
    ) -> Result<(), HostDriverError> {
        match op {
            Op::BindProgram => binds::bind_program(self, command, data, context),
            Op::BindUniformBuffer => binds::bind_uniform_buffer(self, command, data, context),
            Op::BindUniformBuffers => binds::bind_uniform_buffers(self, command, data, context),
            Op::BindStorageBuffer => binds::bind_storage_buffer(self, command, data, context),
            Op::BindStorageBuffers => binds::bind_storage_buffers(self, command, data, context),
            Op::BindVertexBuffer => binds::bind_vertex_buffer(self, command, data, context),
            Op::BindVertexBuffers => binds::bind_vertex_buffers(self, command, data, context),
            Op::BindVertexAttribState => {
                binds::bind_vertex_attributes(self, command, data, context)
            }
            Op::BindVertexStreamState => binds::bind_vertex_streams(self, command, data, context),
            Op::BindHandle(binding) => binds::bind_handle(self, command, binding),
            Op::BindHandles(binding) => binds::bind_handles(self, command, data, binding),
            Op::PushGraphicsConstants => binds::push_graphics(self, command, data, context),
            Op::PushComputeConstants => compute::push_compute(self, command, data, context),
            Op::BindBlendState => state::bind_blend(self, command, data, context),
            Op::BindChannelMaskState => state::bind_channel_mask(self, command, data, context),
            Op::BindColorState => state::bind_color(self, command, data, context),
            Op::BindDepthStencilState => state::bind_depth_stencil(self, command, data, context),
            Op::BindMultisampleState => state::bind_multisample(self, command, data, context),
            Op::BindPolygonState => state::bind_polygon(self, command, data, context),
            Op::SetBlendColor => state::set_blend_color(self, command, data, context),
            Op::SetStencil(stencil) => state::set_stencil(self, command, stencil),
            Op::SetPrimitiveRestart => state::set_primitive_restart(self, command, data, context),
            Op::SetPolygonOffsetClamp => state::set_polygon_offset(self, command, data, context),
            Op::SetDepthClamp => state::set_depth_clamp(self, command, data, context),
            Op::SetRasterizerDiscard => state::set_rasterizer_discard(self, command, data, context),
            Op::SetSampleMask => state::set_sample_mask(self, command, data, context),
            Op::SetRenderEnable => state::set_render_enable(self, command, data, context),
            Op::SetRenderEnableConditional => {
                state::set_render_enable_conditional(self, command, data, context)
            }
            Op::SetViewport => targets::set_viewport(self, command, data, context),
            Op::SetViewports => targets::set_viewports(self, command, data, context),
            Op::SetViewportSwizzles => targets::set_viewport_swizzles(self, command, data, context),
            Op::SetScissor => targets::set_scissor(self, command, data, context),
            Op::SetScissors => targets::set_scissors(self, command, data, context),
            Op::SetDepthRange => targets::set_depth_range(self, command, data, context),
            Op::SetDepthRanges => targets::set_depth_ranges(self, command, data, context),
            Op::DrawArrays => {
                draws::draw_arrays(self, command, data, context)?;
                self.finish_gated()
            }
            Op::DrawArraysInstanced => {
                draws::draw_arrays_instanced(self, command, data, context)?;
                self.finish_gated()
            }
            Op::DrawElements => {
                draws::draw_elements(self, command, data, context)?;
                self.finish_gated()
            }
            Op::DrawElementsBaseVertex => {
                draws::draw_elements_base_vertex(self, command, data, context)?;
                self.finish_gated()
            }
            Op::DrawElementsInstanced => {
                draws::draw_elements_instanced(self, command, data, context)?;
                self.finish_gated()
            }
            Op::DrawElementsIndirect => {
                draws::draw_elements_indirect(self, command, data, context)?;
                self.finish_gated()
            }
            Op::DrawMeshTasks => {
                draws::draw_mesh_tasks(self, command, data, context)?;
                self.finish_gated()
            }
            Op::DrawMeshTasksIndirect => {
                draws::draw_mesh_tasks_indirect(self, command, data, context)?;
                self.finish_gated()
            }
            Op::CallState(execute) => execute(self, command, data, context),
            Op::CallGated(execute) => {
                execute(self, command, data, context)?;
                self.finish_gated()
            }
            Op::CallEnding(execute) => self.run_ending(execute, command, data, context),
        }
    }
}
