use super::{
    BufferRange, DescriptorBinding, Program, TextureViewId, VertexAttribute,
    command::{BindingRecord, BlendDescriptor, Command, Draw, PolygonModeMask, State},
    stream::Shared,
};
use crate::graphics::{AdvancedBlendState, DepthMode};
use ash::vk;
use std::sync::Arc;

#[derive(Clone)]
pub struct ThreadedPipeline {
    pub(super) shared: Arc<Shared>,
}
macro_rules! scalar_setter {
    ($name:ident, $variant:ident, $value:ty) => {
        pub fn $name(&self, value: $value) -> crate::Result<()> {
            self.shared.send(Command::State(State::$variant(value)))
        }
    };
}
impl ThreadedPipeline {
    pub fn set_primitive_topology(
        &self,
        value: impl Into<super::PrimitiveTopology>,
    ) -> crate::Result<()> {
        self.shared
            .send(Command::State(State::Topology(value.into())))
    }
    scalar_setter!(set_primitive_restart, Restart, bool);
    scalar_setter!(set_face_culling, Cull, vk::CullModeFlags);
    scalar_setter!(set_front_face, FrontFace, vk::FrontFace);
    scalar_setter!(set_rasterizer_discard, Discard, bool);
    scalar_setter!(set_line_width, LineWidth, f32);
    scalar_setter!(set_depth_clamp, DepthClamp, bool);
    scalar_setter!(set_depth_mode, DepthMode, DepthMode);
    scalar_setter!(set_logic_op, LogicOp, Option<vk::LogicOp>);
    scalar_setter!(set_blend_constants, BlendConstants, [f32; 4]);
    scalar_setter!(
        set_advanced_blend,
        AdvancedBlend,
        Option<AdvancedBlendState>
    );
    scalar_setter!(set_patch_control_points, PatchControlPoints, u32);

    pub fn set_viewports(&self, values: &[vk::Viewport]) -> crate::Result<()> {
        self.shared
            .send_copy(values, |values| Command::State(State::Viewports(values)))
    }
    pub fn set_scissors(&self, values: &[vk::Rect2D]) -> crate::Result<()> {
        self.shared
            .send_copy(values, |values| Command::State(State::Scissors(values)))
    }
    /// The front and back stencil state; none disables the test.
    pub fn set_stencil_test(&self, value: Option<[vk::StencilOpState; 2]>) -> crate::Result<()> {
        match value {
            Some(value) => self.shared.send_copy(&[value], |value| {
                Command::State(State::Stencil(Some(value)))
            }),
            None => self.shared.send(Command::State(State::Stencil(None))),
        }
    }
    pub fn set_depth_test(
        &self,
        enable: bool,
        write: bool,
        compare: vk::CompareOp,
    ) -> crate::Result<()> {
        self.shared.send(Command::State(State::DepthTest {
            enable,
            write,
            compare,
        }))
    }
    pub fn set_multisample(
        &self,
        alpha_to_coverage: bool,
        alpha_to_one: bool,
        mask: u64,
        locations: [u64; 2],
    ) -> crate::Result<()> {
        self.shared.send(Command::State(State::Multisample {
            alpha_to_coverage,
            alpha_to_one,
            mask,
            locations,
        }))
    }
    /// The backend uses the front polygon mode, or the back
    /// mode while front faces are culled.
    pub fn set_polygon_mode(
        &self,
        front: vk::PolygonMode,
        back: vk::PolygonMode,
    ) -> crate::Result<()> {
        self.shared
            .send(Command::State(State::Polygon { front, back }))
    }
    /// `values` are the constant factor, the clamp and
    /// the slope factor; the backend enables them for the polygon modes in
    /// `enables` that the draw rasterizes in.
    pub fn set_depth_bias(&self, enables: PolygonModeMask, values: [f32; 3]) -> crate::Result<()> {
        self.shared
            .send(Command::State(State::DepthBias { enables, values }))
    }
    /// Sets blending for one color target; target zero replaces an advanced
    /// blend equation.
    pub fn set_blend_state(&self, index: usize, value: BlendDescriptor) -> crate::Result<()> {
        self.shared
            .send(Command::State(State::Blend { index, value }))
    }
    pub fn set_color_masks(&self, masks: [vk::ColorComponentFlags; 8]) -> crate::Result<()> {
        self.shared.send(Command::ColorMasks(masks))
    }
    /// Selects the binding table and program slot the following binding,
    /// program and dispatch commands use.
    pub fn set_bind_point(&self, point: super::BindPoint) -> crate::Result<()> {
        self.shared.send(Command::BindPoint(point))
    }
    pub fn set_program(&self, program: &Program) -> crate::Result<()> {
        self.shared
            .send(Command::Program(program.id(&self.shared)?))
    }
    pub fn set_render_targets(
        &self,
        colors: &[super::ColorTarget],
        depth: Option<TextureViewId>,
        extent: [u32; 2],
        layers: u32,
    ) -> crate::Result<()> {
        self.shared.send_copy(colors, |colors| Command::Targets {
            colors,
            depth,
            extent,
            layers,
        })
    }
    pub fn set_vertex_attributes(&self, values: &[VertexAttribute]) -> crate::Result<()> {
        self.shared.send_copy(values, Command::VertexAttributes)
    }
    pub fn set_vertex_buffers(&self, values: &[super::VertexBuffer]) -> crate::Result<()> {
        self.shared.send_copy(values, Command::VertexBuffers)
    }
    pub fn set_index_buffer(&self, range: BufferRange, kind: vk::IndexType) -> crate::Result<()> {
        self.shared.send(Command::IndexBuffer { range, kind })
    }
    /// Sets a null or zero-extent index assignment without allocating storage.
    pub fn set_empty_index_buffer(
        &self,
        buffer: Option<super::BufferHandle>,
        kind: vk::IndexType,
    ) -> crate::Result<()> {
        self.shared.send(Command::EmptyIndexBuffer { buffer, kind })
    }

    /// Assigns `value` to one slot, retaining the other renderer bindings.
    pub fn update_binding(&self, value: DescriptorBinding) -> crate::Result<()> {
        if let [element] = value.elements[..] {
            return self.shared.send(Command::BindingUpdate {
                set: value.set,
                binding: value.binding,
                element,
            });
        }
        self.send_bindings(std::slice::from_ref(&value))
    }
    /// `update_binding` of each of `values`, which are taken; the vector
    /// keeps its capacity for the caller's next commit.
    pub fn update_bindings(&self, values: &mut Vec<DescriptorBinding>) -> crate::Result<()> {
        let sent = self.send_bindings(values);
        values.clear();
        sent
    }
    fn send_bindings(&self, bindings: &[DescriptorBinding]) -> crate::Result<()> {
        let count = bindings
            .iter()
            .map(|binding| 1 + binding.elements.len())
            .sum();
        let records = bindings.iter().flat_map(|binding| {
            std::iter::once(BindingRecord::Header {
                set: binding.set,
                binding: binding.binding,
                count: binding.elements.len() as u32,
            })
            .chain(binding.elements.iter().copied().map(BindingRecord::Element))
        });
        self.shared
            .send_values(count, records, Command::BindingUpdates)
    }
    pub fn begin_transform_feedback(&self, _topology: vk::PrimitiveTopology) -> crate::Result<()> {
        self.shared.send(Command::BeginTransformFeedback)
    }
    pub fn end_transform_feedback(&self) -> crate::Result<()> {
        self.shared.send(Command::EndTransformFeedback)
    }
    /// Loads the write pointer of feedback buffer `buffer` with the byte
    /// position `position`. The buffer's next capture writes from there, and
    /// a byte count report reads it until then. Otherwise every capture
    /// appends where the buffer's previous one ended, across rendering ends,
    /// program changes, rebinds and disabled feedback.
    pub fn load_transform_feedback(&self, buffer: u8, position: u32) -> crate::Result<()> {
        self.shared
            .send(Command::LoadTransformFeedback { buffer, position })
    }
    pub fn set_transform_feedback_buffers(
        &self,
        buffers: [Option<BufferRange>; 4],
    ) -> crate::Result<()> {
        self.shared
            .send_copy(&buffers, Command::TransformFeedbackBuffers)
    }
    pub fn draw(&self, draw: Draw) -> crate::Result<()> {
        self.shared.send(Command::Draw(draw))
    }
    pub fn dispatch_compute(&self, groups: [u32; 3]) -> crate::Result<()> {
        self.shared.send(Command::Dispatch(groups))
    }
    /// Dispatches with the three group counts the GPU reads from `counts`.
    pub fn dispatch_compute_indirect(&self, counts: BufferRange) -> crate::Result<()> {
        self.shared.send(Command::DispatchIndirect(counts))
    }
    pub fn copy_buffer(&self, source: BufferRange, destination: BufferRange) -> crate::Result<()> {
        self.shared.send(Command::CopyBuffer {
            source,
            destination,
        })
    }
    pub fn clear_buffer(&self, range: BufferRange, value: u32) -> crate::Result<()> {
        self.shared.send(Command::ClearBuffer { range, value })
    }
    pub fn copy_texture(
        &self,
        source: TextureViewId,
        destination: TextureViewId,
    ) -> crate::Result<()> {
        self.shared.send(Command::CopyTexture {
            source,
            destination,
        })
    }
    pub fn copy_texture_region(
        &self,
        source: TextureViewId,
        destination: TextureViewId,
        source_offset: [u32; 3],
        destination_offset: [u32; 3],
        extent: [u32; 3],
    ) -> crate::Result<()> {
        self.shared.send(Command::CopyTextureRegion {
            source,
            destination,
            source_offset,
            destination_offset,
            extent,
        })
    }
    /// Uploads storage bytes into the destination view's selected mip and aspect.
    /// `row_length` and `image_height` are texel pitches; zero selects packed storage.
    /// Array layers come from the destination view, while volumes use the region's Z and depth.
    ///
    /// # Errors
    /// Returns an error if the command cannot be queued. The renderer validates the resources
    /// and region when it executes the command.
    pub fn copy_buffer_to_texture(
        &self,
        source: BufferRange,
        destination: TextureViewId,
        destination_offset: [u32; 3],
        extent: [u32; 3],
        row_length: u32,
        image_height: u32,
    ) -> crate::Result<()> {
        self.shared.send(Command::CopyBufferToTexture {
            source,
            destination,
            destination_offset,
            extent,
            row_length,
            image_height,
        })
    }
    pub fn copy_texture_to_buffer(
        &self,
        source: TextureViewId,
        destination: BufferRange,
        source_offset: [u32; 3],
        extent: [u32; 3],
        row_length: u32,
        image_height: u32,
    ) -> crate::Result<()> {
        self.shared.send(Command::CopyTextureToBuffer {
            source,
            destination,
            source_offset,
            extent,
            row_length,
            image_height,
        })
    }
    /// Clears color target `index` within the first scissor last set.
    pub fn clear_render_target_color(
        &self,
        index: u32,
        layer: u32,
        layer_count: u32,
        mask: vk::ColorComponentFlags,
        color: vk::ClearColorValue,
    ) -> crate::Result<()> {
        self.shared.send(Command::ClearRenderTargetColor {
            index,
            layer,
            layer_count,
            mask,
            color,
        })
    }
    /// Clears the bound depth and stencil target within the clear scissor.
    pub fn clear_render_target_depth_stencil(
        &self,
        clear: super::DepthStencilClear,
    ) -> crate::Result<()> {
        self.shared
            .send(Command::ClearRenderTargetDepthStencil(clear))
    }
    pub fn compute_barrier(&self) -> crate::Result<()> {
        self.shared.send(Command::ComputeBarrier)
    }
    /// Submits the commands sent so far, without waiting for them.
    pub fn submit(&self) -> crate::Result<()> {
        self.shared.send(Command::Submit)
    }
    pub fn barrier(&self) -> crate::Result<()> {
        self.shared.send(Command::Barrier)
    }
    pub fn texture_barrier(&self) -> crate::Result<()> {
        self.shared.send(Command::TextureBarrier)
    }
    pub fn command_buffer_barrier(&self) -> crate::Result<()> {
        self.shared.send(Command::CommandBufferBarrier)
    }
}
