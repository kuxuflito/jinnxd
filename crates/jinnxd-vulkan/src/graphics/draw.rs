use super::{ImageView, NativeBuffer, NativeBufferView, NativeSampler, RenderState, ShaderProgram};
use crate::{Capabilities, Result, Vendor};
use ash::vk;
use std::sync::Arc;

#[derive(Clone)]
pub(crate) struct BufferRange {
    pub(crate) buffer: Arc<NativeBuffer>,
    pub(crate) offset: u64,
    pub(crate) size: u64,
}
impl BufferRange {
    pub(crate) fn new(buffer: Arc<NativeBuffer>, offset: u64, size: u64) -> Result<Self> {
        buffer.range(offset, size)?;
        Ok(Self {
            buffer,
            offset,
            size,
        })
    }
    /// A vertex buffer range, allowing size zero at an offset inside the buffer.
    pub(crate) fn vertex(buffer: Arc<NativeBuffer>, offset: u64, size: u64) -> Result<Self> {
        buffer.range(offset, size.max(1))?;
        Ok(Self {
            buffer,
            offset,
            size,
        })
    }
}
#[derive(Clone)]
pub(crate) enum DescriptorElement {
    Buffer(BufferRange),
    /// The logical empty range retains its backing but has no native buffer access.
    EmptyBuffer(Arc<NativeBuffer>),
    /// Absent UBO/SSBO slot prepared by DescriptorDefaults. Without a backing,
    /// the logical device must enable nullDescriptor. Both forms use offset zero
    /// and VK_WHOLE_SIZE; a backing retains the shared, uninitialized dummy.
    AbsentBuffer(Option<Arc<NativeBuffer>>),
    TexelBuffer(Arc<NativeBufferView>),
    /// Absent texel slot; requires the enabled nullDescriptor feature.
    NullTexelBuffer,
    Sampler(Arc<NativeSampler>),
    Image {
        view: Arc<ImageView>,
        sampler: Option<Arc<NativeSampler>>,
    },
}
#[derive(Clone)]
pub(crate) struct DescriptorBinding {
    pub set: u32,
    pub binding: u32,
    pub elements: Vec<DescriptorElement>,
}
#[derive(Clone, Copy)]
pub struct VertexBinding<R> {
    pub binding: u32,
    pub range: R,
    pub stride: u32,
    pub rate: vk::VertexInputRate,
    /// Native divisor: one for vertex-rate input, at least one for instance-rate.
    /// Guest zero selects vertex-rate input before constructing this binding.
    pub divisor: u32,
}
impl<R> VertexBinding<R> {
    /// The stride this binding must be copied to before a draw, or `None` when
    /// the guest stride is usable. `scalar_alignment` is the largest
    /// `Format::scalar_size` among the attributes that read the binding.
    ///
    /// Vulkan requires component-aligned attribute addresses on every vendor
    /// unless the legacy vertex attribute feature is enabled, and portability
    /// devices add a power-of-two stride alignment. Component sizes are powers
    /// of two, so the larger alignment satisfies both. The copy keeps a final
    /// partial record.
    pub(crate) fn aligned_stride(
        &self,
        capabilities: &Capabilities,
        scalar_alignment: u32,
    ) -> Option<u32> {
        let alignment = capabilities.vertex_buffer_alignment.max(scalar_alignment);
        if alignment == 0 || self.stride.is_multiple_of(alignment) {
            None
        } else {
            self.stride.checked_next_multiple_of(alignment)
        }
    }
}
impl VertexBinding<BufferRange> {
    /// Byte count passed to the native bind on a device from `vendor`.
    pub(super) fn bound_size(&self, vendor: Vendor) -> u64 {
        bound_vertex_size(
            vendor,
            self.range.size,
            self.stride,
            self.range.buffer.size().saturating_sub(self.range.offset),
        )
    }
}
/// Rounds AMD bindings up to a whole element of a nonzero stride, bounded
/// by the bytes available in the buffer. Other vendors keep the supplied size.
pub(crate) fn bound_vertex_size(vendor: Vendor, size: u64, stride: u32, available: u64) -> u64 {
    let stride = u64::from(stride);
    if vendor != Vendor::Amd || stride == 0 {
        return size;
    }
    match size % stride {
        0 => size,
        remainder => (size + (stride - remainder)).min(available),
    }
}
#[derive(Clone, Copy, Debug)]
pub(crate) struct VertexAttribute {
    pub location: u32,
    pub binding: u32,
    pub format: vk::Format,
    pub offset: u32,
}
#[derive(Clone)]
pub enum DrawCommand<R> {
    /// `vkCmdDrawMeshTasksEXT` with `groups` workgroups in x.
    MeshTasks { groups: u32 },
    /// One Vulkan mesh task record, read by the GPU in command order.
    MeshTasksIndirect { commands: R },
    Direct {
        vertices: u32,
        instances: u32,
        first_vertex: u32,
        first_instance: u32,
    },
    Indexed {
        indices: R,
        index_type: vk::IndexType,
        count: u32,
        instances: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    },
    Indirect {
        commands: R,
        count: u32,
        stride: u32,
    },
    IndexedIndirect {
        indices: R,
        index_type: vk::IndexType,
        commands: R,
        count: u32,
        stride: u32,
    },
    /// The GPU count word must not exceed the device's max_draw_indirect_count.
    /// Execution uses its minimum with max_count; submit does not read the word.
    IndirectCount {
        commands: R,
        count: R,
        max_count: u32,
        stride: u32,
    },
    /// GPU-generated indices and command parameters must address the bound index
    /// range. The count word has the same contract as IndirectCount.
    IndexedIndirectCount {
        indices: R,
        index_type: vk::IndexType,
        commands: R,
        count: R,
        max_count: u32,
        stride: u32,
    },
}
impl<R> DrawCommand<R> {
    /// Whether a zero direct/indexed count omits native draw recording and
    /// binding preparation.
    /// Zero instances and GPU-generated indirect parameters do not use this rule.
    pub(crate) fn skips_recording(&self) -> bool {
        matches!(
            self,
            Self::Direct { vertices: 0, .. }
                | Self::Indexed { count: 0, .. }
                | Self::MeshTasks { groups: 0 }
        )
    }
}

pub(crate) struct PushConstants {
    pub stages: vk::ShaderStageFlags,
    pub offset: u32,
    pub bytes: Vec<u8>,
}
pub(crate) struct Draw<S = RenderState> {
    pub program: Arc<ShaderProgram>,
    pub state: S,
    pub descriptors: super::DescriptorBindings,
    pub vertex_buffers: Vec<VertexBinding<BufferRange>>,
    pub attributes: Vec<VertexAttribute>,
    pub push_constants: Vec<PushConstants>,
    pub command: DrawCommand<BufferRange>,
}
#[derive(Clone)]
pub(crate) struct ColorAttachment {
    /// Logical fragment output location; omitted slots have null native attachments.
    pub slot: u32,
    pub view: Arc<ImageView>,
    pub clear: Option<vk::ClearColorValue>,
}
pub(crate) struct DepthAttachment {
    pub view: Arc<ImageView>,
    pub clear_depth: Option<f32>,
    pub clear_stencil: Option<u32>,
}
pub(crate) struct RenderPass {
    pub extent: [u32; 2],
    pub layers: u32,
    pub colors: Vec<ColorAttachment>,
    pub(crate) color_slots: usize,
    pub depth_stencil: Option<DepthAttachment>,
    pub draws: Vec<Draw>,
    pub transform_feedback: Vec<super::TransformFeedbackSpan>,
}

pub(crate) struct VertexBufferState {
    pub source: VertexBinding<BufferRange>,
    pub native: Option<VertexBinding<BufferRange>>,
}
impl VertexBufferState {
    pub(crate) fn new(source: VertexBinding<BufferRange>) -> Self {
        Self {
            source,
            native: None,
        }
    }
}
pub(crate) struct VertexDescriptions {
    values: [VertexBinding<()>; 17],
    count: usize,
}
impl Default for VertexDescriptions {
    fn default() -> Self {
        Self {
            values: [VertexBinding {
                binding: 0,
                range: (),
                stride: 0,
                rate: vk::VertexInputRate::VERTEX,
                divisor: 1,
            }; 17],
            count: 0,
        }
    }
}
impl VertexDescriptions {
    /// Reports whether the effective input layout changed at this descriptor.
    pub(crate) fn set(&mut self, index: usize, value: VertexBinding<()>) -> bool {
        let old = &self.values[index];
        let changed = index >= self.count
            || old.binding != value.binding
            || old.stride != value.stride
            || old.rate != value.rate
            || old.divisor != value.divisor;
        self.values[index] = value;
        self.count = self.count.max(index + 1);
        changed
    }
    pub(crate) fn truncate(&mut self, count: usize) -> bool {
        debug_assert!(count <= self.count);
        std::mem::replace(&mut self.count, count) != count
    }
    pub(crate) fn set_stride(&mut self, index: usize, stride: u32) -> bool {
        std::mem::replace(&mut self.values[index].stride, stride) != stride
    }
    pub(crate) fn as_slice(&self) -> &[VertexBinding<()>] {
        &self.values[..self.count]
    }
}
#[derive(Clone, Copy)]
pub(crate) enum VertexBindingsRef<'a> {
    Bindings(&'a [VertexBinding<BufferRange>]),
    Resolved(&'a [VertexBufferState]),
    Descriptions(&'a [VertexBinding<()>]),
}
impl<'a> VertexBindingsRef<'a> {
    pub(super) fn source_at(self, index: usize) -> &'a VertexBinding<BufferRange> {
        match self {
            Self::Bindings(bindings) => &bindings[index],
            Self::Resolved(slots) => &slots[index].source,
            Self::Descriptions(_) => unreachable!("descriptions have no native ranges"),
        }
    }
    pub(crate) fn len(self) -> usize {
        match self {
            Self::Bindings(v) => v.len(),
            Self::Resolved(v) => v.len(),
            Self::Descriptions(v) => v.len(),
        }
    }
    pub(crate) fn at(self, index: usize) -> &'a VertexBinding<BufferRange> {
        match self {
            Self::Bindings(v) => &v[index],
            Self::Resolved(v) => v[index].native.as_ref().unwrap_or(&v[index].source),
            Self::Descriptions(_) => unreachable!("descriptions have no native ranges"),
        }
    }
    pub(crate) fn iter(
        self,
    ) -> impl ExactSizeIterator<Item = &'a VertexBinding<BufferRange>> + Clone {
        let length = if matches!(self, Self::Descriptions(_)) {
            0
        } else {
            self.len()
        };
        (0..length).map(move |index| self.at(index))
    }
    pub(crate) fn descriptions(self) -> impl ExactSizeIterator<Item = VertexBinding<()>> + Clone {
        (0..self.len()).map(move |index| match self {
            Self::Descriptions(values) => values[index],
            _ => {
                let source = self.at(index);
                VertexBinding {
                    binding: source.binding,
                    range: (),
                    stride: source.stride,
                    rate: source.rate,
                    divisor: source.divisor,
                }
            }
        })
    }
}
#[derive(Clone, Copy)]
pub(crate) struct DrawRef<'a> {
    pub program: &'a Arc<ShaderProgram>,
    pub state: super::state::RenderStateRef<'a>,
    pub descriptors: super::BindingsRef<'a>,
    pub vertex_buffers: VertexBindingsRef<'a>,
    pub attributes: &'a [VertexAttribute],
    pub push_constants: &'a [PushConstants],
    pub command: &'a DrawCommand<BufferRange>,
}
impl Draw {
    pub(crate) fn borrow(&self) -> DrawRef<'_> {
        DrawRef {
            program: &self.program,
            state: self.state.borrow(),
            descriptors: super::BindingsRef::Table(&self.descriptors),
            vertex_buffers: VertexBindingsRef::Bindings(&self.vertex_buffers),
            attributes: &self.attributes,
            push_constants: &self.push_constants,
            command: &self.command,
        }
    }
}
#[derive(Clone, Copy)]
pub(crate) enum DrawsRef<'a> {
    Owned(&'a [Draw]),
    Borrowed(&'a [DrawRef<'a>]),
}
impl<'a> DrawsRef<'a> {
    pub(crate) fn len(self) -> usize {
        match self {
            Self::Owned(draws) => draws.len(),
            Self::Borrowed(draws) => draws.len(),
        }
    }
    pub(crate) fn at(self, index: usize) -> DrawRef<'a> {
        match self {
            Self::Owned(draws) => draws[index].borrow(),
            Self::Borrowed(draws) => draws[index],
        }
    }
    pub(crate) fn first(self) -> Option<DrawRef<'a>> {
        (self.len() != 0).then(|| self.at(0))
    }
    pub(crate) fn iter(
        self,
    ) -> impl ExactSizeIterator<Item = DrawRef<'a>> + DoubleEndedIterator + Clone {
        (0..self.len()).map(move |index| self.at(index))
    }
    pub(crate) fn range(
        self,
        range: std::ops::Range<usize>,
    ) -> impl ExactSizeIterator<Item = DrawRef<'a>> + DoubleEndedIterator + Clone {
        range.map(move |index| self.at(index))
    }
}
#[derive(Clone, Copy)]
pub(crate) struct DepthAttachmentRef<'a> {
    pub view: &'a Arc<ImageView>,
    pub clear_depth: Option<f32>,
    pub clear_stencil: Option<u32>,
}
#[derive(Clone, Copy)]
pub(crate) struct RenderPassRef<'a> {
    pub extent: [u32; 2],
    pub layers: u32,
    pub colors: &'a [ColorAttachment],
    pub(crate) color_slots: usize,
    pub depth_stencil: Option<DepthAttachmentRef<'a>>,
    pub draws: DrawsRef<'a>,
    pub transform_feedback: &'a [super::TransformFeedbackSpan],
}
impl RenderPass {
    pub(crate) fn borrow(&self) -> RenderPassRef<'_> {
        RenderPassRef {
            extent: self.extent,
            layers: self.layers,
            colors: &self.colors,
            color_slots: self.color_slots,
            depth_stencil: self.depth_stencil.as_ref().map(|depth| DepthAttachmentRef {
                view: &depth.view,
                clear_depth: depth.clear_depth,
                clear_stencil: depth.clear_stencil,
            }),
            draws: DrawsRef::Owned(&self.draws),
            transform_feedback: &self.transform_feedback,
        }
    }
}
impl RenderPassRef<'_> {
    pub(super) fn samples(&self) -> vk::SampleCountFlags {
        self.colors
            .first()
            .map(|color| color.view.image.info.samples)
            .or_else(|| {
                self.depth_stencil
                    .as_ref()
                    .map(|depth| depth.view.image.info.samples)
            })
            .unwrap_or(vk::SampleCountFlags::TYPE_1)
    }
    pub(super) fn same_rendering(&self, next: &Self) -> bool {
        if self
            .draws
            .first()
            .zip(next.draws.first())
            .is_some_and(|(a, b)| a.program.guest_barriers != b.program.guest_barriers)
        {
            return false;
        }
        if self.extent != next.extent
            || self.layers != next.layers
            || self.color_slots != next.color_slots
            || self.colors.len() != next.colors.len()
        {
            return false;
        }
        if !self
            .colors
            .iter()
            .zip(next.colors)
            .all(|(a, b)| a.slot == b.slot && Arc::ptr_eq(&a.view, &b.view) && b.clear.is_none())
        {
            return false;
        }
        match (&self.depth_stencil, &next.depth_stencil) {
            (None, None) => {}
            (Some(a), Some(b))
                if Arc::ptr_eq(a.view, b.view)
                    && b.clear_depth.is_none()
                    && b.clear_stencil.is_none() => {}
            _ => return false,
        }
        true
    }
    // Guest shader-memory barriers remain separate commands. Native helpers
    // with writable storage keep command boundaries for their automatic
    // dependencies; write stages come from the program's shader metadata.
    pub(super) fn can_keep_rendering(&self) -> bool {
        if self.draws.first().is_some_and(|first| {
            self.draws
                .iter()
                .any(|draw| draw.program.guest_barriers != first.program.guest_barriers)
        }) {
            return false;
        }
        self.draws.iter().all(|draw| {
            draw.program.guest_barriers
                || (draw.program.buffer_write_stages.is_empty()
                    && draw.program.image_write_stages.is_empty())
        })
    }

    /// Number of logical color slots, including gaps between active attachments.
    pub fn color_slot_count(&self) -> usize {
        self.color_slots
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn amd_rounds_partial_vertex_elements_within_buffer_bounds() {
        // 148 bytes at stride 32: four whole elements and 20 bytes of a fifth.
        assert_eq!(bound_vertex_size(Vendor::Amd, 148, 32, 192), 160);
        for vendor in [Vendor::Intel, Vendor::Nvidia, Vendor::Unknown] {
            assert_eq!(bound_vertex_size(vendor, 148, 32, 192), 148, "{vendor:?}");
        }
        // Whole elements and stride 0 keep the exact size on AMD.
        assert_eq!(bound_vertex_size(Vendor::Amd, 160, 32, 192), 160);
        assert_eq!(bound_vertex_size(Vendor::Amd, 16, 0, 192), 16);
        // The rounded size stops at the buffer end.
        assert_eq!(bound_vertex_size(Vendor::Amd, 148, 32, 150), 150);
        assert_eq!(bound_vertex_size(Vendor::Amd, 148, 32, 148), 148);
    }
}
