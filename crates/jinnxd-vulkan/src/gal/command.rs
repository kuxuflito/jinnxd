use super::{
    BufferHandle, BufferRange, Sampler, TextureView,
    ids::{
        BufferTextureId, BufferViewId, ProgramId, ResourceArrayId, SamplerId, TextureId,
        TextureViewId,
    },
    reply,
    resources::Slabs,
    slab::Creation,
    span_pool::{SpanBlock, SpanRef},
};
use crate::graphics::{
    AdvancedBlendState, DepthMode, ImageHelperKind, ImageInfo, ImageView, NativeBuffer,
    NativeImage, SamplerInfo, ViewInfo,
};
use ash::vk;
use std::sync::Arc;

/// Pipeline state updates.
#[derive(Clone, Copy)]
pub(super) enum State {
    Viewports(SpanRef<vk::Viewport>),
    Scissors(SpanRef<vk::Rect2D>),
    Topology(super::PrimitiveTopology),
    Restart(bool),
    Cull(vk::CullModeFlags),
    FrontFace(vk::FrontFace),
    Discard(bool),
    Polygon {
        front: vk::PolygonMode,
        back: vk::PolygonMode,
    },
    LineWidth(f32),
    DepthClamp(bool),
    DepthMode(DepthMode),
    DepthBias {
        enables: PolygonModeMask,
        values: [f32; 3],
    },
    DepthTest {
        enable: bool,
        write: bool,
        compare: vk::CompareOp,
    },
    /// The front and back stencil state; none disables the test.
    Stencil(Option<SpanRef<[vk::StencilOpState; 2]>>),
    Multisample {
        alpha_to_coverage: bool,
        alpha_to_one: bool,
        mask: u64,
        locations: [u64; 2],
    },
    LogicOp(Option<vk::LogicOp>),
    Blend {
        index: usize,
        value: BlendDescriptor,
    },
    BlendConstants([f32; 4]),
    AdvancedBlend(Option<AdvancedBlendState>),
    PatchControlPoints(u32),
}
/// Blending for one color target; blend constants are set separately.
#[derive(Clone, Copy, Debug)]
pub struct BlendDescriptor {
    pub enable: bool,
    pub equation: vk::ColorBlendEquationEXT,
}
/// The polygon modes depth bias applies to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PolygonModeMask {
    pub point: bool,
    pub line: bool,
    pub fill: bool,
}
pub type VertexBuffer = crate::graphics::VertexBinding<BufferRange>;
/// Vertex input before host-format substitution.
#[derive(Clone, Copy)]
pub struct VertexAttribute {
    pub location: u32,
    pub binding: u32,
    pub format: crate::Format,
    pub offset: u32,
}
/// The pipeline whose binding table and program the binding commands, the
/// program command and dispatches use. 3D draws, including the compute
/// programs that run their vertex and geometry stages, use `Graphics`; guest
/// compute launches use `Compute`. Each matches a Vulkan bind point, which
/// keeps its own bound descriptor sets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BindPoint {
    #[default]
    Graphics,
    Compute,
}
/// One element of a binding, naming its resources by id.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Binding {
    Missing,
    Buffer(BufferRange),
    /// A retained backing with an empty logical shader range.
    EmptyBuffer {
        buffer: BufferHandle,
        write: bool,
    },
    TexelBuffer(BufferViewId),
    Sampler(SamplerId),
    Image {
        view: TextureViewId,
        sampler: Option<SamplerId>,
    },
    MissingImage {
        sampler: Option<SamplerId>,
    },
    NullBuffer,
    NullTexelBuffer,
    /// Uses the array's elements; the array occupies one binding element.
    Array(ResourceArrayId),
}
/// A texture and sampler slot whose owners a binding producer retains.
#[derive(Clone, Default)]
pub struct ImageSlot {
    pub view: Option<TextureView>,
    pub sampler: Option<Sampler>,
}
impl From<&ImageSlot> for Binding {
    fn from(slot: &ImageSlot) -> Self {
        let sampler = slot.sampler.as_ref().map(Sampler::id);
        match &slot.view {
            Some(view) => Self::Image {
                view: view.id(),
                sampler,
            },
            None => Self::MissingImage { sampler },
        }
    }
}
/// A texel buffer or sampler slot whose owner a binding producer retains
/// between commits.
#[derive(Clone, PartialEq, Eq)]
pub enum ElementSlot {
    TexelBuffer(super::BufferView),
    Sampler(Sampler),
}
impl From<&ElementSlot> for Binding {
    fn from(slot: &ElementSlot) -> Self {
        match slot {
            ElementSlot::TexelBuffer(view) => Self::TexelBuffer(view.id()),
            ElementSlot::Sampler(sampler) => Self::Sampler(sampler.id()),
        }
    }
}
/// Binding elements, with one stored inline and larger arrays on the heap.
pub type BindingElements = smallvec::SmallVec<[Binding; 1]>;
/// `elements` as binding elements, reserved fallibly when there is more
/// than one.
pub fn binding_elements(
    elements: impl ExactSizeIterator<Item = Binding>,
) -> Result<BindingElements, std::collections::TryReserveError> {
    if elements.len() <= 1 {
        return Ok(elements.collect());
    }
    let mut array = Vec::new();
    array.try_reserve_exact(elements.len())?;
    array.extend(elements);
    Ok(BindingElements::from_vec(array))
}
#[derive(Clone)]
pub struct DescriptorBinding {
    pub set: u32,
    pub binding: u32,
    pub elements: BindingElements,
}
/// A depth and stencil clear of a range of the target's layers.
#[derive(Clone, Copy, Debug)]
pub struct DepthStencilClear {
    pub layer: u32,
    pub layer_count: u32,
    pub values: DepthStencilValues,
}
/// The values a depth and stencil clear writes, and which depth and stencil bits it writes.
#[derive(Clone, Copy, Debug)]
pub struct DepthStencilValues {
    pub depth: f32,
    pub depth_mask: bool,
    pub stencil: u32,
    pub stencil_mask: u32,
}
#[derive(Clone, Copy)]
pub struct ColorTarget {
    pub slot: u32,
    pub view: TextureViewId,
}
/// Direct and indirect draws. Indexed draws read the last bound index buffer.
#[derive(Clone, Copy)]
pub enum Draw {
    /// Launches `groups` workgroups of the bound task program, or of its mesh
    /// program without one.
    MeshTasks { groups: u32 },
    Direct {
        vertices: u32,
        instances: u32,
        first_vertex: u32,
        first_instance: u32,
    },
    Indexed {
        count: u32,
        instances: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    },
    Indirect {
        commands: BufferRange,
        count: u32,
        stride: u32,
        indexed: bool,
    },
    IndirectCount {
        commands: BufferRange,
        count: BufferRange,
        max_count: u32,
        stride: u32,
        indexed: bool,
    },
}
/// A GAL command as the ring holds it: plain data of at most one cache line,
/// naming resources by id and variable-length arguments by span. Commands
/// that own objects travel as `Cold` with a [`ColdCommand`].
#[derive(Clone, Copy)]
#[expect(
    clippy::enum_variant_names,
    reason = "CommandBufferBarrier names the command-buffer barrier operation"
)]
pub(super) enum Command {
    /// The command is the [`ColdCommand`] beside it.
    Cold,
    DeleteProgram(ProgramId),
    BindPoint(BindPoint),
    State(State),
    ColorMasks([vk::ColorComponentFlags; 8]),
    Program(ProgramId),
    Targets {
        colors: SpanRef<ColorTarget>,
        depth: Option<TextureViewId>,
        extent: [u32; 2],
        layers: u32,
    },
    IndexBuffer {
        range: BufferRange,
        kind: vk::IndexType,
    },
    CreateBufferTexture {
        texture: BufferTextureId,
        format: ash::vk::Format,
    },
    DeleteBufferTexture(BufferTextureId),
    BufferTextureBinding {
        texture: BufferTextureId,
        binding: jinnxd_shader::Binding,
        range: Option<BufferRange>,
    },
    EmptyIndexBuffer {
        buffer: Option<super::BufferHandle>,
        kind: vk::IndexType,
    },
    VertexBuffers(SpanRef<VertexBuffer>),
    VertexAttributes(SpanRef<VertexAttribute>),
    /// One element of one binding.
    BindingUpdate {
        set: u32,
        binding: u32,
        element: Binding,
    },
    BindingUpdates(SpanRef<BindingRecord>),
    /// Creates an array with `count` missing elements.
    CreateArray {
        array: ResourceArrayId,
        count: u32,
    },
    DeleteArray(ResourceArrayId),
    /// Replaces array elements starting at `first`.
    ArrayElements {
        array: ResourceArrayId,
        first: u32,
        elements: SpanRef<Binding>,
    },
    BeginTransformFeedback,
    EndTransformFeedback,
    /// A guest write pointer load: the next capture of the buffer starts at
    /// the byte position.
    LoadTransformFeedback {
        buffer: u8,
        position: u32,
    },
    TransformFeedbackBuffers(SpanRef<Option<BufferRange>>),
    Draw(Draw),
    DrawTexture {
        helper: ImageHelperKind,
        source: TextureViewId,
        sampler: Option<SamplerId>,
        source_region: [[f32; 2]; 2],
        destination_region: [[f32; 2]; 2],
    },
    UpdateCounters,
    CounterReset(crate::graphics::CounterKind),
    FlushPendingQuery,
    EndHostConditional,
    Dispatch([u32; 3]),
    /// A dispatch whose group counts the GPU reads from the range.
    DispatchIndirect(BufferRange),
    CopyBuffer {
        source: BufferRange,
        destination: BufferRange,
    },
    ClearBuffer {
        range: BufferRange,
        value: u32,
    },
    CopyTextureScaled {
        source: TextureViewId,
        destination: TextureViewId,
        regions: SpanRef<crate::graphics::CopyToRegions>,
    },
    CopyTexture {
        source: TextureViewId,
        destination: TextureViewId,
    },
    CopyTextureRegion {
        source: TextureViewId,
        destination: TextureViewId,
        source_offset: [u32; 3],
        destination_offset: [u32; 3],
        extent: [u32; 3],
    },
    CopyBufferToTexture {
        source: BufferRange,
        destination: TextureViewId,
        destination_offset: [u32; 3],
        extent: [u32; 3],
        row_length: u32,
        image_height: u32,
    },
    CopyTextureToBuffer {
        source: TextureViewId,
        destination: BufferRange,
        source_offset: [u32; 3],
        extent: [u32; 3],
        row_length: u32,
        image_height: u32,
    },
    ClearRenderTargetColor {
        index: u32,
        layer: u32,
        layer_count: u32,
        mask: vk::ColorComponentFlags,
        color: vk::ClearColorValue,
    },
    ClearRenderTargetDepthStencil(DepthStencilClear),
    Barrier,
    ComputeBarrier,
    TextureBarrier,
    CommandBufferBarrier,
    DeleteBuffer(BufferHandle),
    DeleteSampler(SamplerId),
    CreateBufferView {
        view: BufferViewId,
        range: BufferRange,
        format: vk::Format,
    },
    DeleteBufferView(BufferViewId),
    SetBufferData {
        buffer: BufferHandle,
        offset: u64,
        bytes: SpanRef<u8>,
    },
    ImageHelper {
        helper: ImageHelperKind,
        operation: super::image_helper::Operation,
    },
    DeleteTexture(TextureId),
    DeleteTextureView(TextureViewId),
    /// Makes regions of a sparse-resident texture resident, or releases them.
    TextureResidency {
        texture: TextureId,
        change: ResidencyChange,
        regions: SpanRef<crate::graphics::ImageRegion>,
    },
    /// Releases completed sync points before a GPU loop dispatch.
    PreFrame,
    /// Submits the open recording, as the producer's own submission point.
    Submit,
    /// The following commands belong to a channel of this queue.
    ChannelQueue(crate::GpuQueue),
    /// The current channel released or reported a semaphore, after the work
    /// recorded so far.
    SemaphoreReleased,
    /// The current channel's ended wait orders it after the other queue's
    /// work, up to that queue's last release or all of it.
    FollowOtherQueue(crate::FollowScope),
    /// The current channel's next command reaches memory through device
    /// addresses, which no buffer use records: it is ordered after all the
    /// other queue's work, and that queue's next work after it.
    OrderAddressWork,
}
const _: () = assert!(size_of::<Command>() <= 64);

/// The change a [`Command::TextureResidency`] makes to its regions.
#[derive(Clone, Copy)]
pub(super) enum ResidencyChange {
    Resident,
    Released,
}

/// A command that owns objects and moves through the ring's cold slot or
/// the foreign queue.
pub(super) enum ColdCommand {
    /// A command whose span did not fit the arena, or was sent by another
    /// thread, with the block holding its span.
    Spilled {
        command: Command,
        spans: SpanBlock,
    },
    CreateProgram(crate::compute::compiler::ProgramRequest),
    /// A program bound to this renderer, which its id names from now on.
    RegisterProgram {
        id: ProgramId,
        program: Arc<super::resources::ProgramShared>,
    },
    CounterEvents(Arc<super::CounterQueueEvents>),
    CounterReport {
        kind: crate::graphics::CounterKind,
        result: super::counter::NativeCounterReport,
    },
    BeginHostConditional(super::HostCounterAccess),
    DriverReports {
        epoch: std::time::Instant,
        ticks_per_second: u64,
        result: super::reply::Sender<crate::driver::ReportObjects>,
    },
    UploadTexture {
        view: TextureViewId,
        bytes: super::UploadBytes,
        region: Option<([u32; 3], [u32; 3], u32)>,
    },
    /// The ASTC blocks of `plane` in `bytes[range]`, converted into the view
    /// and, when given, kept in `output`.
    ConvertAstc {
        view: TextureViewId,
        source: crate::graphics::AstcSource,
        output: Option<crate::graphics::AstcOutput>,
    },
    /// The ASTC blocks of `plane`, the texels of `source` from
    /// `source_offset` one block per texel, converted into the view.
    ConvertAstcFromTexture {
        view: TextureViewId,
        source: TextureViewId,
        source_offset: [u32; 3],
        plane: crate::graphics::AstcPlane,
    },
    /// The view's whole host data, tightly packed in `source`, or converted
    /// from `fallback` when its result was not written.
    UploadTextureFromBuffer {
        view: TextureViewId,
        source: BufferRange,
        fallback: Option<crate::graphics::AstcFallback>,
    },
    CreateBuffer {
        buffer: BufferHandle,
        size: i32,
        access: super::BufferAccess,
        result: Creation<NativeBuffer>,
    },
    CreateSparseBuffer {
        buffer: BufferHandle,
        bindings: Vec<super::SparseBinding>,
        result: Creation<NativeBuffer>,
    },
    GetBufferData {
        buffer: BufferHandle,
        offset: u64,
        size: u64,
        result: reply::Sender<super::ReadbackData>,
    },
    /// Gives the buffers the producer's guest creates from here on device
    /// addresses, until the producer retires.
    AddressGuestBuffers,
    GetBufferDeviceAddress {
        buffer: BufferHandle,
        result: reply::Sender<u64>,
    },
    /// Creates `buffer` over imported guest memory pages and replies with
    /// its device address.
    ImportGuestMemory {
        buffer: BufferHandle,
        pages: crate::GuestMemoryPages,
        uses: crate::GuestMemoryUse,
        result: Creation<NativeBuffer>,
        address: reply::Sender<u64>,
    },
    GetTextureData {
        view: TextureViewId,
        info: super::TextureInfo,
        selection: Option<[u32; 2]>,
        result: reply::Sender<super::FlushData>,
    },
    CreateTexture {
        texture: TextureId,
        info: ImageInfo,
        view_formats: Vec<vk::Format>,
        mutable: bool,
        result: Creation<NativeImage>,
    },
    /// Installs a texture created by another thread.
    InstallTexture {
        texture: TextureId,
        native: super::Result<Arc<NativeImage>>,
    },
    CreateTextureView {
        view: TextureViewId,
        texture: TextureId,
        info: ViewInfo,
        format: crate::Format,
        result: Creation<ImageView>,
    },
    /// A view another thread created for its full storage.
    InstallTextureView {
        view: TextureViewId,
        native: super::Result<Arc<ImageView>>,
    },
    CreateSampler {
        sampler: SamplerId,
        info: SamplerInfo,
    },
    Present {
        texture: TextureViewId,
        crop: super::ImageCrop,
        swap: Box<dyn FnOnce() + Send>,
    },
    CreateSync {
        point: Arc<super::sync::SyncPoint>,
        submission: super::SyncSubmission,
    },
    ShaderBlit(super::shader_request::Pending),
    TextureAction(Box<dyn FnOnce(&mut super::renderer::NativeTextureIo<'_>) + Send>),
    Flush(reply::Sender<()>),
}

/// One entry of a binding update span: a binding's header, then its
/// elements.
#[derive(Clone, Copy)]
pub(super) enum BindingRecord {
    Header { set: u32, binding: u32, count: u32 },
    Element(Binding),
}
const _: () = assert!(size_of::<BindingRecord>() <= 24);

impl Command {
    /// The end of the arena region of the command's span.
    #[inline]
    pub(super) fn arena_end(&self) -> Option<usize> {
        match *self {
            Self::State(State::Viewports(span)) => span.arena_end(),
            Self::State(State::Scissors(span)) => span.arena_end(),
            Self::State(State::Stencil(Some(span))) => span.arena_end(),
            Self::Targets { colors, .. } => colors.arena_end(),
            Self::VertexBuffers(span) => span.arena_end(),
            Self::VertexAttributes(span) => span.arena_end(),
            Self::BindingUpdates(span) => span.arena_end(),
            Self::ArrayElements { elements, .. } => elements.arena_end(),
            Self::TransformFeedbackBuffers(span) => span.arena_end(),
            Self::CopyTextureScaled { regions, .. } => regions.arena_end(),
            Self::TextureResidency { regions, .. } => regions.arena_end(),
            Self::SetBufferData { bytes, .. } => bytes.arena_end(),
            _ => None,
        }
    }
}

impl Binding {
    /// The reference with native resources for the consumer.
    pub(super) fn reference(
        self,
        slabs: &Slabs,
    ) -> super::Result<crate::graphics::descriptor::DescriptorRef> {
        use crate::graphics::{DescriptorElement as Native, descriptor::DescriptorRef as Ref};
        let sampler = |sampler: Option<SamplerId>| {
            sampler
                .map(|sampler| slabs.samplers.get(sampler).cloned())
                .transpose()
        };
        Ok(match self {
            Binding::Missing => Ref::Missing,
            Binding::Buffer(range) => {
                let element = Native::Buffer(range.native(slabs)?);
                if range.write {
                    Ref::Written(element)
                } else {
                    Ref::Element(element)
                }
            }
            Binding::EmptyBuffer { buffer, write } => {
                let element = Native::EmptyBuffer(slabs.buffers.get(buffer)?.clone());
                if write {
                    Ref::Written(element)
                } else {
                    Ref::Element(element)
                }
            }
            Binding::TexelBuffer(view) => {
                Ref::Element(Native::TexelBuffer(slabs.buffer_views.get(view)?.clone()))
            }
            Binding::Sampler(value) => {
                Ref::Element(Native::Sampler(slabs.samplers.get(value)?.clone()))
            }
            Binding::Image {
                view,
                sampler: bound,
            } => Ref::Element(Native::Image {
                view: slabs.views.get(view)?.clone(),
                sampler: sampler(bound)?,
            }),
            Binding::MissingImage { sampler: bound } => Ref::MissingImage {
                sampler: sampler(bound)?,
            },
            Binding::NullBuffer => Ref::Element(Native::AbsentBuffer(None)),
            Binding::NullTexelBuffer => Ref::Element(Native::NullTexelBuffer),
            Binding::Array(_) => {
                return Err(Arc::new(crate::Error::Unsupported(
                    "GAL resource array element",
                )));
            }
        })
    }
}

pub(super) struct IndexBuffer {
    pub range: crate::graphics::BufferRange,
    pub kind: vk::IndexType,
}
impl Draw {
    pub(super) fn native(
        self,
        index: Option<&IndexBuffer>,
        slabs: &Slabs,
    ) -> super::Result<crate::graphics::DrawCommand<crate::graphics::BufferRange>> {
        use crate::graphics::DrawCommand as Native;
        let indexed = || {
            index
                .ok_or_else(|| Arc::new(crate::Error::Unsupported("GAL index buffer is not bound")))
        };
        Ok(match self {
            Self::MeshTasks { groups } => Native::MeshTasks { groups },
            Self::Direct {
                vertices,
                instances,
                first_vertex,
                first_instance,
            } => Native::Direct {
                vertices,
                instances,
                first_vertex,
                first_instance,
            },
            Self::Indexed {
                count,
                instances,
                first_index,
                vertex_offset,
                first_instance,
            } => {
                let index = indexed()?;
                Native::Indexed {
                    indices: index.range.clone(),
                    index_type: index.kind,
                    count,
                    instances,
                    first_index,
                    vertex_offset,
                    first_instance,
                }
            }
            Self::Indirect {
                commands,
                count,
                stride,
                indexed: false,
            } => Native::Indirect {
                commands: commands.native(slabs)?,
                count,
                stride,
            },
            Self::Indirect {
                commands,
                count,
                stride,
                indexed: true,
            } => {
                let index = indexed()?;
                Native::IndexedIndirect {
                    indices: index.range.clone(),
                    index_type: index.kind,
                    commands: commands.native(slabs)?,
                    count,
                    stride,
                }
            }
            Self::IndirectCount {
                commands,
                count,
                max_count,
                stride,
                indexed: false,
            } => Native::IndirectCount {
                commands: commands.native(slabs)?,
                count: count.native(slabs)?,
                max_count,
                stride,
            },
            Self::IndirectCount {
                commands,
                count,
                max_count,
                stride,
                indexed: true,
            } => {
                let index = indexed()?;
                Native::IndexedIndirectCount {
                    indices: index.range.clone(),
                    index_type: index.kind,
                    commands: commands.native(slabs)?,
                    count: count.native(slabs)?,
                    max_count,
                    stride,
                }
            }
        })
    }
}
