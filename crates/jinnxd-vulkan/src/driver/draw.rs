//! The draws the driver records: the render targets and the rendering instance they begin, the
//! program, the dynamic state the renderer's emission diffs, the descriptor sets of the program's
//! layout, the index buffer and the draw command; the vertex input and buffers are in
//! `vertices`.
use super::{
    DriverPushed, DriverWord, Recorder, heap::HeapIndex, objects::Objects, set_cache::PartSetCache,
};
use crate::{
    Error, Result,
    descriptor_pool::DescriptorSet,
    gal::Program,
    graphics::{
        self, AttachmentFeedbackLoopInfo, DrawCommand, ImageView, NativeBuffer, NativeBufferView,
        NativeSampler, ShaderProgram,
        descriptor::{DriverElement, TemplateElement, resolve_driver_element},
    },
};
use ash::vk;
use jinnxd_shader::blocks::{PUSHED_STAGES, PushedBlock};
use std::sync::Arc;

/// The color targets a rendering instance holds at most.
pub(super) const MAX_TARGETS: usize = 8;
/// Buffer indices below this are the recorder thread's slots for the renderer's helper
/// buffers; the executor allocates the others.
pub(super) const HELPER_BUFFERS: u32 = 8;
/// View indices below this are the recorder thread's slots for the renderer's helper views.
/// The widest helper, the FSR reactivity pass, binds twelve views.
pub(super) const HELPER_VIEWS: u32 = 24;
/// Sampler indices below this are the recorder thread's slots for the renderer's helper
/// samplers.
pub(super) const HELPER_SAMPLERS: u32 = 4;

/// A buffer in the driver's table.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct BufferIndex(u32);
impl BufferIndex {
    /// Names no buffer: every buffer, in a write span.
    pub(super) const ALL: Self = Self(u32::MAX);
    pub(super) fn new(index: u32) -> Self {
        Self(index)
    }
    pub(super) fn index(self) -> u32 {
        self.0
    }
}
/// An image view in the driver's table.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ViewIndex(u32);
impl ViewIndex {
    pub(super) fn new(index: u32) -> Self {
        Self(index)
    }
    pub(super) fn index(self) -> u32 {
        self.0
    }
}
/// A sampler in the driver's table.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SamplerIndex(u32);
impl SamplerIndex {
    pub(super) fn new(index: u32) -> Self {
        Self(index)
    }
    pub(super) fn index(self) -> u32 {
        self.0
    }
}
/// A texel buffer view in the driver's table.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct BufferViewIndex(u32);
impl BufferViewIndex {
    pub(super) fn new(index: u32) -> Self {
        Self(index)
    }
    pub(super) fn index(self) -> u32 {
        self.0
    }
}
/// `size` bytes of a buffer from `offset`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct DriverRange {
    pub buffer: BufferIndex,
    pub offset: u64,
    pub size: u64,
}

/// What one binding of a program's layout holds for a draw.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum DriverBinding {
    Missing,
    Buffer(DriverRange),
    TexelBuffer(BufferViewIndex),
    Image {
        view: ViewIndex,
        sampler: Option<SamplerIndex>,
    },
    Sampler(SamplerIndex),
    /// The descriptor set of a pool heap, bound whole at the binding's set.
    Heap(HeapIndex),
    /// A slice of `count` consecutive elements starting at `first` in `DriverDraw::elements`.
    Array {
        first: u32,
        count: u32,
    },
}
/// The value of binding `binding` of set `set`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct DriverDescriptor {
    pub set: u32,
    pub binding: u32,
    pub value: DriverBinding,
}
/// What a draw launches.
pub enum DriverDrawCommand {
    /// The command as given.
    Command(DrawCommand<DriverRange>),
    /// Mesh tasks in x, as many as the 32-bit word `count` holds when the GPU reaches the draw
    /// in command order; y and z are one.
    CountedMeshTasks { count: DriverRange },
}
/// One draw.
pub struct DriverDraw<'a> {
    pub program: &'a Program,
    /// The program that runs `program`'s task stage as compute, before `program` draws its mesh
    /// stage without a task stage (`task_stage`).
    pub task_program: Option<&'a Program>,
    pub command: DriverDrawCommand,
    /// The program's stages, one bit each by stage index, whose bindings
    /// (`DriverRecorder::set_stage_bindings`) the draw binds.
    pub stages: u8,
    /// The changes of the graphics pushed block, with their words.
    pub pushed: DriverPushed,
    pub words: &'a [DriverWord],
    /// What the draw captures into while the game enables transform feedback; none otherwise.
    pub capture: Option<super::DriverCapture>,
}

/// A set of the bound targets: one bit per color slot, and the depth target.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct TargetSet(u16);
impl TargetSet {
    pub const DEPTH: Self = Self(1 << MAX_TARGETS);
    /// The color target of `slot`.
    pub fn color(slot: usize) -> Self {
        debug_assert!(slot < MAX_TARGETS, "a color target slot");
        Self(1 << slot)
    }
    /// The color targets of `slots`, one bit per slot.
    fn colors(slots: u32) -> Self {
        Self(slots as u16 & (Self::DEPTH.0 - 1))
    }
    pub fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }
    fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
    pub(super) fn is_empty(self) -> bool {
        self.0 == 0
    }
    pub(super) fn intersects(self, other: Self) -> bool {
        self.0 & other.0 != 0
    }
    fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }
    fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
    fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }
    /// The aspects of the targets, as `vkCmdSetAttachmentFeedbackLoopEnableEXT` takes them.
    fn feedback_aspects(self) -> vk::ImageAspectFlags {
        let mut aspects = vk::ImageAspectFlags::NONE;
        if !self.without(Self::DEPTH).is_empty() {
            aspects |= vk::ImageAspectFlags::COLOR;
        }
        if self.contains(Self::DEPTH) {
            aspects |= vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
        }
        aspects
    }
}

/// The render targets of the following draws.
#[derive(Default)]
pub(super) struct Targets {
    pub(super) colors: Vec<Option<Arc<ImageView>>>,
    pub(super) depth: Option<Arc<ImageView>>,
    pub(super) extent: [u32; 2],
    pub(super) layers: u32,
    samples: Option<vk::SampleCountFlags>,
    /// The rendering instance of these targets is open in the part.
    pub(super) rendering: bool,
    /// Full-area unconditioned clears deferred until rendering opens with `LOAD_OP_CLEAR`.
    pub(super) clear_colors: [Option<vk::ClearColorValue>; MAX_TARGETS],
    pub(super) clear_depth: Option<f32>,
    pub(super) clear_stencil: Option<u32>,
    /// The targets the following draws read as textures.
    pub(super) reads: TargetSet,
    /// The targets the following draws can write by their color masks and their depth and
    /// stencil state. A draw writes the color targets among them that its program has a
    /// fragment output for.
    writes: TargetSet,
    /// The targets a rendering instance can declare feedback loops: the device has the
    /// declaration for an instance and for a draw, and the view has the usage.
    declarable: TargetSet,
    /// The targets a draw both read and wrote since they were set: their rendering instances
    /// declare them feedback loops.
    feedback: TargetSet,
    /// Whether the current target views are already retained by the open part.
    pub(super) kept_in_part: bool,
}
impl Targets {
    pub(super) fn has_pending_clears(&self) -> bool {
        self.clear_depth.is_some()
            || self.clear_stencil.is_some()
            || self.clear_colors.iter().any(Option::is_some)
    }
    /// The targets whose deferred clears the next rendering instance applies.
    fn pending_clears(&self) -> TargetSet {
        let mut cleared = TargetSet::default();
        for (slot, clear) in self.clear_colors.iter().enumerate() {
            if clear.is_some() {
                cleared.insert(TargetSet::color(slot));
            }
        }
        if self.clear_depth.is_some() || self.clear_stencil.is_some() {
            cleared.insert(TargetSet::DEPTH);
        }
        cleared
    }
    pub(super) fn clear_pending(&mut self) {
        self.clear_colors = [None; MAX_TARGETS];
        self.clear_depth = None;
        self.clear_stencil = None;
    }
}

/// The index in a draw's descriptors of the first descriptor of each binding number of the set
/// being bound; every entry is `NO_DESCRIPTOR` between sets.
#[derive(Default)]
pub(super) struct BindingIndex(Vec<u16>);
/// No descriptor of the binding.
const NO_DESCRIPTOR: u16 = u16::MAX;
impl BindingIndex {
    /// Indexes the descriptors of set `set`; the first descriptor of a binding counts.
    pub(super) fn index(&mut self, descriptors: &[DriverDescriptor], set: u32) {
        for (at, descriptor) in descriptors.iter().enumerate() {
            if descriptor.set != set {
                continue;
            }
            let binding = descriptor.binding as usize;
            if self.0.len() <= binding {
                self.0.resize(binding + 1, NO_DESCRIPTOR);
            }
            if self.0[binding] == NO_DESCRIPTOR {
                self.0[binding] = at as u16;
            }
        }
    }
    /// The value of the indexed descriptor of binding `binding`, if there is one.
    pub(super) fn get<'a>(
        &self,
        descriptors: &'a [DriverDescriptor],
        binding: u32,
    ) -> Option<&'a DriverBinding> {
        self.0
            .get(binding as usize)
            .copied()
            .filter(|&at| at != NO_DESCRIPTOR)
            .map(|at| &descriptors[usize::from(at)].value)
    }
    /// Empties the entries `index` filled for set `set` of `descriptors`.
    pub(super) fn clear(&mut self, descriptors: &[DriverDescriptor], set: u32) {
        for descriptor in descriptors {
            if descriptor.set == set {
                self.0[descriptor.binding as usize] = NO_DESCRIPTOR;
            }
        }
    }
    /// Empties the entries `index` filled for any set of `descriptors`.
    pub(super) fn clear_all(&mut self, descriptors: &[DriverDescriptor]) {
        for descriptor in descriptors {
            if let Some(entry) = self.0.get_mut(descriptor.binding as usize) {
                *entry = NO_DESCRIPTOR;
            }
        }
    }
}

/// The per-draw scratch the recorder reuses.
#[derive(Default)]
pub(super) struct Scratch {
    data: Vec<TemplateElement>,
    lease_key: Vec<[u64; 3]>,
    pub(super) by_binding: BindingIndex,
    pub(super) set_bytes: Vec<u8>,
    pub(super) descriptors: Vec<DriverDescriptor>,
}

/// The texture, image and heap bindings each stage of each bind point was last sent, and their
/// join for the stages of the last draw or dispatch.
#[derive(Default)]
pub(super) struct StageBindings {
    stages: [[(Vec<DriverDescriptor>, Vec<DriverBinding>); PUSHED_STAGES]; 2],
    joined: [JoinedBindings; 2],
}
#[derive(Default)]
struct JoinedBindings {
    /// The stages joined, one bit each by stage index; none after a stage's bindings changed.
    stages: Option<u8>,
    descriptors: Vec<DriverDescriptor>,
    elements: Vec<DriverBinding>,
}
impl StageBindings {
    /// The bindings of the stages `stages` of bind point `point`, in stage order, joined again
    /// only after their stages or a stage's bindings changed. An array's `first` counts from
    /// the joined elements' start.
    fn join(&mut self, point: usize, stages: u8) -> &mut JoinedBindings {
        let joined = &mut self.joined[point];
        if joined.stages != Some(stages) {
            joined.descriptors.clear();
            joined.elements.clear();
            for (stage, (descriptors, elements)) in self.stages[point].iter().enumerate() {
                if stages & 1 << stage == 0 {
                    continue;
                }
                let start = joined.elements.len() as u32;
                joined.elements.extend_from_slice(elements);
                joined
                    .descriptors
                    .extend(
                        descriptors
                            .iter()
                            .map(|&descriptor| match descriptor.value {
                                DriverBinding::Array { first, count } => DriverDescriptor {
                                    value: DriverBinding::Array {
                                        first: first + start,
                                        count,
                                    },
                                    ..descriptor
                                },
                                _ => descriptor,
                            }),
                    );
            }
            joined.stages = Some(stages);
        }
        joined
    }
}

/// Which stage bindings are currently bound at a command buffer bind point.
#[derive(Clone, Copy, PartialEq, Eq)]
enum BindingSource {
    Graphics,
    Compute,
    Task,
}

/// Identifies the program or compatible persistent-heap descriptor-buffer layout whose joined
/// stage bindings are bound on a command buffer at one bind point.
#[derive(Clone, Copy, PartialEq, Eq)]
enum BoundStageKey {
    Program(usize),
    PersistentHeaps {
        allocator: usize,
        active_sets: u16,
        push_range: (u32, u32, u32),
    },
}
impl BoundStageKey {
    fn for_program(program: &ShaderProgram, persistent_only: bool) -> Self {
        if persistent_only && program.push_ranges.len() == 1 {
            Self::PersistentHeaps {
                allocator: Arc::as_ptr(&program.descriptors).addr(),
                active_sets: program.descriptor_summary.active_sets,
                push_range: program.push_ranges[0],
            }
        } else {
            Self::Program(std::ptr::from_ref(program).addr())
        }
    }
}

/// The index buffer, descriptor sets, descriptor buffers and pushed block bound in the open
/// part.
#[derive(Default)]
pub(super) struct Bound {
    indices: Option<(vk::Buffer, u64, vk::IndexType)>,
    /// The heap sets bound at the graphics and the compute bind point.
    heaps: [BoundHeaps; 2],
    /// Descriptor buffers bound via `VK_EXT_descriptor_buffer`.
    pub(super) descriptor_buffers: BoundDescriptorBuffers,
    /// The block last pushed at each bind point, the command buffer it went to and the program
    /// it was pushed for. Every program in the block form at a bind point declares the same push
    /// range, which keeps the words valid across program changes in Vulkan, but Mesa 26.2.6 RADV
    /// with shader objects drops them when another shader is bound, so every driver pushes the
    /// block again at a program change, one 64-byte push. The part keeps every program it binds,
    /// so a program's address names it within one command buffer.
    pushed: [Option<(vk::CommandBuffer, usize, PushedBlock)>; 2],
    /// The command buffer, binding source and program or persistent-heap layout each bind
    /// point's stage bindings were last bound on and for; none once a binding, a heap or the
    /// bound descriptor buffers changed, or another program's sets, such as a helper's, were
    /// bound at the point.
    stage_bindings: [Option<(vk::CommandBuffer, BindingSource, BoundStageKey)>; 2],
}
#[derive(Default)]
pub(super) struct BoundDescriptorBuffers {
    pub(super) command: vk::CommandBuffer,
    pub(super) buffers: smallvec::SmallVec<[(u64, vk::BufferUsageFlags); 16]>,
    pub(super) points: [BoundDescriptorBufferPoint; 2],
}
#[derive(Default)]
pub(super) struct BoundDescriptorBufferPoint {
    pub(super) layout: vk::PipelineLayout,
    pub(super) push_constants: PushRanges,
    pub(super) set_ids: smallvec::SmallVec<[u32; 8]>,
    pub(super) sets: smallvec::SmallVec<[Option<(u32, u64)>; 8]>,
}
/// The pipeline layout sets were last bound with at one bind point, and the sets bound with
/// it at each set number, null where none is. Tracked per command buffer so `upload` and `main`
/// never alias each other's bound state.
#[derive(Default)]
struct BoundHeaps {
    command: vk::CommandBuffer,
    layout: vk::PipelineLayout,
    push_constants: PushRanges,
    set_ids: smallvec::SmallVec<[u32; 8]>,
    sets: Vec<vk::DescriptorSet>,
}

/// A pipeline layout's push constant ranges as `(stages, offset, size)`, which decide whether
/// two layouts are compatible for the sets bound before a program change.
pub(super) type PushRanges = smallvec::SmallVec<[(u32, u32, u32); 1]>;
/// The length of the prefix of sets that stay bound when a layout with sets `set_ids` and push
/// ranges `push` replaces one with `bound_ids` and `bound_push`: Vulkan keeps a set bound only
/// under layouts with identical push constant ranges and identical layouts up to that set.
pub(super) fn compatible_prefix(
    (bound_ids, bound_push): (&[u32], &[(u32, u32, u32)]),
    (set_ids, push): (&[u32], &[(u32, u32, u32)]),
) -> usize {
    if bound_push != push {
        return 0;
    }
    bound_ids
        .iter()
        .zip(set_ids)
        .take_while(|(a, b)| a == b)
        .count()
}
impl Bound {
    /// Invalidates cached descriptor-set state at `point` when switching to descriptor buffers.
    pub(super) fn invalidate_descriptor_sets(&mut self, point: vk::PipelineBindPoint) {
        self.stage_bindings[usize::from(point == vk::PipelineBindPoint::COMPUTE)] = None;
        let heaps = &mut self.heaps[usize::from(point == vk::PipelineBindPoint::COMPUTE)];
        heaps.command = vk::CommandBuffer::null();
        heaps.layout = vk::PipelineLayout::null();
        heaps.sets.clear();
    }
    /// Invalidates cached descriptor-buffer state when a helper binds regular descriptor sets.
    pub(super) fn invalidate_descriptor_buffers(&mut self) {
        self.descriptor_buffers.command = vk::CommandBuffer::null();
        self.descriptor_buffers.buffers.clear();
        self.descriptor_buffers_rebound();
    }
    /// The bound descriptor buffers changed, which unbinds the sets of both bind points: the
    /// recorded set offsets and stage bindings of both points no longer hold.
    pub(super) fn descriptor_buffers_rebound(&mut self) {
        self.descriptor_buffers.invalidate_points();
        self.forget_stage_bindings();
    }
    /// Sets are bound on `command` at `point` with `layout`. Switching command buffers clears
    /// cached state; switching to a layout compatible for the leading sets (`compatible_prefix`)
    /// keeps those sets bound.
    fn binding_with(
        &mut self,
        command: vk::CommandBuffer,
        point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        set_ids: &[u32],
        push_constants: &[(u32, u32, u32)],
    ) {
        let heaps = &mut self.heaps[usize::from(point == vk::PipelineBindPoint::COMPUTE)];
        if heaps.command != command {
            heaps.command = command;
            heaps.layout = layout;
            heaps.push_constants.clear();
            heaps.push_constants.extend_from_slice(push_constants);
            heaps.set_ids.clear();
            heaps.set_ids.extend_from_slice(set_ids);
            heaps.sets.clear();
            return;
        }
        if heaps.layout == layout {
            return;
        }
        let kept = compatible_prefix(
            (&heaps.set_ids, &heaps.push_constants),
            (set_ids, push_constants),
        );
        heaps.layout = layout;
        if heaps.push_constants.as_slice() != push_constants {
            heaps.push_constants.clear();
            heaps.push_constants.extend_from_slice(push_constants);
        }
        if heaps.set_ids.as_slice() != set_ids {
            heaps.set_ids.clear();
            heaps.set_ids.extend_from_slice(set_ids);
        }
        heaps.sets.truncate(kept);
    }
    /// Forgets the stage bindings bound at both bind points, after a heap changed whose version
    /// a bound set may name, or after the bound descriptor buffers changed.
    pub(super) fn forget_stage_bindings(&mut self) {
        self.stage_bindings = [None; 2];
    }
    /// Whether `command` holds the stage bindings of `source` at `point` for `program` already:
    /// either for the exact program, or for a persistent-heap descriptor-buffer layout with
    /// identical set layouts, active sets and push constant range.
    fn stage_bindings_bound(
        &self,
        command: vk::CommandBuffer,
        point: usize,
        source: BindingSource,
        program: &ShaderProgram,
    ) -> bool {
        let Some((bound_command, bound_source, key)) = self.stage_bindings[point] else {
            return false;
        };
        if bound_command != command || bound_source != source {
            return false;
        }
        match key {
            BoundStageKey::Program(program_address) => {
                program_address == std::ptr::from_ref(program).addr()
            }
            BoundStageKey::PersistentHeaps {
                allocator,
                active_sets,
                push_range,
            } => {
                program.descriptors.uses_descriptor_buffer()
                    && program.descriptor_summary.all_persistent
                    && program.descriptor_summary.active_sets == active_sets
                    && Arc::as_ptr(&program.descriptors).addr() == allocator
                    && program.push_ranges.as_slice() == [push_range]
            }
        }
    }
    /// Whether `pushed` is the block last pushed on `command` at `point` for `program`; records
    /// it as pushed when not.
    fn pushed_unchanged(
        &mut self,
        command: vk::CommandBuffer,
        point: vk::PipelineBindPoint,
        (program, pushed): (&ShaderProgram, &PushedBlock),
    ) -> bool {
        let next = Some((command, std::ptr::from_ref(program).addr(), *pushed));
        let last = &mut self.pushed[usize::from(point == vk::PipelineBindPoint::COMPUTE)];
        std::mem::replace(last, next) == next
    }
    /// `program`'s sets are about to be bound at `point`: they replace the stage bindings bound
    /// there, and when `program`'s push range is not `block`, its layout disturbs the pushed
    /// words.
    fn binding_program(
        &mut self,
        point: vk::PipelineBindPoint,
        program: &ShaderProgram,
        block: vk::PushConstantRange,
    ) {
        let index = usize::from(point == vk::PipelineBindPoint::COMPUTE);
        self.stage_bindings[index] = None;
        let block_form = program.push_ranges.as_slice()
            == [(block.stage_flags.as_raw(), block.offset, block.size)];
        if !block_form {
            self.pushed[index] = None;
        }
    }
    /// Whether heap set `handle` is bound at set `set` at `point`, under the layout of the last
    /// `binding_with`; records it as bound when not. Binding other sets with the same layout
    /// leaves it bound.
    fn heap_bound(
        &mut self,
        point: vk::PipelineBindPoint,
        set: u32,
        handle: vk::DescriptorSet,
    ) -> bool {
        let heaps = &mut self.heaps[usize::from(point == vk::PipelineBindPoint::COMPUTE)];
        let set = set as usize;
        if heaps.sets.len() <= set {
            heaps.sets.resize(set + 1, vk::DescriptorSet::null());
        }
        std::mem::replace(&mut heaps.sets[set], handle) == handle
    }
}

impl Recorder {
    pub(super) fn add_buffer(&mut self, buffer: BufferIndex, native: Arc<NativeBuffer>) {
        self.buffers.insert(buffer.0, native);
    }
    /// Drops buffer `buffer` from the table once the parts that used it completed.
    pub(super) fn release_buffer(&mut self, buffer: BufferIndex) {
        self.release_buffer_after(buffer, 0);
    }
    /// Drops buffer `buffer` from the table once part `part` and the parts that used it
    /// completed.
    pub(super) fn release_buffer_after(&mut self, buffer: BufferIndex, part: u64) {
        self.mesh_counts.buffer_released(buffer);
        self.buffers.release_after(buffer.0, part);
    }
    pub(super) fn add_view(&mut self, view: ViewIndex, native: Arc<ImageView>) {
        self.views.insert(view.0, native);
    }
    /// Drops view `view` from the table once the parts that used it completed.
    pub(super) fn release_view(&mut self, view: ViewIndex) {
        self.views.release(view.0);
    }
    pub(super) fn add_buffer_view(&mut self, view: BufferViewIndex, native: Arc<NativeBufferView>) {
        self.buffer_views.insert(view.0, native);
    }
    /// Drops texel buffer view `view` from the table once the parts that used it completed.
    pub(super) fn release_buffer_view(&mut self, view: BufferViewIndex) {
        self.buffer_views.release(view.0);
    }
    /// Adds a sampler, kept for the recorder's life.
    pub(super) fn add_sampler(&mut self, sampler: SamplerIndex, native: Arc<NativeSampler>) {
        self.samplers.insert(sampler.0, native);
    }
    /// The buffer of `buffer`, used by the open part.
    pub(super) fn use_buffer(&mut self, buffer: BufferIndex) -> &Arc<NativeBuffer> {
        self.buffers.used(buffer.0, self.epoch)
    }
    /// The renderer's range of `range`, used by the open part.
    pub(super) fn native_range(&mut self, range: &DriverRange) -> graphics::BufferRange {
        graphics::BufferRange {
            buffer: self.use_buffer(range.buffer).clone(),
            offset: range.offset,
            size: range.size,
        }
    }
    /// Places a buffer of the renderer's helpers at helper slot `slot` of the table for this
    /// part: the table drops it once the part completed.
    pub(super) fn helper_buffer(&mut self, slot: u32, buffer: &Arc<NativeBuffer>) -> BufferIndex {
        debug_assert!(slot < HELPER_BUFFERS, "a helper buffer slot");
        self.buffers.replace(slot, buffer.clone());
        self.buffers.used(slot, self.epoch);
        BufferIndex(slot)
    }
    /// Places a view of the renderer's helpers at helper slot `slot` for this part.
    pub(super) fn helper_view(&mut self, slot: u32, view: &Arc<ImageView>) -> ViewIndex {
        debug_assert!(slot < HELPER_VIEWS, "a helper view slot");
        self.views.replace(slot, view.clone());
        self.views.used(slot, self.epoch);
        ViewIndex(slot)
    }
    /// Places a sampler of the renderer's helpers at helper slot `slot` for this part.
    pub(super) fn helper_sampler(
        &mut self,
        slot: u32,
        sampler: &Arc<NativeSampler>,
    ) -> SamplerIndex {
        debug_assert!(slot < HELPER_SAMPLERS, "a helper sampler slot");
        self.samplers.replace(slot, sampler.clone());
        self.samplers.used(slot, self.epoch);
        SamplerIndex(slot)
    }
    /// Sets the render targets of the following draws: the first `count` color slots in order
    /// and the depth target, rendering `extent` of the layers that every bound view has. A draw
    /// whose shaders write no layer renders the first.
    pub(super) fn set_targets(
        &mut self,
        colors: [Option<Arc<ImageView>>; MAX_TARGETS],
        count: usize,
        depth: Option<Arc<ImageView>>,
        extent: [u32; 2],
    ) -> Result<()> {
        // The reads name the targets set before.
        self.targets.reads = TargetSet::default();
        let same = self.targets.extent == extent
            && self.targets.colors.len() == count
            && same_view(self.targets.depth.as_ref(), depth.as_ref())
            && self
                .targets
                .colors
                .iter()
                .zip(&colors)
                .all(|(bound, view)| same_view(bound.as_ref(), view.as_ref()));
        if same {
            return Ok(());
        }
        self.end_rendering_without_buffer_writes()?;
        self.run.order_target_writes();
        self.rates.targets_changed();
        self.targets.feedback = TargetSet::default();
        self.targets.kept_in_part = false;
        self.targets.colors.clear();
        self.targets.colors.extend(colors.into_iter().take(count));
        self.targets.depth = depth;
        self.targets.samples = self
            .targets
            .colors
            .iter()
            .flatten()
            .chain(self.targets.depth.as_ref())
            .next()
            .map(|view| view.image.info.samples);
        self.targets.extent = extent;
        self.targets.layers = self
            .targets
            .colors
            .iter()
            .flatten()
            .chain(self.targets.depth.as_ref())
            .map(|view| view.range.layer_count)
            .min()
            .unwrap_or(1);
        self.targets.declarable = self.declarable_targets();
        self.target_writes_changed();
        Ok(())
    }
    /// The bound targets a rendering instance can declare feedback loops. Draws use shader
    /// objects, which state a loop's aspects per draw, so the device needs both declarations.
    fn declarable_targets(&self) -> TargetSet {
        let features = self.device.enabled_features();
        let mut declarable = TargetSet::default();
        if !features.unified_image_layouts || !features.attachment_feedback_loop_dynamic_state {
            return declarable;
        }
        for (slot, view) in self.targets.colors.iter().enumerate() {
            if view
                .as_ref()
                .is_some_and(|view| view.admits_feedback_loop())
            {
                declarable.insert(TargetSet::color(slot));
            }
        }
        if self
            .targets
            .depth
            .as_ref()
            .is_some_and(|view| view.admits_feedback_loop())
        {
            declarable.insert(TargetSet::DEPTH);
        }
        declarable
    }
    /// Derives the targets the following draws can write, after the targets, the color masks
    /// or the depth and stencil state changed.
    pub(super) fn target_writes_changed(&mut self) {
        let state = &self.state;
        let mut writes = TargetSet::default();
        for (slot, view) in self.targets.colors.iter().enumerate() {
            let masked = state
                .blend
                .get(slot)
                .is_some_and(|blend| blend.write_mask.is_empty());
            if view.is_some() && !masked {
                writes.insert(TargetSet::color(slot));
            }
        }
        let writes_stencil = |face: &vk::StencilOpState| {
            face.write_mask != 0
                && [face.fail_op, face.pass_op, face.depth_fail_op]
                    .iter()
                    .any(|op| *op != vk::StencilOp::KEEP)
        };
        if self.targets.depth.is_some()
            && (state.depth_test && state.depth_write
                || state
                    .stencil
                    .is_some_and(|faces| faces.iter().any(writes_stencil)))
        {
            writes.insert(TargetSet::DEPTH);
        }
        self.targets.writes = writes;
    }
    /// Ends the open rendering instance, or flushes deferred clears, before work that may write
    /// buffer memory: a transfer, a dispatch, a report pass or a part's end. Counts staged for
    /// mesh draws stop being current (`mesh_counts`).
    pub(super) fn end_rendering(&mut self) -> Result<()> {
        self.mesh_counts.buffer_writes_follow();
        self.end_rendering_without_buffer_writes()
    }
    /// Ends the open rendering instance, or flushes deferred clears, where no work that writes
    /// buffer memory follows before the next draw: a change of targets or of rendering state, a
    /// clear of the bound targets, or a game barrier, which decides on the staged counts itself.
    /// A flush opens an instance that records no draw, so it begins no counter segment and
    /// needs no segment room: nothing on this path ends the part.
    pub(super) fn end_rendering_without_buffer_writes(&mut self) -> Result<()> {
        if !self.targets.rendering {
            if !self.targets.has_pending_clears() || self.failed {
                self.targets.clear_pending();
                return Ok(());
            }
            let command = self.command()?;
            self.end_writes_for_graphics(command);
            self.keep_targets();
            self.open_rendering(command)?;
        }
        self.end_capture()?;
        self.targets.rendering = false;
        self.rates.rendering_ended(&self.targets);
        let command = self
            .open
            .as_ref()
            .expect("rendering is open in a part")
            .command;
        // SAFETY: The rendering instance began in this command buffer; the report hook runs
        // inside it.
        unsafe {
            if let Some(reports) = &mut self.reports {
                reports.end_instance(&self.device, command);
            }
            self.device.raw.cmd_end_rendering(command);
        }
        Ok(())
    }
    /// Begins a rendering instance for draws and bound-target clears, after checking that its
    /// first draw finds free counter segment slots.
    pub(super) fn begin_rendering(&mut self, command: vk::CommandBuffer) -> Result<()> {
        if let Some(reports) = &self.reports {
            reports.prepare_instance()?;
        }
        self.open_rendering(command)
    }
    /// Begins a rendering instance of the targets, loading or clearing each attachment.
    fn open_rendering(&mut self, command: vk::CommandBuffer) -> Result<()> {
        let mut rate = self.rate_attachment(command)?;
        self.run.targets_written(self.targets.pending_clears());
        let feedback = self.targets.feedback;
        let feedback_loop = AttachmentFeedbackLoopInfo::ENABLED;
        let attachment =
            |view: &Arc<ImageView>, clear: Option<vk::ClearValue>, target: TargetSet| {
                let info = vk::RenderingAttachmentInfo::default()
                    .image_view(view.handle)
                    .image_layout(vk::ImageLayout::GENERAL)
                    .store_op(vk::AttachmentStoreOp::STORE);
                let info = match clear {
                    Some(value) => info.load_op(vk::AttachmentLoadOp::CLEAR).clear_value(value),
                    None => info.load_op(vk::AttachmentLoadOp::LOAD),
                };
                if feedback.contains(target) {
                    feedback_loop.declare(info)
                } else {
                    info
                }
            };
        let mut colors = [vk::RenderingAttachmentInfo::default(); MAX_TARGETS];
        for (slot, view) in self.targets.colors.iter().enumerate().take(colors.len()) {
            if let Some(view) = view {
                let clear = self.targets.clear_colors[slot]
                    .take()
                    .map(|color| vk::ClearValue { color });
                colors[slot] = attachment(view, clear, TargetSet::color(slot));
            } else {
                self.targets.clear_colors[slot] = None;
            }
        }
        let clear_depth = self.targets.clear_depth.take();
        let clear_stencil = self.targets.clear_stencil.take();
        let depth_attachment = self.targets.depth.as_ref().map(|view| {
            let clear = clear_depth.map(|depth| vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue { depth, stencil: 0 },
            });
            attachment(view, clear, TargetSet::DEPTH)
        });
        let stencil_attachment = self.targets.depth.as_ref().map(|view| {
            let clear = clear_stencil.map(|stencil| vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 0.0,
                    stencil,
                },
            });
            attachment(view, clear, TargetSet::DEPTH)
        });
        let aspects = self
            .targets
            .depth
            .as_ref()
            .map_or(vk::ImageAspectFlags::empty(), |view| view.range.aspect_mask);
        let [width, height] = self.targets.extent;
        let mut info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D::default(),
                extent: vk::Extent2D { width, height },
            })
            .layer_count(self.targets.layers)
            .color_attachments(&colors[..self.targets.colors.len()]);
        if let Some(rate) = &mut rate {
            info = info.push_next(rate);
        }
        if let Some(depth) = &depth_attachment
            && aspects.contains(vk::ImageAspectFlags::DEPTH)
        {
            info = info.depth_attachment(depth);
        }
        if let Some(stencil) = &stencil_attachment
            && aspects.contains(vk::ImageAspectFlags::STENCIL)
        {
            info = info.stencil_attachment(stencil);
        }
        // SAFETY: The part records outside rendering; the views are kept with it.
        unsafe { self.device.raw.cmd_begin_rendering(command, &info) };
        self.targets.rendering = true;
        Ok(())
    }
    /// The following draws read the bound targets `reads` as textures.
    pub(super) fn set_target_reads(&mut self, reads: TargetSet) {
        self.targets.reads = reads;
    }
    /// Prepares the rendering instance of the next draw, which reads the bound targets `reads`
    /// as textures and writes the bound targets `writes`. Vulkan lets a draw read an attachment
    /// only when no earlier command of the instance wrote it and the draw does not write it,
    /// unless the instance declares the attachment a feedback loop.
    ///
    /// A target the draw only reads is ordered behind its writes: the open instance ends where
    /// it wrote the target, and the next begins behind a barrier from attachment writes. A
    /// target the draw also writes is declared a feedback loop from this instance on, where
    /// it can be (`Targets::declarable`); otherwise the draw renders it without one. Without
    /// either, Radeon GPUs that keep the attachment compressed or bin its primitives return
    /// wrong texels.
    #[cold]
    fn order_target_reads(&mut self, reads: TargetSet, writes: TargetSet) -> Result<()> {
        let written = reads.intersection(writes);
        let loops = written.intersection(self.targets.declarable);
        let declares = !self.targets.feedback.contains(loops);
        let clears = !self.targets.rendering && reads.intersects(self.targets.pending_clears());
        if self.run.wrote_targets(reads.without(written)) || clears || declares {
            if self.targets.rendering || clears {
                self.end_rendering_without_buffer_writes()?;
            }
            self.run.order_target_writes();
        }
        if declares {
            self.targets.feedback.insert(loops);
        }
        Ok(())
    }
    pub(super) fn keep_targets(&mut self) {
        if self.targets.kept_in_part {
            return;
        }
        self.targets.kept_in_part = true;
        let kept = &mut self.open.as_mut().expect("a part is open").resources;
        let targets = &self.targets;
        kept.views.extend(
            targets
                .colors
                .iter()
                .flatten()
                .chain(&targets.depth)
                .cloned(),
        );
    }
    /// Records `draw` with the current targets and state once its program is ready.
    pub(super) fn draw(&mut self, draw: DriverDraw<'_>) -> Result<()> {
        self.change_pushed(super::blocks::GRAPHICS_POINT, &draw.pushed, draw.words)?;
        if self
            .reports
            .as_ref()
            .is_some_and(super::reports::Reports::skips)
        {
            return Ok(());
        }
        // Staging a count ends rendering, so it comes before the checks of a closed instance.
        let mut launch = match draw.command {
            DriverDrawCommand::Command(launch) => launch,
            DriverDrawCommand::CountedMeshTasks { count } => self.counted_mesh_tasks(count)?,
        };
        self.draw_cut_point()?;
        let program = draw.program.wait_native()?;
        let capture = draw
            .capture
            .filter(|_| program.transform_feedback().is_some());
        self.end_other_capture(program, capture.as_ref())?;
        let mut topology = self.state.topology;
        if program.tessellation() {
            topology = vk::PrimitiveTopology::PATCH_LIST;
        } else if topology == vk::PrimitiveTopology::PATCH_LIST {
            return Ok(());
        }
        let writes = self.targets.writes.intersection(
            TargetSet::colors(program.fragment_output_slots()).union(TargetSet::DEPTH),
        );
        if !self.targets.reads.is_empty() {
            self.order_target_reads(self.targets.reads, writes)?;
        }
        if draw.task_program.is_some() {
            self.end_rendering_without_buffer_writes()?;
        }
        if !self.targets.rendering {
            self.make_segment_room()?;
        }
        let task_draw = match draw.task_program {
            Some(task) => match self.run_task_program(task.wait_native()?, &launch)? {
                Some(task_draw) => Some(task_draw),
                None => return Ok(()),
            },
            None => None,
        };
        self.select_rate_program(program)?;
        if !program.tessellation()
            && let Some(pattern) = self.index_pattern
        {
            launch = self.convert_pattern(pattern, launch)?;
        }
        if program.writes_buffers() {
            self.mesh_counts.draw_writes_buffers();
        }
        if self.targets.rendering && self.capture_needs_counter_barrier(capture.as_ref()) {
            self.end_rendering_without_buffer_writes()?;
        }
        let command = self.command()?;
        if !self.targets.rendering {
            self.end_writes_for_graphics(command);
            if capture.is_some() {
                self.order_counters(command);
            }
            self.keep_targets();
            self.begin_rendering(command)?;
        }
        self.run.targets_written(writes);
        // The declared targets this draw reads and writes: shader objects state them per draw.
        let feedback_loops = self
            .targets
            .reads
            .intersection(writes)
            .intersection(self.targets.feedback);
        let samples = self.targets.samples.unwrap_or(vk::SampleCountFlags::TYPE_1);
        let colors = self.targets.colors.len();
        let depth = self.targets.depth.is_some();
        let logic_op = self.state.logic_op.is_some() && self.device.features().logic_op != 0;
        // SAFETY: The part's rendering instance is open; every native this draw binds is
        // kept with the part.
        unsafe {
            self.emitted.bind_program(command, program);
            let state = self.state.borrow().adjusted(
                &self.device,
                graphics::DrawState {
                    topology,
                    colors,
                    depth,
                },
            );
            state.emit(
                &self.device,
                command,
                graphics::EffectiveState {
                    samples,
                    tessellation: program.tessellation(),
                    logic_op,
                    feedback_aspects: feedback_loops.feedback_aspects(),
                    fragment_rate: self.rates.fragment_rate(),
                },
                &mut self.emitted,
            )?;
        }
        if !matches!(
            launch,
            DrawCommand::MeshTasks { .. } | DrawCommand::MeshTasksIndirect { .. }
        ) {
            // SAFETY: The part retains the bound program and vertex buffers.
            unsafe { self.bind_vertices(command, program)? };
        }
        self.bind_stage_bindings(
            command,
            program,
            draw.stages,
            vk::PipelineBindPoint::GRAPHICS,
        )?;
        match &task_draw {
            None => {
                self.push_block(command, vk::PipelineBindPoint::GRAPHICS, program);
                // SAFETY: As above; `end_other_capture` ended a capture this one does not
                // continue, and the instance began behind the barrier from its counter writes.
                unsafe {
                    let draw_capture = match capture {
                        Some(capture) => {
                            self.begin_capture(command, program, capture)?;
                            graphics::DrawCapture::Captures
                        }
                        None => graphics::DrawCapture::NoCapture,
                    };
                    self.begin_draw_reports(command, draw_capture);
                    self.record_draw(command, &launch);
                }
            }
            Some(task_draw) => {
                self.push_task_mesh_block(command, program, task_draw);
                // SAFETY: As above; the rendering instance began behind the barrier from the
                // dispatch's writes.
                unsafe {
                    self.begin_draw_reports(command, graphics::DrawCapture::NoCapture);
                    self.record_task_mesh_draw(command, task_draw);
                }
            }
        }
        self.keep_program(program);
        Ok(())
    }

    /// Begins the counter segments of a draw and opens its conditional scope.
    ///
    /// # Safety
    /// The part's rendering instance is open, before the draw.
    unsafe fn begin_draw_reports(
        &mut self,
        command: vk::CommandBuffer,
        capture: graphics::DrawCapture,
    ) {
        if let Some(reports) = &mut self.reports {
            // SAFETY: Forwarded from this function's contract.
            unsafe {
                reports.begin_draw(&self.device, command, capture);
                reports.select(&self.device, command);
            }
        }
    }

    /// Binds the index buffer of `draw` where it differs from the bound one, and records it.
    ///
    /// # Safety
    /// The part's rendering instance is open with the draw's program and state bound.
    unsafe fn record_draw(&mut self, command: vk::CommandBuffer, draw: &DrawCommand<DriverRange>) {
        let part = self.epoch;
        let mut handle = |range: &DriverRange| self.buffers.used(range.buffer.0, part).inner.handle;
        let raw = &self.device.raw;
        // SAFETY: The caller's contract; the table keeps every buffer used here until the
        // part completes.
        unsafe {
            let mut bind_indices = |buffer, offset, index_type| {
                let bound = (buffer, offset, index_type);
                if self.bound.indices != Some(bound) {
                    raw.cmd_bind_index_buffer(command, buffer, offset, index_type);
                    self.bound.indices = Some(bound);
                }
            };
            match *draw {
                DrawCommand::MeshTasks { groups } => self
                    .device
                    .mesh_shader
                    .as_ref()
                    .expect("mesh programs are created only with VK_EXT_mesh_shader")
                    .cmd_draw_mesh_tasks(command, groups, 1, 1),
                DrawCommand::MeshTasksIndirect { commands } => self
                    .device
                    .mesh_shader
                    .as_ref()
                    .expect("mesh programs are created only with VK_EXT_mesh_shader")
                    .cmd_draw_mesh_tasks_indirect(
                        command,
                        handle(&commands),
                        commands.offset,
                        1,
                        size_of::<vk::DrawMeshTasksIndirectCommandEXT>() as u32,
                    ),
                DrawCommand::Direct {
                    vertices,
                    instances,
                    first_vertex,
                    first_instance,
                } => raw.cmd_draw(command, vertices, instances, first_vertex, first_instance),
                DrawCommand::Indexed {
                    indices,
                    index_type,
                    count,
                    instances,
                    first_index,
                    vertex_offset,
                    first_instance,
                } => {
                    bind_indices(handle(&indices), indices.offset, index_type);
                    raw.cmd_draw_indexed(
                        command,
                        count,
                        instances,
                        first_index,
                        vertex_offset,
                        first_instance,
                    );
                }
                DrawCommand::Indirect {
                    commands,
                    count,
                    stride,
                } => {
                    let buffer = handle(&commands);
                    raw.cmd_draw_indirect(command, buffer, commands.offset, count, stride);
                }
                DrawCommand::IndexedIndirect {
                    indices,
                    index_type,
                    commands,
                    count,
                    stride,
                } => {
                    bind_indices(handle(&indices), indices.offset, index_type);
                    let commands_buffer = handle(&commands);
                    raw.cmd_draw_indexed_indirect(
                        command,
                        commands_buffer,
                        commands.offset,
                        count,
                        stride,
                    );
                }
                DrawCommand::IndexedIndirectCount {
                    indices,
                    index_type,
                    commands,
                    count,
                    max_count,
                    stride,
                } => {
                    bind_indices(handle(&indices), indices.offset, index_type);
                    let commands_buffer = handle(&commands);
                    let count_buffer = handle(&count);
                    raw.cmd_draw_indexed_indirect_count(
                        command,
                        commands_buffer,
                        commands.offset,
                        count_buffer,
                        count.offset,
                        max_count,
                        stride,
                    );
                }
                DrawCommand::IndirectCount {
                    commands,
                    count,
                    max_count,
                    stride,
                } => {
                    let commands_buffer = handle(&commands);
                    let count_buffer = handle(&count);
                    raw.cmd_draw_indirect_count(
                        command,
                        commands_buffer,
                        commands.offset,
                        count_buffer,
                        count.offset,
                        max_count,
                        stride,
                    );
                }
            }
        }
    }

    /// Keeps `descriptors` and `elements` as the bindings of stage `stage` of bind point `point`.
    pub(super) fn set_stage_bindings(
        &mut self,
        (point, stage): (usize, usize),
        descriptors: &[DriverDescriptor],
        elements: &[DriverBinding],
    ) {
        let (kept_descriptors, kept_elements) = &mut self.stage_bindings.stages[point][stage];
        kept_descriptors.clear();
        kept_descriptors.extend_from_slice(descriptors);
        kept_elements.clear();
        kept_elements.extend_from_slice(elements);
        self.stage_bindings.joined[point].stages = None;
        self.bound.stage_bindings[point] = None;
        if point == super::blocks::GRAPHICS_POINT
            && stage == jinnxd_shader::stage_index(jinnxd_shader::Stage::Task) as usize
            && self.bound.stage_bindings[super::blocks::COMPUTE_POINT]
                .is_some_and(|(_, source, _)| source == BindingSource::Task)
        {
            self.bound.stage_bindings[super::blocks::COMPUTE_POINT] = None;
        }
    }
    /// Binds the bindings the draw sent for the graphics bind point's task stage for `task`, the
    /// program that runs it as compute, at the compute bind point, unless `command` holds them
    /// for `task` already.
    pub(super) fn bind_task_stage_bindings(
        &mut self,
        command: vk::CommandBuffer,
        task: &Arc<ShaderProgram>,
    ) -> Result<()> {
        let compute = super::blocks::COMPUTE_POINT;
        if self
            .bound
            .stage_bindings_bound(command, compute, BindingSource::Task, task)
        {
            return Ok(());
        }
        let stage = jinnxd_shader::stage_index(jinnxd_shader::Stage::Task) as usize;
        let graphics = super::blocks::GRAPHICS_POINT;
        let (descriptors, elements) =
            std::mem::take(&mut self.stage_bindings.stages[graphics][stage]);
        let result = self.bind_descriptors_at_inner(
            command,
            task,
            &descriptors,
            &elements,
            vk::PipelineBindPoint::COMPUTE,
        );
        self.stage_bindings.stages[graphics][stage] = (descriptors, elements);
        let persistent_only = result?;
        let key = BoundStageKey::for_program(task, persistent_only);
        self.bound.stage_bindings[compute] = Some((command, BindingSource::Task, key));
        Ok(())
    }
    /// Binds the joined bindings of the stages `stages` of `program` at `point`, unless
    /// `command` holds them for `program` already.
    fn bind_stage_bindings(
        &mut self,
        command: vk::CommandBuffer,
        program: &Arc<ShaderProgram>,
        stages: u8,
        point: vk::PipelineBindPoint,
    ) -> Result<()> {
        let (index, source) = if point == vk::PipelineBindPoint::COMPUTE {
            (super::blocks::COMPUTE_POINT, BindingSource::Compute)
        } else {
            (super::blocks::GRAPHICS_POINT, BindingSource::Graphics)
        };
        if self.stage_bindings.joined[index].stages != Some(stages) {
            self.bound.stage_bindings[index] = None;
        }
        if self
            .bound
            .stage_bindings_bound(command, index, source, program)
        {
            return Ok(());
        }
        let joined = self.stage_bindings.join(index, stages);
        let descriptors = std::mem::take(&mut joined.descriptors);
        let elements = std::mem::take(&mut joined.elements);
        let result =
            self.bind_descriptors_at_inner(command, program, &descriptors, &elements, point);
        let joined = &mut self.stage_bindings.joined[index];
        joined.descriptors = descriptors;
        joined.elements = elements;
        let persistent_only = result?;
        let key = BoundStageKey::for_program(program, persistent_only);
        self.bound.stage_bindings[index] = Some((command, source, key));
        Ok(())
    }
    /// Writes and binds each set of `program`'s layout: pool heaps by their persistent sets,
    /// and the other sets into sets leased for the part.
    pub(super) fn bind_descriptors_at(
        &mut self,
        command: vk::CommandBuffer,
        program: &Arc<ShaderProgram>,
        descriptors: &[DriverDescriptor],
        elements: &[DriverBinding],
        point: vk::PipelineBindPoint,
    ) -> Result<()> {
        self.bind_descriptors_at_inner(command, program, descriptors, elements, point)
            .map(|_| ())
    }
    /// Like [`Self::bind_descriptors_at`], returning whether every bound set used only
    /// persistent descriptor-buffer pool heaps.
    fn bind_descriptors_at_inner(
        &mut self,
        command: vk::CommandBuffer,
        program: &Arc<ShaderProgram>,
        descriptors: &[DriverDescriptor],
        elements: &[DriverBinding],
        point: vk::PipelineBindPoint,
    ) -> Result<bool> {
        let block = crate::compute::pushed_block_range(
            &self.device,
            point == vk::PipelineBindPoint::COMPUTE,
        );
        self.bound.binding_program(point, program, block);
        let defaults = self.take_defaults();
        let bound = if program.descriptors.uses_descriptor_buffer() {
            self.bind_descriptor_buffers(
                command,
                program,
                (descriptors, elements),
                point,
                &defaults,
            )
        } else {
            self.bound.invalidate_descriptor_buffers();
            self.bind_sets(command, program, (descriptors, elements), point, &defaults)
                .map(|()| false)
        };
        self.defaults = Some(defaults);
        bound
    }
    /// Pushes the pushed block for `program`'s stages at `point` unless `command` holds those
    /// words for `program` already.
    fn push_block(
        &mut self,
        command: vk::CommandBuffer,
        point: vk::PipelineBindPoint,
        program: &ShaderProgram,
    ) {
        let pushed = self.blocks.pushed[usize::from(point == vk::PipelineBindPoint::COMPUTE)];
        self.push_pushed(command, point, program, pushed);
    }
    /// Pushes `pushed` for `program`'s stages at `point` unless `command` holds those words for
    /// `program` already.
    pub(super) fn push_pushed(
        &mut self,
        command: vk::CommandBuffer,
        point: vk::PipelineBindPoint,
        program: &ShaderProgram,
        pushed: PushedBlock,
    ) {
        if self
            .bound
            .pushed_unchanged(command, point, (program, &pushed))
        {
            return;
        }
        let range = program.info.declaration.push_constants[0];
        // SAFETY: A host driver program is in the block form, whose one push range is the
        // pushed block's; the bytes are the range's size.
        unsafe {
            self.device.raw.cmd_push_constants(
                command,
                program.layout,
                range.stage_flags,
                range.offset,
                &pushed.bytes(),
            );
        }
    }
    fn bind_sets(
        &mut self,
        command: vk::CommandBuffer,
        program: &Arc<ShaderProgram>,
        (descriptors, elements): (&[DriverDescriptor], &[DriverBinding]),
        point: vk::PipelineBindPoint,
        defaults: &graphics::DescriptorDefaults,
    ) -> Result<()> {
        let templates = &program.templates;
        let allocator = &program.descriptors;
        let part = self.epoch;
        let part_value = self.cuts.open_part_value(part);
        self.bound.binding_with(
            command,
            point,
            program.layout,
            allocator.set_compat_ids(),
            &program.push_ranges,
        );
        for set in 0..templates.set_count() {
            if templates.set_bindings(set).is_empty() {
                continue;
            }
            // A pool heap set binds its heap, or the all-missing heap for an unbound pool, and
            // nothing where the program does not read it; the other sets are leased.
            let named = descriptors
                .iter()
                .find(|descriptor| descriptor.set == set)
                .map(|descriptor| descriptor.value);
            let handle = match (allocator.persistent_array(set), named) {
                (true, None) => continue,
                (true, Some(DriverBinding::Heap(heap))) => {
                    self.heaps.used(heap.index(), part).bind(part_value)
                }
                (true, Some(DriverBinding::Missing)) => {
                    self.missing_heap(program, set, defaults)?.bind(part_value)
                }
                _ => self.leased_set(program, set, (descriptors, elements), defaults)?,
            };
            if self.bound.heap_bound(point, set, handle) {
                continue;
            }
            // SAFETY: `handle` has the layout of `set`: a heap's set of that layout, which the
            // table keeps until the part completes, or a set leased for it and kept in
            // `self.kept().sets` until then.
            unsafe {
                self.device.raw.cmd_bind_descriptor_sets(
                    command,
                    point,
                    program.layout,
                    set,
                    &[handle],
                    &[],
                );
            }
        }
        Ok(())
    }
    /// A set of `program`'s layout `set` holding `descriptors`, leased for the part unless the
    /// part already wrote one with the same contents.
    fn leased_set(
        &mut self,
        program: &Arc<ShaderProgram>,
        set: u32,
        (descriptors, elements): (&[DriverDescriptor], &[DriverBinding]),
        defaults: &graphics::DescriptorDefaults,
    ) -> Result<vk::DescriptorSet> {
        let templates = &program.templates;
        let allocator = &program.descriptors;
        let mut data = std::mem::take(&mut self.scratch.data);
        data.clear();
        let mut lease_key = std::mem::take(&mut self.scratch.lease_key);
        lease_key.clear();
        let mut by_binding = std::mem::take(&mut self.scratch.by_binding);
        by_binding.index(descriptors, set);
        let resolved = self.resolve_set_data(
            program,
            set,
            ((descriptors, elements), &by_binding),
            defaults,
            (&mut data, &mut lease_key),
        );
        by_binding.clear(descriptors, set);
        self.scratch.by_binding = by_binding;
        let handle = resolved.and_then(|()| {
            let set_layout = ash::vk::Handle::as_raw(allocator.set_layout(set));
            let hash = PartSetCache::<vk::DescriptorSet>::hash(set_layout, set, &lease_key);
            if let Some(cached) = self.leased_sets.get(set_layout, set, &lease_key, hash) {
                return Ok(cached);
            }
            let lease = allocator.lease_set(&self.device, set)?;
            let handle = lease.handle;
            // SAFETY: The set is new to this part and `data` holds every element of the set's
            // template in order.
            unsafe {
                templates.update(set, handle, data.as_ptr().cast());
            }
            self.leased_sets
                .insert((set_layout, set), &lease_key, hash, handle);
            self.kept().sets.push(lease);
            Ok(handle)
        });
        self.scratch.data = data;
        self.scratch.lease_key = lease_key;
        handle
    }

    /// Resolves each element of set `set`'s bindings into `data`, in template order, and the key
    /// of the leased set they fill into `lease_key`.
    fn resolve_set_data(
        &mut self,
        program: &ShaderProgram,
        set: u32,
        ((descriptors, elements), by_binding): (
            (&[DriverDescriptor], &[DriverBinding]),
            &BindingIndex,
        ),
        defaults: &graphics::DescriptorDefaults,
        (data, lease_key): (&mut Vec<TemplateElement>, &mut Vec<[u64; 3]>),
    ) -> Result<()> {
        let templates = &program.templates;
        let part = self.epoch;
        for template in &templates.bindings()[templates.set_bindings(set)] {
            let declaration = &template.declaration;
            if declaration.count == 0 {
                continue;
            }
            lease_key.push([
                u64::from(declaration.binding) | (u64::from(declaration.count) << 32),
                declaration.kind.as_raw() as u64,
                u64::MAX,
            ]);
            let values =
                BindingElements::of(by_binding.get(descriptors, declaration.binding), elements)?;
            for index in 0..declaration.count as usize {
                let driver_element = element(
                    &mut self.buffers,
                    &mut self.buffer_views,
                    &mut self.views,
                    &self.samplers,
                    part,
                    values.get(index),
                );
                let resolved = resolve_driver_element(program, template, driver_element, defaults)?;
                // SAFETY: `resolve_driver_element` initialized the element for
                // `declaration.kind`.
                lease_key.push(unsafe { resolved.cache_key(declaration.kind) });
                data.push(resolved);
            }
        }
        Ok(())
    }
}

/// The elements of one binding's value: an array's slice of the draw's elements, or the value
/// alone at element zero.
#[derive(Clone, Copy)]
pub(super) enum BindingElements<'a> {
    Array(&'a [DriverBinding]),
    Single(Option<&'a DriverBinding>),
}
impl<'a> BindingElements<'a> {
    /// The elements of `value`, whose array slice, if it is one, is in `elements`.
    pub(super) fn of(
        value: Option<&'a DriverBinding>,
        elements: &'a [DriverBinding],
    ) -> Result<Self> {
        match value {
            Some(&DriverBinding::Array { first, count }) => {
                let first = first as usize;
                first
                    .checked_add(count as usize)
                    .and_then(|end| elements.get(first..end))
                    .map(Self::Array)
                    .ok_or(Error::Unsupported("descriptor array slice bounds"))
            }
            value => Ok(Self::Single(value)),
        }
    }
    /// The value of element `index`.
    pub(super) fn get(self, index: usize) -> Option<&'a DriverBinding> {
        match self {
            Self::Array(slice) => slice.get(index),
            Self::Single(value) => value.filter(|_| index == 0),
        }
    }
    /// The elements a set key names one by one: an array's every element, else the first.
    pub(super) fn key_entries(self) -> usize {
        match self {
            Self::Array(slice) => slice.len().max(1),
            Self::Single(_) => 1,
        }
    }
}

/// The element binding `value` holds, from the driver's tables, used by part `part`.
pub(super) fn element<'a>(
    buffers: &'a mut super::BufferTable,
    buffer_views: &'a mut Objects<Arc<NativeBufferView>>,
    views: &'a mut Objects<Arc<ImageView>>,
    samplers: &'a Objects<Arc<NativeSampler>>,
    part: u64,
    value: Option<&DriverBinding>,
) -> DriverElement<'a> {
    match value {
        None
        | Some(DriverBinding::Missing | DriverBinding::Heap(_) | DriverBinding::Array { .. }) => {
            DriverElement::Missing
        }
        Some(DriverBinding::Buffer(range)) => DriverElement::Buffer(
            vk::DescriptorBufferInfo::default()
                .buffer(buffers.used(range.buffer.0, part).inner.handle)
                .offset(range.offset)
                .range(range.size),
        ),
        Some(DriverBinding::TexelBuffer(view)) => {
            DriverElement::TexelBuffer(buffer_views.used(view.0, part))
        }
        Some(DriverBinding::Image { view, sampler }) => DriverElement::Image {
            view: views.used(view.0, part),
            sampler: sampler.map(|sampler| samplers.get(sampler.0)),
        },
        Some(DriverBinding::Sampler(sampler)) => DriverElement::Sampler(samplers.get(sampler.0)),
    }
}

fn same_view(bound: Option<&Arc<ImageView>>, view: Option<&Arc<ImageView>>) -> bool {
    match (bound, view) {
        (None, None) => true,
        (Some(bound), Some(view)) => Arc::ptr_eq(bound, view),
        _ => false,
    }
}

/// What a part keeps besides its command buffer.
#[derive(Default)]
pub(super) struct KeptResources {
    /// Render target views and the views of transfers and helpers.
    pub(super) views: Vec<Arc<ImageView>>,
    /// Buffers of the renderer's helpers and of transfers.
    pub(super) buffers: Vec<Arc<NativeBuffer>>,
    /// Images the part moved to the general layout.
    pub(super) images: Vec<Arc<graphics::NativeImage>>,
    pub(super) programs: Vec<Arc<ShaderProgram>>,
    pub(super) sets: Vec<DescriptorSet>,
    /// The chunks of the recorder thread's own staging.
    pub(super) staging: Vec<Arc<super::staging::StagingLease>>,
    /// The chunks of the transfer staging.
    pub(super) transfer_staging: Vec<Arc<super::staging::StagingLease>>,
}
impl KeptResources {
    /// Drops what a completed part kept and keeps the lists' memory for the next part.
    pub(super) fn clear(&mut self) {
        let Self {
            views,
            buffers,
            images,
            programs,
            sets,
            staging,
            transfer_staging,
        } = self;
        views.clear();
        buffers.clear();
        images.clear();
        programs.clear();
        sets.clear();
        staging.clear();
        transfer_staging.clear();
    }
}

impl Recorder {
    /// Records a direct or indirect dispatch outside rendering.
    pub(super) fn dispatch(
        &mut self,
        program: &Program,
        (pushed, words): (&DriverPushed, &[DriverWord]),
        dispatch: super::DispatchCommand<DriverRange>,
    ) -> Result<()> {
        self.change_pushed(super::blocks::COMPUTE_POINT, pushed, words)?;
        self.cut_point()?;
        let program = program.wait_native()?;
        self.end_rendering()?;
        let command = self.command()?;
        self.begin_dispatches(command);
        // Image memory holds no buffer bytes: only storage image stores reach the source.
        if program.writes_images() {
            self.rates.source_may_change();
        }
        // SAFETY: The part records outside rendering; the program is kept with it. Binding the
        // compute stage leaves the graphics stages and the dynamic state the next draw keeps.
        unsafe { program.bind(command) };
        // A compute program's stage has the first stage index.
        self.bind_stage_bindings(command, program, 1, vk::PipelineBindPoint::COMPUTE)?;
        self.push_block(command, vk::PipelineBindPoint::COMPUTE, program);
        match dispatch {
            super::DispatchCommand::Direct { groups } => {
                // SAFETY: The bound compute program and its descriptors are retained by the part.
                unsafe {
                    self.device
                        .raw
                        .cmd_dispatch(command, groups[0], groups[1], groups[2])
                };
            }
            super::DispatchCommand::Indirect { commands } => {
                let buffer = self.use_buffer(commands.buffer).inner.handle;
                // SAFETY: The part retains the buffer. The executor resolved an aligned
                // VkDispatchIndirectCommand in it before sending the dispatch.
                unsafe {
                    self.device
                        .raw
                        .cmd_dispatch_indirect(command, buffer, commands.offset)
                };
            }
        }
        // SAFETY: The part's command buffer is recording.
        unsafe { self.device.unbind_compute_shader(command) };
        self.run.dispatched();
        self.keep_program(program);
        Ok(())
    }
    /// Orders a dispatch after every command of another kind before it, with a barrier unless
    /// one separates them already. The console idles the channel when its commands change
    /// between the graphics and the compute engine, so games record no barrier there; the mark
    /// the dispatch leaves on the run makes the next command of another kind wait for it the
    /// same way.
    ///
    /// The destination names every access a dispatch makes to memory earlier commands write:
    /// constant banks through uniform buffer descriptors (`UNIFORM_READ`); storage buffers,
    /// physical storage buffer addresses, texel buffers, sampled and storage images
    /// (`SHADER_READ`, `SHADER_WRITE`); and the indirect group counts (`INDIRECT_COMMAND_READ`
    /// at `DRAW_INDIRECT`). Only the CPU writes descriptors and stage blocks.
    fn begin_dispatches(&mut self, command: vk::CommandBuffer) {
        if !self.run.orders_dispatch() {
            let sources = self.run.dispatch_sources();
            self.run.clear();
            self.barrier_between(
                command,
                sources,
                (
                    vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::DRAW_INDIRECT,
                    vk::AccessFlags::UNIFORM_READ
                        | vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::SHADER_WRITE
                        | vk::AccessFlags::INDIRECT_COMMAND_READ,
                ),
            );
        }
    }
    /// Keeps `program` with the open part, once for each run of commands that use it.
    pub(super) fn keep_program(&mut self, program: &Arc<ShaderProgram>) {
        let programs = &mut self.kept().programs;
        if !programs
            .last()
            .is_some_and(|kept| Arc::ptr_eq(kept, program))
        {
            programs.push(program.clone());
        }
    }
}
