//! The executor's calls: each checks what the executor can decide, allocates what it returns,
//! and sends the call to the recorder thread. No call waits for the recorder thread; errors the
//! recorder thread meets return from the next hand-over. A state setter whose value did not
//! change since it was last sent sends nothing (`SentState`).
use super::{
    BufferImageDirection, BufferIndex, BufferViewIndex, ConditionWord, DriverBinding,
    DriverComparison, DriverDescriptor, DriverDraw, DriverOperands, DriverPushed, DriverRange,
    DriverRecorder, DriverVertexBuffer, DriverWord, GameBarrierScope, HeapIndex, LoadOrder,
    PackedTexels, Recorder, SamplerIndex, StagedBytes, TransferBytes, VertexChange, ViewIndex,
    draw::MAX_TARGETS, heap::PoolHeap, mesh_counts::CountOrder, state::stencil_equal,
    transfer::inline_write,
};
use crate::{
    Error, Result,
    gal::{self, BlendDescriptor, PolygonModeMask, PrimitiveTopology},
    graphics::{
        self, BufferMemoryClass, CounterKind, DepthMode, DriverCounter, ImageView, NativeBuffer,
        NativeImage, NativeSampler, equation_equal,
    },
};
use ash::vk;
use smallvec::SmallVec;
use std::sync::Arc;

const BINDINGS_PER_PACKET: usize = super::queue::MAX_SLICE_BYTES / size_of::<DriverBinding>();

fn descriptor_payload_fits(
    descriptors: &[DriverDescriptor],
    elements: &[DriverBinding],
) -> Result<()> {
    let bytes = size_of_val(descriptors)
        .next_multiple_of(8)
        .saturating_add(size_of_val(elements).next_multiple_of(8));
    if bytes > super::queue::MAX_SLICE_BYTES {
        return Err(Error::Unsupported(
            "descriptor payload exceeds command ring",
        ));
    }
    Ok(())
}

/// A resident memory-pool chunk registered in the host driver's buffer table. Its bytes start
/// `phase` bytes into the native buffer.
pub struct DriverPoolBuffer {
    native: Arc<NativeBuffer>,
    index: BufferIndex,
    device_address: u64,
    phase: u64,
    size: u64,
}
impl DriverPoolBuffer {
    /// Bytes of the segment `native`, table index `index`, from `phase` for `size` bytes.
    pub(super) fn in_segment(
        native: Arc<NativeBuffer>,
        index: BufferIndex,
        device_address: u64,
        phase: u64,
        size: u64,
    ) -> Self {
        Self {
            native,
            index,
            device_address,
            phase,
            size,
        }
    }
    /// Table index for driver commands and descriptors.
    pub fn index(&self) -> BufferIndex {
        self.index
    }
    /// Underlying native buffer, for background readbacks, and where the chunk's bytes start
    /// in it.
    pub fn native(&self) -> (&Arc<NativeBuffer>, u64) {
        (&self.native, self.phase)
    }
    /// GPU device address of byte 0, or 0 if device addresses are unsupported.
    pub fn device_address(&self) -> u64 {
        self.device_address
    }
    /// Logical byte size of the buffer.
    pub fn size(&self) -> u64 {
        self.size
    }
    /// Whether the backing allocation is host-visible.
    pub fn is_host_mapped(&self) -> bool {
        self.native.is_host_mapped()
    }
    /// Whether the backing allocation lives in `DEVICE_LOCAL` memory.
    pub fn is_device_local(&self) -> bool {
        self.native.memory_class().is_some_and(|class| {
            matches!(
                class,
                BufferMemoryClass::DeviceLocal | BufferMemoryClass::DeviceLocalMapped
            )
        })
    }
    /// Returns a [`DriverRange`] covering `offset..offset + size`.
    pub fn range(&self, offset: u64, size: u64) -> DriverRange {
        DriverRange {
            buffer: self.index,
            offset: self.phase + offset,
            size,
        }
    }
    /// Copies `bytes` directly into a host-mapped pool buffer at `offset`.
    pub fn write_mapped(&self, offset: u64, bytes: &[u8]) -> Result<()> {
        self.native.inner.write_at(self.phase + offset, bytes)
    }
    /// Exposes the host-mapped byte range `offset..offset + size` directly as a mutable slice to
    /// `fill`.
    ///
    /// # Safety
    /// The caller must ensure all GPU access to `offset..offset + size` has completed, no
    /// recording overlaps it, and no other CPU access to the range exists while `fill` runs.
    pub unsafe fn write_mapped_with<T>(
        &self,
        offset: u64,
        size: u64,
        fill: impl FnOnce(&mut [u8]) -> T,
    ) -> Result<T> {
        if offset
            .checked_add(size)
            .is_none_or(|logical_end| logical_end > self.size)
        {
            return Err(Error::Unsupported("mapped buffer mutable range"));
        }
        let Some(physical_offset) = self.phase.checked_add(offset) else {
            return Err(Error::Unsupported("mapped buffer mutable range"));
        };
        // SAFETY: The logical range lies within `self.size`, and the caller guarantees exclusive
        // access across the GPU and CPU while `fill` runs.
        unsafe {
            self.native
                .inner
                .with_owned_mapped_range_mut(physical_offset, size, fill)
        }
    }
}

/// Where a pool chunk buffer's memory comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolBufferPlacement {
    /// Any memory of the access.
    Plain,
    /// Memory that sparse aliases can bind where the device has them, else any.
    SparseAliasable,
    /// Device memory that address segment units bind: the chunk's bytes start `phase` bytes
    /// past a unit boundary of it, so each unit of the GPU addresses it holds is a unit of it.
    Units { phase: u64 },
}

/// The format `view` interprets its texels as.
fn logical_format(view: &ImageView) -> Result<crate::Format> {
    crate::Format::from_vulkan(view.format()).ok_or(Error::Unsupported(
        "a driver view format without a renderer format",
    ))
}

/// The values the executor last sent each state setter; none before the first.
#[derive(Default)]
pub(super) struct SentState {
    topology: Option<PrimitiveTopology>,
    restart: Option<bool>,
    provoking: Option<vk::ProvokingVertexModeEXT>,
    patch_size: Option<u32>,
    cull: Option<vk::CullModeFlags>,
    front_face: Option<vk::FrontFace>,
    discard: Option<bool>,
    polygon_modes: Option<[vk::PolygonMode; 2]>,
    line_width: Option<u32>,
    depth_clamp: Option<bool>,
    depth_mode: Option<DepthMode>,
    depth_bias: Option<(PolygonModeMask, [u32; 3])>,
    depth_test: Option<(bool, bool, vk::CompareOp)>,
    depth_bounds: Option<Option<[u32; 2]>>,
    stencil: Option<Option<[vk::StencilOpState; 2]>>,
    multisample: Option<(bool, bool, u64)>,
    logic_op: Option<Option<vk::LogicOp>>,
    blend: [Option<BlendDescriptor>; MAX_TARGETS],
    blend_constants: Option<[u32; 4]>,
    color_masks: Option<[vk::ColorComponentFlags; MAX_TARGETS]>,
}
/// Records `value` as sent; whether it differs from the value sent before.
fn changed<T: PartialEq>(sent: &mut Option<T>, value: T) -> bool {
    if sent.as_ref() == Some(&value) {
        return false;
    }
    *sent = Some(value);
    true
}

impl DriverRecorder {
    /// Sends a call that cannot fail.
    #[inline]
    fn set(&mut self, call: impl FnOnce(&mut Recorder) + Send + 'static) {
        self.end_ordered_conversions();
        self.recorded = true;
        self.queue.send_infallible(call);
    }

    /// Ends the epoch: the commands sent in it are submitted as one part, after the parts
    /// before it. Returns the first error the recorder or submit thread met.
    pub fn hand_over(&mut self) -> Result<()> {
        if std::mem::take(&mut self.recorded) {
            self.end_epoch(false);
        }
        self.queue.failure()?;
        self.parts.failed()
    }
    /// Ends the epoch for a completion: it is signalled on the timeline even when it recorded
    /// nothing. Returns the epoch, which `Parts::wait` waits for.
    pub fn hand_over_signalled(&mut self) -> Result<u64> {
        self.recorded = false;
        let epoch = self.end_epoch(true);
        self.queue.failure()?;
        self.parts.failed()?;
        Ok(epoch)
    }
    /// Marks the game's present in command order: mesh count staging forgets the followers no
    /// draw read in this or the previous present. Records no command.
    ///
    /// A blit scratch image no scaled copy used since the previous present is released.
    pub fn presented(&mut self) {
        if let Some(scratch) = &mut self.blit_scratch
            && !std::mem::take(&mut scratch.used)
        {
            self.blit_scratch = None;
        }
        self.queue.send(|recorder| {
            recorder.mesh_counts.presented();
            Ok(())
        });
    }
    /// The newest epoch handed over; zero before the first.
    pub fn handed_over(&self) -> u64 {
        self.epoch - 1
    }
    /// Whether any commands have been recorded into the current open epoch.
    pub fn has_recorded(&self) -> bool {
        self.recorded
    }
    /// Publishes buffered ring packets to the recorder thread without ending the epoch.
    pub fn publish(&mut self) {
        self.queue.publish();
    }
    fn end_epoch(&mut self, signal: bool) -> u64 {
        let epoch = self.epoch;
        // The part's end records the recorder's batch.
        self.ordered_conversions = false;
        for indices in [
            &mut self.buffers,
            &mut self.buffer_views,
            &mut self.views,
            &mut self.heaps,
        ] {
            indices.epoch_ended();
        }
        self.queue
            .send_always(move |recorder| recorder.hand_over(epoch, signal));
        self.queue.publish();
        self.parts.mark_handed(epoch);
        self.epoch += 1;
        epoch
    }
    /// The epoch the following commands go into. Data placed for one epoch is placed again
    /// for another.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }
    /// Records a full memory barrier: every write before it is visible to every access after
    /// it. Rendering ends first.
    pub fn barrier(&mut self) {
        self.send(|recorder| recorder.barrier(GameBarrierScope::AllWork, CountOrder::AllWrites));
    }
    /// Records the game's barrier, which orders the earlier graphics work before the later
    /// work of `scope`. Rendering ends first.
    pub fn game_barrier(&mut self, scope: GameBarrierScope) {
        // Only the game's indirect-data ordering, whose scope is all work, orders shader stores
        // before later indirect parameter reads.
        let order = match scope {
            GameBarrierScope::AllWork => CountOrder::DrawStores,
            GameBarrierScope::Primitives | GameBarrierScope::Fragments => CountOrder::Unordered,
        };
        self.send(move |recorder| recorder.barrier(scope, order));
    }

    /// Adds the buffer behind renderer handle `buffer` to the driver's table.
    pub fn add_buffer(&mut self, buffer: gal::BufferHandle) -> Result<BufferIndex> {
        let native = self.renderer.native_buffer(buffer)?;
        let index = BufferIndex::new(self.buffers.allocate());
        self.alias_sources.added(index, &native);
        self.set(move |recorder| recorder.add_buffer(index, native));
        Ok(index)
    }
    /// Allocates a pool chunk buffer of `size` bytes in `placement` and registers it in the
    /// driver's buffer table with device-address capability when supported.
    ///
    /// # Errors
    /// Returns allocation failures; for [`PoolBufferPlacement::Units`], also `Unsupported` on a
    /// device without address segments or when the memory cannot back segment units.
    pub fn create_pool_buffer(
        &mut self,
        size: u64,
        access: gal::BufferAccess,
        placement: PoolBufferPlacement,
    ) -> Result<DriverPoolBuffer> {
        let effective_access = if self.device.has_host_driver_device_addresses() {
            access | gal::BufferAccess::DEVICE_ADDRESS
        } else {
            access
        };
        let domain = self.renderer.driver_shared().buffers.clone();
        let phase = match placement {
            PoolBufferPlacement::Units { phase } => phase,
            PoolBufferPlacement::Plain | PoolBufferPlacement::SparseAliasable => 0,
        };
        let native = if let PoolBufferPlacement::Units { .. } = placement {
            let (Some(segments), Some(sparse)) = (
                &self.device.address_segments,
                &self.device.native_sparse_buffers,
            ) else {
                return Err(Error::Unsupported("pool chunks in address segment units"));
            };
            let unit = segments.requirements.alignment.max(sparse.alignment);
            domain.allocate_sparse_pool_buffer(
                (phase + size).next_multiple_of(unit),
                effective_access,
                unit,
                sparse.memory_types & segments.requirements.memory_type_bits,
            )?
        } else if placement == PoolBufferPlacement::SparseAliasable
            && effective_access.contains(gal::BufferAccess::DEVICE_MEMORY)
            && let Some(sparse) = self.device.native_sparse_buffers
        {
            match domain.allocate_sparse_pool_buffer(
                size,
                effective_access,
                sparse.alignment,
                sparse.memory_types,
            ) {
                Ok(buffer) => buffer,
                Err(error) if refuses_sparse_placement(&error) => {
                    domain.allocate_gal_buffer(size, effective_access)?
                }
                Err(error) => return Err(error),
            }
        } else {
            domain.allocate_gal_buffer(size, effective_access)?
        };
        let device_address = if self.device.has_host_driver_device_addresses() {
            native.inner.device_address()? + phase
        } else {
            0
        };
        let index = BufferIndex::new(self.buffers.allocate());
        self.alias_sources.added(index, &native);
        let table = native.clone();
        self.set(move |recorder| recorder.add_buffer(index, table));
        Ok(DriverPoolBuffer {
            native,
            index,
            device_address,
            phase,
            size,
        })
    }
    /// Device-local transfer storage retained by the commands that use it.
    pub fn device_transfer_buffer(&mut self, size: u64) -> DriverRange {
        let index = BufferIndex::new(self.buffers.allocate());
        self.send(move |recorder| {
            let buffer = recorder
                .domain
                .allocate_gal_buffer(size, gal::BufferAccess::ADDRESSED_DEVICE_MEMORY)?;
            recorder.add_buffer(index, buffer);
            Ok(())
        });
        DriverRange {
            buffer: index,
            offset: 0,
            size,
        }
    }

    /// Drops buffer `buffer` from the table once the parts that used it completed, and counts
    /// a free of its index, which may then name another buffer.
    pub fn release_buffer(&mut self, buffer: BufferIndex) {
        self.free_buffer_index(buffer);
        self.set(move |recorder| recorder.release_buffer(buffer));
    }
    /// Frees the index of `buffer` and counts the free.
    pub(super) fn free_buffer_index(&mut self, buffer: BufferIndex) {
        let index = buffer.index() as usize;
        if index >= self.buffer_releases.len() {
            self.buffer_releases.resize(index + 1, 0);
        }
        self.buffer_releases[index] = self.buffer_releases[index].wrapping_add(1);
        self.buffers.free(buffer.index());
        self.alias_sources.released(buffer);
    }
    /// The times buffer index `buffer` was freed. A range of that index kept while the count is
    /// unchanged names the buffer it named when it was kept.
    pub fn buffer_releases(&self, buffer: BufferIndex) -> u32 {
        self.buffer_releases
            .get(buffer.index() as usize)
            .copied()
            .unwrap_or(0)
    }
    /// Adds `view` to the driver's table.
    pub fn add_view(&mut self, view: &Arc<ImageView>) -> ViewIndex {
        let native = view.clone();
        let index = ViewIndex::new(self.views.allocate());
        self.set(move |recorder| recorder.add_view(index, native));
        index
    }
    /// Drops view `view` from the table once the parts that used it completed.
    pub fn release_view(&mut self, view: ViewIndex) {
        self.views.free(view.index());
        self.set(move |recorder| recorder.release_view(view));
    }
    /// Creates a texel buffer view of `range` interpreted as `format` in the driver's table, for
    /// the texel usage `usage` (uniform or storage) of a pool buffer, which carries both.
    pub fn create_buffer_view(
        &mut self,
        range: DriverRange,
        format: vk::Format,
        usage: vk::BufferUsageFlags,
    ) -> Result<BufferViewIndex> {
        // Without a view usage of its own a view takes every texel usage of its buffer.
        let checked = if self.device.supports_buffer_view_usage() {
            usage
        } else {
            vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER
        };
        graphics::NativeBufferView::validate_for_device(
            &self.device,
            checked,
            format,
            range.offset,
            range.size,
        )?;
        let index = BufferViewIndex::new(self.buffer_views.allocate());
        self.send(move |recorder| {
            let buffer = recorder.buffers.get(range.buffer.index()).clone();
            let view = graphics::NativeBufferView::validated(
                buffer,
                format,
                range.offset,
                range.size,
                usage,
            )?;
            recorder.add_buffer_view(index, view);
            Ok(())
        });
        Ok(index)
    }
    /// Drops texel buffer view `view` from the table once the parts that used it completed.
    pub fn release_buffer_view(&mut self, view: BufferViewIndex) {
        self.buffer_views.free(view.index());
        self.set(move |recorder| recorder.release_buffer_view(view));
    }
    /// A sampler of `info`, kept for the recorder's life.
    pub fn create_sampler(&mut self, info: &graphics::SamplerInfo) -> Result<SamplerIndex> {
        let native = NativeSampler::new(self.device.clone(), info)?;
        let index = SamplerIndex::new(self.samplers.allocate());
        self.set(move |recorder| recorder.add_sampler(index, native));
        Ok(index)
    }
    /// Adds a heap of `length` elements, its pool's, for pool array set `set` once its program
    /// layout is ready. Its samplers take `comparison` when set. Every element starts missing.
    pub fn create_heap(
        &mut self,
        program: &gal::Program,
        (set, length): (u32, u32),
        comparison: Option<bool>,
    ) -> Result<HeapIndex> {
        // Boxed: a heap is larger than a command's arguments and is sent once.
        let domain = self.renderer.driver_shared().buffers.clone();
        let heap = Box::new(PoolHeap::new(&domain, program, (set, length), comparison)?);
        let index = HeapIndex::new(self.heaps.allocate());
        self.send(move |recorder| recorder.add_heap(index, *heap));
        Ok(index)
    }
    /// Drops heap `heap` from the table once the parts that bound it completed.
    pub fn release_heap(&mut self, heap: HeapIndex) {
        self.heaps.free(heap.index());
        self.set(move |recorder| recorder.release_heap(heap));
    }
    /// Writes elements `first..` of `heap`. The caller keeps the elements' previous views and
    /// samplers until the parts that may read them complete (`retire`).
    pub fn write_heap(&mut self, heap: HeapIndex, mut first: u32, elements: &[DriverBinding]) {
        for elements in elements.chunks(BINDINGS_PER_PACKET) {
            self.send_with(elements, &[] as &[u8], move |recorder, elements, _| {
                recorder.write_heap(heap, first, elements)
            });
            first = first.saturating_add(elements.len() as u32);
        }
    }
    /// Releases the views and buffer views heap elements showed before a write, dropped once the
    /// parts recorded so far complete. Samplers stay for the recorder's life.
    pub fn retire(&mut self, elements: impl IntoIterator<Item = DriverBinding>) {
        let mut retired = std::mem::take(&mut self.retired);
        retired.clear();
        retired.extend(elements.into_iter().filter(|element| {
            matches!(
                element,
                DriverBinding::Image { .. } | DriverBinding::TexelBuffer(_)
            )
        }));
        for element in &retired {
            match element {
                DriverBinding::Image { view, .. } => self.views.free(view.index()),
                DriverBinding::TexelBuffer(view) => self.buffer_views.free(view.index()),
                _ => {}
            }
        }
        for elements in retired.chunks(BINDINGS_PER_PACKET) {
            self.send_with(elements, &[] as &[u8], |recorder, elements, _| {
                recorder.retire(elements.iter().copied());
                Ok(())
            });
        }
        self.retired = retired;
    }

    /// Selects the primitive assembly of the following draws.
    pub fn set_topology(&mut self, topology: PrimitiveTopology) {
        if changed(&mut self.sent.topology, topology) {
            if !self.device.enabled_features().provoking_vertex_last {
                self.active_program = None;
            }
            self.set(move |recorder| recorder.set_topology(topology));
        }
    }
    pub fn set_provoking_vertex(&mut self, mode: vk::ProvokingVertexModeEXT) {
        if changed(&mut self.sent.provoking, mode) {
            if !self.device.enabled_features().provoking_vertex_last {
                self.active_program = None;
            }
            self.set(move |recorder| recorder.set_provoking_vertex(mode));
        }
    }
    pub fn set_patch_size(&mut self, size: u32) {
        if changed(&mut self.sent.patch_size, size) {
            self.set(move |recorder| recorder.state.patch_control_points = size);
        }
    }
    pub fn set_primitive_restart(&mut self, enable: bool) {
        if changed(&mut self.sent.restart, enable) {
            self.set(move |recorder| recorder.set_primitive_restart(enable));
        }
    }
    pub fn set_face_culling(&mut self, cull: vk::CullModeFlags) {
        if changed(&mut self.sent.cull, cull) {
            self.set(move |recorder| recorder.set_face_culling(cull));
        }
    }
    pub fn set_front_face(&mut self, face: vk::FrontFace) {
        if changed(&mut self.sent.front_face, face) {
            self.set(move |recorder| recorder.set_front_face(face));
        }
    }
    pub fn set_rasterizer_discard(&mut self, discard: bool) {
        if changed(&mut self.sent.discard, discard) {
            self.set(move |recorder| recorder.set_rasterizer_discard(discard));
        }
    }
    pub fn set_polygon_mode(&mut self, front: vk::PolygonMode, back: vk::PolygonMode) {
        if changed(&mut self.sent.polygon_modes, [front, back]) {
            self.set(move |recorder| recorder.set_polygon_mode(front, back));
        }
    }
    pub fn set_line_width(&mut self, width: f32) {
        if changed(&mut self.sent.line_width, width.to_bits()) {
            self.set(move |recorder| recorder.set_line_width(width));
        }
    }
    pub fn set_depth_clamp(&mut self, enable: bool) {
        if changed(&mut self.sent.depth_clamp, enable) {
            self.set(move |recorder| recorder.set_depth_clamp(enable));
        }
    }
    pub fn set_depth_mode(&mut self, mode: DepthMode) {
        if changed(&mut self.sent.depth_mode, mode) {
            self.set(move |recorder| recorder.set_depth_mode(mode));
        }
    }
    /// The constant factor, clamp and slope factor, enabled for the polygon modes in `enables`.
    pub fn set_depth_bias(&mut self, enables: PolygonModeMask, values: [f32; 3]) {
        if changed(
            &mut self.sent.depth_bias,
            (enables, values.map(f32::to_bits)),
        ) {
            self.set(move |recorder| recorder.set_depth_bias(enables, values));
        }
    }
    pub fn set_depth_test(&mut self, enable: bool, write: bool, compare: vk::CompareOp) {
        if changed(&mut self.sent.depth_test, (enable, write, compare)) {
            self.set(move |recorder| recorder.set_depth_test(enable, write, compare));
        }
    }
    /// The depth attachment's accepted range. None disables the depth bounds test.
    /// An enabled range requires the device's `depthBounds` feature.
    pub fn set_depth_bounds(&mut self, bounds: Option<[f32; 2]>) {
        if changed(
            &mut self.sent.depth_bounds,
            bounds.map(|bounds| bounds.map(f32::to_bits)),
        ) {
            self.set(move |recorder| recorder.set_depth_bounds(bounds));
        }
    }
    /// The front and back stencil state; none disables the test.
    pub fn set_stencil_test(&mut self, stencil: Option<[vk::StencilOpState; 2]>) {
        let same = match (&self.sent.stencil, &stencil) {
            (Some(None), None) => true,
            (Some(Some(sent)), Some(new)) => sent
                .iter()
                .zip(new)
                .all(|(sent, new)| stencil_equal(sent, new)),
            _ => false,
        };
        if !same {
            self.sent.stencil = Some(stencil);
            self.set(move |recorder| recorder.set_stencil_test(stencil));
        }
    }
    pub fn set_multisample(&mut self, alpha_to_coverage: bool, alpha_to_one: bool, mask: u64) {
        let values = (alpha_to_coverage, alpha_to_one, mask);
        if changed(&mut self.sent.multisample, values) {
            self.set(move |recorder| {
                recorder.set_multisample(alpha_to_coverage, alpha_to_one, mask)
            });
        }
    }
    pub fn set_logic_op(&mut self, op: Option<vk::LogicOp>) {
        if changed(&mut self.sent.logic_op, op) {
            self.set(move |recorder| recorder.set_logic_op(op));
        }
    }
    pub fn set_blend_state(&mut self, index: usize, value: BlendDescriptor) -> Result<()> {
        let Some(sent) = self.sent.blend.get_mut(index) else {
            return Err(Error::Unsupported("a color target index beyond eight"));
        };
        let same = sent.as_ref().is_some_and(|sent| {
            sent.enable == value.enable && equation_equal(&sent.equation, &value.equation)
        });
        if !same {
            *sent = Some(value);
            self.set(move |recorder| recorder.set_blend_state(index, value));
        }
        Ok(())
    }
    pub fn set_blend_constants(&mut self, constants: [f32; 4]) {
        if changed(&mut self.sent.blend_constants, constants.map(f32::to_bits)) {
            self.set(move |recorder| recorder.set_blend_constants(constants));
        }
    }
    pub fn set_color_masks(&mut self, masks: [vk::ColorComponentFlags; MAX_TARGETS]) {
        if changed(&mut self.sent.color_masks, masks) {
            self.set(move |recorder| recorder.set_color_masks(masks));
        }
    }
    pub fn set_viewports(&mut self, viewports: &[vk::Viewport]) {
        self.send_with(viewports, &[] as &[u8], |recorder, viewports, _| {
            recorder.set_viewports(viewports)
        });
    }
    pub fn set_scissors(&mut self, scissors: &[vk::Rect2D]) {
        self.send_with(scissors, &[] as &[u8], |recorder, scissors, _| {
            recorder.set_scissors(scissors);
            Ok(())
        });
    }
    /// Sets the vertex buffers and attributes of the following draws; `change` says whether
    /// the vertex input changed or only the buffers' ranges.
    pub fn set_vertices(
        &mut self,
        buffers: &[DriverVertexBuffer],
        attributes: &[gal::VertexAttribute],
        change: VertexChange,
    ) {
        self.send_with(buffers, attributes, move |recorder, buffers, attributes| {
            recorder.set_vertices(buffers, attributes, change);
            Ok(())
        });
    }
    /// Sets the render targets of the following draws: color slots in order and the depth
    /// target, rendering `extent` of the layers that every bound view has. A draw whose shaders
    /// write no layer renders the first.
    pub fn set_targets(
        &mut self,
        colors: &[Option<&Arc<ImageView>>],
        depth: Option<&Arc<ImageView>>,
        extent: [u32; 2],
    ) -> Result<()> {
        if colors.len() > MAX_TARGETS {
            return Err(Error::Unsupported("more than eight color targets"));
        }
        let mut natives: [_; MAX_TARGETS] = Default::default();
        for (native, view) in natives.iter_mut().zip(colors) {
            *native = view.cloned();
        }
        let count = colors.len();
        let depth = depth.cloned();
        self.send(move |recorder| recorder.set_targets(natives, count, depth, extent));
        Ok(())
    }

    /// Sends `program` for the following draws or dispatches, with `task_program`, which runs
    /// its task stage as compute. Cached pairs send only their mirrored slot index without
    /// cloning `Arc`s across threads.
    fn send_program(&mut self, program: &gal::Program, task_program: Option<&gal::Program>) {
        let task_id = task_program.map_or(0, |task| task.identity() as u64);
        let slot = (((program.identity() as u64) ^ task_id.rotate_left(17))
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            >> 56) as usize
            & (super::PROGRAM_SLOTS - 1);
        let cached = self.program_slots[slot]
            .as_ref()
            .is_some_and(|(sent, sent_task)| {
                sent.same(program)
                    && match (sent_task, task_program) {
                        (Some(a), Some(b)) => a.same(b),
                        (None, None) => true,
                        _ => false,
                    }
            });
        if cached && self.active_program == Some(slot) {
            return;
        }
        self.active_program = Some(slot);
        let check_provoking = !self.device.enabled_features().provoking_vertex_last
            && self.sent.provoking == Some(vk::ProvokingVertexModeEXT::LAST_VERTEX)
            && self.sent.topology
                != Some(PrimitiveTopology::Native(vk::PrimitiveTopology::POINT_LIST));
        if cached {
            if check_provoking {
                self.send(move |recorder| {
                    let (program, _) = recorder.program_slots[slot]
                        .as_ref()
                        .expect("a cached program precedes a draw");
                    if program.wait_native()?.uses_provoking_vertex {
                        return Err(Error::Unsupported(
                            "last provoking vertex for flat shader inputs",
                        ));
                    }
                    recorder.rates.program_changed();
                    recorder.active_program = slot;
                    Ok(())
                });
            } else {
                self.set(move |recorder| {
                    recorder.rates.program_changed();
                    recorder.active_program = slot;
                });
            }
            return;
        }
        let task_program = task_program.cloned();
        self.program_slots[slot] = Some((program.clone(), task_program.clone()));
        let program = program.clone();
        self.send(move |recorder| {
            if check_provoking && program.wait_native()?.uses_provoking_vertex {
                return Err(Error::Unsupported(
                    "last provoking vertex for flat shader inputs",
                ));
            }
            recorder.rates.program_changed();
            recorder.program_slots[slot] = Some((program, task_program));
            recorder.active_program = slot;
            Ok(())
        });
    }
    /// Sets the texture, image and heap bindings of stage `stage` (by stage index) of the
    /// graphics or the compute bind point (`compute`) for the following draws or dispatches:
    /// `descriptors`, and the `elements` of their arrays, which an array's `first` indexes.
    pub fn set_stage_bindings(
        &mut self,
        (compute, stage): (bool, usize),
        descriptors: &[DriverDescriptor],
        elements: &[DriverBinding],
    ) -> Result<()> {
        descriptor_payload_fits(descriptors, elements)?;
        let point = usize::from(compute);
        self.send_with(
            descriptors,
            elements,
            move |recorder, descriptors, elements| {
                recorder.set_stage_bindings((point, stage), descriptors, elements);
                Ok(())
            },
        );
        Ok(())
    }
    /// The following draws read the bound targets `reads` as textures.
    pub fn set_target_reads(&mut self, reads: super::TargetSet) {
        self.send(move |recorder| {
            recorder.set_target_reads(reads);
            Ok(())
        });
    }
    /// Records `draw` with the current targets and state. The recorder thread waits for
    /// compilation when it reaches the draw.
    pub fn draw(&mut self, draw: DriverDraw<'_>) {
        self.send_program(draw.program, draw.task_program);
        let (command, stages, pushed) = (draw.command, draw.stages, draw.pushed);
        // The capture travels as the packet's second slice, which is empty without it.
        let capture = draw.capture.as_slice();
        self.send_with(draw.words, capture, move |recorder, words, capture| {
            let slot = recorder.active_program;
            let (program, task_program) = recorder.program_slots[slot]
                .take()
                .expect("a program precedes a draw");
            let drawn = recorder.draw(DriverDraw {
                program: &program,
                task_program: task_program.as_ref(),
                command,
                stages,
                pushed,
                words,
                capture: capture.first().copied(),
            });
            recorder.program_slots[slot] = Some((program, task_program));
            drawn
        });
    }
    /// Records a direct or indirect dispatch outside rendering, with the changes `pushed` of
    /// the compute pushed block and their `words`.
    pub fn dispatch(
        &mut self,
        program: &gal::Program,
        (pushed, words): (DriverPushed, &[DriverWord]),
        dispatch: super::DispatchCommand<DriverRange>,
    ) {
        self.send_program(program, None);
        self.send_with(words, &[] as &[u8], move |recorder, words, _| {
            let slot = recorder.active_program;
            let (program, task_program) = recorder.program_slots[slot]
                .take()
                .expect("a program precedes a dispatch");
            let dispatched = recorder.dispatch(&program, (&pushed, words), dispatch);
            recorder.program_slots[slot] = Some((program, task_program));
            dispatched
        });
    }
    /// Clears every component of color target `slot` to `value`, whose bits the target's
    /// format interprets. A slot without a target clears nothing.
    pub fn clear_color(&mut self, slot: u32, value: vk::ClearColorValue) {
        self.send(move |recorder| recorder.clear_color(slot, value));
    }
    /// Clears the depth target's depth to `depth` and its whole stencil to `stencil`, each when
    /// given and the target has the aspect.
    pub fn clear_depth_stencil(&mut self, depth: Option<f32>, stencil: Option<u32>) {
        self.send(move |recorder| recorder.clear_depth_stencil(depth, stencil));
    }

    /// Clears the components `mask` of color target `slot` to `value` within the first
    /// scissor. A slot without a target clears nothing.
    pub fn clear_color_masked(
        &mut self,
        slot: u32,
        value: vk::ClearColorValue,
        mask: vk::ColorComponentFlags,
    ) {
        self.send(move |recorder| recorder.clear_target_color_masked(slot, value, mask));
    }
    /// Clears the depth target's depth, when `values` writes it, and the stencil bits of its
    /// mask within the first scissor.
    pub fn clear_depth_stencil_masked(&mut self, values: gal::DepthStencilValues) {
        self.send(move |recorder| recorder.clear_target_depth_stencil_masked(values));
    }
    /// Clears the components `mask` of `view` to `value` within `region`, in command order.
    pub fn clear_view(
        &mut self,
        view: &Arc<ImageView>,
        value: vk::ClearColorValue,
        mask: vk::ColorComponentFlags,
        region: vk::Rect2D,
    ) {
        let view = view.clone();
        self.send(move |recorder| recorder.clear_color_masked(view, value, mask, region));
    }

    /// Runs `body` with full optimal images created through [`Self::create_image`] placed in the
    /// evictable image pool, restoring the previous setting on return.
    pub fn with_evictable_images<T>(&mut self, body: impl FnOnce(&mut Self) -> T) -> T {
        let previous = std::mem::replace(&mut self.evictable_images, true);
        let result = body(self);
        self.evictable_images = previous;
        result
    }

    /// Allocates guest texture storage in the renderer's image domain and records
    /// its first layout transition before any command uses it.
    pub fn create_image(
        &mut self,
        info: graphics::ImageInfo,
        formats: &[vk::Format],
        views: graphics::ViewFormats,
    ) -> Result<Arc<NativeImage>> {
        let image = if info.residency == graphics::ImageResidency::Sparse {
            self.allocate_sparse_image(info, formats, views)?
        } else {
            let domain = self.renderer.image_domain();
            let allocation = if self.evictable_images {
                domain.allocate_evictable_image_uninitialized(
                    info,
                    formats,
                    views == graphics::ViewFormats::Mutable,
                )?
            } else {
                match views {
                    graphics::ViewFormats::Mutable => {
                        domain.allocate_mutable_image_uninitialized(info, formats)?
                    }
                    graphics::ViewFormats::Listed => {
                        domain.allocate_image_uninitialized(info, formats)?
                    }
                }
            };
            allocation.into_image()?
        };
        let initializing = image.clone();
        self.send(move |recorder| recorder.initialize_image(initializing));
        Ok(image)
    }
    /// Loads `bytes`, host-layout texels, into `view` in `order`: the whole view, or the region
    /// of `offset`, `extent` and row length in texels.
    pub fn load_image(
        &mut self,
        view: Arc<ImageView>,
        bytes: gal::UploadBytes,
        region: Option<([u32; 3], [u32; 3], u32)>,
        order: LoadOrder,
    ) {
        self.send(move |recorder| recorder.load_image(view, bytes, region, order));
    }
    /// Converts the ASTC blocks of `source` into `view` in `order`.
    pub fn convert_astc(
        &mut self,
        view: Arc<ImageView>,
        source: graphics::AstcSource,
        order: LoadOrder,
    ) {
        let convert = move |recorder: &mut Recorder| recorder.convert_astc(view, source, order);
        match order {
            LoadOrder::BeforePart => self.send(convert),
            LoadOrder::InCommandOrder => self.send_ordered_conversion(convert),
        }
    }
    /// Whether `load_block_linear` can record: the renderer compiled its program.
    pub fn block_linear_ready(&self) -> bool {
        self.block_linear.ready().is_some()
    }
    /// Loads `slice` of the block-linear storage in `source` into `view` at `offset` in `order`,
    /// on the GPU. Call it once `block_linear_ready`.
    pub fn load_block_linear(
        &mut self,
        (view, offset): (Arc<ImageView>, [u32; 3]),
        source: impl Into<TransferBytes>,
        slice: graphics::BlockLinearSlice,
        order: LoadOrder,
    ) {
        let source = source.into();
        self.send(move |recorder| recorder.load_block_linear(view, source, &slice, offset, order));
    }
    /// Copies `source_region` of `source` into `destination_region` of `destination`, scaled
    /// and converted as their formats need, filtering linearly when `linear`, in command order.
    pub fn copy_image_scaled(
        &mut self,
        source: &Arc<ImageView>,
        destination: &Arc<ImageView>,
        (source_region, destination_region): ([[i32; 2]; 2], [[i32; 2]; 2]),
        linear: bool,
    ) -> Result<()> {
        let regions = graphics::CopyToRegions {
            source: source_region,
            destination: destination_region,
            linear,
            samples: [source, destination].map(|view| view.image().info().samples.as_raw()),
            formats: [logical_format(source)?, logical_format(destination)?],
        };
        let source = if graphics::views_overlap(source, destination) {
            let levels = source.subresources().level_count;
            let levels = levels.min(destination.subresources().level_count);
            self.stage_blit_source(source, source_region, levels)?
        } else {
            source.clone()
        };
        let destination = destination.clone();
        self.send(move |recorder| recorder.copy_scaled(source, destination, regions));
        Ok(())
    }
    /// Records the FSR evaluation of `images` with `parameters` in command order. Returns
    /// `false`, recording nothing, when the device or the images cannot run it.
    pub fn evaluate_fsr3(
        &mut self,
        images: graphics::Fsr3Images,
        parameters: graphics::Fsr3Parameters,
    ) -> bool {
        if !graphics::Fsr3Upscaler::supports(&self.device, &images, &parameters) {
            if !self.fsr3_refusal_logged && !graphics::Fsr3Upscaler::device_supports(&self.device) {
                self.fsr3_refusal_logged = true;
                log::info!(
                    target: "Gpu",
                    "The device cannot run FSR 3.1.6; DLSS evaluations are scaled copies"
                );
            }
            return false;
        }
        self.send_with(
            std::slice::from_ref(&parameters),
            &[] as &[u8],
            move |recorder, parameters, _| recorder.evaluate_fsr3(images, &parameters[0]),
        );
        true
    }
    /// Upscales `source` in the first encoding into `destination` in the second with FSR 1 in
    /// command order. Returns `false`, recording nothing, when the device or the views cannot
    /// run it.
    pub fn upscale(
        &mut self,
        views: (&Arc<ImageView>, &Arc<ImageView>),
        encodings: [super::LightEncoding; 2],
    ) -> bool {
        self.image_operation(
            super::image_operations::ImageOperation::Upscale,
            views,
            encodings,
        )
    }
    /// Copies `source` in the first encoding into the whole of `destination` in the second with
    /// bilinear filtering, converting between linear light and its square roots, in command
    /// order. Returns `false`, recording nothing, when the device or the views cannot run it.
    pub fn copy_converted(
        &mut self,
        views: (&Arc<ImageView>, &Arc<ImageView>),
        encodings: [super::LightEncoding; 2],
    ) -> bool {
        self.image_operation(
            super::image_operations::ImageOperation::ConvertedCopy,
            views,
            encodings,
        )
    }
    fn image_operation(
        &mut self,
        operation: super::image_operations::ImageOperation,
        (source, destination): (&Arc<ImageView>, &Arc<ImageView>),
        encodings: [super::LightEncoding; 2],
    ) -> bool {
        if !super::image_operations::ImageOperations::supports(&self.device, source, destination) {
            return false;
        }
        let views = (source.clone(), destination.clone());
        self.send(move |recorder| recorder.image_operation(operation, views, encodings));
        true
    }
    /// Drops the FSR history of every evaluation index of `network_instance`.
    pub fn drop_fsr3_network(&mut self, network_instance: u32) {
        self.set(move |recorder| recorder.drop_fsr3_network(network_instance));
    }
    /// Starts the FSR history of every evaluation index of `network_instance` afresh.
    pub fn reset_fsr3_network(&mut self, network_instance: u32) {
        self.set(move |recorder| recorder.reset_fsr3_network(network_instance));
    }

    /// A view of `source` that a scaled copy of `region` can read while it writes `source`'s
    /// subresources: a scratch image of the view's shape holding the texels the copy reads from
    /// the view's first `levels` levels, in every layer or depth slice.
    fn stage_blit_source(
        &mut self,
        source: &Arc<ImageView>,
        region: [[i32; 2]; 2],
        levels: u32,
    ) -> Result<Arc<ImageView>> {
        let info = source.image().info();
        let subresources = source.subresources();
        let is_3d = info.kind == vk::ImageType::TYPE_3D;
        let scratch_info = blit_scratch_info(source, levels);
        let (extent, layers) = (scratch_info.extent, scratch_info.layers);
        let scratch = self.blit_scratch(source, scratch_info)?;
        let aspect = info.aspect();
        let block = if aspect == vk::ImageAspectFlags::COLOR {
            info.transfer_block(aspect)?
        } else {
            [1, 1, 1]
        };
        let source_base_layer = if is_3d {
            0
        } else {
            subresources.base_array_layer
        };
        let source_z = if source.depth_slices() {
            subresources.base_array_layer
        } else {
            0
        };
        // A 1D copy's second coordinate does not address texels.
        let read_axes = if info.kind == vk::ImageType::TYPE_1D {
            1
        } else {
            2
        };
        let mut copies = SmallVec::<[vk::ImageCopy; MAX_SCRATCH_LEVELS]>::new();
        for level in 0..levels {
            let level_extent = [
                (extent[0] >> level).max(1),
                (extent[1] >> level).max(1),
                if is_3d {
                    (extent[2] >> level).max(1)
                } else {
                    1
                },
            ];
            let mut start = [0; 2];
            let mut end = [level_extent[0], level_extent[1]];
            for axis in 0..read_axes {
                let read = blit_read_span(region, axis, extent[axis], level);
                start[axis] = read.start - read.start % block[axis];
                end[axis] = read
                    .end
                    .next_multiple_of(block[axis])
                    .min(level_extent[axis]);
            }
            if start[0] >= end[0] || start[1] >= end[1] {
                continue;
            }
            let subresource = |mip_level, base_array_layer| vk::ImageSubresourceLayers {
                aspect_mask: aspect,
                mip_level,
                base_array_layer,
                layer_count: layers,
            };
            copies.push(vk::ImageCopy {
                src_subresource: subresource(
                    subresources.base_mip_level + level,
                    source_base_layer,
                ),
                src_offset: vk::Offset3D {
                    x: start[0] as i32,
                    y: start[1] as i32,
                    z: source_z as i32,
                },
                dst_subresource: subresource(level, 0),
                dst_offset: vk::Offset3D {
                    x: start[0] as i32,
                    y: start[1] as i32,
                    z: 0,
                },
                extent: vk::Extent3D {
                    width: end[0] - start[0],
                    height: end[1] - start[1],
                    depth: level_extent[2],
                },
            });
        }
        if !copies.is_empty() {
            let (source, destination) = (source.clone(), scratch.clone());
            self.send_with(&copies, &[] as &[u8], move |recorder, copies, _| {
                recorder.copy_levels(source, destination, copies)
            });
        }
        Ok(scratch)
    }
    /// The view of the scratch image of `info` that stands in for `source`: the scratch and
    /// view kept from the last overlapping scaled copy when they have that shape, or new ones
    /// kept for the next. Marks the scratch used for `presented`.
    fn blit_scratch(
        &mut self,
        source: &ImageView,
        info: graphics::ImageInfo,
    ) -> Result<Arc<ImageView>> {
        let view_format = source.format();
        let subresources = source.subresources();
        let fits = |view: &ImageView| {
            let range = view.subresources();
            let [a, b] = [view.component_mapping(), source.component_mapping()];
            view.kind == source.kind
                && range.aspect_mask == subresources.aspect_mask
                && range.level_count == info.mip_levels
                && range.layer_count == subresources.layer_count
                && (a.r, a.g, a.b, a.a) == (b.r, b.g, b.b, b.a)
        };
        let image = match &mut self.blit_scratch {
            Some(scratch) if scratch.info == info && scratch.view_format == view_format => {
                scratch.used = true;
                if fits(&scratch.view) {
                    return Ok(scratch.view.clone());
                }
                scratch.image.clone()
            }
            _ if view_format == info.format => {
                self.create_image(info, &[info.format], graphics::ViewFormats::Listed)?
            }
            _ => self.create_image(
                info,
                &[info.format, view_format],
                graphics::ViewFormats::Mutable,
            )?,
        };
        let view = image.view_with_format(
            graphics::ViewInfo {
                kind: source.kind,
                aspect: subresources.aspect_mask,
                mips: 0..info.mip_levels,
                layers: 0..subresources.layer_count,
                components: source.component_mapping(),
            },
            view_format,
        )?;
        self.blit_scratch = Some(BlitScratch {
            info,
            view_format,
            image,
            view: view.clone(),
            used: true,
        });
        Ok(view)
    }
    /// Copies `extent` texels of `source` at `source_offset` into `destination` at
    /// `destination_offset`, one level of each, in command order. Between a compressed and an
    /// uncompressed format of one block size, `extent` counts the source's texels; the z of a
    /// 3D side's offset is its depth slice.
    pub fn copy_image_region(
        &mut self,
        source: &Arc<ImageView>,
        destination: &Arc<ImageView>,
        (source_offset, destination_offset, extent): ([u32; 3], [u32; 3], [u32; 3]),
    ) {
        let (source, destination) = (source.clone(), destination.clone());
        self.send(move |recorder| {
            recorder.copy_region(
                source,
                destination,
                (source_offset, destination_offset),
                extent,
            )
        });
    }
    /// Copies between `buffer` and the region of `view` at `offset` of `extent` texels, whose
    /// rows in the buffer are `row_length` texels long and images `image_height` rows high
    /// (zero for tight packing), in command order.
    pub fn copy_buffer_image(
        &mut self,
        buffer: impl Into<TransferBytes>,
        view: &Arc<ImageView>,
        region: ([u32; 3], [u32; 3]),
        packing: (u32, u32),
        direction: BufferImageDirection,
    ) {
        let (buffer, view) = (buffer.into(), view.clone());
        self.send(move |recorder| {
            recorder.copy_buffer_image(buffer, view, region, packing, direction)
        });
    }

    /// Loads `texels`, which do not overlap, from `source` into `view` in command order.
    pub fn load_packed_texels(
        &mut self,
        source: StagedBytes,
        view: Arc<ImageView>,
        texels: Vec<PackedTexels>,
    ) {
        self.send(move |recorder| recorder.load_packed_texels(source, view, &texels));
    }

    /// Writes `bytes` to `destination` in command order: commands recorded before read what
    /// the buffer held, commands recorded after read `bytes`.
    pub fn write_buffer(&mut self, destination: &DriverRange, bytes: &[u8]) -> Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        let target = DriverRange {
            size: bytes.len() as u64,
            ..*destination
        };
        if inline_write(target.offset, bytes.len()) {
            self.send_with(bytes, &[] as &[u8], move |recorder, bytes, _| {
                recorder.update_buffer(&target, bytes)
            });
            return Ok(());
        }
        let mut written = 0;
        for chunk in bytes.chunks(self.max_staged_bytes() as usize) {
            let source = self.stage(chunk)?;
            let size = chunk.len() as u64;
            let target = DriverRange {
                buffer: target.buffer,
                offset: target.offset + written,
                size,
            };
            self.send(move |recorder| recorder.copy_staged(source, &target));
            written += size;
        }
        Ok(())
    }
    /// Fills `destination` with the repeated 32-bit `value`; its offset and size are multiples
    /// of four.
    pub fn fill_buffer(&mut self, destination: &DriverRange, value: u32) {
        let target = *destination;
        self.send(move |recorder| recorder.fill_buffer(&target, value));
    }
    /// Records an event release: the GPU writes `value` into the event's `word` once `number`,
    /// the release's place among the device's releases, is what `Parts::release_number` reads.
    /// `publish` runs on the recorder thread, before the part that holds the write of the number
    /// can be submitted, with the timeline value of that part.
    pub fn release_event(
        &mut self,
        word: &DriverRange,
        (value, number): (u32, u32),
        publish: impl FnOnce(u64) + Send + 'static,
    ) {
        let word = *word;
        self.send(move |recorder| {
            recorder.write_release_number(number)?;
            publish(recorder.newest_part());
            recorder.fill_buffer(&word, value)
        });
    }
    /// Copies `source` to `destination`; the ranges have the same size and do not overlap.
    pub fn copy_buffer(&mut self, source: impl Into<TransferBytes>, destination: &DriverRange) {
        let (source, target) = (source.into(), *destination);
        self.send(move |recorder| match source {
            TransferBytes::Buffer(source) => recorder.copy_buffer(&source, &target),
            TransferBytes::Staged(source) => recorder.copy_staged(source, &target),
        });
    }
    /// Whether the device records transform feedback captures: it enables transform feedback
    /// and its guest memory buffers take the transform feedback usage
    /// (`Device::capture_usage`).
    pub fn records_captures(&self) -> bool {
        self.device.feedback.is_some() && !self.device.capture_usage.is_empty()
    }
    /// Creates the counter words of a queue's transform feedback captures, one 32-bit byte
    /// position per buffer binding (`DriverCapture::counters`), none of which holds a position
    /// yet.
    ///
    /// # Errors
    /// Returns `Unsupported` where the device does not enable transform feedback or its guest
    /// memory buffers take no transform feedback usage (`Device::capture_usage`), and
    /// allocation failures.
    pub fn create_capture_counters(&mut self) -> Result<DriverRange> {
        if self.device.feedback.is_none() {
            return Err(Error::Unsupported(
                "transform feedback on a device without VK_EXT_transform_feedback",
            ));
        }
        if self.device.capture_usage.is_empty() {
            return Err(Error::Unsupported(
                "transform feedback into guest memory buffers without transform feedback usage",
            ));
        }
        let native = self.renderer.buffer_domain().allocate_feedback_counter()?;
        let size = native.inner.size;
        let index = BufferIndex::new(self.buffers.allocate());
        self.set(move |recorder| recorder.add_buffer(index, native));
        let counters = DriverRange {
            buffer: index,
            offset: 0,
            size,
        };
        Ok(counters)
    }
    /// Ends the open transform feedback capture and sets every position of `counters` to
    /// zero.
    pub fn reset_capture_positions(&mut self, counters: &DriverRange) {
        let counters = *counters;
        self.send(move |recorder| recorder.reset_capture_positions(&counters));
    }
    /// Ends the open capture and writes the positions of `counters` to `store`, zero for a
    /// binding that holds none.
    pub fn store_capture_positions(&mut self, counters: &DriverRange, store: &DriverRange) {
        let (counters, store) = (*counters, *store);
        self.send(move |recorder| recorder.store_capture_positions(&counters, &store));
    }
    /// Ends the open capture and loads the positions the next captures resume from out of
    /// `load` into `counters`.
    pub fn load_capture_positions(&mut self, load: &DriverRange, counters: &DriverRange) {
        let (load, counters) = (*load, *counters);
        self.send(move |recorder| recorder.load_capture_positions(&load, &counters));
    }
    /// Ends the open capture and releases `counters`.
    pub fn release_capture_counters(&mut self, counters: &DriverRange) {
        let released = *counters;
        self.send(move |recorder| recorder.forget_capture_positions(&released));
        self.release_buffer(counters.buffer);
    }
    /// Copies `regions` from `source` to `destination` in one `vkCmdCopyBuffer` command.
    pub fn copy_buffer_regions(
        &mut self,
        source: BufferIndex,
        destination: BufferIndex,
        regions: &[vk::BufferCopy],
    ) {
        if regions.is_empty() {
            return;
        }
        self.send_with(regions, &[] as &[u8], move |recorder, regions, _| {
            recorder.copy_buffer_regions(source, destination, regions)
        });
    }
    /// Copies `regions` of the chunk of `source` to `destination` in one `vkCmdCopyBuffer`
    /// command. A copy before the part leaves an open render pass open.
    pub fn copy_staged_regions(
        &mut self,
        source: StagedBytes,
        destination: BufferIndex,
        regions: &[vk::BufferCopy],
        order: LoadOrder,
    ) {
        if regions.is_empty() {
            return;
        }
        self.send_with(regions, &[] as &[u8], move |recorder, regions, _| {
            recorder.copy_staged_regions(source, destination, regions, order)
        });
    }

    /// Creates the report objects; report ticks count `ticks_per_second` from `epoch`.
    pub fn start_reports(
        &mut self,
        epoch: std::time::Instant,
        ticks_per_second: u64,
    ) -> Result<()> {
        // Boxed: the objects are large and sent once.
        let objects = Box::new(self.renderer.driver_reports(epoch, ticks_per_second)?);
        self.set(move |recorder| recorder.start_reports(*objects));
        Ok(())
    }
    /// Whether the device counts `kind` exactly.
    pub fn supports_counter(&self, kind: CounterKind) -> bool {
        DriverCounter::of(kind).is_ok_and(|counter| counter.supported(&self.device))
    }
    /// Starts a new total of `kind` in command order.
    pub fn reset_counter(&mut self, kind: CounterKind) -> Result<()> {
        DriverCounter::of(kind)?;
        self.send(move |recorder| recorder.reset_counter(kind));
        Ok(())
    }
    /// Writes into `report` the total of `kind` since its reset and the time the GPU reaches
    /// this point. Returns the counter report's number, which conditions name it by.
    pub fn report_counter(&mut self, kind: CounterKind, report: &DriverRange) -> Result<u64> {
        DriverCounter::of(kind)?;
        let number = self.counter_reports;
        self.counter_reports += 1;
        let report = *report;
        self.send(move |recorder| recorder.report_counter(kind, &report, number));
        Ok(number)
    }
    /// Number of counter reports recorded so far.
    pub fn counter_reports(&self) -> u64 {
        self.counter_reports
    }
    /// Marks counter reports before `end` as retired: later conditions never reference them.
    pub fn retire_counter_reports(&mut self, end: u64) {
        self.set(move |recorder| recorder.retire_counter_reports(end));
    }
    /// Writes `value` into bytes 0..8 of `report` in command order and the time the GPU
    /// reaches this point into bytes 8..16.
    pub fn report_value(&mut self, report: &DriverRange, value: u64) {
        let report = *report;
        self.send(move |recorder| recorder.report_value(&report, value));
    }
    /// Writes the reports recorded so far, their totals and ticks, for the GPU readers after
    /// this point. Ends rendering when reports are pending.
    pub fn publish_reports(&mut self) {
        self.send(Recorder::publish_reports);
    }
    /// Gates the following draws and bound-target clears on two counter operands: decided on
    /// the CPU when the operands' parts sum to nothing, through the predicate word of their
    /// one part, and otherwise by summing them on the GPU.
    pub fn begin_condition(
        &mut self,
        operands: DriverOperands,
        comparison: DriverComparison,
    ) -> Result<()> {
        self.conditional_rendering()?;
        self.condition_open = true;
        self.send(move |recorder| recorder.begin_condition(operands, comparison));
        Ok(())
    }
    /// Gates the following draws and bound-target clears on two 64-bit words.
    #[cold]
    pub fn begin_word_condition(
        &mut self,
        words: [ConditionWord; 2],
        comparison: DriverComparison,
    ) -> Result<()> {
        self.conditional_rendering()?;
        self.condition_open = true;
        self.send(move |recorder| recorder.begin_word_condition(words, comparison));
        Ok(())
    }
    fn conditional_rendering(&self) -> Result<()> {
        match self.device.driver_conditional {
            Some(_) => Ok(()),
            None => Err(Error::Unsupported("host-driver conditional rendering")),
        }
    }
    /// Ends the gated run: the following draws and clears record unconditionally.
    pub fn end_condition(&mut self) {
        if std::mem::take(&mut self.condition_open) {
            self.set(Recorder::end_condition);
        }
    }
}

/// Whether `error` refuses only the sparse-aliasable placement of a pool buffer, which an
/// ordinary buffer can take instead: the buffer needs a dedicated allocation, or the memory types
/// that sparse buffers bind cannot hold it.
fn refuses_sparse_placement(error: &Error) -> bool {
    use crate::{
        device_memory::HEAP_REFUSAL,
        resources::{MEMORY_CLASS_REFUSAL, PADDED_DEDICATED_REFUSAL},
    };
    matches!(
        error,
        Error::DedicatedAllocationRequired
            | Error::Vulkan(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)
            | Error::Unsupported(PADDED_DEDICATED_REFUSAL | MEMORY_CLASS_REFUSAL | HEAP_REFUSAL)
    )
}

/// The scratch image that holds the source texels of a scaled copy that writes the
/// subresources it reads.
pub(super) struct BlitScratch {
    info: graphics::ImageInfo,
    view_format: vk::Format,
    image: Arc<NativeImage>,
    /// The view the last copy read, kept for the next copy of the same view shape.
    view: Arc<ImageView>,
    /// A scaled copy used the scratch since the last present.
    used: bool,
}

/// The levels a scratch image stages without spilling to the heap: a 32768-texel image has 16.
const MAX_SCRATCH_LEVELS: usize = 16;

/// The shape of the scratch image that holds the first `levels` levels of `source` for a
/// scaled copy: the view's extent, layers or depth slices and samples, in its storage format.
fn blit_scratch_info(source: &ImageView, levels: u32) -> graphics::ImageInfo {
    let info = source.image().info();
    let subresources = source.subresources();
    let base_extent = source.extent();
    let extent = if source.depth_slices() {
        [base_extent[0], base_extent[1], subresources.layer_count]
    } else {
        base_extent
    };
    graphics::ImageInfo {
        kind: info.kind,
        cube: matches!(
            source.kind,
            vk::ImageViewType::CUBE | vk::ImageViewType::CUBE_ARRAY
        ),
        format: info.format,
        extent,
        mip_levels: levels,
        layers: if info.kind == vk::ImageType::TYPE_3D {
            1
        } else {
            subresources.layer_count
        },
        samples: info.samples,
        usage: vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::SAMPLED,
        residency: graphics::ImageResidency::Full,
    }
}

/// The texels along `axis` of level `level` that a scaled copy of `region` reads from a view
/// whose first level is `size` texels long: the texels between the region's ends at that
/// level, and one more on each side for linear filtering.
fn blit_read_span(
    region: [[i32; 2]; 2],
    axis: usize,
    size: u32,
    level: u32,
) -> std::ops::Range<u32> {
    let level_size = (size >> level).max(1);
    let at_level = |end: i32| (end.clamp(0, size as i32) as u32) >> level;
    let [first, second] = [at_level(region[0][axis]), at_level(region[1][axis])];
    first.min(second).saturating_sub(1)..(first.max(second) + 1).min(level_size)
}
