mod alias_blit;
mod buffer_upload;
mod image_creation;
pub use image_creation::ImageCreation;
pub(crate) use image_creation::initialize_background_image;
mod commands;
mod direct;
mod driver_queries;
mod retention;
mod transfers;
use retention::NativeResources;
pub(crate) use retention::RetentionMark;
pub(crate) use transfers::{copy_or_resolve, memory_barrier, record_staged_copies};
mod main_queries;
mod readback_output;
use super::{
    BufferRange, DescriptorElement, Dispatch, DispatchCommand, DrawCommand, ImageView,
    NativeBuffer, NativeImage, RenderPass,
    descriptor::{DescriptorSetUpdater, PreparedDescriptors},
    transfer,
};
use super::{
    dispatch::record_dispatch,
    record::{PassPipeline, RenderingScope, record_depth_stencil_resolve, record_pass_in_scope},
};
use crate::{
    Device, Error, Queue, Result,
    descriptor_pool::DescriptorSetCache,
    resources::{Buffer, Commands, Fence, FencePurpose, complete_before_drop},
};
use ash::vk;
pub(crate) use main_queries::MainQueries;
use main_queries::QueryRecording;
use std::sync::Arc;

/// Whether a helper participates in the main command buffer's active queries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HelperQueryParticipation {
    Included,
    Excluded,
}

pub(crate) enum RenderCommand {
    /// Helper draws do not advance guest draw history. Borrowed-main-buffer
    /// helpers can still contribute to active native queries.
    HelperRender {
        pass: RenderPass,
        queries: HelperQueryParticipation,
    },
    Dispatch(Dispatch),
    UploadImage {
        view: Arc<ImageView>,
        bytes: crate::gal::UploadBytes,
    },
    /// The whole view from `source`, tightly packed, written by earlier GPU
    /// commands and not written again.
    UploadImageFromBuffer {
        view: Arc<ImageView>,
        source: BufferRange,
    },
    /// A retained payload for a selected mip/layer rectangle, with row length
    /// in texels (zero selects tightly packed rows).
    UploadImageRegion {
        view: Arc<ImageView>,
        bytes: crate::gal::UploadBytes,
        offset: [u32; 3],
        extent: [u32; 3],
        row_length: u32,
    },
    /// Copy the common mip and layer range of two views, clamped to their
    /// extents; a multisampled source resolves into a single-sample one.
    /// Between blocked images, each mip copies every block both mips hold,
    /// including a block one of them holds partly.
    CopyImage {
        source: Arc<ImageView>,
        destination: Arc<ImageView>,
    },
    /// Full selected depth/stencil attachment resolve using native sample zero.
    /// Both views select one mip; destination covers every selected source layer.
    ResolveDepthStencil {
        source: Arc<ImageView>,
        destination: Arc<ImageView>,
    },
    /// One-mip copy with texel offsets. A volume-to-array copy uses extent depth
    /// as its slice count and the destination view's first layer. An extent
    /// ending inside a block copies that whole block, up to each mip's edge.
    CopyImageRegion {
        source: Arc<ImageView>,
        destination: Arc<ImageView>,
        source_offset: [u32; 3],
        destination_offset: [u32; 3],
        extent: [u32; 3],
    },
    /// Storage-byte copy into an existing buffer. Row length and image height
    /// are texel pitches; zero selects tightly packed rows or slices.
    CopyImageToBuffer {
        source: Arc<ImageView>,
        destination: BufferRange,
        source_offset: [u32; 3],
        extent: [u32; 3],
        row_length: u32,
        image_height: u32,
    },
    /// Storage-byte upload from an existing buffer into one selected mip/aspect.
    /// Pitches are texels; zero uses packed rows/slices. Array layers come from
    /// the view, while volume extent Z selects physical depth slices.
    CopyBufferToImage {
        source: BufferRange,
        destination: Arc<ImageView>,
        destination_offset: [u32; 3],
        extent: [u32; 3],
        row_length: u32,
        image_height: u32,
    },
    /// Raw storage-format blit; typed aliases require a graphics helper.
    /// Endpoints are clamped before mip scaling. X and 2D Y endpoints may be reversed.
    BlitImage {
        source: Arc<ImageView>,
        destination: Arc<ImageView>,
        source_region: [[i32; 2]; 2],
        destination_region: [[i32; 2]; 2],
        linear: bool,
    },
    CopyBuffer {
        source: BufferRange,
        destination: BufferRange,
    },
    /// One native copy with a region per whole source record, each placed at
    /// the next destination stride.
    CopyBufferRecords {
        source: BufferRange,
        destination: BufferRange,
        source_stride: u32,
        destination_stride: u32,
    },
    ClearBuffer {
        range: BufferRange,
        value: u32,
    },
    /// Guest write pointer loads: writes each present position into its
    /// buffer's word of the four transform feedback counters, which the
    /// next capture of the buffer resumes from and byte count reports copy.
    LoadFeedbackPositions {
        counters: BufferRange,
        positions: [Option<u32>; 4],
    },
    /// Raw storage-format clear; typed aliases require a graphics helper.
    ClearColor {
        view: Arc<ImageView>,
        color: vk::ClearColorValue,
    },
    /// A full execution and memory dependency between preceding and following
    /// commands, including storage writes made by graphics or compute shaders.
    /// Guest incoherent barrier, deferred until relevant shader accesses.
    GuestBarrier(super::GuestBarrier),
    /// Explicit dependency for generated compute helper output.
    ComputeBarrier,
    /// Keeps a deleted buffer until this recording completes: shaders may
    /// reach it through its device address in commands recorded before,
    /// which retain no binding of it. The renderer makes the recording wait
    /// for the other queue's work too.
    RetainBuffer(Arc<NativeBuffer>),
}
#[derive(Debug)]
pub(crate) struct RenderResults {
    pub(crate) readbacks: Vec<Vec<u8>>,
    pub(crate) query_storage: Option<Box<super::counter::QueryBuffers>>,
}

/// One-shot native helper commands, consumed when recorded.
pub(crate) struct RenderBatch {
    device: Arc<Device>,
    staging: Option<Arc<super::MemoryAllocationDomain>>,
    pub(crate) commands: Vec<RenderCommand>,
    pub(crate) readbacks: Vec<Arc<ImageView>>,
}
impl RenderBatch {
    pub(crate) fn new(device: Arc<Device>) -> Self {
        Self {
            device,
            staging: None,
            commands: vec![],
            readbacks: vec![],
        }
    }
    pub(crate) fn submit(self, queue: &mut Queue) -> Result<RenderSubmission> {
        self.submit_with_purpose(queue, FencePurpose::Render)
    }
    pub(crate) fn submit_with_purpose(
        self,
        queue: &mut Queue,
        purpose: FencePurpose,
    ) -> Result<RenderSubmission> {
        let (_, submission) = RenderRecorder::record_and_submit(queue, purpose, |recorder| {
            self.record_into(recorder)
        })?;
        Ok(submission)
    }

    pub(crate) fn record_into(self, recorder: &mut RenderRecorder) -> Result<()> {
        if !Arc::ptr_eq(&recorder.device, &self.device) {
            return Err(Error::Message("render queue device mismatch".into()));
        }
        recorder.record_commands(&self.commands, &self.readbacks, self.staging.as_ref())
    }
}
impl RenderRecorder {
    pub(crate) fn image_creation(&mut self) -> ImageCreation<'_> {
        ImageCreation {
            owner: image_creation::CreationOwner::Main(&mut self.native),
        }
    }
    pub(crate) fn initialize_image(
        &mut self,
        allocation: super::ImageAllocation,
    ) -> Result<Arc<NativeImage>> {
        self.native.initialize_image(allocation)
    }
    pub(crate) fn temporary_images<'a>(&'a mut self, queue: &'a mut Queue) -> ImageCreation<'a> {
        ImageCreation {
            owner: image_creation::CreationOwner::Temporary {
                queue,
                submitted: &mut self.submitted_uploads,
            },
        }
    }
    /// Reserves staging on the main command buffer, reclaimed after this
    /// recording's fence or on abort.
    /// The bytes are uninitialized; the caller's commands write them.
    pub(crate) fn reserve_or_create(
        &mut self,
        staging: &Arc<super::MemoryAllocationDomain>,
        size: u64,
    ) -> Result<super::BufferRange> {
        self.buffer_staging.reserve_or_create(
            staging,
            self.native.commands.command_use(),
            size,
            |_| {},
        )
    }
    /// Helper parameters: `words` in a staging range of this recording.
    pub(crate) fn parameters(
        &mut self,
        staging: &Arc<super::MemoryAllocationDomain>,
        words: &[u32],
    ) -> Result<super::BufferRange> {
        self.buffer_staging.reserve_or_create(
            staging,
            self.native.commands.command_use(),
            words.len() as u64 * 4,
            |output| {
                for (output, word) in output.chunks_exact_mut(4).zip(words) {
                    output.copy_from_slice(&word.to_ne_bytes());
                }
            },
        )
    }
    /// `bytes` in a staging range of this recording.
    pub(crate) fn stage(
        &mut self,
        staging: &Arc<super::MemoryAllocationDomain>,
        bytes: &[u8],
    ) -> Result<super::BufferRange> {
        self.buffer_staging.reserve_or_create(
            staging,
            self.native.commands.command_use(),
            bytes.len() as u64,
            |output| output.copy_from_slice(bytes),
        )
    }
    pub(crate) fn record_command(
        &mut self,
        command: &RenderCommand,
        staging: &Arc<super::MemoryAllocationDomain>,
    ) -> Result<()> {
        self.record_command_run(std::slice::from_ref(command), staging)
    }
    /// Records `commands` in order. Consecutive transfers that need no order
    /// among themselves share one pair of barriers, and such dispatches one
    /// dependency on the work before them (`hazards::barrier_group_len`).
    pub(crate) fn record_command_run(
        &mut self,
        commands: &[RenderCommand],
        staging: &Arc<super::MemoryAllocationDomain>,
    ) -> Result<()> {
        self.record_commands(commands, &[], Some(staging))
    }
    /// `record_command` with `pipeline` in place of the shared helper
    /// pipeline, which helper commands signal as they begin.
    pub(crate) fn record_on(
        &mut self,
        pipeline: &mut super::HelperPipeline,
        command: &RenderCommand,
        staging: &Arc<super::MemoryAllocationDomain>,
    ) -> Result<()> {
        std::mem::swap(&mut self.descriptors.helper, &mut pipeline.updater);
        let recorded = self.record_command(command, staging);
        std::mem::swap(&mut self.descriptors.helper, &mut pipeline.updater);
        recorded
    }
}

/// Backend-owned native recording. Appends emit commands immediately; only
/// submit ends the buffer and admits its native work. Accepted recording
/// invalidates buffer conversion caches before later consumer lookups.
#[derive(Default)]
pub(crate) struct RecordingState {
    buffer_staging: super::buffer_staging::BufferStaging,
    /// Empty between recordings; kept for its capacity.
    mirrors: Vec<Arc<NativeBuffer>>,
    scope: RenderingScope,
    descriptors: DescriptorState,
    render: super::render_access::RenderLoopAccess,
}
/// The descriptor updaters of the renderer's pipeline, of its guest compute
/// launches and of helper operations, and the sets prepared for the current
/// recording call.
#[derive(Default)]
pub(crate) struct DescriptorState {
    /// The 3D pipeline's bindings. Its draws bind at the native graphics
    /// bind point and the compute programs that run its vertex and geometry
    /// stages at the native compute bind point.
    pub(super) graphics: DescriptorSetUpdater,
    /// Guest compute launches' bindings, bound at the native compute bind
    /// point.
    pub(super) compute: DescriptorSetUpdater,
    pub(super) helper: DescriptorSetUpdater,
    /// The updater whose sets and pushes are bound at the native compute
    /// bind point of the current command buffer; `None` before the first
    /// dispatch.
    compute_bound: Option<buffer_upload::DescriptorPipeline>,
    pub(super) prepared: PreparedDescriptors,
    /// The sets of every updater, owned by this recording state.
    pub(super) sets: DescriptorSetCache,
}
impl DescriptorState {
    /// Invalidates every pipeline's bindings for a new command buffer.
    fn signal_command_buffer_change(&mut self) {
        self.graphics.signal_command_buffer_change();
        self.compute.signal_command_buffer_change();
        self.helper.signal_command_buffer_change();
        self.compute_bound = None;
    }
    /// Records that `pipeline` binds a dispatch at the native compute bind
    /// point. When another updater bound there since, `pipeline`'s sets and
    /// pushes were replaced, so it binds them again.
    pub(super) fn bind_compute(&mut self, pipeline: buffer_upload::DescriptorPipeline) {
        if self.compute_bound.is_some_and(|bound| bound != pipeline) {
            match pipeline {
                buffer_upload::DescriptorPipeline::Graphics => self.graphics.signal_rebind(),
                buffer_upload::DescriptorPipeline::Compute => self.compute.signal_rebind(),
                buffer_upload::DescriptorPipeline::Helper => self.helper.signal_rebind(),
            }
        }
        self.compute_bound = Some(pipeline);
    }
    /// The 3D pipeline's updater.
    pub(crate) fn graphics(&mut self) -> &mut DescriptorSetUpdater {
        &mut self.graphics
    }
    /// The updater of `point`, to which binding commands bind references.
    pub(crate) fn pipeline(&mut self, point: crate::gal::BindPoint) -> &mut DescriptorSetUpdater {
        match point {
            crate::gal::BindPoint::Graphics => &mut self.graphics,
            crate::gal::BindPoint::Compute => &mut self.compute,
        }
    }
    /// Gives both pipelines the defaults they write for missing references.
    pub(crate) fn set_defaults(&mut self, defaults: Arc<super::DescriptorDefaults>) {
        self.graphics.set_defaults(defaults.clone());
        self.compute.set_defaults(defaults);
    }
    /// Gives both pipelines array `array` with `count` missing elements.
    pub(crate) fn create_array(&mut self, array: u32, count: u32) -> Result<()> {
        self.graphics.create_array(array, count)?;
        self.compute.create_array(array, count)
    }
    /// Replaces the deleted buffer texture in both pipelines' bindings.
    pub(crate) fn delete_buffer_texture(
        &mut self,
        texture: crate::gal::BufferTextureId,
    ) -> Result<()> {
        self.graphics.delete_buffer_texture(texture)?;
        self.compute.delete_buffer_texture(texture)
    }
    /// Updates resource array elements and marks their descriptor sets dirty.
    pub(crate) fn set_array_elements(
        &mut self,
        array: u32,
        first: u32,
        elements: impl ExactSizeIterator<Item = Result<super::descriptor::DescriptorRef>> + Clone,
    ) -> Result<()> {
        self.graphics
            .set_array_elements(array, first, elements.clone(), &mut self.sets)?;
        self.compute
            .set_array_elements(array, first, elements, &mut self.sets)
    }
    /// Forgets every pipeline's bindings and drops the cached sets, which no unfinished command
    /// buffer uses. The defaults and the resource arrays stay.
    fn release_bindings(&mut self) {
        self.graphics.release_bindings();
        self.compute.release_bindings();
        self.helper.release_bindings();
        self.compute_bound = None;
        self.prepared = PreparedDescriptors::default();
        self.sets = DescriptorSetCache::default();
    }
    /// Removes the resource array and its cached descriptor sets.
    pub(crate) fn dispose_array(&mut self, array: u32) -> Result<()> {
        self.graphics.dispose_array(array, &mut self.sets)?;
        self.compute.dispose_array(array, &mut self.sets)
    }
}
impl RecordingState {
    /// # Safety
    /// The caller constructs the canonical main queue of a newly created device
    /// and has not constructed another render access for that device.
    pub(crate) unsafe fn for_new_device() -> Self {
        Self {
            // SAFETY: The caller guarantees unique new-device construction.
            render: super::render_access::RenderLoopAccess::main(unsafe {
                super::render_access::RenderAccess::for_new_device()
            }),
            ..Default::default()
        }
    }
    /// Recording on a per-thread background queue, whose helper parameters use
    /// temporary buffers instead of a staging ring.
    pub(crate) fn background() -> Self {
        Self {
            buffer_staging: super::buffer_staging::BufferStaging::temporary_only(),
            ..Default::default()
        }
    }
    /// Moves the state into a recorder. The queue keeps an empty state with the
    /// same staging policy until submission returns this one.
    fn take(&mut self) -> Self {
        let empty = Self {
            buffer_staging: self.buffer_staging.empty_like(),
            render: self.render.empty_like(),
            ..Default::default()
        };
        std::mem::replace(self, empty)
    }
    /// Forgets the programs, descriptors and vertex buffers bound last, which would otherwise
    /// stay alive until another binding replaces them. No recording is open and no unfinished
    /// command buffer uses the cached sets. The descriptor defaults and the resource arrays stay.
    pub(crate) fn release_bindings(&mut self) {
        self.descriptors.release_bindings();
        if let Some(access) = self.render.access() {
            access.vertices = super::VertexBufferStates::default();
        }
    }
    /// Releases the active buffer mirrors with their recording lease.
    fn clear_mirrors(&mut self, command: &Arc<crate::resources::CommandBufferUse>) {
        let Some(access) = self.render.access() else {
            return;
        };
        for buffer in self.mirrors.drain(..) {
            buffer.pending.clear_mirrors(access, command);
        }
    }
    /// # Safety
    /// The same-device WSI recording retains this initialized view after producer
    /// ordering. The main/helper recording has returned its unique state here.
    pub(crate) unsafe fn record_composition_read(
        &mut self,
        device: &Device,
        command: vk::CommandBuffer,
        view: &ImageView,
    ) {
        // SAFETY: The caller owns the retained WSI recording and restored main
        // access; no descriptor-lent helper still owns that capability.
        unsafe {
            super::hazards::BarrierState::record_composition_read(
                device,
                command,
                view,
                self.render.shader(),
            );
        }
    }
    /// See [`RenderRecorder::pass_depth_stencil`]; no rendering is open.
    pub(crate) fn pass_depth_stencil(&mut self, writes: bool, targets: bool) {
        self.scope.pass_depth_stencil(writes, targets);
    }
    /// See [`RenderRecorder::descriptors`]; no recording is open.
    pub(crate) fn descriptors(&mut self) -> &mut DescriptorState {
        &mut self.descriptors
    }
    /// The state a recording that is not submitted returns to its queue: its
    /// staging rings and descriptor sets, whose completion tracking frees
    /// what the dropped command buffer held, and pending incoherent state.
    /// Storage-owned usage history outlives this command buffer. The rendering
    /// scope of the dropped command buffer does not describe executed work.
    fn abandoned(
        buffer_staging: super::buffer_staging::BufferStaging,
        descriptors: DescriptorState,
        mut scope: RenderingScope,
        render: super::render_access::RenderLoopAccess,
    ) -> Self {
        let mut state = Self {
            buffer_staging,
            descriptors,
            render,
            ..Default::default()
        };
        scope.barriers.abandon_queue();
        state.scope.barriers = scope.barriers;
        state
    }
}

/// Native recording invariant: the rented main lease begins once on device,
/// and native recording happens through that lease (see `Commands`). Native resources
/// retain every selected backing, including those of written descriptors,
/// until their command buffer slot is released, after completion or an
/// unsubmitted abort. Submission closes rendering/query work before ending main
/// and hands its resources to the slot once submitted.
/// Preload and standalone children have separate leases/tokens/fences; their
/// own leases and fences retain successful submissions even when main fails.
pub(crate) struct RenderRecorder {
    buffer_staging: super::buffer_staging::BufferStaging,
    /// The buffers with mirrors on this recording.
    mirrors: Vec<Arc<NativeBuffer>>,
    submitted_uploads: Vec<buffer_upload::SubmittedUpload>,
    resources: NativeResources,
    device: Arc<Device>,
    native: QueryRecording,
    purpose: FencePurpose,
    results: RenderResults,
    outputs: Vec<readback_output::ReadbackOutput>,
    descriptors: DescriptorState,
    scope: RenderingScope,
    /// The device's render access, on the render loop's recordings.
    render: super::render_access::RenderLoopAccess,
    /// The transform feedback binding this recording acquired
    /// (`TransformFeedbackSpan::binding`).
    feedback_binding: Option<u64>,
}
/// The device's render access on `queue`: held by its open recording, or
/// between recordings by the queue's recording state.
pub(crate) fn render_access<'a>(
    recorder: Option<&'a mut RenderRecorder>,
    queue: &'a mut Queue,
) -> Option<&'a mut super::RenderAccess> {
    match recorder {
        Some(recorder) => recorder.render.access(),
        None => queue.recording.render.access(),
    }
}
/// Finishes a helper on the current main recording, including an unlinked draw.
pub(crate) fn finish_main_helper(recorder: Option<&mut RenderRecorder>, queue: &mut Queue) {
    match recorder {
        Some(recorder) => recorder.finish_helper(),
        None => {
            queue.recording.render.dirty_guest_vertex_buffers();
            queue
                .recording
                .descriptors
                .graphics
                .signal_command_buffer_change();
        }
    }
}
/// Keeps a temporary recorder attached to its queue across fallible construction
/// and unwinding. Successful submission consumes the recorder itself.
struct RecordingScope<'a> {
    queue: &'a mut Queue,
    recorder: Option<RenderRecorder>,
}
impl Drop for RecordingScope<'_> {
    fn drop(&mut self) {
        if let Some(recorder) = self.recorder.take() {
            recorder.abandon(self.queue);
        }
    }
}
/// The state is already back in the queue when submission can fail or unwind.
/// Successful submission consumes this guard without an extra state predicate.
struct AbortRecording<'a>(&'a mut Queue);
impl AbortRecording<'_> {
    fn complete(self) {
        std::mem::forget(self);
    }
}
impl Drop for AbortRecording<'_> {
    fn drop(&mut self) {
        let state = self.0.recording.take();
        self.0.recording = RecordingState::abandoned(
            state.buffer_staging,
            state.descriptors,
            state.scope,
            state.render,
        );
    }
}
impl RenderRecorder {
    /// The use of the main command buffer.
    pub(crate) fn command_use(&self) -> &Arc<crate::resources::CommandBufferUse> {
        self.native.commands.command_use()
    }
    /// A temporary recording whose queue retains its unique state on every
    /// construction/recording error or unwind before native submission.
    pub(crate) fn record_and_submit<T>(
        queue: &mut Queue,
        purpose: FencePurpose,
        record: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<(T, RenderSubmission)> {
        let mut scope = RecordingScope {
            queue,
            recorder: None,
        };
        scope.recorder = Some(Self::new(scope.queue, purpose)?);
        let value = record(scope.recorder.as_mut().unwrap())?;
        let submission = scope.recorder.take().unwrap().submit(scope.queue)?;
        Ok((value, submission))
    }
    /// The renderer pipeline's depth or stencil state, or its render targets,
    /// were set: `writes` is whether the current state writes depth/stencil.
    pub(crate) fn pass_depth_stencil(&mut self, writes: bool, targets: bool) {
        self.scope.pass_depth_stencil(writes, targets);
    }
    /// The descriptor updaters, to which the renderer's binding commands
    /// bind references.
    pub(crate) fn descriptors(&mut self) -> &mut DescriptorState {
        &mut self.descriptors
    }
    /// The open render recording in `slot`, begun on `queue` if none is open.
    pub(crate) fn open<'a>(slot: &'a mut Option<Self>, queue: &mut Queue) -> Result<&'a mut Self> {
        if slot.is_none() {
            *slot = Some(Self::new(queue, FencePurpose::Render)?);
        }
        Ok(slot.as_mut().unwrap())
    }
    pub(crate) fn new(queue: &mut Queue, purpose: FencePurpose) -> Result<Self> {
        let native = QueryRecording::new(queue)?;
        Self::prepare_native(queue, &native);
        let state = queue.recording.take();
        Ok(Self::with_native(queue, purpose, state, native))
    }
    /// The open main recording, begun on `queue` if none is open. On the
    /// compute queue it is an ordinary recording: the main queries count
    /// graphics work and stay on the graphics queue.
    pub(crate) fn open_main<'a>(
        slot: &'a mut Option<Self>,
        queries: &mut Option<MainQueries>,
        queue: &mut Queue,
    ) -> Result<&'a mut Self> {
        if queue.active_queue() == crate::GpuQueue::Compute {
            return Self::open(slot, queue);
        }
        if slot.is_none() {
            let native = MainQueries::take(queries)?;
            Self::prepare_native(queue, &native);
            let state = queue.recording.take();
            *slot = Some(Self::with_native(
                queue,
                FencePurpose::Render,
                state,
                native,
            ));
        }
        Ok(slot.as_mut().unwrap())
    }
    /// Returns unsubmitted descriptors/staging and query storage to their owners.
    pub(crate) fn abandon(mut self, queue: &mut Queue) {
        // The abandoned command buffer takes any open rendering queries with it.
        self.scope.queries.discard();
        queue.recording = RecordingState {
            buffer_staging: self.buffer_staging,
            mirrors: self.mirrors,
            descriptors: self.descriptors,
            scope: self.scope,
            render: self.render,
        };
        let returned = AbortRecording(queue);
        returned.0.recording.render.dirty_guest_vertex_buffers();
        returned
            .0
            .recording
            .clear_mirrors(self.native.commands.command_use());
        if let Some(storage) = self.native.plan.take_buffers() {
            returned.0.query_storage.push(storage);
        }
    }
    fn prepare_native(queue: &mut Queue, native: &QueryRecording) {
        let device = queue.device();
        // SAFETY: This same-device lease records main or a typed separate
        // helper; host uploads become visible before its first resource use.
        unsafe {
            device.raw.cmd_pipeline_barrier(
                native.commands.buffers[0],
                vk::PipelineStageFlags::HOST,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::HOST_WRITE)
                    .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)],
                &[],
                &[],
            );
        }
        // Image dependencies survive submission; dynamic commands do not.
        queue.recording.scope.emitted.reset();
        queue.recording.descriptors.signal_command_buffer_change();
    }
    fn with_native(
        queue: &Queue,
        purpose: FencePurpose,
        state: RecordingState,
        native: QueryRecording,
    ) -> Self {
        let device = queue.device().clone();
        let render = state.render;
        let resources = NativeResources::new(device.clone(), native.commands.use_token());
        let mut scope = state.scope;
        scope.barriers.queue = native.commands.command_use().queue();
        Self {
            buffer_staging: state.buffer_staging,
            mirrors: state.mirrors,
            submitted_uploads: Vec::new(),
            resources,
            device,
            native,
            purpose,
            results: RenderResults {
                readbacks: vec![],
                query_storage: None,
            },
            outputs: vec![],
            descriptors: state.descriptors,
            scope,
            render,
            feedback_binding: None,
        }
    }
    pub(crate) fn prepare_counter_storage(&self) -> Result<super::counter::CounterStorage> {
        self.native.plan.prepare_counter_storage()
    }
    pub(crate) fn publish_counter_storage(
        &mut self,
        read: &super::counter::CounterRead,
        storage: super::counter::CounterStorage,
    ) {
        self.native.plan.publish_counter_storage(read, storage);
    }
    pub(crate) fn retain_counter(&mut self, owner: crate::gal::NativeCounterReport) {
        self.native.plan.retain_counter(owner);
    }
    pub(crate) fn submit_main(
        self,
        queue: &mut Queue,
        queries: &mut Option<MainQueries>,
    ) -> Result<RenderSubmission> {
        if queue.active_queue() == crate::GpuQueue::Compute {
            return self.submit(queue);
        }
        let mut submission = self.submit(queue)?;
        *queries = Some(MainQueries::continue_from(
            queue,
            &mut submission.pending.as_mut().unwrap()._queries,
        )?);
        Ok(submission)
    }
    /// Closes CPU/native helper recording without admitting it. The returned
    /// owner lends restored main state to final WSI recording before submission.
    pub(super) fn close(self, queue: &mut Queue) -> ClosedRecording<'_> {
        queue.recording = RecordingState {
            buffer_staging: self.buffer_staging,
            mirrors: self.mirrors,
            scope: self.scope,
            descriptors: self.descriptors,
            render: self.render,
        };
        let returned = AbortRecording(queue);
        let queue = &mut *returned.0;
        queue.recording.render.dirty_guest_vertex_buffers();
        queue
            .recording
            .clear_mirrors(self.native.commands.command_use());
        let command = self.native.commands.buffers[0];
        // SAFETY: The state is back in its unique queue owner; this lease retains
        // active rendering/query dependencies while rendering and its queries end.
        unsafe {
            queue
                .recording
                .scope
                .end(&self.device, command, queue.recording.render.access());
        }
        // Release hooks precede lease release on success, error and unwind.
        drop(self.resources);
        ClosedRecording {
            returned,
            device: self.device,
            native: self.native,
            purpose: self.purpose,
            results: self.results,
            outputs: self.outputs,
            submitted_uploads: self.submitted_uploads,
        }
    }
    pub(crate) fn submit(self, queue: &mut Queue) -> Result<RenderSubmission> {
        self.close(queue).submit()
    }
}

/// One closed native recording, not yet admitted. The queue already owns its
/// unique rendering state; abort returns a clean state before releasing leases.
pub(super) struct ClosedRecording<'a> {
    returned: AbortRecording<'a>,
    device: Arc<Device>,
    native: QueryRecording,
    purpose: FencePurpose,
    results: RenderResults,
    outputs: Vec<readback_output::ReadbackOutput>,
    submitted_uploads: Vec<buffer_upload::SubmittedUpload>,
}
impl ClosedRecording<'_> {
    pub(super) fn queue(&mut self) -> &mut Queue {
        self.returned.0
    }
    pub(super) fn submit(mut self) -> Result<RenderSubmission> {
        let queue = &mut *self.returned.0;
        let command = self.native.commands.buffers[0];
        let prepare = (|| {
            let preload = self
                .native
                .preload
                .take()
                .map(|preload| preload.submit(queue))
                .transpose()?;
            let fence = Arc::new(Fence::pooled(queue, self.purpose)?);
            Ok::<_, Error>((preload, fence))
        })();
        let (preload, fence) = match prepare {
            Ok(prepared) => prepared,
            Err(error) => {
                if let Some(storage) = self.native.plan.take_buffers() {
                    queue.query_storage.push(storage);
                }
                return Err(error);
            }
        };
        let mut pending = Pending::new(
            self.native.plan,
            fence,
            self.native.commands.into_lease(),
            self.results,
            self.outputs,
            self.submitted_uploads,
        );
        pending._preload = preload;
        // SAFETY: Rendering and queries ended at close. Pending owns the main
        // lease/release hooks and every already-admitted preload child.
        unsafe {
            pending._queries.finish(command);
            queue
                .recording
                .scope
                .barriers
                .host_read(&self.device, command);
            self.device.raw.end_command_buffer(command)?;
        }
        pending.submit(queue, command, &mut self.native.queries)?;
        queue.recording.scope.emitted.reset();
        self.returned.complete();
        Ok(RenderSubmission {
            pending: Some(pending),
        })
    }
}

impl RenderCommand {
    /// Whether the command moves bytes between a buffer and a buffer or an image, or clears a
    /// buffer: a transfer that only transfer commands after it can depend on.
    pub(crate) fn is_buffer_transfer(&self) -> bool {
        matches!(
            self,
            Self::UploadImageRegion { .. }
                | Self::CopyImageToBuffer { .. }
                | Self::CopyBufferToImage { .. }
                | Self::CopyBuffer { .. }
                | Self::ClearBuffer { .. }
        )
    }
    fn signal_buffer_writes(&self, access: &mut super::RenderAccess) {
        self.buffer_writes(&mut |buffer, offset, size| buffer.signal_write(access, offset, size));
    }
    fn buffer_writes<'a>(
        &'a self,
        callback: &mut (impl FnMut(&'a Arc<NativeBuffer>, u64, u64) + ?Sized),
    ) {
        match self {
            Self::CopyBuffer { destination, .. }
            | Self::CopyBufferRecords { destination, .. }
            | Self::CopyImageToBuffer { destination, .. } => {
                callback(&destination.buffer, destination.offset, destination.size)
            }
            Self::ClearBuffer { range, .. } => callback(&range.buffer, range.offset, range.size),
            Self::LoadFeedbackPositions { counters, .. } => {
                callback(&counters.buffer, counters.offset, counters.size)
            }
            Self::Dispatch(_)
            | Self::HelperRender { .. }
            | Self::UploadImage { .. }
            | Self::UploadImageRegion { .. }
            | Self::UploadImageFromBuffer { .. }
            | Self::CopyBufferToImage { .. }
            | Self::ClearColor { .. }
            | Self::CopyImage { .. }
            | Self::ResolveDepthStencil { .. }
            | Self::CopyImageRegion { .. }
            | Self::BlitImage { .. }
            | Self::GuestBarrier(_)
            | Self::ComputeBarrier
            | Self::RetainBuffer(_) => {}
        }
    }
}
/// Completion owner for recorded commands and all referenced native resources.
/// Polling readiness never substitutes shader compilation readiness for GPU work.
pub(crate) struct RenderSubmission {
    pending: Option<Pending>,
}
impl RenderSubmission {
    pub(crate) fn publish_counter_storage(
        &mut self,
        read: &super::counter::CounterRead,
        storage: super::counter::CounterStorage,
    ) {
        self.pending
            .as_mut()
            .unwrap()
            ._queries
            .publish_counter_storage(read, storage);
    }
    pub(crate) fn retain_counter(&mut self, owner: crate::gal::NativeCounterReport) {
        self.pending
            .as_mut()
            .unwrap()
            ._queries
            .retain_counter(owner);
    }
    pub(crate) fn fence(&self) -> Option<Arc<Fence>> {
        self.pending.as_ref().map(|pending| pending.fence.clone())
    }
    pub(crate) fn try_complete(&mut self) -> Result<Option<RenderResults>> {
        let Some(pending) = &mut self.pending else {
            return Ok(None);
        };
        if !pending.fence.ready()? {
            return Ok(None);
        }
        let result = pending.results()?;
        self.pending.take();
        Ok(Some(result))
    }
    pub(crate) fn wait(mut self) -> Result<RenderResults> {
        let pending = self
            .pending
            .as_mut()
            .ok_or_else(|| Error::Message("render submission already completed".into()))?;
        pending.fence.wait()?;
        let result = pending.results()?;
        self.pending.take();
        Ok(result)
    }
}
pub(super) fn allocate_staging(
    device: &Arc<Device>,
    allocations: Option<&Arc<super::MemoryAllocationDomain>>,
    size: u64,
    usage: vk::BufferUsageFlags,
) -> Result<Arc<NativeBuffer>> {
    if let Some(allocations) = allocations {
        allocations.allocate_staging(size, usage)
    } else {
        let inner = Buffer::new(device.clone(), size, usage)?;
        Ok(NativeBuffer::destination_owner(inner, usage))
    }
}
struct Pending {
    _queries: super::counter::QueryPlan,
    fence: Arc<Fence>,
    _lease: crate::resources::CommandLease,
    results: Option<RenderResults>,
    outputs: Vec<readback_output::ReadbackOutput>,
    _preload: Option<buffer_upload::SubmittedUpload>,
    _submitted_uploads: Vec<buffer_upload::SubmittedUpload>,
    submitted: bool,
    #[cfg(feature = "fault-injection")]
    _gate: Option<Arc<crate::fault::SubmissionGate>>,
}
impl Pending {
    fn new(
        queries: super::counter::QueryPlan,
        fence: Arc<Fence>,
        lease: crate::resources::CommandLease,
        results: RenderResults,
        outputs: Vec<readback_output::ReadbackOutput>,
        submitted_uploads: Vec<buffer_upload::SubmittedUpload>,
    ) -> Self {
        Self {
            _queries: queries,
            fence,
            _lease: lease,
            results: Some(results),
            outputs,
            _preload: None,
            _submitted_uploads: submitted_uploads,
            submitted: false,
            #[cfg(feature = "fault-injection")]
            _gate: None,
        }
    }
    fn submit(
        &mut self,
        queue: &mut Queue,
        command: vk::CommandBuffer,
        queries: &mut super::counter::BatchQueries,
    ) -> Result<()> {
        self._lease.wait_at_submission()?;
        #[cfg(feature = "fault-injection")]
        {
            crate::fault::render_submit_checkpoint()?;
            // SAFETY: Callers end this command buffer's rendering and queries;
            // Pending retains its lease, query pages and dependencies to fence.
            self._gate =
                unsafe { crate::fault::submit_render(queue, command, self.fence.clone())? };
        }
        #[cfg(not(feature = "fault-injection"))]
        queue.submit_buffer(command, self.fence.clone(), self._lease.other_queue_value())?;
        self._lease.submitted(self.fence.clone());
        queries.submitted();
        self.submitted = true;
        Ok(())
    }

    fn results(&mut self) -> Result<RenderResults> {
        let results = self.results.as_mut().unwrap();
        // A failed read leaves native storage and all output vectors intact.
        for (output, bytes) in self.outputs.iter().zip(&mut results.readbacks) {
            output.read_into(bytes)?;
        }
        results.query_storage = self._queries.take_buffers();
        Ok(self.results.take().unwrap())
    }
}
impl Drop for Pending {
    fn drop(&mut self) {
        if self.submitted {
            complete_before_drop(|| {
                if self.fence.failed_before_submit() {
                    Ok(())
                } else {
                    self.fence.wait()
                }
            });
        }
    }
}
