//! Incoherent shader barriers and storage-level image access state.
//! Buffer bindings do not participate in a resource graph. Transfers establish
//! their own dependencies, including cross-handle sparse aliases.
use super::render_access::RenderAccess;
use super::{ImageView, NativeImage, RenderCommand, ShaderProgram};
use crate::{
    Device, GpuQueue,
    channel_queues::{BarrierScope, BarrierSide},
};
use ash::vk;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum GuestBarrier {
    Texture,
    All,
    CommandBuffer,
}

/// A sampled or storage image queued for a write-to-read barrier after
/// its binding is set.
pub(super) struct BoundImage {
    pub image: Arc<NativeImage>,
    pub stages: vk::PipelineStageFlags,
}

#[derive(Default)]
pub(super) struct ImageState {
    read_stages: vk::PipelineStageFlags,
    read_access: vk::AccessFlags,
    write_stages: vk::PipelineStageFlags,
    write_access: vk::AccessFlags,
}
impl ImageState {
    fn access(
        &mut self,
        stages: vk::PipelineStageFlags,
        access: vk::AccessFlags,
        write: bool,
    ) -> Dependency {
        let mut dependency = Dependency::default();
        dependency.add(
            self.write_stages
                | if write {
                    self.read_stages
                } else {
                    vk::PipelineStageFlags::empty()
                },
            self.write_access
                | if write {
                    self.read_access
                } else {
                    vk::AccessFlags::empty()
                },
            stages,
            access,
        );
        self.write_access = vk::AccessFlags::empty();
        self.write_stages = vk::PipelineStageFlags::empty();
        if write {
            self.read_access = vk::AccessFlags::empty();
            self.read_stages = vk::PipelineStageFlags::empty();
            self.write_access = access;
            self.write_stages = stages;
        } else {
            self.read_access |= access;
            self.read_stages |= stages;
        }
        dependency
    }
}
#[derive(Default, Clone, Copy)]
struct Dependency {
    source_stages: vk::PipelineStageFlags,
    source_access: vk::AccessFlags,
    dest_stages: vk::PipelineStageFlags,
    dest_access: vk::AccessFlags,
}
impl Dependency {
    fn add(
        &mut self,
        source_stages: vk::PipelineStageFlags,
        source_access: vk::AccessFlags,
        dest_stages: vk::PipelineStageFlags,
        dest_access: vk::AccessFlags,
    ) {
        if source_access.is_empty() || source_stages.is_empty() {
            return;
        }
        self.source_stages |= source_stages;
        self.source_access |= source_access;
        self.dest_stages |= dest_stages;
        self.dest_access |= dest_access;
    }
    pub fn merge(&mut self, other: Self) {
        self.source_stages |= other.source_stages;
        self.source_access |= other.source_access;
        self.dest_stages |= other.dest_stages;
        self.dest_access |= other.dest_access;
    }
    pub fn needed(&self) -> bool {
        !self.source_access.is_empty()
    }
    pub unsafe fn emit(self, device: &Device, command: vk::CommandBuffer) {
        if self.needed() {
            unsafe {
                device.raw.cmd_pipeline_barrier(
                    command,
                    self.source_stages,
                    self.dest_stages,
                    vk::DependencyFlags::empty(),
                    &[vk::MemoryBarrier::default()
                        .src_access_mask(self.source_access)
                        .dst_access_mask(self.dest_access)],
                    &[],
                    &[],
                );
            }
        }
    }
}
struct ImageBarrier {
    source: vk::PipelineStageFlags,
    destination: vk::PipelineStageFlags,
    native: vk::ImageMemoryBarrier<'static>,
}

/// The stage and access masks of a barrier on a command buffer of `queue`.
fn queue_scopes(
    queue: GpuQueue,
    source_stages: vk::PipelineStageFlags,
    source_access: vk::AccessFlags,
    dest_stages: vk::PipelineStageFlags,
    dest_access: vk::AccessFlags,
) -> (BarrierScope, BarrierScope) {
    let scope = |stages, access, side| queue.barrier_scope(BarrierScope { stages, access }, side);
    (
        scope(source_stages, source_access, BarrierSide::Source),
        scope(dest_stages, dest_access, BarrierSide::Destination),
    )
}

/// Helper writes set aside while a dispatch of a group records
/// (`BarrierState::take_helper_writes`).
pub(super) struct HelperWrites {
    stages: vk::PipelineStageFlags,
    access: vk::AccessFlags,
}

#[derive(Default)]
pub(super) struct BarrierState {
    /// The queue of the command buffer the barriers are recorded on. State
    /// left by the other queue's recordings can name stages this queue's
    /// family lacks; the queue timelines order that work instead.
    pub(super) queue: GpuQueue,
    buffer_writes: vk::PipelineStageFlags,
    image_writes: vk::PipelineStageFlags,
    /// Whether a render pass wrote attachments since the last guest barrier: persistent arrays
    /// read them through the barrier the guest orders.
    attachment_writes: bool,
    helper_writes: vk::PipelineStageFlags,
    helper_access: vk::AccessFlags,
    queued: Option<GuestBarrier>,
    feedback: bool,
    memory: Dependency,
    image_barriers: Vec<ImageBarrier>,
    queued_count: usize,
}
impl BarrierState {
    fn queue_memory(&mut self, dependency: Dependency) {
        if dependency.needed() {
            if !self.memory.needed() {
                self.queued_count += 1;
            }
            self.memory.merge(dependency);
        }
    }
    fn queue_image(&mut self, image: &NativeImage, dependency: Dependency) {
        if !dependency.needed() {
            return;
        }
        self.image_barriers.push(ImageBarrier {
            source: dependency.source_stages,
            destination: dependency.dest_stages,
            native: vk::ImageMemoryBarrier::default()
                .src_access_mask(dependency.source_access)
                .dst_access_mask(dependency.dest_access)
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image.handle)
                .subresource_range(image.storage_barrier_range()),
        });
        self.queued_count += 1;
    }
    pub(super) fn needed(&self) -> bool {
        self.queued_count != 0
    }
    pub(super) fn abandon_queue(&mut self) {
        self.memory = Dependency::default();
        self.image_barriers.clear();
        self.queued_count = 0;
    }
    /// The caller closes dynamic rendering before emitting a queued dependency.
    /// Barriers are grouped by stage pair, with up to sixteen images per call.
    /// Retained capacity survives the next recording.
    pub(super) unsafe fn emit(&mut self, device: &Device, command: vk::CommandBuffer) {
        while self.queued_count != 0 {
            // A queued dependency is the memory one or an image's.
            let (source, destination) = if self.memory.needed() {
                (self.memory.source_stages, self.memory.dest_stages)
            } else {
                let first = &self.image_barriers[0];
                (first.source, first.destination)
            };
            let mut memory = smallvec::SmallVec::<[vk::MemoryBarrier<'static>; 1]>::new();
            if self.memory.needed()
                && self.memory.source_stages == source
                && self.memory.dest_stages == destination
            {
                let dependency = std::mem::take(&mut self.memory);
                self.queued_count -= 1;
                let (from, to) = queue_scopes(
                    self.queue,
                    source,
                    dependency.source_access,
                    destination,
                    dependency.dest_access,
                );
                memory.push(
                    vk::MemoryBarrier::default()
                        .src_access_mask(from.access)
                        .dst_access_mask(to.access),
                );
            }
            let mut images = smallvec::SmallVec::<[vk::ImageMemoryBarrier<'static>; 16]>::new();
            // Remove contiguous matching runs and stop scanning at the native
            // batch bound; the next batch handles the tail.
            let mut first_match = None;
            let mut index = 0;
            let mut end = self.image_barriers.len();
            while index < self.image_barriers.len() {
                let barrier = &self.image_barriers[index];
                if barrier.source == source && barrier.destination == destination {
                    let (from, to) = queue_scopes(
                        self.queue,
                        source,
                        barrier.native.src_access_mask,
                        destination,
                        barrier.native.dst_access_mask,
                    );
                    images.push(
                        barrier
                            .native
                            .src_access_mask(from.access)
                            .dst_access_mask(to.access),
                    );
                    self.queued_count -= 1;
                    first_match.get_or_insert(index);
                    if images.len() == 16 {
                        end = index + 1;
                        break;
                    }
                } else if let Some(first) = first_match.take() {
                    self.image_barriers.drain(first..index);
                    index = first;
                    end = self.image_barriers.len();
                }
                index += 1;
            }
            if let Some(first) = first_match {
                self.image_barriers.drain(first..end);
            }
            let (from, to) = queue_scopes(
                self.queue,
                source,
                vk::AccessFlags::empty(),
                destination,
                vk::AccessFlags::empty(),
            );
            // SAFETY: The recording owner retains each storage before queuing;
            // barriers use its complete native aspects/mips/layers in GENERAL.
            unsafe {
                device.raw.cmd_pipeline_barrier(
                    command,
                    from.stages,
                    to.stages,
                    vk::DependencyFlags::empty(),
                    memory.as_slice(),
                    &[],
                    &images,
                );
            }
        }
    }
    fn queue_pending(&mut self) {
        let dependency = self.prepare_program(
            vk::PipelineStageFlags::empty(),
            vk::PipelineStageFlags::empty(),
            false,
            false,
            false,
        );
        self.queue_memory(dependency);
    }
    /// Takes the helper writes not yet ordered before later commands. A
    /// dispatch of a group (`barrier_group_len`) records without them: they
    /// are the group's earlier dispatches, whose bytes it does not touch.
    /// Whatever else the dispatch records while they are set aside also
    /// touches only its own bindings: a group's dispatches bind only
    /// buffers, and preparing their descriptors uploads pending data into
    /// the bound ranges or copies ranges it reads into mirrors, each
    /// transfer with barriers of its own (`UploadContext::resolve`).
    /// [`Self::restore_helper_writes`] returns them after it records.
    pub(super) fn take_helper_writes(&mut self) -> HelperWrites {
        HelperWrites {
            stages: std::mem::take(&mut self.helper_writes),
            access: std::mem::take(&mut self.helper_access),
        }
    }
    pub(super) fn restore_helper_writes(&mut self, writes: HelperWrites) {
        self.helper_writes |= writes.stages;
        self.helper_access |= writes.access;
    }
    pub fn queue_guest(&mut self, kind: GuestBarrier) {
        self.queued = Some(self.queued.map_or(kind, |old| old.max(kind)));
    }
    /// Includes the current program before resolving a queued incoherent
    /// barrier and retains its stages afterward.
    pub(super) fn program(
        &mut self,
        program: &ShaderProgram,
        feedback: bool,
        transform_feedback: bool,
    ) {
        let dependency = self.prepare_program(
            program.buffer_write_stages,
            program.image_write_stages,
            !program.guest_barriers,
            feedback,
            transform_feedback,
        );
        self.queue_memory(dependency);
    }
    fn prepare_program(
        &mut self,
        buffer_stages: vk::PipelineStageFlags,
        image_stages: vk::PipelineStageFlags,
        helper_program: bool,
        feedback: bool,
        transform_feedback: bool,
    ) -> Dependency {
        let mut dependency = Dependency::default();
        let helper = std::mem::take(&mut self.helper_writes);
        dependency.add(
            helper,
            std::mem::take(&mut self.helper_access),
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
        );
        let extra = if transform_feedback {
            vk::PipelineStageFlags::TRANSFORM_FEEDBACK_EXT
        } else {
            vk::PipelineStageFlags::empty()
        };
        self.buffer_writes |= buffer_stages | extra;
        self.image_writes |= image_stages;
        self.feedback |= feedback;
        if let Some(kind) = self.queued {
            let buffers = kind != GuestBarrier::Texture && !self.buffer_writes.is_empty();
            if !self.image_writes.is_empty() || buffers || self.attachment_writes {
                if std::mem::take(&mut self.attachment_writes) {
                    dependency.add(
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                            | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        vk::AccessFlags::SHADER_READ,
                    );
                }
                let mut access = vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE;
                if buffers {
                    access |= vk::AccessFlags::INDEX_READ
                        | vk::AccessFlags::VERTEX_ATTRIBUTE_READ
                        | vk::AccessFlags::UNIFORM_READ;
                    if transform_feedback
                        || self
                            .buffer_writes
                            .contains(vk::PipelineStageFlags::TRANSFORM_FEEDBACK_EXT)
                    {
                        access |= vk::AccessFlags::TRANSFORM_FEEDBACK_WRITE_EXT;
                    }
                }
                if kind == GuestBarrier::CommandBuffer {
                    access |= vk::AccessFlags::INDIRECT_COMMAND_READ;
                }
                dependency.add(
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    access,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    access,
                );
                self.image_writes = image_stages;
                if kind != GuestBarrier::Texture {
                    self.buffer_writes = buffer_stages | extra;
                }
                self.queued = None;
                self.feedback = false;
            } else if self.feedback {
                dependency.add(
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::AccessFlags::SHADER_WRITE,
                    vk::PipelineStageFlags::ALL_GRAPHICS,
                    vk::AccessFlags::SHADER_READ,
                );
                self.feedback = false;
            }
        }
        if helper_program {
            self.helper_writes |= buffer_stages | image_stages | extra;
            if !(buffer_stages | image_stages).is_empty() {
                self.helper_access |= vk::AccessFlags::SHADER_WRITE;
            }
            if !extra.is_empty() {
                self.helper_access |= vk::AccessFlags::TRANSFORM_FEEDBACK_WRITE_EXT;
            }
        }
        dependency
    }
    /// Queues pending write-to-read dependencies for images prepared by
    /// binding events.
    pub(super) fn bindings(&mut self, bindings: &[BoundImage], access: &mut RenderAccess) {
        for binding in bindings {
            let state = binding.image.history.rw(access);
            state.read_stages |= binding.stages;
            state.read_access |= vk::AccessFlags::SHADER_READ;
            let mut dependency = Dependency::default();
            dependency.add(
                state.write_stages,
                state.write_access,
                binding.stages,
                vk::AccessFlags::SHADER_READ,
            );
            state.write_access = vk::AccessFlags::empty();
            self.queue_image(&binding.image, dependency);
        }
    }
    fn image_access(
        &mut self,
        view: &ImageView,
        stages: vk::PipelineStageFlags,
        access: vk::AccessFlags,
        write: bool,
        owner: &mut RenderAccess,
    ) {
        let dependency = view.image.history.rw(owner).access(stages, access, write);
        self.queue_image(&view.image, dependency);
    }
    /// # Safety
    /// The caller records outside rendering on this image's device and retains
    /// the view through native completion, after its producer is ordered.
    pub(super) unsafe fn record_composition_read(
        device: &Device,
        command: vk::CommandBuffer,
        view: &ImageView,
        owner: &mut RenderAccess,
    ) {
        let dependency = view.image.history.rw(owner).access(
            vk::PipelineStageFlags::FRAGMENT_SHADER,
            vk::AccessFlags::SHADER_READ,
            false,
        );
        if dependency.needed() {
            // SAFETY: The retained initialized image and same-device recording
            // are supplied by the caller; masks come from its storage history.
            unsafe {
                device.raw.cmd_pipeline_barrier(
                    command,
                    dependency.source_stages,
                    dependency.dest_stages,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[vk::ImageMemoryBarrier::default()
                        .src_access_mask(dependency.source_access)
                        .dst_access_mask(dependency.dest_access)
                        .old_layout(vk::ImageLayout::GENERAL)
                        .new_layout(vk::ImageLayout::GENERAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(view.image.handle)
                        .subresource_range(view.image.storage_barrier_range())],
                );
            }
        }
    }
    pub(super) fn load_attachments(
        &mut self,
        pass: &super::draw::RenderPassRef<'_>,
        owner: &mut RenderAccess,
    ) {
        self.attachment_writes |= !pass.colors.is_empty() || pass.depth_stencil.is_some();
        for color in pass.colors {
            self.image_access(
                &color.view,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags::COLOR_ATTACHMENT_READ | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                true,
                owner,
            );
            color.view.image.history.rw(owner).write_access =
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE;
        }
        if let Some(depth) = &pass.depth_stencil {
            self.image_access(
                depth.view,
                vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                true,
                owner,
            );
            let state = depth.view.image.history.rw(owner);
            state.write_stages = vk::PipelineStageFlags::LATE_FRAGMENT_TESTS;
            state.write_access = vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE;
        }
    }
    pub(super) fn store_attachments(
        &mut self,
        pass: &super::draw::RenderPassRef<'_>,
        owner: &mut RenderAccess,
    ) {
        for color in pass.colors {
            self.store_image(
                &color.view,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                owner,
            );
        }
        if let Some(depth) = &pass.depth_stencil {
            self.store_image(
                depth.view,
                vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                owner,
            );
        }
    }
    fn store_image(
        &mut self,
        view: &ImageView,
        stages: vk::PipelineStageFlags,
        access: vk::AccessFlags,
        owner: &mut RenderAccess,
    ) {
        let state = view.image.history.rw(owner);
        state.write_stages = stages;
        state.write_access = access;
    }
    /// Records the dependencies `group` needs before it: a transfer group
    /// (`barrier_group_len`), whose images share one barrier command and
    /// whose buffers another, or one command of another kind. A dispatch
    /// records its own dependencies, so a dispatch group records nothing
    /// here.
    ///
    /// # Safety
    /// The caller records this same-device command buffer outside rendering
    /// and retains every image view and validated buffer range of `group`
    /// through native completion or unsubmitted abort.
    pub unsafe fn before_transfer(
        &mut self,
        device: &Device,
        command: vk::CommandBuffer,
        group: &[RenderCommand],
    ) {
        let mut ranges = TransferRanges::new();
        let mut images = ImageTransferBarriers::default();
        for capture in group {
            for_transfer_images(capture, |view, write| {
                let range = view_transfer_range(view);
                images.add(
                    self.queue,
                    &view.image,
                    range,
                    write,
                    TransferBarrier::Before,
                );
            });
            let Some(buffers) = transfer_buffers(capture) else {
                // SAFETY: The caller retains the view, whose transfer range
                // is in GENERAL, and records outside rendering.
                unsafe { images.emit(device, command) };
                return;
            };
            ranges.extend(buffers.into_iter().flatten());
        }
        // SAFETY: The caller retains the views, whose transfer ranges are in
        // GENERAL, and the validated ranges, and records outside rendering.
        unsafe {
            images.emit(device, command);
            buffer_transfers(device, command, &ranges, TransferBarrier::Before);
        }
        self.queue_pending();
        // SAFETY: The caller records outside rendering on this device.
        unsafe {
            self.emit(device, command);
        }
    }
    /// Records the dependencies that make the writes of `group` visible to
    /// the commands after it and order its reads before their writes.
    ///
    /// # Safety
    /// As `before_transfer`, immediately after the transfers of `group`.
    pub unsafe fn after_transfer(
        &mut self,
        device: &Device,
        command: vk::CommandBuffer,
        group: &[RenderCommand],
    ) {
        let mut ranges = TransferRanges::new();
        let mut images = ImageTransferBarriers::default();
        for capture in group {
            for_transfer_images(capture, |view, write| {
                let range = view_transfer_range(view);
                images.add(
                    self.queue,
                    &view.image,
                    range,
                    write,
                    TransferBarrier::After,
                );
            });
            ranges.extend(transfer_buffers(capture).into_iter().flatten().flatten());
        }
        // SAFETY: The caller retains these validated image views and ranges in
        // the recording lease. The views' transfer ranges are in GENERAL, and
        // this command buffer is recording outside rendering immediately after
        // the transfers.
        unsafe {
            images.emit(device, command);
            buffer_transfers(device, command, &ranges, TransferBarrier::After);
        }
    }
    pub unsafe fn readback(&mut self, device: &Device, command: vk::CommandBuffer) {
        unsafe {
            release(
                device,
                command,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::AccessFlags::MEMORY_WRITE,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_READ,
            );
        }
    }
    pub unsafe fn host_read(&mut self, device: &Device, command: vk::CommandBuffer) {
        unsafe {
            self.queue_pending();
            self.emit(device, command);
            release(
                device,
                command,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::AccessFlags::MEMORY_WRITE,
                vk::PipelineStageFlags::HOST,
                vk::AccessFlags::HOST_READ,
            );
        }
    }
    pub unsafe fn compute(&mut self, device: &Device, command: vk::CommandBuffer) {
        unsafe {
            release(
                device,
                command,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
            );
        }
        self.helper_writes &= !vk::PipelineStageFlags::COMPUTE_SHADER;
        if (self.helper_writes & !vk::PipelineStageFlags::TRANSFORM_FEEDBACK_EXT).is_empty() {
            self.helper_access &= !vk::AccessFlags::SHADER_WRITE;
        }
    }
}
fn for_transfer_images(capture: &RenderCommand, mut visit: impl FnMut(&ImageView, bool)) {
    match capture {
        RenderCommand::CopyBufferToImage { destination, .. } => visit(destination, true),
        RenderCommand::ClearColor { view, .. } => visit(view, true),
        _ => {}
    }
}
/// The buffer ranges of the transfers that record between one pair of
/// barriers, each with the access its transfer makes.
type TransferRanges<'a> =
    smallvec::SmallVec<[(&'a super::BufferRange, vk::AccessFlags); 2 * MAX_GROUP_COMMANDS]>;

/// The buffer ranges a transfer reads and writes; `None` for a command that
/// records no transfer barriers.
fn transfer_buffers(
    capture: &RenderCommand,
) -> Option<[Option<(&super::BufferRange, vk::AccessFlags)>; 2]> {
    let read = |range| Some((range, vk::AccessFlags::TRANSFER_READ));
    let write = |range| Some((range, vk::AccessFlags::TRANSFER_WRITE));
    Some(match capture {
        RenderCommand::CopyImage { .. }
        | RenderCommand::CopyImageRegion { .. }
        | RenderCommand::BlitImage { .. }
        | RenderCommand::ClearColor { .. } => [None, None],
        RenderCommand::CopyImageToBuffer { destination, .. } => [write(destination), None],
        RenderCommand::CopyBufferToImage { source, .. } => [read(source), None],
        RenderCommand::CopyBuffer {
            source,
            destination,
        }
        | RenderCommand::CopyBufferRecords {
            source,
            destination,
            ..
        } => [read(source), write(destination)],
        RenderCommand::ClearBuffer { range, .. } => [write(range), None],
        _ => return None,
    })
}

/// The side of a transfer its dependency stands on.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum TransferBarrier {
    /// From every earlier access to the transfer.
    Before,
    /// From the transfer to every later access.
    After,
}

/// The most guest buffer copies the render thread queues before it records
/// them as one run.
pub(crate) const MAX_SHARED_COPIES: usize = 16;

/// The most commands that record as one group (`barrier_group_len`); the
/// barriers of a group hold their buffer ranges and images without
/// allocating.
pub(super) const MAX_GROUP_COMMANDS: usize = 64;

/// The commands that may record as a group with the commands beside them.
#[derive(Clone, Copy, PartialEq, Eq)]
enum GroupKind {
    /// Buffer copies, buffer clears and copies from a buffer into an image,
    /// between one pair of barriers.
    Transfer,
    /// Dispatches of helper programs that bind only buffers, which the
    /// group's earlier dispatches do not order (`record_commands`).
    Dispatch,
}

fn group_kind(command: &RenderCommand) -> Option<GroupKind> {
    match command {
        RenderCommand::CopyBuffer { .. }
        | RenderCommand::ClearBuffer { .. }
        | RenderCommand::CopyBufferToImage { .. } => Some(GroupKind::Transfer),
        RenderCommand::Dispatch(dispatch)
            if !dispatch.program.guest_barriers
                && dispatch.program.image_write_stages.is_empty()
                && matches!(dispatch.command, super::DispatchCommand::Direct { .. })
                && dispatch.descriptors.iter().all(|(_, _, elements)| {
                    elements
                        .iter()
                        .all(|element| matches!(element, super::DescriptorElement::Buffer(_)))
                }) =>
        {
            Some(GroupKind::Dispatch)
        }
        _ => None,
    }
}

/// Calls `visit` with each buffer range a command of a group reads or
/// writes, and whether it writes the range. A dispatch writes the ranges of
/// the bindings its program may write.
fn visit_group_buffers<'a>(
    command: &'a RenderCommand,
    visit: &mut impl FnMut(&'a super::BufferRange, bool),
) {
    match command {
        RenderCommand::CopyBuffer {
            source,
            destination,
        } => {
            visit(source, false);
            visit(destination, true);
        }
        RenderCommand::ClearBuffer { range, .. } => visit(range, true),
        RenderCommand::CopyBufferToImage { source, .. } => visit(source, false),
        RenderCommand::Dispatch(dispatch) => {
            for (set, binding, elements) in dispatch.descriptors.iter() {
                let write = dispatch.program.buffer_writable(set, binding);
                for element in elements {
                    if let super::DescriptorElement::Buffer(range) = element {
                        visit(range, write);
                    }
                }
            }
        }
        _ => {}
    }
}

/// Whether two commands of one group kind may run in either order: neither
/// writes bytes the other reads or writes, and they write no image
/// subresource in common.
fn independent(a: &RenderCommand, b: &RenderCommand) -> bool {
    let mut shared = false;
    visit_group_buffers(a, &mut |a, a_writes| {
        visit_group_buffers(b, &mut |b, b_writes| {
            shared |= (a_writes || b_writes)
                && a.buffer
                    .overlaps_ranges(a.offset, a.size, &b.buffer, b.offset, b.size);
        });
    });
    fn destination(command: &RenderCommand) -> Option<&ImageView> {
        match command {
            RenderCommand::CopyBufferToImage { destination, .. } => Some(destination),
            _ => None,
        }
    }
    let images = destination(a)
        .zip(destination(b))
        .is_some_and(|(a, b)| transfer_ranges_overlap(a, b));
    !shared && !images
}

/// Whether the transfer ranges of two views share a subresource of one
/// memory: an image and its format aliases bind the same memory.
pub(crate) fn transfer_ranges_overlap(a: &ImageView, b: &ImageView) -> bool {
    let spans = |range: vk::ImageSubresourceRange| {
        (
            range.base_mip_level..range.base_mip_level.saturating_add(range.level_count),
            range.base_array_layer..range.base_array_layer.saturating_add(range.layer_count),
        )
    };
    let intersect =
        |a: &std::ops::Range<u32>, b: &std::ops::Range<u32>| a.start < b.end && b.start < a.end;
    let (a_mips, a_layers) = spans(view_transfer_range(a));
    let (b_mips, b_layers) = spans(view_transfer_range(b));
    a.image.shares_memory(&b.image)
        && intersect(&a_mips, &b_mips)
        && intersect(&a_layers, &b_layers)
}

/// How many of the leading `commands` record as one group: commands of one
/// [`GroupKind`] of which none writes bytes or an image subresource that
/// another reads or writes, or one command of any other kind. Zero only for
/// no commands.
///
/// Such commands need no order among themselves: each reads bytes no other
/// writes and writes bytes no other touches, so every order gives the same
/// bytes. For copies the rule is stricter than Vulkan's for the regions of
/// one `vkCmdCopyBuffer`, which forbids a source region that overlaps a
/// destination region and nothing else: the copies of a group are separate
/// commands that may run in any order, so two that wrote one byte could
/// leave either's value. The barriers before a transfer group order all of
/// its commands after the commands before it, and the barriers after it
/// order the commands that follow after all of them; a dispatch group waits
/// for earlier work once, before its first dispatch. Ranges compare by the
/// memory behind them, so two sparse buffers over the same allocation count
/// as the same bytes.
pub(super) fn barrier_group_len(commands: &[RenderCommand]) -> usize {
    let Some(kind) = commands.first().and_then(group_kind) else {
        return commands.len().min(1);
    };
    let mut group = 1;
    for command in commands.iter().take(MAX_GROUP_COMMANDS).skip(1) {
        let joins = group_kind(command) == Some(kind)
            && commands[..group]
                .iter()
                .all(|member| independent(member, command));
        if !joins {
            break;
        }
        group += 1;
    }
    group
}
fn view_transfer_range(view: &ImageView) -> vk::ImageSubresourceRange {
    let mut range = view.range;
    if view.image.info.kind == vk::ImageType::TYPE_3D {
        range.base_array_layer = 0;
        range.layer_count = 1;
    }
    range
}
/// Reuse bounds already validated by the transfer planner without repeating
/// planning or allocating another region list. The native barrier covers the operation's mip/layer
/// envelope, including its selected aspects.
pub(super) fn transfer_range(
    regions: impl IntoIterator<Item = vk::ImageSubresourceLayers>,
) -> Option<vk::ImageSubresourceRange> {
    let mut result: Option<vk::ImageSubresourceRange> = None;
    for region in regions {
        if let Some(range) = &mut result {
            let last_mip = (range.base_mip_level + range.level_count).max(region.mip_level + 1);
            let last_layer = (range.base_array_layer + range.layer_count)
                .max(region.base_array_layer + region.layer_count);
            range.base_mip_level = range.base_mip_level.min(region.mip_level);
            range.base_array_layer = range.base_array_layer.min(region.base_array_layer);
            range.level_count = last_mip - range.base_mip_level;
            range.layer_count = last_layer - range.base_array_layer;
            range.aspect_mask |= region.aspect_mask;
        } else {
            result = Some(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(region.aspect_mask)
                    .base_mip_level(region.mip_level)
                    .level_count(1)
                    .base_array_layer(region.base_array_layer)
                    .layer_count(region.layer_count),
            );
        }
    }
    result
}
pub(super) unsafe fn image_transfer(
    device: &Device,
    command: vk::CommandBuffer,
    queue: GpuQueue,
    view: &ImageView,
    range: vk::ImageSubresourceRange,
    write: bool,
    barrier: TransferBarrier,
) {
    // SAFETY: The caller supplies the retained storage and its validated range.
    unsafe { image_storage_transfer(device, command, queue, &view.image, range, write, barrier) }
}
/// # Safety
/// The caller records this same-device command buffer of `queue` outside
/// rendering and retains `image`, whose validated `range` is in GENERAL.
pub(super) unsafe fn image_storage_transfer(
    device: &Device,
    command: vk::CommandBuffer,
    queue: GpuQueue,
    image: &super::NativeImage,
    range: vk::ImageSubresourceRange,
    write: bool,
    barrier: TransferBarrier,
) {
    let mut barriers = ImageTransferBarriers::default();
    barriers.add(queue, image, range, write, barrier);
    // SAFETY: The caller's contract above.
    unsafe { barriers.emit(device, command) }
}
/// The image dependencies of a group of transfers on one side, recorded as
/// one barrier command: the stages of every image's dependency together,
/// which orders each image at least as its own dependency would.
#[derive(Default)]
struct ImageTransferBarriers {
    source: vk::PipelineStageFlags,
    destination: vk::PipelineStageFlags,
    images: smallvec::SmallVec<[vk::ImageMemoryBarrier<'static>; MAX_GROUP_COMMANDS]>,
}
impl ImageTransferBarriers {
    /// Adds the dependency of a transfer that reads or writes `range` of
    /// `image` on the side `barrier` names.
    fn add(
        &mut self,
        queue: GpuQueue,
        image: &super::NativeImage,
        range: vk::ImageSubresourceRange,
        write: bool,
        barrier: TransferBarrier,
    ) {
        let mut range = range;
        // separateDepthStencilLayouts is not enabled. Vulkan requires both aspects
        // in barriers for combined depth/stencil storage, even GENERAL -> GENERAL
        // (VUID-VkImageMemoryBarrier-image-03320). Copy regions remain aspect-local.
        let depth_stencil = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
        if image.info.aspect() == depth_stencil {
            range.aspect_mask = depth_stencil;
        }
        if image.info.kind == vk::ImageType::TYPE_3D {
            // Without maintenance9 a 3D mip is one barrier subresource, including
            // all depth slices. Use its forward-compatible Vulkan representation.
            range.base_array_layer = 0;
            range.layer_count = vk::REMAINING_ARRAY_LAYERS;
        }
        // Transfer preparation and release are separate from guest incoherent
        // shader ordering; ranges come from the operation.
        let normal = vk::AccessFlags::SHADER_READ
            | vk::AccessFlags::SHADER_WRITE
            | vk::AccessFlags::COLOR_ATTACHMENT_READ
            | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
            | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
            | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
            | vk::AccessFlags::TRANSFER_READ
            | vk::AccessFlags::TRANSFER_WRITE;
        let access = if write {
            vk::AccessFlags::TRANSFER_WRITE
        } else {
            vk::AccessFlags::TRANSFER_READ
        };
        let (source, source_access, destination, destination_access) =
            if barrier == TransferBarrier::Before {
                (
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    normal,
                    vk::PipelineStageFlags::TRANSFER,
                    access,
                )
            } else {
                (
                    vk::PipelineStageFlags::TRANSFER,
                    access,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    normal,
                )
            };
        let (source, destination) = queue_scopes(
            queue,
            source,
            source_access,
            destination,
            destination_access,
        );
        self.source |= source.stages;
        self.destination |= destination.stages;
        self.images.push(
            vk::ImageMemoryBarrier::default()
                .src_access_mask(source.access)
                .dst_access_mask(destination.access)
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image.handle)
                .subresource_range(range),
        );
    }
    /// # Safety
    /// The caller records this same-device command buffer outside rendering
    /// and retains every added image, whose added range is in GENERAL.
    unsafe fn emit(&self, device: &Device, command: vk::CommandBuffer) {
        if self.images.is_empty() {
            return;
        }
        // SAFETY: The caller's contract above.
        unsafe {
            device.raw.cmd_pipeline_barrier(
                command,
                self.source,
                self.destination,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &self.images,
            );
        }
    }
}
unsafe fn release(
    device: &Device,
    command: vk::CommandBuffer,
    source: vk::PipelineStageFlags,
    source_access: vk::AccessFlags,
    dest: vk::PipelineStageFlags,
    dest_access: vk::AccessFlags,
) {
    let mut dependency = Dependency::default();
    dependency.add(source, source_access, dest, dest_access);
    unsafe {
        dependency.emit(device, command);
    }
}
/// # Safety
/// The caller records this same-device command buffer through its lease,
/// records outside rendering, and retains the validated nonempty buffer range
/// through native completion or unsubmitted abort. Usage and actual access match
/// `write`. The dependency covers that range or its aliasing allocation.
pub(super) unsafe fn buffer_transfer(
    device: &Device,
    command: vk::CommandBuffer,
    range: &super::BufferRange,
    write: bool,
    barrier: TransferBarrier,
) {
    let access = if write {
        vk::AccessFlags::TRANSFER_WRITE
    } else {
        vk::AccessFlags::TRANSFER_READ
    };
    // SAFETY: the caller's contract above.
    unsafe { buffer_transfers(device, command, &[(range, access)], barrier) }
}
/// One dependency between the commands around a group of transfers and the
/// transfer access each of `ranges` names, on the side `barrier` names.
///
/// # Safety
/// As `buffer_transfer`, for every range.
unsafe fn buffer_transfers(
    device: &Device,
    command: vk::CommandBuffer,
    ranges: &[(&super::BufferRange, vk::AccessFlags)],
    barrier: TransferBarrier,
) {
    if ranges.is_empty() {
        return;
    }
    let all = vk::PipelineStageFlags::ALL_COMMANDS;
    let transfer = vk::PipelineStageFlags::TRANSFER;
    let normal = vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE;
    let (source, dest) = if barrier == TransferBarrier::Before {
        (all, transfer)
    } else {
        (transfer, all)
    };
    let sides = |access| {
        if barrier == TransferBarrier::Before {
            (normal, access)
        } else {
            (access, normal)
        }
    };
    // Sparse aliases and guest memory imports bind the same memory to
    // distinct buffers and need a cross-handle transfer dependency.
    let can_alias = |range: &super::BufferRange| {
        range.buffer.sparse.is_some()
            || range.buffer.inner.is_imported()
            || device.capabilities().sparse_buffer
                && (!range.buffer.inner.is_pooled()
                    || (range.buffer.inner.allocation_size >= 64 * 1024
                        && range.buffer.inner.memory_offset.is_multiple_of(64 * 1024)))
    };
    if ranges.iter().any(|(range, _)| can_alias(range)) {
        let access = ranges
            .iter()
            .fold(vk::AccessFlags::empty(), |all, (_, access)| all | *access);
        let (source_access, dest_access) = sides(access);
        // SAFETY: The buffer_transfer contract supplies a live recording; the
        // global dependency also covers memory accessed through another handle.
        unsafe {
            release(device, command, source, source_access, dest, dest_access);
        }
    } else {
        let barriers: smallvec::SmallVec<[_; 2 * MAX_GROUP_COMMANDS]> = ranges
            .iter()
            .map(|(range, access)| {
                let (source_access, dest_access) = sides(*access);
                vk::BufferMemoryBarrier::default()
                    .src_access_mask(source_access)
                    .dst_access_mask(dest_access)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(range.buffer.inner.handle)
                    .offset(range.offset)
                    .size(range.size)
            })
            .collect();
        // SAFETY: The buffer_transfer contract retains these validated native
        // ranges; buffer-specific dependencies cover their nonaliasing access.
        unsafe {
            device.raw.cmd_pipeline_barrier(
                command,
                source,
                dest,
                vk::DependencyFlags::empty(),
                &[],
                &barriers,
                &[],
            );
        }
    }
}
pub(super) fn shader_stages(flags: vk::ShaderStageFlags) -> vk::PipelineStageFlags {
    let mut stages = vk::PipelineStageFlags::empty();
    for (shader, pipeline) in [
        (
            vk::ShaderStageFlags::VERTEX,
            vk::PipelineStageFlags::VERTEX_SHADER,
        ),
        (
            vk::ShaderStageFlags::TESSELLATION_CONTROL,
            vk::PipelineStageFlags::TESSELLATION_CONTROL_SHADER,
        ),
        (
            vk::ShaderStageFlags::TESSELLATION_EVALUATION,
            vk::PipelineStageFlags::TESSELLATION_EVALUATION_SHADER,
        ),
        (
            vk::ShaderStageFlags::GEOMETRY,
            vk::PipelineStageFlags::GEOMETRY_SHADER,
        ),
        (
            vk::ShaderStageFlags::FRAGMENT,
            vk::PipelineStageFlags::FRAGMENT_SHADER,
        ),
        (
            vk::ShaderStageFlags::COMPUTE,
            vk::PipelineStageFlags::COMPUTE_SHADER,
        ),
        (
            vk::ShaderStageFlags::TASK_EXT,
            vk::PipelineStageFlags::TASK_SHADER_EXT,
        ),
        (
            vk::ShaderStageFlags::MESH_EXT,
            vk::PipelineStageFlags::MESH_SHADER_EXT,
        ),
    ] {
        if flags.intersects(shader) {
            stages |= pipeline;
        }
    }
    stages
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn transfer_barriers_cover_only_planned_subresources() {
        assert!(transfer_range([]).is_none());
        let regions = [
            vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::DEPTH)
                .mip_level(2)
                .base_array_layer(3)
                .layer_count(2),
            vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::STENCIL)
                .mip_level(3)
                .base_array_layer(3)
                .layer_count(2),
        ];
        let range = transfer_range(regions).unwrap();
        assert_eq!((range.base_mip_level, range.level_count), (2, 2));
        assert_eq!((range.base_array_layer, range.layer_count), (3, 2));
        assert_eq!(
            range.aspect_mask,
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
        );
    }
    #[test]
    fn guest_barriers_are_typed_deferred_and_elided_without_writes() {
        let mut state = BarrierState::default();
        let none = vk::PipelineStageFlags::empty();
        let compute = vk::PipelineStageFlags::COMPUTE_SHADER;
        state.queue_guest(GuestBarrier::Texture);
        assert!(
            !state
                .prepare_program(compute, none, false, false, false)
                .needed()
        );
        assert!(
            state
                .prepare_program(none, compute, false, false, false)
                .needed()
        );
        assert_eq!(state.buffer_writes, compute);
        state.queue_guest(GuestBarrier::CommandBuffer);
        let dependency = state.prepare_program(none, none, false, false, false);
        assert!(
            dependency
                .dest_access
                .contains(vk::AccessFlags::INDIRECT_COMMAND_READ)
        );
        assert!(
            !dependency
                .dest_access
                .intersects(vk::AccessFlags::HOST_READ | vk::AccessFlags::HOST_WRITE)
        );
        state.queue_guest(GuestBarrier::All);
        assert!(
            !state
                .prepare_program(none, none, false, false, false)
                .needed()
        );
    }
    #[test]
    fn helper_ordering_is_independent_of_guest_explicit_barriers() {
        let mut state = BarrierState::default();
        let none = vk::PipelineStageFlags::empty();
        assert!(
            !state
                .prepare_program(
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    none,
                    true,
                    false,
                    false
                )
                .needed()
        );
        let dependency = state.prepare_program(none, none, false, false, false);
        assert_eq!(
            dependency.source_stages,
            vk::PipelineStageFlags::COMPUTE_SHADER
        );
        assert_eq!(dependency.source_access, vk::AccessFlags::SHADER_WRITE);
    }
    #[test]
    fn outside_dependency_restart_includes_attachment_stores() {
        let mut state = ImageState::default();
        let color = vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT;
        let access =
            vk::AccessFlags::COLOR_ATTACHMENT_READ | vk::AccessFlags::COLOR_ATTACHMENT_WRITE;
        assert!(!state.access(color, access, true).needed());
        // Another resource requires an outside dependency. Rendering has ended
        // before load_attachments collects the new instance's load dependency.
        let mut dependency = Dependency::default();
        dependency.add(
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::PipelineStageFlags::VERTEX_INPUT,
            vk::AccessFlags::VERTEX_ATTRIBUTE_READ,
        );
        dependency.merge(state.access(color, access, true));
        assert!(
            dependency
                .source_stages
                .contains(color | vk::PipelineStageFlags::TRANSFER)
        );
        assert!(
            dependency.source_access.contains(
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE | vk::AccessFlags::TRANSFER_WRITE
            )
        );
    }
    #[test]
    fn repeated_image_reads_do_not_grow_access_history() {
        let mut state = ImageState::default();
        state.access(
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::TRANSFER_WRITE,
            true,
        );
        let stages = vk::PipelineStageFlags::FRAGMENT_SHADER;
        assert!(
            state
                .access(stages, vk::AccessFlags::SHADER_READ, false)
                .needed()
        );
        for _ in 0..10000 {
            assert!(
                !state
                    .access(stages, vk::AccessFlags::SHADER_READ, false)
                    .needed()
            );
        }
        let dependency = state.access(
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::TRANSFER_WRITE,
            true,
        );
        assert!(
            dependency
                .source_access
                .contains(vk::AccessFlags::SHADER_READ)
        );
    }
}

#[cfg(test)]
#[path = "hazards_native_tests.rs"]
mod native_tests;
