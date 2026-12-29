//! The queue each command runs on. The producer names the queue of the channel
//! whose commands follow (`Command::ChannelQueue`); the work of a side channel
//! runs on the compute queue when its family can run it, and on the graphics
//! queue otherwise.
//!
//! Order between the queues:
//! - a use of a buffer or image that the other queue's unfinished submission
//!   also used waits for that submission on the other queue's timeline
//!   (`graphics::buffer_uses`, `graphics::image_queue_uses`);
//! - a channel whose semaphore acquire met a write by a channel of the other
//!   queue waits for that queue's work up to its last semaphore release or
//!   report (`Command::SemaphoreReleased`, `Command::FollowOtherQueue`), and
//!   a channel whose syncpoint wait ended waits for all that queue's work;
//! - work of a side channel that needs the graphics queue keeps its channel's
//!   order: it waits for the compute queue's work before it, and the compute
//!   queue's next work waits for it.
//!
//! Each submission records the queues of the channels whose work it holds,
//! so a host sync for a range a channel wrote waits only for those
//! submissions.
use super::*;
use crate::{FollowScope, GpuQueue, resources::CommandBufferUse};
use std::sync::Weak;

/// The queue a command runs on.
#[derive(Clone, Copy)]
pub(super) enum QueueUse {
    /// Records nothing on the GPU, so it runs with whichever queue is active.
    Any,
    /// Runs on the queue of its channel.
    Channel,
    /// A dispatch, which chooses its queue from its program
    /// (`Renderer::dispatch`).
    Program,
    /// Needs the graphics queue.
    Graphics,
}
impl QueueUse {
    /// The queue use of a buffer copy, also when the render thread records
    /// it later with the copies queued beside it.
    pub(super) const BUFFER_COPY: Self = Self::Channel;
    /// The queue use of an ASTC conversion, also when the render thread
    /// records it later with the conversions batched beside it.
    pub(super) const ASTC_CONVERSION: Self = Self::Graphics;
}

impl Command {
    pub(super) fn queue_use(&self) -> QueueUse {
        use QueueUse::*;
        match self {
            Self::Cold
            | Self::DeleteProgram(_)
            | Self::BindPoint(_)
            | Self::Program(_)
            | Self::CreateBufferTexture { .. }
            | Self::DeleteBufferTexture(_)
            | Self::BufferTextureBinding { .. }
            | Self::BindingUpdate { .. }
            | Self::BindingUpdates(_)
            | Self::CreateArray { .. }
            | Self::DeleteArray(_)
            | Self::ArrayElements { .. }
            | Self::UpdateCounters
            | Self::FlushPendingQuery
            | Self::EndHostConditional
            | Self::DeleteBuffer(_)
            | Self::DeleteSampler(_)
            | Self::CreateBufferView { .. }
            | Self::DeleteBufferView(_)
            | Self::DeleteTexture(_)
            | Self::DeleteTextureView(_)
            | Self::PreFrame
            | Self::Submit
            | Self::ChannelQueue(_)
            | Self::SemaphoreReleased
            | Self::FollowOtherQueue(_) => Any,
            Self::Dispatch(_) | Self::DispatchIndirect(_) => Program,
            Self::CopyBuffer { .. } => QueueUse::BUFFER_COPY,
            Self::ClearBuffer { .. }
            | Self::SetBufferData { .. }
            | Self::OrderAddressWork
            | Self::Barrier
            | Self::ComputeBarrier
            | Self::CommandBufferBarrier => Channel,
            Self::State(_)
            | Self::ColorMasks(_)
            | Self::Targets { .. }
            | Self::IndexBuffer { .. }
            | Self::EmptyIndexBuffer { .. }
            | Self::VertexBuffers(_)
            | Self::VertexAttributes(_)
            | Self::BeginTransformFeedback
            | Self::EndTransformFeedback
            | Self::LoadTransformFeedback { .. }
            | Self::TransformFeedbackBuffers(_)
            | Self::Draw(_)
            | Self::DrawTexture { .. }
            | Self::CounterReset(_)
            | Self::CopyTextureScaled { .. }
            | Self::CopyTexture { .. }
            | Self::CopyTextureRegion { .. }
            | Self::CopyBufferToTexture { .. }
            | Self::CopyTextureToBuffer { .. }
            | Self::ClearRenderTargetColor { .. }
            | Self::ClearRenderTargetDepthStencil(_)
            | Self::TextureBarrier
            | Self::ImageHelper { .. }
            | Self::TextureResidency { .. } => Graphics,
        }
    }
}
impl ColdCommand {
    pub(super) fn queue_use(&self) -> QueueUse {
        use QueueUse::*;
        match self {
            // A spilled command chooses in `Renderer::execute`.
            Self::Spilled { .. }
            | Self::CreateProgram(_)
            | Self::RegisterProgram { .. }
            | Self::CounterEvents(_)
            | Self::AddressGuestBuffers
            | Self::CreateBuffer { .. }
            | Self::CreateSparseBuffer { .. }
            | Self::GetBufferData { .. }
            | Self::GetBufferDeviceAddress { .. }
            | Self::ImportGuestMemory { .. }
            | Self::InstallTexture { .. }
            | Self::CreateTextureView { .. }
            | Self::InstallTextureView { .. }
            | Self::CreateSampler { .. }
            | Self::CreateSync { .. }
            | Self::Flush(_) => Any,
            Self::DriverReports { .. }
            | Self::CounterReport { .. }
            | Self::BeginHostConditional(_)
            | Self::UploadTexture { .. }
            | Self::UploadTextureFromBuffer { .. }
            | Self::GetTextureData { .. }
            | Self::CreateTexture { .. }
            | Self::Present { .. }
            | Self::ShaderBlit(_)
            | Self::TextureAction(_) => Graphics,
            Self::ConvertAstc { .. } | Self::ConvertAstcFromTexture { .. } => {
                QueueUse::ASTC_CONVERSION
            }
        }
    }
}

/// The queue state of the renderer: the queue of the channel whose commands
/// execute, and the cross-queue waits its next submissions owe.
#[derive(Default)]
pub(super) struct ChannelQueueState {
    /// The queue of the channel whose commands execute.
    channel: GpuQueue,
    /// Per queue, a wait for all the other queue's work so far, requested
    /// while the other queue's recording was open and applied when the
    /// queue is next entered, after that recording's submission.
    deferred: [bool; 2],
    /// Work of a side channel ran on the graphics queue since the compute
    /// queue last followed the graphics queue.
    rerouted: bool,
    /// Per queue, where its channels' last semaphore release or report
    /// stands among its submissions.
    releases: [ReleasePoint; 2],
}

/// The submission that holds a queue's work before a semaphore release.
#[derive(Default)]
enum ReleasePoint {
    /// No release recorded: following it follows the queue's work so far.
    #[default]
    NoRelease,
    /// The work is in submissions up to this value of the queue's timeline.
    Submitted(u64),
    /// The work ends in this recording, open at the release.
    Recording(Weak<CommandBufferUse>),
}

/// What a queue's next work waits for to follow the other queue's work.
enum ReleaseWait {
    /// Nothing: the work's submission completed.
    Completed,
    /// This value of the other queue's timeline.
    Value(u64),
    /// The other queue's open recording, once submitted.
    OpenRecording,
}

impl Renderer {
    /// Runs `record` on the queue `queue_use` names for the current channel.
    /// The open recording after it holds the channel's work, also when
    /// `record` submitted and reopened the recording.
    pub(super) fn on_queue<T>(
        &mut self,
        queue_use: QueueUse,
        record: impl FnOnce(&mut Self) -> crate::Result<T>,
    ) -> crate::Result<T> {
        if self.queue.channel_queues().is_none() {
            return record(self);
        }
        self.enter_queue(queue_use)?;
        let result = record(self);
        self.held_after(queue_use);
        result
    }
    /// Makes the queue `queue_use` needs active before a command of the
    /// current channel, and records that the open recording holds the
    /// channel's work.
    pub(super) fn enter_queue(&mut self, queue_use: QueueUse) -> crate::Result<()> {
        let queue = match queue_use {
            QueueUse::Any | QueueUse::Program => return Ok(()),
            QueueUse::Channel => self.queues.channel,
            QueueUse::Graphics => GpuQueue::Graphics,
        };
        if self.queue.channel_queues().is_some() {
            let rerouted = self.queues.channel == GpuQueue::Compute && queue == GpuQueue::Graphics;
            self.switch_queue(queue, rerouted)?;
        }
        self.queue.hold_queue(self.queues.channel);
        Ok(())
    }
    /// After a command that records, the open recording holds the channel's
    /// work.
    fn held_after(&mut self, queue_use: QueueUse) {
        if !matches!(queue_use, QueueUse::Any) {
            self.queue.hold_queue(self.queues.channel);
        }
    }
    /// Submits the open recording and makes `queue` active. Work of a side
    /// channel moved to the graphics queue (`rerouted`) follows its channel's
    /// compute work, and the compute queue's next work follows it.
    fn switch_queue(&mut self, queue: GpuQueue, rerouted: bool) -> crate::Result<()> {
        let from = self.queue.active_queue();
        if from != queue {
            self.flush()?;
            let queues = self
                .queue
                .channel_queues()
                .expect("queue switch without compute queue");
            queues.set_active(queue);
            let follow = queue == GpuQueue::Compute && std::mem::take(&mut self.queues.rerouted);
            if follow || std::mem::take(&mut self.queues.deferred[queue.index()]) {
                queues.request_wait(queue, queues.signaled(from));
            }
        }
        if rerouted {
            // The compute queue has no open recording now.
            self.queues.rerouted = true;
            let queues = self
                .queue
                .channel_queues()
                .expect("reroute without compute queue");
            queues.request_wait(GpuQueue::Graphics, queues.signaled(GpuQueue::Compute));
        }
        Ok(())
    }
    /// The current channel released or reported a semaphore: the work its
    /// queue holds so far precedes the write.
    pub(super) fn semaphore_released(&mut self) {
        let Some(queues) = self.queue.channel_queues() else {
            return;
        };
        let queue = self.queues.channel;
        let open = (queues.active() == queue)
            .then(|| self.open_command_use())
            .flatten();
        self.queues.releases[queue.index()] = match open {
            Some(command) => ReleasePoint::Recording(Arc::downgrade(command)),
            None => ReleasePoint::Submitted(queues.signaled(queue)),
        };
    }
    /// The open recording waits for all the other queue's submitted work.
    /// That queue holds no open recording while this one is active.
    pub(super) fn follow_other_queue_submissions(&self) {
        if let Some(queues) = self.queue.channel_queues() {
            let active = queues.active();
            queues.request_wait(active, queues.signaled(active.other()));
        }
    }
    /// Orders the current channel's next command, which reaches memory
    /// through device addresses, against the other queue's work on both
    /// sides: the open recording, which will hold it, follows the other
    /// queue's submitted work, and the other queue's next work follows this
    /// recording once it is submitted.
    pub(super) fn order_address_work(&mut self) {
        self.follow_other_queue_submissions();
        if let Some(queues) = self.queue.channel_queues() {
            self.queues.deferred[queues.active().other().index()] = true;
        }
    }
    /// The current channel's wait ended: its queue's next work waits for
    /// the other queue's work in `scope`. When that work ends in the other
    /// queue's open recording, the wait applies once the recording is
    /// submitted, at the switch to this queue. The queue's own open
    /// recording is submitted first, so the work before the wait does not
    /// wait.
    pub(super) fn follow_other_queue(&mut self, scope: FollowScope) -> crate::Result<()> {
        if self.queue.channel_queues().is_none() {
            return Ok(());
        }
        let queue = self.queues.channel;
        let wait = match scope {
            FollowScope::LastRelease => self.release_wait(queue.other()),
            FollowScope::AllWork => self.all_work_wait(queue.other()),
        };
        let value = match wait {
            ReleaseWait::Completed => return Ok(()),
            ReleaseWait::OpenRecording => {
                self.queues.deferred[queue.index()] = true;
                return Ok(());
            }
            ReleaseWait::Value(value) => value,
        };
        if self.queue.active_queue() == queue && self.open_command_use().is_some() {
            self.flush()?;
        }
        let queues = self.queue.channel_queues().expect("checked above");
        queues.request_wait(queue, value);
        Ok(())
    }
    /// What following `other`'s last release waits for.
    fn release_wait(&self, other: GpuQueue) -> ReleaseWait {
        match &self.queues.releases[other.index()] {
            ReleasePoint::NoRelease => self.all_work_wait(other),
            ReleasePoint::Submitted(value) => ReleaseWait::Value(*value),
            ReleasePoint::Recording(command) => {
                // A released lease has completed, and with it the release's
                // work.
                let Some(command) = command.upgrade() else {
                    return ReleaseWait::Completed;
                };
                match command.fence().and_then(|fence| fence.timeline()) {
                    Some((queue, value)) if queue == other => ReleaseWait::Value(value),
                    // Unsubmitted: the recording is still the open one.
                    _ => self.all_work_wait(other),
                }
            }
        }
    }
    /// What following all of `other`'s work so far waits for.
    fn all_work_wait(&self, other: GpuQueue) -> ReleaseWait {
        let queues = self.queue.channel_queues().expect("compute queue");
        if queues.active() == other && self.open_command_use().is_some() {
            ReleaseWait::OpenRecording
        } else {
            ReleaseWait::Value(queues.signaled(other))
        }
    }
    /// The use of the open recording's main command buffer.
    fn open_command_use(&self) -> Option<&Arc<CommandBufferUse>> {
        match &self.recorder {
            Some(recorder) => Some(recorder.command_use()),
            None => self
                .main_queries
                .as_ref()
                .and_then(graphics::MainQueries::command_use),
        }
    }
    /// The following commands belong to a channel of `queue`.
    pub(super) fn set_channel_queue(&mut self, queue: GpuQueue) {
        self.queues.channel = queue;
    }
    /// Submits the open recording and returns to the graphics queue, after
    /// all the compute queue's work, before the queue is lent or the
    /// producer retires.
    pub(super) fn join_queues(&mut self) -> crate::Result<()> {
        if self.queue.active_queue() == GpuQueue::Graphics {
            return Ok(());
        }
        self.flush()?;
        let queues = self.queue.channel_queues().expect("compute queue active");
        queues.set_active(GpuQueue::Graphics);
        queues.request_wait(GpuQueue::Graphics, queues.signaled(GpuQueue::Compute));
        Ok(())
    }
}

/// Whether the compute queue can run a dispatch of `program`: a compute
/// program binds no input attachments, which only a render pass reads.
pub(super) fn compute_queue_program(program: &graphics::ShaderProgram) -> bool {
    program.compute()
        && program
            .layout()
            .descriptors
            .iter()
            .all(|declaration| declaration.kind != ash::vk::DescriptorType::INPUT_ATTACHMENT)
}
