//! The graphics and compute queues the renderer submits guest work to.
//!
//! The first GPU channel a guest opens records on the graphics queue; later
//! channels record on a compute queue of a compute-only family, so a small
//! compute side channel does not wait behind the main channel's rendering.
//! Each queue signals its own timeline semaphore, one value per submission,
//! and a submission waits for the other queue's value its work must follow.
use crate::{Device, Result};
use ash::vk;
use std::{
    cell::Cell,
    sync::{Arc, Condvar, Mutex},
};

/// A queue the renderer submits to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GpuQueue {
    /// The device's graphics queue, which runs every kind of work.
    #[default]
    Graphics = 0,
    /// A queue of a compute-only family, for the compute and transfer work of
    /// side channels.
    Compute = 1,
}
impl GpuQueue {
    /// The queue's index in per-queue tables.
    pub fn index(self) -> usize {
        self as usize
    }
    /// The other of the two queues.
    pub fn other(self) -> Self {
        match self {
            Self::Graphics => Self::Compute,
            Self::Compute => Self::Graphics,
        }
    }
}

/// How much of the other queue's work a channel's ended wait follows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FollowScope {
    /// The other queue's work up to its channels' last semaphore release or
    /// report: the wait was an acquire that met a write by a channel of
    /// that queue.
    LastRelease,
    /// All the other queue's work so far: a syncpoint wait, or an acquire
    /// whose semaphore address does not translate, which any of that
    /// queue's work may have ended.
    AllWork,
}

/// A set of queues, used for the channels whose work a submission holds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuQueues(u8);
impl GpuQueues {
    pub const NONE: Self = Self(0);
    pub(crate) const ALL: Self = Self(0b11);
    pub(crate) fn intersects(self, other: Self) -> bool {
        self.0 & other.0 != 0
    }
}
impl From<GpuQueue> for GpuQueues {
    fn from(queue: GpuQueue) -> Self {
        Self(1 << queue as u8)
    }
}
impl std::ops::BitOr for GpuQueues {
    type Output = Self;
    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}
impl std::ops::BitOrAssign for GpuQueues {
    fn bitor_assign(&mut self, other: Self) {
        self.0 |= other.0;
    }
}

/// Whether side channels use a compute queue, from `JINNXD_CHANNEL_QUEUES`:
/// unset follows the driver, `0` keeps one queue and `1` uses a capable
/// compute family on any driver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum QueueSetting {
    Default,
    Off,
    On,
}
impl QueueSetting {
    /// The setting a new device follows. Fault-injection builds keep one
    /// queue: their gated render submissions go straight to the graphics
    /// queue, outside the queue timelines, and the fault module submits each
    /// ungated render submission without the cross-queue wait its resource
    /// uses raised.
    pub(crate) fn for_device() -> Self {
        if crate::fault_hooks::single_queue() {
            return Self::Off;
        }
        match std::env::var("JINNXD_CHANNEL_QUEUES").ok().as_deref() {
            Some("0") => Self::Off,
            Some("1") => Self::On,
            _ => Self::Default,
        }
    }
}

/// Whether the side channels' work goes to a capable compute-only family on
/// `driver`. By default only RADV takes it: it is the driver the change was
/// measured on, and concurrent sharing keeps its compression there, while
/// ANV before Xe2 drops CCS compression for every concurrent image.
pub(crate) fn use_compute_queue(driver: Option<vk::DriverId>, setting: QueueSetting) -> bool {
    match setting {
        QueueSetting::Off => false,
        QueueSetting::On => true,
        QueueSetting::Default => driver == Some(vk::DriverId::MESA_RADV),
    }
}

/// The pipeline stages a compute-only family supports.
const COMPUTE_FAMILY_STAGES: vk::PipelineStageFlags = vk::PipelineStageFlags::from_raw(
    vk::PipelineStageFlags::TOP_OF_PIPE.as_raw()
        | vk::PipelineStageFlags::DRAW_INDIRECT.as_raw()
        | vk::PipelineStageFlags::COMPUTE_SHADER.as_raw()
        | vk::PipelineStageFlags::TRANSFER.as_raw()
        | vk::PipelineStageFlags::BOTTOM_OF_PIPE.as_raw()
        | vk::PipelineStageFlags::HOST.as_raw()
        | vk::PipelineStageFlags::ALL_COMMANDS.as_raw(),
);
/// The access types the stages of a compute-only family perform.
const COMPUTE_FAMILY_ACCESS: vk::AccessFlags = vk::AccessFlags::from_raw(
    vk::AccessFlags::INDIRECT_COMMAND_READ.as_raw()
        | vk::AccessFlags::UNIFORM_READ.as_raw()
        | vk::AccessFlags::SHADER_READ.as_raw()
        | vk::AccessFlags::SHADER_WRITE.as_raw()
        | vk::AccessFlags::TRANSFER_READ.as_raw()
        | vk::AccessFlags::TRANSFER_WRITE.as_raw()
        | vk::AccessFlags::HOST_READ.as_raw()
        | vk::AccessFlags::HOST_WRITE.as_raw()
        | vk::AccessFlags::MEMORY_READ.as_raw()
        | vk::AccessFlags::MEMORY_WRITE.as_raw(),
);

/// Which side of a pipeline barrier a scope is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BarrierSide {
    Source,
    Destination,
}

/// One side of a pipeline barrier: its stages and their accesses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BarrierScope {
    pub(crate) stages: vk::PipelineStageFlags,
    pub(crate) access: vk::AccessFlags,
}
impl GpuQueue {
    /// `scope` limited to the stages and accesses this queue's family runs.
    /// Work of the removed graphics stages runs on the graphics queue, which
    /// the queue timelines order with this one, so the barrier need not name
    /// it. A source with no stage left orders nothing and becomes the top of
    /// the pipe; a destination with none left becomes its bottom.
    pub(crate) fn barrier_scope(self, scope: BarrierScope, side: BarrierSide) -> BarrierScope {
        if self == Self::Graphics {
            return scope;
        }
        let stages = scope.stages & COMPUTE_FAMILY_STAGES;
        if stages.is_empty() {
            return BarrierScope {
                stages: match side {
                    BarrierSide::Source => vk::PipelineStageFlags::TOP_OF_PIPE,
                    BarrierSide::Destination => vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                },
                access: vk::AccessFlags::empty(),
            };
        }
        BarrierScope {
            stages,
            access: scope.access & COMPUTE_FAMILY_ACCESS,
        }
    }
}

/// The timeline semaphore of each queue. Every render submission of a queue
/// signals the next value of its timeline.
pub(crate) struct QueueTimelines {
    device: Arc<Device>,
    semaphores: [vk::Semaphore; 2],
}
impl QueueTimelines {
    fn new(device: Arc<Device>) -> Result<Self> {
        let create = || {
            let mut kind =
                vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
            // SAFETY: the device enables timeline semaphores with a compute
            // family (capabilities::compute_family).
            unsafe {
                device.raw.create_semaphore(
                    &vk::SemaphoreCreateInfo::default().push_next(&mut kind),
                    None,
                )
            }
        };
        let graphics = create()?;
        let compute = match create() {
            Ok(compute) => compute,
            Err(error) => {
                // SAFETY: nothing has used the semaphore.
                unsafe { device.raw.destroy_semaphore(graphics, None) };
                return Err(error.into());
            }
        };
        Ok(Self {
            device,
            semaphores: [graphics, compute],
        })
    }
    pub(crate) fn semaphore(&self, queue: GpuQueue) -> vk::Semaphore {
        self.semaphores[queue.index()]
    }
}
impl Drop for QueueTimelines {
    fn drop(&mut self) {
        crate::resources::complete_before_drop(|| {
            // SAFETY: the device outlives this owner.
            unsafe { self.device.raw.device_wait_idle() }.map_err(Into::into)
        });
        for semaphore in self.semaphores {
            // SAFETY: the device is idle, so no batch waits for or signals it.
            unsafe { self.device.raw.destroy_semaphore(semaphore, None) };
        }
    }
}

/// The timeline values each queue's submissions have reached the native
/// queue with. A submission that waits for the other queue's value is
/// submitted after that value's signal, so no wait reaches the driver before
/// its signal. The renderer closes on the first failed submission; from then
/// on, a wait for a value of the failed queue that has not reached the
/// driver fails instead of blocking.
#[derive(Default)]
pub(crate) struct SubmitOrder {
    state: Mutex<[QueueOrder; 2]>,
    changed: Condvar,
}
#[derive(Clone, Copy, Default)]
struct QueueOrder {
    submitted: u64,
    failure: Option<vk::Result>,
}
impl SubmitOrder {
    /// `queue`'s submission of `value` reached the native queue.
    pub(crate) fn submitted(&self, queue: GpuQueue, value: u64) {
        let mut state = self.state.lock().unwrap();
        let order = &mut state[queue.index()];
        order.submitted = order.submitted.max(value);
        self.changed.notify_all();
    }
    /// A submission of `queue` failed with `error`.
    pub(crate) fn failed(&self, queue: GpuQueue, error: vk::Result) {
        self.state.lock().unwrap()[queue.index()]
            .failure
            .get_or_insert(error);
        self.changed.notify_all();
    }
    /// Blocks until `queue`'s submission of `value` reached the native queue,
    /// or returns the failure that keeps it from being signalled.
    pub(crate) fn wait_submitted(
        &self,
        queue: GpuQueue,
        value: u64,
    ) -> std::result::Result<(), vk::Result> {
        let mut state = self.state.lock().unwrap();
        loop {
            let order = state[queue.index()];
            if order.submitted >= value {
                return Ok(());
            }
            if let Some(error) = order.failure {
                return Err(error);
            }
            state = self.changed.wait(state).unwrap();
        }
    }
}

/// The render queue's compute queue and the timeline state of both queues.
/// It belongs to the render loop's [`Queue`](crate::Queue).
pub(crate) struct ChannelQueues {
    pub(crate) compute: Arc<crate::device::QueueSynchronization>,
    pub(crate) compute_pool: std::cell::OnceCell<Arc<crate::resources::CommandPool>>,
    timelines: QueueTimelines,
    pub(crate) order: Arc<SubmitOrder>,
    /// The queue new recordings are rented from and submitted to.
    active: Cell<GpuQueue>,
    /// The last value each queue's submissions signal.
    signaled: [Cell<u64>; 2],
    /// The other queue's value the next submission of each queue waits for.
    requested: [Cell<u64>; 2],
}
impl ChannelQueues {
    pub(crate) fn new(device: &Arc<Device>, compute_family: u32) -> Result<Self> {
        // SAFETY: the device was created with one queue of the family.
        let raw = unsafe { device.raw.get_device_queue(compute_family, 0) };
        Ok(Self {
            compute: Arc::new(crate::device::QueueSynchronization::new(
                device.clone(),
                raw,
            )?),
            compute_pool: std::cell::OnceCell::new(),
            timelines: QueueTimelines::new(device.clone())?,
            order: Arc::default(),
            active: Cell::new(GpuQueue::Graphics),
            signaled: Default::default(),
            requested: Default::default(),
        })
    }
    pub(crate) fn active(&self) -> GpuQueue {
        self.active.get()
    }
    pub(crate) fn set_active(&self, queue: GpuQueue) {
        self.active.set(queue);
    }
    /// The last value `queue`'s submissions signal.
    pub(crate) fn signaled(&self, queue: GpuQueue) -> u64 {
        self.signaled[queue.index()].get()
    }
    /// The next submission of `queue` waits for `value` on the other
    /// queue's timeline.
    pub(crate) fn request_wait(&self, queue: GpuQueue, value: u64) {
        let requested = &self.requested[queue.index()];
        requested.set(requested.get().max(value));
    }
    /// The timeline operations of the next submission of `queue`, which must
    /// follow `other_value` on the other queue: the wait for the other
    /// queue's value, if any, and the signal of this queue's next value.
    pub(crate) fn next_submission(
        &self,
        queue: GpuQueue,
        other_value: u64,
    ) -> (
        Option<crate::device::TimelineWait>,
        crate::device::TimelineWait,
    ) {
        let other = queue.other();
        let value = other_value.max(self.requested[queue.index()].replace(0));
        let wait = (value != 0).then(|| crate::device::TimelineWait {
            semaphore: self.timelines.semaphore(other),
            value,
        });
        let next = self.signaled[queue.index()].get() + 1;
        self.signaled[queue.index()].set(next);
        let signal = crate::device::TimelineWait {
            semaphore: self.timelines.semaphore(queue),
            value: next,
        };
        (wait, signal)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A barrier recorded on the compute queue after graphics work names only
    /// stages and accesses the compute family has; the queue timelines order
    /// the graphics work instead.
    #[test]
    fn compute_barriers_drop_graphics_stages_and_accesses() {
        let source = BarrierScope {
            stages: vk::PipelineStageFlags::FRAGMENT_SHADER
                | vk::PipelineStageFlags::COMPUTE_SHADER,
            access: vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
        };
        assert_eq!(
            GpuQueue::Compute.barrier_scope(source, BarrierSide::Source),
            BarrierScope {
                stages: vk::PipelineStageFlags::COMPUTE_SHADER,
                access: vk::AccessFlags::SHADER_WRITE,
            }
        );
        let graphics_only = BarrierScope {
            stages: vk::PipelineStageFlags::ALL_GRAPHICS,
            access: vk::AccessFlags::SHADER_READ,
        };
        assert_eq!(
            GpuQueue::Compute
                .barrier_scope(graphics_only, BarrierSide::Source)
                .stages,
            vk::PipelineStageFlags::TOP_OF_PIPE
        );
        assert_eq!(
            GpuQueue::Compute.barrier_scope(graphics_only, BarrierSide::Destination),
            BarrierScope {
                stages: vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                access: vk::AccessFlags::empty(),
            }
        );
        assert_eq!(
            GpuQueue::Graphics.barrier_scope(source, BarrierSide::Source),
            source
        );
    }
}
