//! The barriers the recorder records: a game's barriers, and the global memory barriers between
//! the recorder's own commands.
use super::{Recorder, mesh_counts::CountOrder};
use crate::Result;
use ash::vk;

/// The later work a barrier orders after the earlier graphics work. NVN's ordering bits
/// (inferred from the API's definitions): primitive ordering completes the earlier primitives
/// before the later ones start, fragment ordering completes the earlier fragments before the
/// later fragments start, and indirect-data ordering completes all earlier work before later
/// commands read their parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GameBarrierScope {
    /// Every later command, its parameter reads included.
    AllWork,
    /// The later draws, at every graphics stage; Vulkan's graphics stages include their
    /// indirect parameter reads.
    Primitives,
    /// The later draws' fragment stages.
    Fragments,
}

impl Recorder {
    /// Records a barrier that makes every earlier write visible to the later accesses of
    /// `scope`. Rendering ends first. A barrier is a cut point: when the part ends there, its end
    /// barrier covers every access.
    ///
    /// A barrier narrower than all work waits for the earlier graphics work only: the transfer
    /// run's writes and dispatches are ordered as at any other command (`end_writes` and the
    /// dispatch-ordering rule), and the later dispatches do not wait. A fragment-scope barrier
    /// also leaves the later draws' stages before the fragment stages running.
    ///
    /// `order` names the earlier writes the barrier orders before later reads of staged mesh
    /// counts; the staged counts stop being current only when such a write was recorded since
    /// they were copied.
    pub(super) fn barrier(&mut self, scope: GameBarrierScope, order: CountOrder) -> Result<()> {
        if self.open.is_none() && !self.targets.has_pending_clears() {
            return Ok(());
        }
        if self.cut_due()? {
            return self.cut();
        }
        self.mesh_counts.barrier(order);
        self.end_rendering_without_buffer_writes()?;
        if self.open.is_none() || self.run.is_full_barrier_current() {
            return Ok(());
        }
        let command = self.command()?;
        // The graphics work the barrier orders includes task programs run as compute.
        let graphics_stages =
            vk::PipelineStageFlags::ALL_GRAPHICS | self.task_payloads.ordered_stages();
        let destination_stages = match scope {
            GameBarrierScope::AllWork => {
                self.run.barrier_recorded();
                self.full_barrier(command);
                return Ok(());
            }
            GameBarrierScope::Primitives => graphics_stages,
            GameBarrierScope::Fragments => {
                vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::FRAGMENT_SHADER
                    | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
            }
        };
        if let Some((src_stages, src_access)) = self.run.take_writes() {
            self.barrier_between(
                command,
                (
                    src_stages | graphics_stages,
                    src_access | vk::AccessFlags::MEMORY_WRITE,
                ),
                (
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                ),
            );
            self.run.attachment_writes_ordered();
            return Ok(());
        }
        self.barrier_between(
            command,
            (graphics_stages, vk::AccessFlags::MEMORY_WRITE),
            (
                destination_stages,
                vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
            ),
        );
        if scope == GameBarrierScope::Primitives {
            self.run.attachment_writes_ordered();
        }
        Ok(())
    }
    /// Records a barrier from every earlier access to every later one, outside rendering.
    pub(super) fn full_barrier(&self, command: vk::CommandBuffer) {
        self.barrier_between(
            command,
            (
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::AccessFlags::MEMORY_WRITE,
            ),
            (
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
            ),
        );
    }
    /// Records a global memory barrier from the `sources` stages and accesses to the
    /// `destinations`, outside rendering. Uses Vulkan 1.3 `vkCmdPipelineBarrier2` when enabled.
    pub(super) fn barrier_between(
        &self,
        command: vk::CommandBuffer,
        (source_stages, source_accesses): (vk::PipelineStageFlags, vk::AccessFlags),
        (destination_stages, destination_accesses): (vk::PipelineStageFlags, vk::AccessFlags),
    ) {
        if self.device.synchronization2() {
            self.barrier2(
                command,
                (
                    vk::PipelineStageFlags2::from_raw(u64::from(source_stages.as_raw())),
                    vk::AccessFlags2::from_raw(u64::from(source_accesses.as_raw())),
                ),
                (
                    vk::PipelineStageFlags2::from_raw(u64::from(destination_stages.as_raw())),
                    vk::AccessFlags2::from_raw(u64::from(destination_accesses.as_raw())),
                ),
            );
            return;
        }
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(source_accesses)
            .dst_access_mask(destination_accesses);
        // SAFETY: The caller records outside rendering in the open part.
        unsafe {
            self.device.raw.cmd_pipeline_barrier(
                command,
                source_stages,
                destination_stages,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
        }
    }
    /// Records a Vulkan 1.3 `vkCmdPipelineBarrier2` global memory barrier outside rendering.
    fn barrier2(
        &self,
        command: vk::CommandBuffer,
        (source_stages, source_accesses): (vk::PipelineStageFlags2, vk::AccessFlags2),
        (destination_stages, destination_accesses): (vk::PipelineStageFlags2, vk::AccessFlags2),
    ) {
        let barrier = vk::MemoryBarrier2::default()
            .src_stage_mask(source_stages)
            .src_access_mask(source_accesses)
            .dst_stage_mask(destination_stages)
            .dst_access_mask(destination_accesses);
        let barriers = [barrier];
        let info = vk::DependencyInfo::default().memory_barriers(&barriers);
        // SAFETY: `synchronization2` is enabled on this device and the caller records outside
        // rendering in the open part.
        unsafe {
            self.device.raw.cmd_pipeline_barrier2(command, &info);
        }
    }
}
