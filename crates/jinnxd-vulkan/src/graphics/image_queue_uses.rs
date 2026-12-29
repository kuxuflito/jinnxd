//! The order of image uses between the graphics and the compute queue.
use super::buffer_uses::Access;
use crate::{
    GpuQueue, Result,
    resources::{CommandBufferUse, Fence},
};
use std::sync::{Arc, Mutex, Weak};

/// The latest command buffers of each queue that used an image and that
/// wrote it. A read follows the other queue's latest write and a write
/// follows the other queue's latest use, while that use's submission is
/// unfinished; reads do not order each other, and uses on one queue follow
/// each other in its submission order. Only a read through a descriptor
/// whose type the shader cannot write counts as a read; every other use
/// (storage images, uploads, copies, clears, layout transitions, render
/// targets, the renderer's own helper passes) counts as a write. The guest
/// orders its channels with syncpoints the back may have expired before
/// the GPU ran the work, so a guest use on one queue cannot rely on the
/// guest's waits to follow the other queue's.
///
/// Background threads' recordings go to the graphics queue
/// (`QueueTarget::background`), which orders them with its own uses, so
/// they order only against the compute queue, and on the CPU, as their
/// submissions signal no timeline: a background use waits for the compute
/// queue's conflicting submitted use, and a compute use for the conflicting
/// submitted background uses. A wait on the GPU would hold every later
/// graphics submission behind the compute work, while the background thread
/// waits for its own copy anyway. When one of the two has no fence yet as
/// they meet, each notes the other, and the one submitted second waits for
/// the other: just before its submission, each waits for the other if that
/// has a fence by then. What stays unordered is a pair that both check
/// before either has a fence: the compute recording between its check and
/// the fence its submission sets, while the background recording is
/// between its own check and its fence, about one submission call each. No
/// CPU order relates those two, and the guest has not ordered them either.
/// Images are shared with background threads, which is why the uses sit
/// behind a lock rather than a render-thread cell. Without a compute queue
/// every recording goes to the graphics queue and none takes part.
#[derive(Default)]
pub(crate) struct ImageQueueUses {
    uses: Mutex<Uses>,
}
#[derive(Default)]
struct Uses {
    /// Indexed by [`crate::GpuQueue::index`]. A released lease drops its use,
    /// so a use that no longer upgrades has completed.
    queues: [LastUses; 2],
    /// The uses of background recordings, of any thread. A background use
    /// drops the released ones before it records its own.
    background: Vec<(Weak<CommandBufferUse>, Access)>,
}
/// A queue's uses of an image, and its writes.
#[derive(Default)]
struct LastUses {
    any: QueueUses,
    write: QueueUses,
}
/// The recordings of one queue that used an image since its latest
/// submitted one: those without a fence, and the submitted one with the
/// highest timeline value, whose fence covers every earlier submission of
/// the queue. The render thread records a preload beside the main
/// recording, so the two can be open together.
#[derive(Default)]
struct QueueUses(Vec<Weak<CommandBufferUse>>);
impl ImageQueueUses {
    /// Orders `command`'s use of the image after the uses of the other
    /// queue it conflicts with and records it.
    pub(crate) fn follow(&self, command: &Arc<CommandBufferUse>, access: Access) -> Result<()> {
        let uses = command.slot_uses();
        if !uses.two_queues() {
            return Ok(());
        }
        match uses.queue() {
            Some(queue) => self.follow_on_queue(queue, command, access),
            None => self.follow_from_background(command, access),
        }
    }
    /// A render recording of `queue` follows the other queue's latest
    /// conflicting use on its timeline and, on the compute queue, the
    /// conflicting background uses.
    fn follow_on_queue(
        &self,
        queue: GpuQueue,
        command: &Arc<CommandBufferUse>,
        access: Access,
    ) -> Result<()> {
        let mut uses = self.uses.lock().unwrap();
        // The other queue's uses are submitted: a queue switch submits its
        // open recordings before this queue records, so they do not change
        // while it does, and a use this recording already made with
        // `access`, or a write, followed them.
        if !uses.queues[queue.index()].holds(command, access) {
            if let Some(fence) = uses.queues[queue.other().index()].unfinished(access)?
                && let Some((signaled, value)) = fence.timeline()
                && signaled == queue.other()
            {
                command.follow_other_queue(value);
            }
            uses.queues[queue.index()].record(command, access);
        }
        let mut background = Vec::new();
        if queue == GpuQueue::Compute {
            for (other, recorded) in &uses.background {
                if access == Access::Read && *recorded == Access::Read {
                    continue;
                }
                let Some(other) = other.upgrade() else {
                    continue;
                };
                match other.fence() {
                    Some(fence) => background.push(fence),
                    None => {
                        command.follow_at_submission(&other);
                        other.follow_at_submission(command);
                    }
                }
            }
        }
        drop(uses);
        for fence in background {
            if !fence.ready()? {
                fence.wait()?;
            }
        }
        Ok(())
    }
    /// A background recording follows the compute queue's latest
    /// conflicting submitted use, is ordered with the open ones at
    /// submission, and is recorded for the compute queue's later uses.
    fn follow_from_background(
        &self,
        command: &Arc<CommandBufferUse>,
        access: Access,
    ) -> Result<()> {
        let mut uses = self.uses.lock().unwrap();
        // A compute use without a fence belongs to a render-thread recording
        // that is still open. Whichever of the two is submitted second waits
        // for the other, if that has a fence by then.
        let compute = uses.queues[GpuQueue::Compute.index()].conflicting(access);
        compute.each_open(|open| {
            open.follow_at_submission(command);
            command.follow_at_submission(open);
        });
        let fence = compute.latest();
        let background = &mut uses.background;
        background.retain(|(other, _)| other.strong_count() != 0);
        match background.iter_mut().find(|(other, _)| command.is(other)) {
            Some((_, recorded)) if access == Access::Write => *recorded = Access::Write,
            Some(_) => {}
            None => background.push((Arc::downgrade(command), access)),
        }
        drop(uses);
        if let Some(fence) = fence
            && !fence.ready()?
        {
            fence.wait()?;
        }
        Ok(())
    }
}
impl LastUses {
    /// Whether `command` is recorded with `access`, or as a write.
    fn holds(&self, command: &CommandBufferUse, access: Access) -> bool {
        match access {
            Access::Read => self.any.holds(command),
            Access::Write => self.write.holds(command),
        }
    }
    /// Records `command` as a use, and as a write for a write.
    fn record(&mut self, command: &Arc<CommandBufferUse>, access: Access) {
        self.any.record(command);
        if access == Access::Write {
            self.write.record(command);
        }
    }
    /// The uses that a use with `access` conflicts with.
    fn conflicting(&self, access: Access) -> &QueueUses {
        match access {
            Access::Read => &self.write,
            Access::Write => &self.any,
        }
    }
    /// The fence of the latest conflicting submitted use, while it is
    /// unfinished.
    fn unfinished(&self, access: Access) -> Result<Option<Arc<Fence>>> {
        match self.conflicting(access).latest() {
            Some(fence) if !fence.ready()? => Ok(Some(fence)),
            _ => Ok(None),
        }
    }
}
impl QueueUses {
    fn holds(&self, command: &CommandBufferUse) -> bool {
        self.0.iter().any(|other| command.is(other))
    }
    fn record(&mut self, command: &Arc<CommandBufferUse>) {
        if self.holds(command) {
            return;
        }
        let latest = self.latest_value();
        self.0.retain(|other| {
            other.upgrade().is_some_and(|other| {
                other
                    .submitted_value()
                    .is_none_or(|value| Some(value) == latest)
            })
        });
        self.0.push(Arc::downgrade(command));
    }
    /// The timeline value of the latest submitted use.
    fn latest_value(&self) -> Option<u64> {
        self.0
            .iter()
            .filter_map(|other| other.upgrade()?.submitted_value())
            .max()
    }
    /// The fence of the latest submitted use.
    fn latest(&self) -> Option<Arc<Fence>> {
        self.0
            .iter()
            .filter_map(|other| {
                let other = other.upgrade()?;
                Some((other.submitted_value()?, other))
            })
            .max_by_key(|(value, _)| *value)
            .and_then(|(_, other)| other.fence())
    }
    /// Calls `each` with every use without a fence.
    fn each_open(&self, mut each: impl FnMut(&Arc<CommandBufferUse>)) {
        for other in &self.0 {
            if let Some(other) = other.upgrade()
                && other.fence().is_none()
            {
                each(&other);
            }
        }
    }
}

// Fault-injection builds keep one queue (`channel_queues::QueueSetting`).
#[cfg(all(test, not(feature = "fault-injection")))]
mod tests {
    use crate::{
        GpuQueue,
        graphics::{
            BufferRange, ImageView, MemoryAllocationDomain, MemoryPoolClass, NativeBuffer,
            RenderBatch, RenderCommand, RenderRecorder, RenderSubmission,
        },
        resources::FencePurpose,
    };
    use std::sync::Arc;

    const BLUE: [u8; 4] = [0, 0, 255, 255];
    const RED: [u8; 4] = [255, 0, 0, 255];
    const GREEN: [u8; 4] = [0, 255, 0, 255];
    const EXTENT: [u32; 2] = [64, 64];
    const TEXELS: usize = (EXTENT[0] * EXTENT[1]) as usize;

    struct Images {
        instance: Arc<crate::Instance>,
        device: Arc<crate::Device>,
        queue: crate::Queue,
        staging: Arc<MemoryAllocationDomain>,
        view: Arc<ImageView>,
    }
    /// A blue image, written and finished on the graphics queue, with the
    /// compute queue active; none on a device without a compute queue
    /// (`JINNXD_CHANNEL_QUEUES=1` adds one beside drivers other than RADV).
    fn blue_image() -> Option<Images> {
        let instance = crate::Instance::new(&[], true).unwrap();
        let (device, mut queue) = crate::Device::headless(&instance).unwrap();
        let images = MemoryAllocationDomain::new(
            device.clone(),
            MemoryPoolClass::OptimalImage,
            Default::default(),
        );
        let staging = Arc::new(MemoryAllocationDomain::new(
            device.clone(),
            MemoryPoolClass::Buffer,
            Default::default(),
        ));
        let image = images
            .upload_rgba_for_startup(&staging, &mut queue, EXTENT, &BLUE.repeat(TEXELS))
            .unwrap();
        queue.channel_queues()?.set_active(GpuQueue::Compute);
        Some(Images {
            view: image.full_view().unwrap(),
            instance,
            device,
            queue,
            staging,
        })
    }
    /// A copy of `color` into every texel of `view`.
    fn fill(
        staging: &MemoryAllocationDomain,
        view: &Arc<ImageView>,
        color: [u8; 4],
    ) -> RenderCommand {
        let texels = staging.upload(&color.repeat(TEXELS)).unwrap();
        RenderCommand::CopyBufferToImage {
            source: BufferRange::new(texels.clone(), 0, texels.size()).unwrap(),
            destination: view.clone(),
            destination_offset: [0; 3],
            extent: [EXTENT[0], EXTENT[1], 1],
            row_length: 0,
            image_height: 0,
        }
    }
    /// A copy of every texel of `view` into a new buffer.
    fn copy_out(
        staging: &MemoryAllocationDomain,
        view: &Arc<ImageView>,
    ) -> (Arc<NativeBuffer>, RenderCommand) {
        let output = staging.upload(&[0; TEXELS * 4]).unwrap();
        let command = RenderCommand::CopyImageToBuffer {
            source: view.clone(),
            destination: BufferRange::new(output.clone(), 0, output.size()).unwrap(),
            source_offset: [0; 3],
            extent: [EXTENT[0], EXTENT[1], 1],
            row_length: 0,
            image_height: 0,
        };
        (output, command)
    }
    /// Submits a copy of `view` on `background`, a background queue.
    fn read_on(
        device: &Arc<crate::Device>,
        staging: &MemoryAllocationDomain,
        view: &Arc<ImageView>,
        background: &mut crate::Queue,
    ) -> (Arc<NativeBuffer>, RenderSubmission) {
        let (output, command) = copy_out(staging, view);
        let mut batch = RenderBatch::new(device.clone());
        batch.commands.push(command);
        let submission = batch.submit(background).unwrap();
        (output, submission)
    }
    impl Images {
        /// Submits a red write of the image on the compute queue.
        fn write_red(&mut self) -> RenderSubmission {
            let mut batch = RenderBatch::new(self.device.clone());
            batch.commands.push(fill(&self.staging, &self.view, RED));
            batch.submit(&mut self.queue).unwrap()
        }
        /// Submits a copy of the image on a background queue.
        fn read_in_background(&self) -> (Arc<NativeBuffer>, RenderSubmission, crate::Queue) {
            let mut background = self.queue.target().background().unwrap();
            let (output, submission) =
                read_on(&self.device, &self.staging, &self.view, &mut background);
            (output, submission, background)
        }
        /// Checks the copy's texels and that synchronization validation
        /// found every access ordered: a copy racing a write may read the
        /// expected texels by timing alone.
        fn finish(self, output: &NativeBuffer, expected: [u8; 4]) {
            let mut bytes = vec![0; TEXELS * 4];
            output.read_host_mapped(0, &mut bytes).unwrap();
            assert!(bytes == expected.repeat(TEXELS));
            let log = self.instance.validation_log();
            drop((self.view, self.staging, self.queue, self.device));
            assert!(log.messages().is_empty(), "{:?}", log.messages());
        }
    }

    #[test]
    #[ignore = "requires Vulkan with a compute queue and Khronos validation"]
    fn background_copy_reads_the_compute_queues_submitted_write() {
        let Some(mut images) = blue_image() else {
            return;
        };
        let write = images.write_red();
        let (output, read, background) = images.read_in_background();
        read.wait().unwrap();
        write.wait().unwrap();
        drop(background);
        images.finish(&output, RED);
    }

    #[test]
    #[ignore = "requires Vulkan with a compute queue and Khronos validation"]
    fn compute_write_leaves_a_submitted_background_copy_its_texels() {
        let Some(mut images) = blue_image() else {
            return;
        };
        let (output, read, background) = images.read_in_background();
        let write = images.write_red();
        write.wait().unwrap();
        read.wait().unwrap();
        drop(background);
        images.finish(&output, BLUE);
    }

    /// The background copy meets the open compute recording's write, follows
    /// the submitted write before it, and the open write follows the copy.
    #[test]
    #[ignore = "requires Vulkan with a compute queue and Khronos validation"]
    fn background_copy_between_a_submitted_and_an_open_write() {
        let Some(mut images) = blue_image() else {
            return;
        };
        let red = images.write_red();
        let mut background = images.queue.target().background().unwrap();
        let ((output, read), green) = RenderRecorder::record_and_submit(
            &mut images.queue,
            FencePurpose::Render,
            |recorder| {
                recorder
                    .record_command(&fill(&images.staging, &images.view, GREEN), &images.staging)?;
                Ok(read_on(
                    &images.device,
                    &images.staging,
                    &images.view,
                    &mut background,
                ))
            },
        )
        .unwrap();
        green.wait().unwrap();
        read.wait().unwrap();
        red.wait().unwrap();
        drop(background);
        images.finish(&output, RED);
    }

    /// The open compute recording's write meets the open background copy,
    /// and its submission follows the copy submitted in between.
    #[test]
    #[ignore = "requires Vulkan with a compute queue and Khronos validation"]
    fn open_write_follows_a_copy_submitted_before_it() {
        let Some(mut images) = blue_image() else {
            return;
        };
        let mut background = images.queue.target().background().unwrap();
        let mut compute = None;
        let (output, read) =
            RenderRecorder::record_and_submit(&mut background, FencePurpose::Render, |recorder| {
                let (output, copy) = copy_out(&images.staging, &images.view);
                recorder.record_command(&copy, &images.staging)?;
                RenderRecorder::open(&mut compute, &mut images.queue)?
                    .record_command(&fill(&images.staging, &images.view, GREEN), &images.staging)?;
                Ok(output)
            })
            .unwrap();
        let green = compute.take().unwrap().submit(&mut images.queue).unwrap();
        green.wait().unwrap();
        read.wait().unwrap();
        drop(background);
        images.finish(&output, BLUE);
    }

    /// The background copy meets the open compute recording's write, which
    /// is submitted while the copy still records: the copy follows it.
    #[test]
    #[ignore = "requires Vulkan with a compute queue and Khronos validation"]
    fn copy_follows_a_write_submitted_while_it_records() {
        let Some(mut images) = blue_image() else {
            return;
        };
        let mut compute = None;
        RenderRecorder::open(&mut compute, &mut images.queue)
            .unwrap()
            .record_command(&fill(&images.staging, &images.view, GREEN), &images.staging)
            .unwrap();
        let mut background = images.queue.target().background().unwrap();
        let mut green = None;
        let (output, read) =
            RenderRecorder::record_and_submit(&mut background, FencePurpose::Render, |recorder| {
                let (output, copy) = copy_out(&images.staging, &images.view);
                recorder.record_command(&copy, &images.staging)?;
                green = Some(compute.take().unwrap().submit(&mut images.queue)?);
                Ok(output)
            })
            .unwrap();
        read.wait().unwrap();
        green.unwrap().wait().unwrap();
        drop(background);
        images.finish(&output, GREEN);
    }

    /// The compute recording's write meets the open background copy and is
    /// submitted first: the copy follows it.
    #[test]
    #[ignore = "requires Vulkan with a compute queue and Khronos validation"]
    fn copy_follows_a_later_write_submitted_first() {
        let Some(mut images) = blue_image() else {
            return;
        };
        let mut background = images.queue.target().background().unwrap();
        let mut green = None;
        let (output, read) =
            RenderRecorder::record_and_submit(&mut background, FencePurpose::Render, |recorder| {
                let (output, copy) = copy_out(&images.staging, &images.view);
                recorder.record_command(&copy, &images.staging)?;
                let mut compute = None;
                RenderRecorder::open(&mut compute, &mut images.queue)?
                    .record_command(&fill(&images.staging, &images.view, GREEN), &images.staging)?;
                green = Some(compute.take().unwrap().submit(&mut images.queue)?);
                Ok(output)
            })
            .unwrap();
        read.wait().unwrap();
        green.unwrap().wait().unwrap();
        drop(background);
        images.finish(&output, GREEN);
    }
}
