use super::*;
use std::{
    collections::VecDeque,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Mutex,
        atomic::{AtomicBool, AtomicI32, Ordering},
    },
};

/// The display queue has 64 slots, each retaining at most one pending frame.
pub(super) const PENDING_FRAMES: usize = 64;

/// The host driver's frames that the render thread has yet to compose, in display order.
///
/// The host driver submits to the GPU without passing through the render thread, so a game that
/// gets a frame's texture back before the frame's composition is submitted can draw a later
/// frame into the texture first, and the display then shows that frame in place of this one. The
/// render thread therefore releases each frame after it submitted the composition. It does not
/// leave the release to the back, which records all the work the game queued before it looks for
/// more: a game with two window textures would wait for that work before each frame.
///
/// The frames are shared, not moved to the render thread, so that the back can release those left
/// at a stop before the session shuts the guest's kernel down. Each is released under the lock,
/// so none is being released once the back found the queue empty.
#[derive(Clone, Default)]
pub(super) struct UncomposedFrames(Arc<Uncomposed>);

#[derive(Default)]
struct Uncomposed {
    frames: Mutex<VecDeque<DisplayFrame>>,
    /// A release on the render thread panicked, which fails the back.
    release_failed: AtomicBool,
}

impl UncomposedFrames {
    fn push(&self, frame: DisplayFrame) {
        self.0.frames.lock().unwrap().push_back(frame);
    }
    /// Releases the oldest frame on the render thread, if the back did not release it at a stop.
    /// If the release fails, `wake_back` makes the back look at `check`.
    fn release_composed(&self, wake_back: impl FnOnce()) {
        let mut frames = self.0.frames.lock().unwrap();
        if let Some(frame) = frames.pop_front()
            && !release(frame)
        {
            self.0.release_failed.store(true, Ordering::Release);
            wake_back();
        }
    }
    fn release_all(&self) {
        for frame in self.0.frames.lock().unwrap().drain(..) {
            release(frame);
        }
    }
    /// # Errors
    /// Returns an error once a release on the render thread failed: the game would wait for the
    /// frame's texture without end.
    pub(super) fn check(&self) -> Result<(), ChannelError> {
        if self.0.release_failed.load(Ordering::Acquire) {
            return Err(ChannelError::Engine(
                "the guest's display did not take a frame back",
            ));
        }
        Ok(())
    }
}

/// Releases `frame`; false when the release panicked.
///
/// A release panics when another thread panicked with the display queue locked, and when the
/// guest's kernel has shut down, which happens before a release only once the session gave the
/// back up. Neither the render thread, which outlives the session, nor the back's stop runs in a
/// stage that catches a panic, so it ends here.
fn release(frame: DisplayFrame) -> bool {
    let released = catch_unwind(AssertUnwindSafe(|| frame.release())).is_ok();
    if !released {
        log::error!(target: "Gpu", "The guest's display did not take a frame back");
    }
    released
}

/// Where a display frame's texture view comes from.
enum FrameSource {
    /// The host driver's image, which the driver draws to on its own submissions.
    HostDriver,
    /// The texture cache, whose draws the render thread submits in stream order.
    TextureCache,
}

impl Back {
    /// Retains a display frame until its queue reaches the corresponding present marker.
    pub(super) fn present(
        &mut self,
        frame: DisplayFrame,
        statistics: &PerformanceStatistics,
    ) -> Result<(), ChannelError> {
        if self.pending_frames.len() == self.pending_frames.capacity() {
            return Err(ChannelError::Engine("too many pending display frames"));
        }
        self.pending_frames.push_back(frame);
        self.run_host_driver(statistics)
    }
    /// Presents ready frames in display order without waiting on a parked driver queue.
    pub(super) fn present_ready_frames(
        &mut self,
        statistics: &PerformanceStatistics,
    ) -> Result<bool, ChannelError> {
        let mut progress = false;
        while let Some(frame) = self.pending_frames.front() {
            if let Some((executor, memory)) = &self.host_driver
                && memory.same_memory_owner(&frame.memory)
                && frame
                    .info
                    .host_driver_fence
                    .is_some_and(|value| !executor.frame_ready(value))
            {
                break;
            }
            // Fence and window waits belong to presentation, including held frames.
            statistics.record_fifo_end(FifoThread::Back);
            let presented = self.present_frame();
            statistics.record_fifo_start(FifoThread::Back);
            presented?;
            progress = true;
        }
        Ok(progress)
    }
    /// Releases the frames not presented or not composed without waiting for either. Once the
    /// front dispatches nothing more, a held frame's fence may never complete; its lease
    /// returns the slot to the guest's display queue, which wakes the queue's waiters
    /// through the guest's kernel, so this runs before the session shuts the kernel down.
    pub(super) fn release_pending_frames(&mut self) {
        self.uncomposed_frames.release_all();
        for frame in self.pending_frames.drain(..) {
            release(frame);
        }
    }
    fn present_frame(&mut self) -> Result<(), ChannelError> {
        let mut frame = self
            .pending_frames
            .pop_front()
            .expect("the frame was checked");
        let (texture, crop, source) = self.prepare_display_frame(&mut frame)?;
        let window = self.renderer.window();
        let presented = match source {
            FrameSource::HostDriver => {
                self.uncomposed_frames.push(frame);
                let frames = self.uncomposed_frames.clone();
                let wake_back = self.runtime.host_driver_waker();
                window.present(texture.id(), crop, move || {
                    frames.release_composed(wake_back);
                })
            }
            FrameSource::TextureCache => {
                let presented = window.present(texture.id(), crop, || {});
                frame.release();
                presented
            }
        };
        presented.map_err(native_error)
    }
    /// Advances the sequence, waits for the frame's acquire fence and captures
    /// its synchronized surface from the texture cache before presentation.
    fn prepare_display_frame(
        &mut self,
        frame: &mut DisplayFrame,
    ) -> Result<
        (
            jinnxd_vulkan::gal::TextureView,
            jinnxd_vulkan::gal::ImageCrop,
            FrameSource,
        ),
        ChannelError,
    > {
        self.runtime
            .sequence()
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        frame.wait().map_err(ChannelError::Backend)?;
        // A host driver's window texture lives in the driver's image of its storage.
        let driven = self
            .host_driver
            .as_ref()
            .is_some_and(|(_, memory)| memory.same_memory_owner(&frame.memory));
        if driven
            && let Some(Some(view)) = self.with_host_driver(|executor, context| {
                let surface = crate::guest_frame::texture_info(&frame.info)?;
                executor.frame(frame.info.cpu_address, &surface, context)
            })?
        {
            let extent = view.extent();
            let size = [extent[0] as i32, extent[1] as i32];
            let crop = crate::guest_frame::frame_crop(&frame.info, &view, 1.0, size)
                .map_err(engine_failure("presentation frame capture"))?;
            return Ok((view, crop, FrameSource::HostDriver));
        }
        let index = self.process_index(frame.memory.clone())?;
        self.ensure_native_process(index, frame.memory.clone(), self.runtime.sequence())?;
        let textures = &mut self.processes[index].native.as_mut().unwrap().textures;
        let (view, crop) =
            crate::guest_frame::capture_frame(&frame.info, textures, &self.host_sync)
                .map_err(engine_failure("presentation frame capture"))?;
        Ok((view, crop, FrameSource::TextureCache))
    }
    pub(super) fn ensure_native_process(
        &mut self,
        index: usize,
        memory: jinnxd_kernel::RetainedProcessMemory,
        sequence: Arc<AtomicI32>,
    ) -> Result<(), ChannelError> {
        let process = &mut self.processes[index];
        if process.native.is_some() {
            return Ok(());
        }
        let writer = memory
            .claim_resource_writer()
            .map_err(engine_failure("process resource ownership"))?;
        let programs = match &mut process.shaders {
            Some(shaders) => crate::physical_memory::ShaderPrograms::new(
                shaders.prewarmer().cloned(),
                shaders.take_loaded_programs(),
            )
            .map_err(engine_failure("shader cache admission"))?,
            None => Default::default(),
        };
        let physical = self.runtime.register_process(writer.memory());
        let (buffers, textures) = crate::guest_resources::process_caches(
            self.renderer.clone(),
            &physical,
            writer,
            sequence,
            self.host_sync.clone(),
            process.render_scale.clone(),
            &self.settings,
        );
        process.native = Some(NativeProcessResources {
            buffers,
            textures,
            programs,
            qmds: Default::default(),
        });
        Ok(())
    }
}
