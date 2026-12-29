mod effects;
mod game_capture;
mod present_tracking;
mod recording;
use crate::{
    Device, Error, Frame, GamePicture, Overlay, OverlayResources, Queue, Result, SurfaceRef,
    surface::{Selection, select_with_color_space},
};
use crate::{
    composition::Compositor,
    resources::{
        Commands, Fence, FencePurpose, Semaphore, barrier, color_layers, color_range,
        complete_before_drop,
    },
};
use ash::vk;
pub use effects::{AntiAliasing, PresentationEffectStatus, PresentationSettings, ScalingFilter};
pub use game_capture::GameCapture;
use present_tracking::PresentTracking;
use recording::FrameTarget;
use std::sync::Arc;

/// Frames in flight: each slot records, submits and retires one frame.
const SLOTS: usize = 2;

pub struct Capture {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}
pub enum PresentOutcome {
    Retry,
    Recreate,
    Presented {
        capture: Option<Capture>,
        suboptimal: bool,
    },
}
#[derive(Clone, Copy)]
enum Acquisition {
    Acquired,
    Rendered,
    Consumed,
}

// Slot reuse waits for render completion before resetting its synchronization
// objects or releasing frame, overlay and readback owners.
struct Slot {
    #[cfg(feature = "fault-injection")]
    gate: Option<Arc<crate::fault::SubmissionGate>>,
    /// Signaled by the slot's acquisition and waited on by the submission
    /// that signals `render`: the frame's render submission, or the empty
    /// submission that consumes an acquisition that is not rendered. Once
    /// `render` signals, the acquisition and that wait are complete, so the
    /// acquisition needs no fence of its own.
    acquire: Semaphore,
    render: Fence,
    pending: bool,
    frame: Option<Frame>,
    overlay: Option<OverlayResources>,
    capture: Option<Arc<crate::graphics::NativeBuffer>>,
}
impl Slot {
    fn new(device: Arc<Device>) -> Result<Self> {
        Ok(Self {
            #[cfg(feature = "fault-injection")]
            gate: None,
            acquire: Semaphore::new(device.clone())?,
            render: Fence::new(device, false, FencePurpose::Render)?,
            pending: false,
            frame: None,
            overlay: None,
            capture: None,
        })
    }
    fn submit(
        &mut self,
        queue: &mut Queue,
        command: vk::CommandBuffer,
        finished: &Semaphore,
    ) -> Result<()> {
        self.render.reset()?;
        let waits = [self.acquire.handle];
        let stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
        let commands = [command];
        let signals = [finished.handle];
        #[cfg(feature = "fault-injection")]
        crate::fault::check(crate::fault::FaultPoint::Submit)?;
        let info = vk::SubmitInfo::default()
            .wait_semaphores(&waits)
            .wait_dst_stage_mask(&stages)
            .command_buffers(&commands)
            .signal_semaphores(&signals);
        // SAFETY: This slot retains the recorded source/overlay and owns the
        // acquire/render synchronization. Its command buffer is ended, helper
        // writes precede it on this queue, and queue locking serializes submit.
        unsafe {
            #[cfg(feature = "fault-injection")]
            {
                self.gate = crate::fault::submit(queue, &info, self.render.handle)?;
            }
            #[cfg(not(feature = "fault-injection"))]
            queue
                .device()
                .raw
                .queue_submit(*queue.lock(), &[info], self.render.handle)?;
        }
        self.pending = true;
        if let Some(overlay) = &self.overlay {
            overlay.submitted();
        }
        Ok(())
    }
    fn retire(&mut self) -> Result<bool> {
        if self.pending && !self.render.ready()? {
            return Ok(false);
        }
        self.pending = false;
        #[cfg(feature = "fault-injection")]
        {
            self.gate = None;
        }
        self.frame = None;
        self.overlay = None;
        self.capture = None;
        Ok(true)
    }
    fn finish(&mut self) -> Result<()> {
        if self.pending {
            // The wait returned: the GPU no longer uses this slot. Polling
            // the fence again would only repeat what the wait established.
            self.render.wait()?;
            self.pending = false;
        }
        // Without pending work the slot always retires.
        self.retire()?;
        Ok(())
    }
}
struct SwapImage {
    handle: vk::Image,
    view: vk::ImageView,
    finished: Semaphore,
}
struct Swapchain {
    device: Arc<Device>,
    api: ash::khr::swapchain::Device,
    handle: vk::SwapchainKHR,
    images: Vec<SwapImage>,
    selection: Selection,
}
impl Swapchain {
    /// Creates a swapchain that replaces the `oldSwapchain` that `tracking`
    /// names, which it takes right before `vkCreateSwapchainKHR`.
    fn new(
        device: Arc<Device>,
        surface: SurfaceRef<'_>,
        selection: Selection,
        tracking: &mut PresentTracking,
    ) -> Result<Self> {
        let api = ash::khr::swapchain::Device::new(&device.instance.raw, &device.raw);
        let mut s = Self {
            device,
            api,
            handle: vk::SwapchainKHR::null(),
            images: vec![],
            selection,
        };
        unsafe {
            #[cfg(feature = "fault-injection")]
            crate::fault::check(crate::fault::FaultPoint::Swapchain)?;
            let families = [s.device.family, s.device.present_family];
            let mut create_info = vk::SwapchainCreateInfoKHR::default()
                .surface(surface.handle)
                .min_image_count(selection.count)
                .image_format(selection.format.format)
                .image_color_space(selection.format.color_space)
                .image_extent(selection.extent)
                .image_array_layers(1)
                .image_usage(selection.usage)
                .pre_transform(selection.transform)
                .composite_alpha(selection.alpha)
                .present_mode(selection.present_mode)
                .clipped(true)
                .old_swapchain(tracking.old_swapchain());
            if s.device.present_family != s.device.family {
                create_info = create_info
                    .image_sharing_mode(vk::SharingMode::CONCURRENT)
                    .queue_family_indices(&families);
            } else {
                create_info = create_info.image_sharing_mode(vk::SharingMode::EXCLUSIVE);
            }
            s.handle = s.api.create_swapchain(&create_info, None)?;
            for handle in s.api.get_swapchain_images(s.handle)? {
                let image = SwapImage {
                    handle,
                    view: vk::ImageView::null(),
                    finished: Semaphore::new(s.device.clone())?,
                };
                s.images.push(image);
                let image = s.images.last_mut().unwrap();
                #[cfg(feature = "fault-injection")]
                crate::fault::check(crate::fault::FaultPoint::ImageView)?;
                image.view = s.device.raw.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(handle)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(selection.format.format)
                        .subresource_range(color_range()),
                    None,
                )?;
            }
        }
        Ok(s)
    }
}
/// The presenter drops a swapchain once the uses of its images completed and
/// [`PresentTracking`] needs it no longer.
impl Drop for Swapchain {
    fn drop(&mut self) {
        // SAFETY: See the drop contract above.
        unsafe {
            for image in &self.images {
                self.device.raw.destroy_image_view(image.view, None);
            }
            self.api.destroy_swapchain(self.handle, None);
        }
    }
}

/// Owns queue recording and presentation for a borrowed native surface. Images,
/// overlay resources and synchronization objects live until their GPU users finish.
///
/// Every call takes the device's main [`Queue`]. Before the presenter drops,
/// [`Self::drain`] completes its work, which dropping alone cannot do:
///
/// - With or without swapchain maintenance, only `drain` consumes an acquired
///   image that was not rendered, as consuming it takes a queue submission.
/// - Without swapchain maintenance, only `drain` can observe that presents
///   whose images were not acquired again stopped waiting on their semaphores.
///
/// Dropping without `drain` destroys those semaphores and swapchains
/// regardless.
pub struct Presenter<'a> {
    images: Arc<crate::graphics::MemoryAllocationDomain>,
    staging: Arc<crate::graphics::MemoryAllocationDomain>,
    surface: SurfaceRef<'a>,
    swapchain: Option<Swapchain>,
    slots: Vec<Slot>,
    commands: Commands,
    compositor: Compositor,
    device: Arc<Device>,
    frame: Frame,
    next: usize,
    generation: u64,
    acquired: Option<(usize, usize, Acquisition)>,
    deferred: Option<(bool, bool)>,
    /// Submitted capture awaiting render-fence completion and readback.
    capture_pending: Option<(usize, vk::Extent2D, vk::Format, bool)>,
    lost: bool,
    effects: Option<effects::Effects>,
    composing: Option<effects::Composition>,
    tracking: PresentTracking,
    color_space_passthrough: bool,
    swapchain_dirty: bool,
    game_capture: game_capture::PendingCapture,
}
struct StandalonePresentation;
impl crate::gal::PresentationCommands for StandalonePresentation {
    fn acquired(&mut self, _: &mut Queue) -> Result<()> {
        Ok(())
    }
    fn effect_capture(&mut self, _: &mut Queue) -> Result<()> {
        Ok(())
    }
    fn before_submit(&mut self, _: &mut Queue) -> Result<()> {
        Ok(())
    }
}

impl<'a> Presenter<'a> {
    pub fn new(
        device: &Arc<Device>,
        surface: SurfaceRef<'a>,
        frame: Frame,
        images: Arc<crate::graphics::MemoryAllocationDomain>,
        staging: Arc<crate::graphics::MemoryAllocationDomain>,
    ) -> Result<Self> {
        if !Arc::ptr_eq(&device.instance, surface.instance)
            || !Arc::ptr_eq(device, frame.view.image().device())
            || !Arc::ptr_eq(device, images.device())
            || !Arc::ptr_eq(device, staging.device())
            || images.class() != crate::graphics::MemoryPoolClass::OptimalImage
            || staging.class() != crate::graphics::MemoryPoolClass::Buffer
        {
            return Err(Error::Message(
                "presentation resources belong to different Vulkan devices/instances".into(),
            ));
        }
        let slots = (0..SLOTS)
            .map(|_| Slot::new(device.clone()))
            .collect::<Result<Vec<_>>>()?;
        let commands = Commands::light(device)?;
        // These shader objects and descriptors are independent of swapchain format
        // and extent. Prepare them once before any frame can be recorded.
        let compositor = Compositor::new(device.clone())?;
        Ok(Self {
            images,
            staging,
            surface,
            swapchain: None,
            slots,
            commands,
            compositor,
            device: device.clone(),
            frame,
            next: 0,
            generation: 0,
            acquired: None,
            deferred: None,
            capture_pending: None,
            lost: false,
            effects: None,
            composing: None,
            tracking: PresentTracking::new(device),
            color_space_passthrough: false,
            swapchain_dirty: false,
            game_capture: game_capture::PendingCapture::default(),
        })
    }
    pub fn set_frame(&mut self, frame: Frame) -> Result<()> {
        if !Arc::ptr_eq(&self.device, frame.view.image().device()) {
            return Err(Error::Message(
                "frame belongs to another Vulkan device".into(),
            ));
        }
        self.frame = frame;
        Ok(())
    }
    /// Leaves the bottom `share` of the target's height, rounded as
    /// [`crate::game_rows`] rounds it, to the overlay: the game image fits
    /// in the rows above. 0 gives the game the whole target.
    pub fn reserve_bottom(&mut self, share: f32) {
        debug_assert!((0.0..1.0).contains(&share), "reserved share {share}");
        self.compositor.set_bottom_share(share);
    }
    /// Prepare effects on the existing shader workers. The native renderer owns
    /// the compiler independently of diagnostic clients and closes it at teardown.
    pub fn set_postprocessing(
        &mut self,
        compiler: Arc<crate::compute::ComputeCompiler>,
        settings: PresentationSettings,
    ) -> Result<()> {
        if compiler
            .native_device()
            .is_none_or(|device| !Arc::ptr_eq(device, &self.device))
        {
            return Err(Error::Unsupported("foreign presentation effects owner"));
        }
        if let Some(effects) = &mut self.effects {
            if !Arc::ptr_eq(&effects.compiler, &compiler) {
                return Err(Error::Unsupported("replacement presentation effects owner"));
            }
            effects.configure(settings)
        } else {
            self.effects = Some(effects::Effects::new(
                compiler,
                settings,
                self.images.clone(),
                self.staging.clone(),
            )?);
            Ok(())
        }
    }
    pub fn postprocessing_status(&self) -> PresentationEffectStatus {
        self.effects
            .as_ref()
            .map_or(PresentationEffectStatus::Disabled, effects::Effects::status)
    }
    pub fn postprocessing_pending(&self) -> bool {
        self.effects.as_ref().is_some_and(effects::Effects::pending)
    }
    pub fn generation(&self) -> u64 {
        self.generation
    }
    /// Request advertised B8 UNORM passthrough. The next new presentation returns
    /// Recreate, after any retained rendered frame or capture completes. Calling
    /// this with the current value also requires a fresh surface query.
    pub fn set_color_space_passthrough(&mut self, enabled: bool) {
        self.color_space_passthrough = enabled;
        self.swapchain_dirty = true;
    }
    pub fn extent(&self) -> Option<[u32; 2]> {
        self.swapchain
            .as_ref()
            .map(|s| [s.selection.extent.width, s.selection.extent.height])
    }
    /// How the current frame is drawn on the swapchain; none before the
    /// swapchain exists.
    pub fn game_picture(&self) -> Option<GamePicture> {
        self.extent()
            .map(|extent| self.compositor.game_picture(&self.frame, extent))
    }
    /// An acquired frame or capture still needs completion. The next presentation
    /// call may finish it without recording the current frame or overlay.
    pub fn frame_pending(&self) -> bool {
        self.deferred.is_some() || self.capture_pending.is_some()
    }
    /// Release completed frame owners before reserving another game snapshot.
    /// Active acquisition and capture slots keep their existing synchronization.
    pub fn retire_ready_frames(&mut self) -> Result<()> {
        for (index, slot) in self.slots.iter_mut().enumerate() {
            if self.acquired.is_some_and(|(active, _, _)| active == index)
                || self
                    .capture_pending
                    .is_some_and(|(capture, _, _, _)| capture == index)
            {
                continue;
            }
            let _ = slot.retire()?;
        }
        Ok(())
    }
    pub fn resize(&mut self, queue: &mut Queue, size: [u32; 2], vsync: bool) -> Result<()> {
        self.drain_frames(queue)?;
        self.recreate(size, vsync)
    }
    /// Advance resize without waiting for a render, acquire or WSI fence.
    pub fn try_resize(&mut self, queue: &mut Queue, size: [u32; 2], vsync: bool) -> Result<bool> {
        if self.deferred.is_some() || self.capture_pending.is_some() {
            return Ok(false);
        }
        if !self.try_drain(queue)? {
            return Ok(false);
        }
        self.recreate(size, vsync)?;
        Ok(true)
    }
    /// Finish an acquired frame or capture before resize, without starting a new frame.
    pub fn try_finish_present(
        &mut self,
        queue: &mut Queue,
        overlay: Option<&mut dyn Overlay>,
    ) -> Result<Option<PresentOutcome>> {
        if self.deferred.is_none() && self.capture_pending.is_none() {
            return Ok(None);
        }
        self.try_present(queue, overlay, false).map(Some)
    }
    /// Replaces the swapchain after the GPU finished the presenter's frames.
    fn recreate(&mut self, size: [u32; 2], vsync: bool) -> Result<()> {
        self.tracking.replace(self.swapchain.take());
        if size.contains(&0) {
            self.swapchain_dirty = false;
            return Ok(());
        }
        let device = &self.device;
        let api = ash::khr::surface::Instance::new(&device.instance.entry, &device.instance.raw);
        let caps = unsafe {
            api.get_physical_device_surface_capabilities(device.physical, self.surface.handle)
        }?;
        let formats = unsafe {
            api.get_physical_device_surface_formats(device.physical, self.surface.handle)
        }?;
        #[cfg(feature = "fault-injection")]
        let formats = if crate::fault::take(crate::fault::FaultPoint::UnormSurface) {
            formats
                .into_iter()
                .filter(|format| {
                    matches!(
                        format.format,
                        vk::Format::B8G8R8A8_UNORM | vk::Format::R8G8B8A8_UNORM
                    )
                })
                .collect()
        } else {
            formats
        };
        #[cfg(feature = "fault-injection")]
        let formats = if crate::fault::take(crate::fault::FaultPoint::SrgbSurface) {
            formats
                .into_iter()
                .filter(|format| {
                    matches!(
                        format.format,
                        vk::Format::B8G8R8A8_SRGB | vk::Format::R8G8B8A8_SRGB
                    )
                })
                .collect()
        } else {
            formats
        };
        let modes = unsafe {
            api.get_physical_device_surface_present_modes(device.physical, self.surface.handle)
        }?;
        if let Some(selection) = select_with_color_space(
            &caps,
            &formats,
            &modes,
            size,
            vsync,
            self.color_space_passthrough,
        )? {
            if !vsync && selection.present_mode == vk::PresentModeKHR::FIFO {
                eprintln!("presentation: immediate/mailbox unavailable; using FIFO");
            }
            let swapchain =
                Swapchain::new(device.clone(), self.surface, selection, &mut self.tracking)?;
            self.tracking.swapchain_created(swapchain.images.len())?;
            self.swapchain = Some(swapchain);
            self.generation += 1;
        }
        self.swapchain_dirty = false;
        Ok(())
    }
    /// Present after preceding renderer commands have been submitted on `queue`.
    pub fn present(
        &mut self,
        queue: &mut Queue,
        overlay: Option<&mut dyn Overlay>,
        capture: bool,
    ) -> Result<PresentOutcome> {
        self.present_with_main(queue, overlay, capture, &mut StandalonePresentation, |_| {
            Ok(())
        })
    }
    /// Delivers completed game pixels before scaling.
    pub fn present_with_main(
        &mut self,
        queue: &mut Queue,
        overlay: Option<&mut dyn Overlay>,
        capture: bool,
        main: &mut impl crate::gal::PresentationCommands,
        mut on_capture: impl FnMut(GameCapture) -> Result<()>,
    ) -> Result<PresentOutcome> {
        if self.lost {
            return Err(vk::Result::ERROR_DEVICE_LOST.into());
        }
        self.check_queue(queue)?;
        let result = self.present_inner(queue, overlay, capture, false, main, &mut on_capture);
        if let Err(error) = &result {
            self.lost = error.is_device_lost();
            if !self.lost {
                self.deferred = None;
                self.abandon(queue)?;
            }
        }
        result
    }
    /// Advance one retained frame without explicitly waiting for GPU or WSI fences.
    /// Presentation waits on the render semaphore; the native WSI call may block.
    /// Capture retries until the rendered pixels are ready for CPU readback.
    /// The caller submits preceding renderer commands on this queue first.
    pub fn try_present(
        &mut self,
        queue: &mut Queue,
        overlay: Option<&mut dyn Overlay>,
        capture: bool,
    ) -> Result<PresentOutcome> {
        self.try_present_with(queue, overlay, capture, &mut |_| Ok(()))
    }
    /// [`Self::try_present`], delivering a requested game capture to `on_capture`.
    fn try_present_with(
        &mut self,
        queue: &mut Queue,
        overlay: Option<&mut dyn Overlay>,
        capture: bool,
        on_capture: &mut impl FnMut(GameCapture) -> Result<()>,
    ) -> Result<PresentOutcome> {
        self.check_queue(queue)?;
        if self.lost {
            return Err(vk::Result::ERROR_DEVICE_LOST.into());
        }
        let result = self.present_inner(
            queue,
            overlay,
            capture,
            true,
            &mut StandalonePresentation,
            on_capture,
        );
        if let Err(error) = &result {
            self.lost = error.is_device_lost();
            if !self.lost {
                self.deferred = None;
                self.try_abandon(queue)?;
            }
        }
        result
    }
    fn present_inner(
        &mut self,
        queue: &mut Queue,
        overlay: Option<&mut dyn Overlay>,
        capture: bool,
        nonblocking: bool,
        main: &mut impl crate::gal::PresentationCommands,
        on_capture: &mut impl FnMut(GameCapture) -> Result<()>,
    ) -> Result<PresentOutcome> {
        if self.capture_pending.is_some() {
            return self.finish_capture(nonblocking);
        }
        if let Some((capture, suboptimal)) = self.deferred
            && matches!(self.acquired, Some((_, _, Acquisition::Rendered)))
        {
            return self.finish_present(queue, capture, suboptimal, nonblocking);
        }
        if self.deferred.is_none() {
            if nonblocking {
                if !self.try_abandon(queue)? {
                    return Ok(PresentOutcome::Retry);
                }
            } else {
                self.abandon(queue)?;
            }
        }
        if self.swapchain_dirty {
            return Ok(PresentOutcome::Recreate);
        }
        let Some(swapchain) = self.swapchain.as_mut() else {
            return Ok(PresentOutcome::Retry);
        };
        let slot = &mut self.slots[self.next];
        let (capture, index, suboptimal) = if let Some((capture, suboptimal)) = self.deferred {
            let (_, index, _) = self.acquired.unwrap();
            (capture, index as u32, suboptimal)
        } else {
            if !slot.retire()? {
                if nonblocking {
                    return Ok(PresentOutcome::Retry);
                }
                slot.finish()?;
            }
            if capture
                && !swapchain
                    .selection
                    .usage
                    .contains(vk::ImageUsageFlags::TRANSFER_SRC)
            {
                return Err(Error::Unsupported("swapchain pixel readback"));
            }
            #[cfg(feature = "fault-injection")]
            {
                if crate::fault::take(crate::fault::FaultPoint::AcquireTimeout) {
                    return Ok(PresentOutcome::Retry);
                }
                if crate::fault::take(crate::fault::FaultPoint::AcquireOutOfDate) {
                    return Ok(PresentOutcome::Recreate);
                }
            }
            self.tracking.acquiring(self.next);
            // SAFETY: The live swapchain belongs to this device. The slot's
            // semaphore is unsignaled with no pending operation: slot
            // retirement observed the render fence of the submission that
            // waited on its previous acquisition, and an acquisition that
            // does not succeed leaves it untouched.
            let (index, suboptimal) = match unsafe {
                swapchain.api.acquire_next_image(
                    swapchain.handle,
                    if nonblocking { 1_000_000 } else { u64::MAX },
                    slot.acquire.handle,
                    vk::Fence::null(),
                )
            } {
                Ok(value) => value,
                Err(vk::Result::TIMEOUT | vk::Result::NOT_READY) => {
                    return Ok(PresentOutcome::Retry);
                }
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => return Ok(PresentOutcome::Recreate),
                Err(error) => return Err(error.into()),
            };
            self.acquired = Some((self.next, index as usize, Acquisition::Acquired));
            self.deferred = Some((capture, suboptimal));
            main.acquired(queue)?;
            (capture, index, suboptimal)
        };
        if self.composing.is_none() {
            // Reusable effect output for this slot cannot be overwritten until
            // its previous composition fence has completed.
            if !self.slots[self.next].retire()? {
                if nonblocking {
                    return Ok(PresentOutcome::Retry);
                }
                self.slots[self.next].finish()?;
            }
        }
        let swapchain = self.swapchain.as_mut().unwrap();
        let extent = [
            swapchain.selection.extent.width,
            swapchain.selection.extent.height,
        ];
        let game_area = self.compositor.game_area(extent);
        let target_format = swapchain.selection.format.format;
        let mut target = recording::FrameRecording {
            device: &self.device,
            compositor: &mut self.compositor,
            staging: &self.staging,
            command: self.commands.buffers[self.next],
            slot: &mut self.slots[self.next],
            image: &mut swapchain.images[index as usize],
            image_index: index as usize,
            tracking: &mut self.tracking,
            selection: &swapchain.selection,
            slot_index: self.next,
            generation: self.generation,
            capture,
            nonblocking,
            overlay,
            main,
        };
        if self.composing.is_none()
            || matches!(self.composing, Some(effects::Composition::Prepared { .. }))
        {
            let (frame, stage) = match self.composing.take() {
                Some(effects::Composition::Prepared { frame, settings }) => {
                    (frame, effects::Stage::Prepared { settings })
                }
                None => (
                    self.frame.clone(),
                    effects::Stage::Compose {
                        capture: self.game_capture.requested(),
                    },
                ),
                _ => unreachable!(),
            };
            self.composing = if let Some(effects) = &mut self.effects {
                effects.frame(
                    queue,
                    frame,
                    game_area,
                    target_format,
                    self.next,
                    stage,
                    &mut target,
                )?
            } else {
                Some(effects::Composition::Ready(frame))
            };
            if self.composing.is_none() {
                return Ok(PresentOutcome::Retry);
            }
        }
        if let Some(effects::Composition::Game { frame, effect, .. }) = &self.composing {
            if *effect && !self.effects.as_mut().unwrap().finish_effect(nonblocking)? {
                return Ok(PresentOutcome::Retry);
            }
            if self.game_capture.requested() {
                self.game_capture.admit(frame, queue)?;
            }
            if !self.game_capture.advance(nonblocking, on_capture)? {
                return Ok(PresentOutcome::Retry);
            }
            let Some(effects::Composition::Game {
                frame,
                settings,
                scaler,
                ..
            }) = self.composing.take()
            else {
                unreachable!();
            };
            self.composing = self.effects.as_mut().unwrap().frame(
                queue,
                frame,
                game_area,
                target_format,
                self.next,
                effects::Stage::Scale { settings, scaler },
                &mut target,
            )?;
        }
        if let Some(effects::Composition::Ready(frame)) = &self.composing {
            if self.game_capture.requested() {
                self.game_capture.admit(frame, queue)?;
            }
            if !self.game_capture.advance(nonblocking, on_capture)? {
                return Ok(PresentOutcome::Retry);
            }
            if !target.ready()? {
                return Ok(PresentOutcome::Retry);
            }
            target.record_frame(queue, frame)?;
            self.composing = Some(effects::Composition::Recorded);
        }
        let Some(effects::Composition::Recorded) = &self.composing else {
            return Ok(PresentOutcome::Retry);
        };
        target.submit(queue)?;
        self.composing = None;
        self.acquired = Some((self.next, index as usize, Acquisition::Rendered));
        self.finish_present(queue, capture, suboptimal, nonblocking)
    }
    fn finish_present(
        &mut self,
        queue: &mut Queue,
        capture: bool,
        suboptimal: bool,
        nonblocking: bool,
    ) -> Result<PresentOutcome> {
        let (slot_index, index, _) = self.acquired.unwrap();
        let slot = &self.slots[slot_index];
        let waits_on_semaphore = self.tracking.present_waits_on_semaphore();
        if (capture || !waits_on_semaphore) && nonblocking && !slot.render.ready()? {
            return Ok(PresentOutcome::Retry);
        }
        let swapchain = self.swapchain.as_mut().unwrap();
        let extent = swapchain.selection.extent;
        let format = swapchain.selection.format.format;
        let image = &mut swapchain.images[index];
        if !waits_on_semaphore {
            // The frame's writes are available once its render fence signals,
            // and a present makes available writes visible to its reads. The
            // signaled `finished` semaphore has no pending operation and is
            // replaced, as no present waits on it.
            if !nonblocking {
                slot.render.wait()?;
            }
            image.finished = Semaphore::new(self.device.clone())?;
        }
        let fences = self.tracking.present_fence(index)?.map(|fence| [fence]);
        let waits = [image.finished.handle];
        let swaps = [swapchain.handle];
        let indices = [index as u32];
        let mut completion = fences
            .as_ref()
            .map(|fences| vk::SwapchainPresentFenceInfoEXT::default().fences(fences));
        let mut info = vk::PresentInfoKHR::default()
            .swapchains(&swaps)
            .image_indices(&indices);
        if waits_on_semaphore {
            info = info.wait_semaphores(&waits);
        }
        if let Some(completion) = &mut completion {
            info = info.push_next(completion);
        }
        #[cfg(feature = "fault-injection")]
        crate::fault::check(crate::fault::FaultPoint::Present)?;
        #[cfg(feature = "fault-injection")]
        crate::fault::present_checkpoint(&self.device, slot.render.handle)?;
        // Slots retain render resources until their fences complete. A present
        // that waits on the render semaphore needs no CPU-observed completion
        // first.
        // SAFETY: The swapchain, image index and semaphore belong to this device, and
        // `with_present_queue` synchronizes the queue for the call.
        let result = queue
            .with_present_queue(|present| unsafe { swapchain.api.queue_present(present, &info) });
        #[cfg(feature = "fault-injection")]
        let result = result.and_then(|suboptimal| {
            if crate::fault::take(crate::fault::FaultPoint::PresentOutOfDate) {
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR)
            } else if crate::fault::take(crate::fault::FaultPoint::PresentSurfaceLost) {
                Err(vk::Result::ERROR_SURFACE_LOST_KHR)
            } else {
                Ok(suboptimal)
            }
        });
        // These WSI errors still enqueue their semaphore waits and present fence.
        let enqueued = result.is_ok()
            || matches!(
                result,
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR
                    | vk::Result::ERROR_SURFACE_LOST_KHR
                    | vk::Result::ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT)
            );
        if enqueued {
            self.tracking.presented(index);
            self.acquired = None;
            self.deferred = None;
        }
        let present_suboptimal = match result {
            Ok(v) => v,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => return Ok(PresentOutcome::Recreate),
            Err(e) => return Err(e.into()),
        };
        let suboptimal = suboptimal || present_suboptimal;
        self.deferred = None;
        self.next = (self.next + 1) % SLOTS;
        if capture {
            self.capture_pending = Some((slot_index, extent, format, suboptimal));
            self.finish_capture(nonblocking)
        } else {
            Ok(PresentOutcome::Presented {
                capture: None,
                suboptimal,
            })
        }
    }
    fn finish_capture(&mut self, nonblocking: bool) -> Result<PresentOutcome> {
        let (slot_index, extent, format, suboptimal) = self.capture_pending.unwrap();
        let slot = &self.slots[slot_index];
        if nonblocking {
            if !slot.render.ready()? {
                return Ok(PresentOutcome::Retry);
            }
        } else {
            slot.render.wait()?;
        }
        let mut rgba = slot.capture.as_ref().unwrap().staging_buffer().read()?;
        if matches!(
            format,
            vk::Format::B8G8R8A8_SRGB | vk::Format::B8G8R8A8_UNORM
        ) {
            for pixel in rgba.chunks_exact_mut(4) {
                pixel.swap(0, 2);
            }
        }
        self.capture_pending = None;
        Ok(PresentOutcome::Presented {
            capture: Some(Capture {
                width: extent.width,
                height: extent.height,
                rgba,
            }),
            suboptimal,
        })
    }
    fn try_abandon(&mut self, queue: &mut Queue) -> Result<bool> {
        self.abandon_inner(queue, true)
    }
    fn abandon(&mut self, queue: &mut Queue) -> Result<()> {
        self.abandon_inner(queue, false).map(|_| ())
    }
    fn abandon_inner(&mut self, queue: &mut Queue, nonblocking: bool) -> Result<bool> {
        self.check_queue(queue)?;
        let Some((slot_index, image_index, stage)) = self.acquired else {
            return Ok(true);
        };
        let slot = &mut self.slots[slot_index];
        // The acquisition succeeded, so its semaphore signal operation is
        // pending or done. An acquisition that is not rendered gets an empty
        // submission that waits on it; the render fence then covers both.
        if matches!(stage, Acquisition::Acquired) {
            slot.render.reset()?;
            let waits = [slot.acquire.handle];
            let stages = [vk::PipelineStageFlags::ALL_COMMANDS];
            unsafe {
                self.device.raw.queue_submit(
                    *queue.lock(),
                    &[vk::SubmitInfo::default()
                        .wait_semaphores(&waits)
                        .wait_dst_stage_mask(&stages)],
                    slot.render.handle,
                )
            }?;
            slot.pending = true;
            self.acquired = Some((slot_index, image_index, Acquisition::Consumed));
        }
        if nonblocking {
            if !slot.render.ready()? {
                return Ok(false);
            }
        } else {
            slot.render.wait()?;
        }
        slot.pending = false;
        let swapchain = self.swapchain.as_mut().unwrap();
        if matches!(stage, Acquisition::Rendered) {
            swapchain.images[image_index].finished = Semaphore::new(self.device.clone())?;
            self.acquired = Some((slot_index, image_index, Acquisition::Consumed));
        }
        if !self.tracking.release(swapchain.handle, image_index)? {
            self.swapchain_dirty = true;
        }
        self.acquired = None;
        self.composing = None;
        Ok(true)
    }
    /// Retire ready WSI/render state without waiting; false retains pending owners.
    pub fn try_drain(&mut self, queue: &mut Queue) -> Result<bool> {
        if self.lost {
            return Ok(true);
        }
        self.deferred = None;
        self.capture_pending = None;
        if !self.try_abandon(queue)? {
            return Ok(false);
        }
        for slot in &mut self.slots {
            if !slot.retire()? {
                return Ok(false);
            }
        }
        self.tracking.frames_complete();
        self.tracking.try_presents_complete()
    }
    /// Completes effect dispatches and WSI work that read the guest's frames and
    /// forgets them, so a retired guest's images can be released. The caller
    /// keeps polling the renderer between false results.
    pub fn try_quiesce_guest(&mut self, queue: &mut Queue) -> Result<bool> {
        if let Some(effects) = &mut self.effects
            && !effects.try_quiesce()?
        {
            return Ok(false);
        }
        if !self.try_drain(queue)? {
            return Ok(false);
        }
        self.composing = None;
        self.game_capture = game_capture::PendingCapture::default();
        if let Some(effects) = &mut self.effects {
            effects.reset_source();
        }
        Ok(true)
    }
    /// Completes the presenter's GPU and WSI work; see [`Presenter`].
    pub fn drain(&mut self, queue: &mut Queue) -> Result<()> {
        let frames = self.drain_frames(queue);
        let device_lost = self.lost || frames.as_ref().is_err_and(Error::is_device_lost);
        if device_lost {
            return frames;
        }
        let presents = self.tracking.wait_for_present_queue_idle(queue);
        frames.and(presents)
    }
    /// Completes the frames and the presents that replacing the swapchain
    /// needs complete.
    fn drain_frames(&mut self, queue: &mut Queue) -> Result<()> {
        if self.lost {
            return Ok(());
        }
        self.deferred = None;
        self.capture_pending = None;
        self.abandon(queue)?;
        for slot in &mut self.slots {
            slot.finish()?;
        }
        self.tracking.frames_complete();
        self.tracking.wait_presents()
    }
    fn check_queue(&self, queue: &Queue) -> Result<()> {
        if !Arc::ptr_eq(&self.device, queue.device()) {
            return Err(Error::Unsupported("foreign presentation queue"));
        }
        Ok(())
    }
    fn terminal_drain(&mut self) -> Result<()> {
        if self.lost {
            return Ok(());
        }
        // No semaphore or acquired image is reused during destruction. The
        // swapchain can be destroyed after every acquire/render/present use
        // that the presenter can observe completes; terminal teardown needs no
        // release or queue submission. Without a queue it cannot consume an
        // acquisition that was not rendered: only a preceding `drain` observes
        // that acquisition's completion.
        if let Some((slot, _, stage)) = self.acquired {
            if !matches!(stage, Acquisition::Acquired) {
                self.slots[slot].render.wait()?;
            }
            self.acquired = None;
        }
        for slot in &mut self.slots {
            slot.finish()?;
        }
        self.tracking.wait_presents()
    }
}
impl Drop for Presenter<'_> {
    fn drop(&mut self) {
        complete_before_drop(|| self.terminal_drain());
    }
}
