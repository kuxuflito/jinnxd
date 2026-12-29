use super::{
    guest_window::{self, GuestPresentation, StoppingWindow},
    status_bar::WindowStatusBar,
    *,
};
use crate::{
    GuestControl, GuestRuntime, exit::exit_with_threads_left_running, guest::teardown::GuestSession,
};
use jinnxd_vulkan::gal::{ImageCrop, RenderLoop, WindowPresenter};

struct NativeWindow<'surface, 'host> {
    presenter: Presenter<'surface>,
    compiler: Arc<jinnxd_vulkan::compute::ComputeCompiler>,
    mailbox: &'host Arc<Mailbox>,
    control: GuestControl,
    options: &'host Options,
    status_bar: Option<WindowStatusBar>,
    size: [u32; 2],
    vsync: bool,
    frames: u64,
    /// When the guest last presented.
    last_frame: Instant,
    renderdoc: Option<&'host mut jinnxd_vulkan::RenderDocCapture<'surface>>,
    capturing: bool,
    /// The guest's frames are presented; its teardown turns this off.
    presenting: bool,
}
impl<'surface> GuestPresentation<'surface> for NativeWindow<'surface, '_> {
    fn presenter(&mut self) -> &mut Presenter<'surface> {
        &mut self.presenter
    }
}
impl WindowPresenter for NativeWindow<'_, '_> {
    fn drain(&mut self, queue: &mut jinnxd_vulkan::Queue) -> Result<()> {
        self.presenter.drain(queue)
    }

    fn present(
        &mut self,
        queue: &mut jinnxd_vulkan::Queue,
        main: &mut impl jinnxd_vulkan::gal::PresentationCommands,
        texture: Arc<jinnxd_vulkan::graphics::ImageView>,
        crop: ImageCrop,
        swap: Box<dyn FnOnce() + Send>,
    ) -> Result<()> {
        if !self.presenting {
            swap();
            return Ok(());
        }
        // A zero extent cannot back a swapchain, so presentation waits for a
        // valid size. An occluded window with a valid extent presents normally.
        let mut state = self.mailbox.state.lock().unwrap_or_else(|e| e.into_inner());
        while !state.stop && state.size.contains(&0) {
            state = self
                .mailbox
                .wake
                .wait(state)
                .unwrap_or_else(|e| e.into_inner());
        }
        if state.stop {
            drop(state);
            swap();
            return Ok(());
        }
        let size = state.size;
        state.dirty = false;
        drop(state);
        let (_, capture, settings) = self.control.take();
        if let Some(settings) = settings {
            self.presenter
                .set_postprocessing(self.compiler.clone(), settings)?;
        }
        if capture {
            self.presenter.request_game_capture();
        }
        let mut resize = self.size != size;
        if let Some(vsync) = self.control.take_vsync() {
            self.vsync = vsync;
            resize = true;
        }
        if resize {
            self.presenter.resize(queue, size, self.vsync)?;
            self.size = size;
        }
        let frame = Frame::new(
            texture,
            [
                crop.left as u32,
                crop.top as u32,
                (crop.right - crop.left) as u32,
                (crop.bottom - crop.top) as u32,
            ],
            [crop.flip_x, crop.flip_y],
        )?
        .with_aspect(if crop.is_stretched {
            jinnxd_vulkan::Aspect::Stretch
        } else {
            jinnxd_vulkan::Aspect::Proportions {
                width: crop.aspect_ratio_x,
                height: crop.aspect_ratio_y,
            }
        })?;
        self.presenter.set_frame(frame)?;
        loop {
            let overlay = match &mut self.status_bar {
                Some(bar) => bar.overlay(size, self.presenter.frame_pending())?,
                None => None,
            };
            match self
                .presenter
                .present_with_main(queue, overlay, false, main, |capture| {
                    self.control.deliver_capture(&capture);
                    let exported = self
                        .options
                        .capture
                        .as_deref()
                        .map_or(Ok(()), |path| write_game_capture(path, &capture));
                    self.control.deliver_owned_capture(capture, Box::new(drop));
                    exported?;
                    Ok(())
                })? {
                PresentOutcome::Recreate => self.presenter.resize(queue, size, self.vsync)?,
                PresentOutcome::Retry => continue,
                PresentOutcome::Presented { suboptimal, .. } => {
                    self.frames = self.frames.saturating_add(1);
                    if self.frames == 1 {
                        drop(self.control.confirm_first_frame());
                    }
                    self.last_frame = Instant::now();
                    if let Some(bar) = &mut self.status_bar {
                        bar.presented();
                    }
                    if let Some(events) = &self.options.frame_events {
                        events.record().map_err(Error::FrameEvents)?;
                    }
                    self.mailbox.update(|state| {
                        state.touch_aspect = (!crop.is_stretched)
                            .then_some(crop.aspect_ratio_x / crop.aspect_ratio_y)
                    });
                    swap();
                    if self.capturing {
                        if !self.renderdoc.as_mut().expect("capture owner").end() {
                            return Err(Error::Message("RenderDoc failed to end capture".into()));
                        }
                        self.capturing = false;
                    }
                    if suboptimal {
                        self.size = [0, 0];
                    }
                    if self
                        .options
                        .frames
                        .is_some_and(|limit| self.frames >= u64::from(limit))
                    {
                        self.mailbox.update(|state| state.stop = true);
                    }
                    return Ok(());
                }
            }
        }
    }
}

impl NativeWindow<'_, '_> {
    /// Follows the status bar and, while the guest does not present,
    /// presents what the bar shows anew over the guest's last frame.
    /// Returns when the bar next needs the render loop, none while it needs
    /// nothing but the guest's frames.
    fn follow_status_bar(&mut self, consumer: &mut RenderLoop) -> Result<Option<Instant>> {
        let Self {
            presenter,
            mailbox,
            control,
            status_bar: Some(bar),
            size: presented_size,
            vsync,
            frames,
            last_frame,
            ..
        } = self
        else {
            return Ok(None);
        };
        let presented = *frames > 0;
        let Some(mut due) = bar.follow(presented, presenter, mailbox)? else {
            return Ok(None);
        };
        let size = {
            let state = mailbox.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.stop {
                return Ok(None);
            }
            state.size
        };
        if size.contains(&0) || !bar.outdated(size) {
            return Ok(Some(due));
        }
        let carried_until = *last_frame + GUEST_FRAME_GAP;
        if !control.paused() && Instant::now() < carried_until {
            return Ok(Some(due.min(carried_until)));
        }
        consumer.with_queue(|queue| {
            if *presented_size != size {
                presenter.resize(queue, size, *vsync)?;
                *presented_size = size;
                // The game image's shown size follows the new swapchain.
                if let Some(next) = bar.follow(presented, presenter, mailbox)? {
                    due = due.min(next);
                }
            }
            present_status_bar(queue, presenter, bar, presented_size, size, *vsync)
        })?;
        Ok(Some(due))
    }
}

/// Presents the guest's last frame with the bar's current drawing in a
/// window `size` pixels large, until a present shows that drawing: one that
/// only finishes a pending frame shows what that frame recorded. The
/// swapchain has `size` already; a suboptimal present clears
/// `presented_size` so that the next one makes it again.
fn present_status_bar(
    queue: &mut jinnxd_vulkan::Queue,
    presenter: &mut Presenter<'_>,
    bar: &mut WindowStatusBar,
    presented_size: &mut [u32; 2],
    size: [u32; 2],
    vsync: bool,
) -> Result<()> {
    loop {
        let overlay = bar.overlay(size, presenter.frame_pending())?;
        match presenter.present(queue, overlay, false)? {
            PresentOutcome::Recreate => presenter.resize(queue, size, vsync)?,
            PresentOutcome::Retry => {}
            PresentOutcome::Presented { suboptimal, .. } => {
                bar.presented();
                if suboptimal {
                    *presented_size = [0, 0];
                }
                if suboptimal || !bar.outdated(size) {
                    return Ok(());
                }
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "the launch's render owner hands over each window owner it created"
)]
pub(super) fn render_guest<'surface>(
    mailbox: &Arc<Mailbox>,
    options: &Options,
    input: Option<input_loop::SessionInput>,
    runtime: GuestRuntime,
    mut consumer: RenderLoop,
    mut presenter: Presenter<'surface>,
    background: Frame,
    status_bar: Option<WindowStatusBar>,
    profile: &AllocationProfile,
    mut renderdoc: Option<jinnxd_vulkan::RenderDocCapture<'surface>>,
) -> Result<()> {
    let control = runtime.control.clone();
    let compiler = runtime.executor.shared_compiler();
    let statistics = runtime.statistics.clone();
    let mut performance = statistics.window();
    presenter.set_postprocessing(compiler.clone(), options.presentation)?;
    presenter.set_color_space_passthrough(options.color_space_passthrough);
    mailbox
        .render_thread
        .set(thread::current())
        .map_err(|_| Error::Unsupported("guest render owner already bound"))?;
    let mut session = GuestSession::start(runtime, mailbox.waker());
    let capturing = if let Some(controller) = &mut renderdoc {
        controller.start(options.renderdoc.as_deref().expect("capture prefix"))?
    } else {
        false
    };
    let mut native = NativeWindow {
        presenter,
        compiler: compiler.clone(),
        mailbox,
        control,
        options,
        status_bar,
        size: [0, 0],
        vsync: options.vsync,
        frames: 0,
        last_frame: Instant::now(),
        renderdoc: renderdoc.as_mut(),
        capturing,
        presenting: true,
    };
    let rendering: Result<()> = (|| {
        loop {
            if mailbox.state.lock().unwrap_or_else(|e| e.into_inner()).stop
                || session.poll().is_some()
                || !consumer.poll(&mut native)?
            {
                return Ok(());
            }
            // GAL commands, native completions and session reports unpark
            // this same consumer. The host mailbox unparks it for
            // window/control/stop changes.
            match native.follow_status_bar(&mut consumer)? {
                Some(due) => thread::park_timeout(due.saturating_duration_since(Instant::now())),
                None => thread::park(),
            }
        }
    })();
    if let Err(error) = &rendering {
        log::error!(target: "Gpu", "Render loop failed: {error}");
    }
    // Stop producers: the guest's input, its presentation, then its threads.
    let detached = input.map_or(Ok(()), |input| input.detach(mailbox));
    if let Err(error) = &detached {
        log::error!(target: "Hid", "Couldn't detach the game's input: {error}");
    }
    native.presenting = false;
    let mut window = StoppingWindow::new(&mut consumer, &mut native, &background);
    let outcome = session.stop().run_to_end(&mut window);
    let stopped = window.rendered;
    if outcome.threads_left_running {
        exit_with_threads_left_running();
    }
    let frames = native.frames;
    let closed = guest_window::finish_then_release(outcome.guest_memory, || {
        let closed = guest_window::close_renderer(&mut consumer, &mut native);
        drop(native);
        closed
    });
    compiler.shutdown_shared();
    rendering?;
    stopped?;
    if let Some(failure) = outcome.failure {
        return Err(Error::Session(Box::new(failure)));
    }
    closed?;
    if let Err(error) = profile.close() {
        eprintln!("allocation profile not saved: {error}");
    }
    // The whole run's figures.
    let metrics = performance.advance(&statistics);
    eprintln!(
        "game: {:.2} FPS, FIFO: {:.2}%",
        metrics.game_fps, metrics.fifo_percent
    );
    eprintln!("presentation: {frames} guest frames");
    Ok(())
}

pub(super) fn write_game_capture(
    path: &std::path::Path,
    capture: &jinnxd_vulkan::GameCapture,
) -> Result<()> {
    // Source capture retains native byte order. PPM export applies the captured
    // flips and color conversion once, independently of host letterboxing/UI.
    use ash::vk;
    let bpp = match capture.format {
        vk::Format::R8G8B8A8_UNORM
        | vk::Format::R8G8B8A8_SRGB
        | vk::Format::B8G8R8A8_UNORM
        | vk::Format::B8G8R8A8_SRGB => 4,
        vk::Format::R5G6B5_UNORM_PACK16
        | vk::Format::B5G6R5_UNORM_PACK16
        | vk::Format::R4G4B4A4_UNORM_PACK16 => 2,
        _ => return Err(Error::Unsupported("game capture export format")),
    };
    let file = std::fs::File::create(path)
        .map_err(|e| Error::Message(format!("capture {}: {e}", path.display())))?;
    let mut file = std::io::BufWriter::new(file);
    write!(file, "P6\n{} {}\n255\n", capture.width, capture.height)
        .map_err(|e| Error::Message(e.to_string()))?;
    for y in 0..capture.height {
        let sy = if capture.flip_y {
            capture.height - 1 - y
        } else {
            y
        };
        for x in 0..capture.width {
            let sx = if capture.flip_x {
                capture.width - 1 - x
            } else {
                x
            };
            let offset = (sy as usize * capture.width as usize + sx as usize) * bpp;
            let bytes = &capture.data()[offset..offset + bpp];
            let pixel = if bpp == 4 {
                let mut pixel: [u8; 4] = bytes.try_into().unwrap();
                if matches!(
                    capture.format,
                    vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB
                ) {
                    pixel.swap(0, 2);
                }
                pixel
            } else {
                let word = u16::from_le_bytes(bytes.try_into().unwrap());
                if capture.format == vk::Format::R4G4B4A4_UNORM_PACK16 {
                    [
                        (word >> 12) as u8 * 17,
                        ((word >> 8) & 15) as u8 * 17,
                        ((word >> 4) & 15) as u8 * 17,
                        (word & 15) as u8 * 17,
                    ]
                } else {
                    let mut pixel = [
                        (((word >> 11) & 31) * 255 / 31) as u8,
                        (((word >> 5) & 63) * 255 / 63) as u8,
                        ((word & 31) * 255 / 31) as u8,
                        255,
                    ];
                    if capture.format == vk::Format::B5G6R5_UNORM_PACK16 {
                        pixel.swap(0, 2);
                    }
                    pixel
                }
            };
            file.write_all(&pixel[..3])
                .map_err(|e| Error::Message(e.to_string()))?;
        }
    }
    file.flush().map_err(|e| Error::Message(e.to_string()))
}
