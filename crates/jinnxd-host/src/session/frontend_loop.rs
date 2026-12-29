//! The persistent frontend: one GAL renderer, render loop, presenter and
//! shared compiler for the window's whole lifetime. Each guest gets the
//! renderer's one producer and its own GPU.MainThread; retiring a guest
//! returns the renderer to the frontend, which presents its menu with the
//! renderer's queue meanwhile and keeps the next producer until a launch.
use super::{
    guest_window::{self, GuestPresentation, StoppingWindow},
    input_loop::{ControlBinding, SessionInput},
    status_bar::{Band, StatusPlacement, StatusSampler},
    *,
};
use crate::{
    AttachFailure, GuestControl, GuestNative,
    burning_tile::{BurningTile, Scene},
    exit::exit_with_threads_left_running,
    frontend::{
        Frontend, GuestPreparation, LaunchError, PreparationStatus, PreparedGuest, StatusBarChoice,
    },
    guest::{
        failure::{SessionFailure, SessionThread, ThreadStage, install_panic_order, run_stage},
        teardown::{Ending, GuestSession, Outcome, Step, Stopping},
    },
    native_input::{ControllerEvent, InputError, NavigationEvent},
    ui::{
        Departure, Document, FrontendAction, FrontendUpdate, GameOperation, GameStatus,
        WindowState, frontend::FrontendPage,
    },
};
use jinnxd_vulkan::gal::{GalProducer, ImageCrop, RenderLoop, WindowPresenter};
use std::sync::mpsc::{self, Receiver, SyncSender, TryRecvError};

/// Over a running game only the pause chord reaches the frontend, plus the
/// releases and resets that end held frontend input.
pub(super) fn route_navigation(captured: bool, event: NavigationEvent) -> bool {
    captured
        || matches!(
            event,
            NavigationEvent::PauseChord | NavigationEvent::Release(_) | NavigationEvent::Reset
        )
}

/// How long a screenshot waits for a frame to capture.
const SCREENSHOT_TIMEOUT: Duration = Duration::from_secs(10);
/// How long a refused preparation may take to end before it is left behind.
const PREPARATION_END: Duration = Duration::from_secs(10);

/// A launch waiting for the running guest to retire.
enum AfterStop {
    /// A requested game, with a selector owned by an initial startup request.
    Launch {
        entry: crate::ui::Entry,
        application_id: Option<u64>,
    },
    /// The running game again, as its restart request asks
    /// (`ActiveGuest::next_launch`).
    Restart,
}
/// Where an attached guest's session stands.
enum GuestState {
    Running(GuestSession),
    /// Stopped; its teardown advances once per loop pass.
    Stopping(Stopping),
}
struct ActiveGuest {
    /// Taken only while the frontend moves the session to its next stage.
    session: Option<GuestState>,
    control: Arc<dyn crate::ShellGuestControl>,
    native_control: GuestControl,
    entry: crate::ui::Entry,
    next_launch: Box<dyn FnOnce() -> std::result::Result<Option<GuestPreparation>, String> + Send>,
    actions: crate::ActionSink,
    turbo_percent: u32,
    /// The status last reported to the menu.
    status: Option<GameStatus>,
    /// When a pending screenshot gives up waiting for a frame.
    screenshot: Option<Instant>,
    /// The turbo a pending Turbo operation waits for the runtime to apply.
    turbo_request: Option<bool>,
    /// The mode, docked when true, a pending Console mode operation waits
    /// for the runtime to apply.
    docked_request: Option<bool>,
    pause: bool,
    frame_ready: bool,
    /// What the status bar shows, when the game shows it.
    status_bar: Option<StatusSampler>,
}
impl ActiveGuest {
    fn running(&self) -> bool {
        matches!(self.session, Some(GuestState::Running(_)))
    }
}

/// Returns the memory a retired game freed to the system. It takes a thread of
/// its own, because the walk over that memory would hold up the library's
/// frames.
fn start_allocator_trim() {
    jinnxd_common::allocator::keep_freed_memory();
    let started = thread::Builder::new()
        .name("Allocator.Trim".into())
        .spawn(jinnxd_common::allocator::trim_allocator);
    if let Err(error) = started {
        log::warn!(target: "Application", "Couldn't return the game's memory to the system: {error}");
    }
}

/// A prepared game, a launch error to show, or the failure of the thread that
/// prepared it.
type Prepared =
    std::result::Result<std::result::Result<PreparedGuest, LaunchError>, SessionFailure>;

/// A preparation job on its own thread. The thread keeps its result until the
/// frontend takes it, and drops a result the frontend refuses itself.
struct Preparation {
    status: Arc<PreparationStatus>,
    /// The result while the frontend wants it; dropping the receiver refuses
    /// the result.
    result: Option<Receiver<Prepared>>,
    /// Gives a taken result that cannot be attached back to the thread.
    returned: Option<SyncSender<PreparedGuest>>,
    /// The thread drops a game given back to it.
    dropping: bool,
    /// Returns whether the drop of a refused game ended all its threads.
    worker: Option<thread::JoinHandle<bool>>,
    /// The drop of a refused game panicked, so service threads it had yet to
    /// stop may still run.
    threads_left_running: bool,
    /// When a refused preparation that has not ended is left behind.
    deadline: Option<Instant>,
}
impl Preparation {
    fn start(job: GuestPreparation, waker: crate::guest::Waker) -> std::io::Result<Self> {
        install_panic_order();
        let status = Arc::new(PreparationStatus::default());
        let shared = status.clone();
        let (send, result) = mpsc::sync_channel(0);
        let (returned, give_back) = mpsc::sync_channel(1);
        let worker = thread::Builder::new()
            .name(SessionThread::Preparation.name().into())
            .spawn(move || {
                let prepared =
                    run_stage(SessionThread::Preparation, ThreadStage::Preparing, || {
                        Ok::<_, std::convert::Infallible>(job(shared))
                    });
                waker();
                // The zero-capacity send ends when the frontend takes the
                // result, or returns it here when the frontend refuses it.
                let refused = match send.send(prepared) {
                    Err(mpsc::SendError(refused)) => Some(refused),
                    Ok(()) => give_back.recv().ok().map(|prepared| Ok(Ok(prepared))),
                };
                run_stage(
                    SessionThread::Preparation,
                    ThreadStage::DroppingSession,
                    || {
                        if let Some(refused) = refused {
                            jinnxd_common::allocator::drop_to_system(refused);
                        }
                        Ok::<_, std::convert::Infallible>(())
                    },
                )
                .is_ok()
            })?;
        Ok(Self {
            status,
            result: Some(result),
            returned: Some(returned),
            dropping: false,
            worker: Some(worker),
            threads_left_running: false,
            deadline: None,
        })
    }
    /// Whether the frontend still wants the result.
    fn wanted(&self) -> bool {
        self.result.is_some()
    }
    /// Refuses the result and tells the job to stop early.
    fn cancel(&mut self) {
        if self.result.take().is_some() {
            self.status.cancel();
            self.deadline = Some(Instant::now() + PREPARATION_END);
        }
    }
    /// The result, once the job has one.
    fn take(&mut self) -> Option<Prepared> {
        let taken = match self.result.as_ref()?.try_recv() {
            Err(TryRecvError::Empty) => return None,
            Ok(prepared) => prepared,
            Err(TryRecvError::Disconnected) => Ok(Err(LaunchError::Failed(
                "The preparation ended without a result.".into(),
            ))),
        };
        self.result = None;
        self.deadline = Some(Instant::now() + PREPARATION_END);
        Some(taken)
    }
    /// Hands a taken result that was not attached back to the thread, which
    /// drops it there.
    fn give_back(&mut self, prepared: PreparedGuest) {
        if let Some(returned) = self.returned.take() {
            // A thread that is gone has dropped its receiver, and the send
            // hands the result back to drop it here.
            drop(returned.send(prepared));
            self.dropping = true;
        }
    }
    /// Joins the thread once it has ended, or leaves one behind past its
    /// deadline: `true` either way. A taken result that was attached lets the
    /// thread end.
    fn finished(&mut self) -> bool {
        if self.result.is_none() {
            self.returned = None;
        }
        let Some(worker) = &self.worker else {
            return true;
        };
        if !worker.is_finished() {
            if self
                .deadline
                .is_none_or(|deadline| Instant::now() < deadline)
            {
                return false;
            }
            log::error!(
                target: "Application",
                "Leaving a preparation behind: {}",
                SessionFailure::timed_out(
                    SessionThread::Preparation,
                    ThreadStage::Preparing,
                    PREPARATION_END
                )
            );
            self.worker = None;
            return true;
        }
        if let Some(worker) = self.worker.take() {
            self.threads_left_running = !worker.join().unwrap_or(false);
        }
        true
    }
}

#[cfg(feature = "test-support")]
struct Identity {
    device: usize,
    compiler: usize,
    renderer: usize,
}
#[cfg(feature = "test-support")]
fn phase(mailbox: &Mailbox, phase: &'static str, identity: &Identity, presenter: &Presenter<'_>) {
    test_support::notify(
        mailbox,
        test_support::Notice::FrontendPhase {
            phase,
            compiler: identity.compiler,
            renderer: identity.renderer,
            device: identity.device,
            presenter: presenter as *const _ as usize,
            generation: presenter.generation(),
        },
    );
}

/// The window owners the frontend borrows from the session.
pub(super) struct Owners<'host> {
    pub mailbox: &'host Arc<Mailbox>,
    pub options: &'host Options,
    /// Attaches and detaches the guests' input.
    pub input: Option<SessionInput>,
    pub profile: &'host AllocationProfile,
    pub frontend: Arc<Frontend>,
    pub proxy: EventLoopProxy<Event>,
}

/// The Vulkan owners the session prepared for the frontend's renderer and
/// presenter.
pub(super) struct Graphics<'surface> {
    pub surface: jinnxd_vulkan::SurfaceRef<'surface>,
    pub queue: jinnxd_vulkan::Queue,
    pub compiler: Arc<jinnxd_vulkan::compute::ComputeCompiler>,
    pub images: Arc<MemoryAllocationDomain>,
    pub staging: Arc<MemoryAllocationDomain>,
    pub renderdoc: Option<jinnxd_vulkan::RenderDocCapture<'surface>>,
}

/// Presentation shared by guest frames, which the render loop presents as
/// their Present commands execute, and by the frontend's own frames.
struct FrontendWindow<'surface, 'host> {
    presenter: Presenter<'surface>,
    compiler: Arc<jinnxd_vulkan::compute::ComputeCompiler>,
    mailbox: &'host Arc<Mailbox>,
    options: &'host Options,
    ui: jinnxd_vulkan::ui::UiRenderer,
    ui_visible: bool,
    /// The guest whose frames are shown; none while no guest runs or while
    /// one retires.
    guest: Option<GuestControl>,
    size: [u32; 2],
    vsync: bool,
    color_space_passthrough: bool,
    recreate: bool,
    /// Frames presented, guest frames among them.
    presented: u64,
    guest_frames: u64,
    confirmed_launch: Option<crate::ConfirmedLaunch>,
    last_guest_frame: Instant,
    /// A game capture reached the guest's capture sinks.
    game_captured: bool,
    screenshot_saved: ScreenshotSaved,
    mist: crate::mist::Mist,
    /// The tile whose game starts, over the mist.
    tile: Option<BurningTile>,
    /// The intro while it shows, over the frontend's frames and the guest's.
    intro: Option<crate::intro::BootIntro>,
}
/// What one present draws under the intro: the mist, the tile of a starting
/// game over it, and the interface over both.
fn under_intro<'a>(
    mist: Option<&'a mut jinnxd_vulkan::mist::MistOverlay<'_>>,
    tile: Option<&'a mut jinnxd_vulkan::ui::BurnOverlay<'_>>,
    ui: Option<&'a mut jinnxd_vulkan::ui::UiRenderer>,
) -> Option<jinnxd_vulkan::OverlayStack<'a>> {
    let mist = mist.map(|mist| mist as &mut dyn Overlay);
    let tile = tile.map(|tile| tile as &mut dyn Overlay);
    jinnxd_vulkan::OverlayStack::new([mist, tile], ui)
}
/// Where the last captured frame was saved, `Some(None)` when it was not.
#[derive(Clone, Default)]
struct ScreenshotSaved(Arc<Mutex<Option<Option<std::path::PathBuf>>>>);
impl ScreenshotSaved {
    fn reply(&self) -> crate::guest::CaptureSaved {
        let slot = self.0.clone();
        Box::new(move |file| *slot.lock().unwrap() = Some(file))
    }
    fn take(&self) -> Option<Option<std::path::PathBuf>> {
        self.0.lock().unwrap().take()
    }
}
impl FrontendWindow<'_, '_> {
    /// Applies a guest's presentation settings, or the frontend's own.
    fn configure(&mut self, guest: Option<&crate::frontend::GuestPresentation>) -> Result<()> {
        let (postprocessing, vsync, passthrough) = guest.map_or(
            (
                self.options.presentation,
                self.options.vsync,
                self.options.color_space_passthrough,
            ),
            |guest| {
                (
                    guest.postprocessing,
                    guest.vsync,
                    guest.color_space_passthrough,
                )
            },
        );
        self.presenter
            .set_postprocessing(self.compiler.clone(), postprocessing)?;
        if passthrough != self.color_space_passthrough {
            self.color_space_passthrough = passthrough;
            self.presenter.set_color_space_passthrough(passthrough);
            self.recreate = true;
        }
        if vsync != self.vsync {
            self.vsync = vsync;
            self.recreate = true;
        }
        Ok(())
    }
}
impl WindowPresenter for FrontendWindow<'_, '_> {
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
        let Some(control) = self.guest.clone() else {
            swap();
            return Ok(());
        };
        // The frontend keeps serving its menu, so a hidden window drops guest
        // frames instead of waiting for a valid size.
        let (size, stop) = {
            let state = self.mailbox.state.lock().unwrap_or_else(|e| e.into_inner());
            (
                if state.suspended { [0, 0] } else { state.size },
                state.stop,
            )
        };
        if stop || size.contains(&0) {
            swap();
            return Ok(());
        }
        let (_, capture, settings) = control.take();
        if let Some(settings) = settings {
            self.presenter
                .set_postprocessing(self.compiler.clone(), settings)?;
        }
        if capture {
            self.presenter.request_game_capture();
        }
        if let Some(vsync) = control.take_vsync() {
            self.vsync = vsync;
            self.recreate = true;
        }
        if self.size != size || self.recreate {
            self.presenter.resize(queue, size, self.vsync)?;
            self.size = size;
            self.recreate = false;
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
        let options = self.options;
        let saved = self.screenshot_saved.clone();
        let mut mist = self.mist.overlay(Instant::now());
        let mut tile = self
            .tile
            .as_ref()
            .map(|tile| tile.overlay(crate::ui::dp_ratio(size)));
        loop {
            let mut next = under_intro(
                mist.as_mut(),
                tile.as_mut(),
                self.ui_visible.then_some(&mut self.ui),
            );
            let mut layers = crate::intro::Layers::new(
                self.intro.as_mut(),
                next.as_mut().map(|next| next as &mut dyn Overlay),
            );
            let overlay = layers.overlay();
            let mut captured = false;
            let outcome =
                self.presenter
                    .present_with_main(queue, overlay, false, main, |capture| {
                        captured = true;
                        control.deliver_capture(&capture);
                        let exported = options.capture.as_deref().map_or(Ok(()), |path| {
                            guest_loop::write_game_capture(path, &capture)
                        });
                        control.deliver_owned_capture(capture, saved.reply());
                        exported
                    })?;
            self.game_captured |= captured;
            match outcome {
                PresentOutcome::Recreate => self.presenter.resize(queue, size, self.vsync)?,
                PresentOutcome::Retry => continue,
                PresentOutcome::Presented { suboptimal, .. } => {
                    self.presented += 1;
                    self.guest_frames += 1;
                    if self.guest_frames == 1 {
                        self.confirmed_launch = control.confirm_first_frame();
                    }
                    if let Some(events) = &self.options.frame_events {
                        events.record().map_err(Error::FrameEvents)?;
                    }
                    self.last_guest_frame = Instant::now();
                    self.mailbox.update(|state| {
                        state.touch_aspect = (!crop.is_stretched)
                            .then_some(crop.aspect_ratio_x / crop.aspect_ratio_y)
                    });
                    swap();
                    self.recreate |= suboptimal;
                    return Ok(());
                }
            }
        }
    }
}

impl<'surface> GuestPresentation<'surface> for FrontendWindow<'surface, '_> {
    fn presenter(&mut self) -> &mut Presenter<'surface> {
        &mut self.presenter
    }
}

pub(super) fn render_frontend(owners: Owners<'_>, graphics: Graphics<'_>) -> Result<()> {
    let profile = owners.profile;
    let mut frontend = FrontendLoop::new(owners, graphics)?;
    let rendering = frontend.run();
    frontend.shut_down(rendering, profile)
}

/// The preparation thread and the launch queued behind it.
#[derive(Default)]
struct Preparations {
    /// The latest preparation, wanted or not, until its thread ends.
    current: Option<Preparation>,
    /// A launch the retired guest asked for, or a game the library launched
    /// over it, started once no preparation thread runs.
    queued_next: Option<(crate::ui::Entry, GuestPreparation)>,
}
impl Preparations {
    /// The preparation whose result is still wanted.
    fn wanted(&self) -> Option<&Preparation> {
        self.current.as_ref().filter(|current| current.wanted())
    }
}

/// The RenderDoc capture of the first attached guest.
#[derive(Default)]
struct RenderDocState<'surface> {
    renderdoc: Option<jinnxd_vulkan::RenderDocCapture<'surface>>,
    capturing: bool,
    attempted: bool,
    finished: bool,
}

#[cfg(feature = "test-support")]
struct TestState {
    identity: Identity,
    pending_capture: Option<PathBuf>,
    last_view: String,
    last_artwork: usize,
}

/// What one loop iteration takes from the mailbox.
struct Tick {
    desired: [u32; 2],
    dirty: bool,
    events: Vec<NavigationEvent>,
    controllers: Vec<ControllerEvent>,
    raw: Vec<Input>,
    host_pause: bool,
    display: crate::platform::WindowDisplay,
    fullscreen: bool,
}

/// The frontend's render thread: its renderer, presentation, menu document
/// and the guest it runs.
struct FrontendLoop<'surface, 'host> {
    native: FrontendWindow<'surface, 'host>,
    consumer: RenderLoop,
    /// The producer waits here between guests; `retire_producer` refills it.
    spare: Option<GalProducer>,
    background: Frame,
    burner: jinnxd_vulkan::ui::BurnRenderer,
    /// The device the frontend's intros draw with.
    device: Arc<jinnxd_vulkan::Device>,
    /// The intro's sound after the hand-over, while its tail plays out.
    intro_sound: Option<crate::intro::Sound>,
    /// The starting game as the intro last followed it.
    launch: crate::intro::Launch,
    /// The running guest's latest load stage.
    load_stage: Option<crate::LoadStage>,
    compiler: Arc<jinnxd_vulkan::compute::ComputeCompiler>,
    mailbox: &'host Arc<Mailbox>,
    options: &'host Options,
    frontend: Arc<Frontend>,
    proxy: EventLoopProxy<Event>,
    input: Option<SessionInput>,
    document: Document,
    active: Option<ActiveGuest>,
    preparations: Preparations,
    /// What starts once the running guest has retired.
    launch_after_stop: Option<AfterStop>,
    /// A precompile job's shader part asked for while the frontend was busy
    /// with a guest; it starts once the frontend is idle.
    deferred_shaders: Option<crate::frontend::services::ShaderPart>,
    explicit_stop: bool,
    /// The running guest's session failure, shown once it has retired.
    failure: Option<SessionFailure>,
    /// The end of a retired guest or a refused preparation left a thread that
    /// may still be running, so the frontend starts no other game and its
    /// close ends the process at once.
    threads_left_running: bool,
    closing: bool,
    redraw: Redraw,
    /// When the frontend's next frame is due while it shows.
    next_frame: Instant,
    /// A refresh came while the frontend shows and its frame is not drawn
    /// yet. Input changes what the next frame shows but never draws one
    /// ahead of the refresh.
    frame_due: bool,
    /// The window's display: the frontend draws once per refresh and lays
    /// out in its pixels.
    display: crate::platform::WindowDisplay,
    initial_notice: bool,
    capture: RenderDocState<'surface>,
    capture_state: bool,
    text_input: bool,
    /// A controller screen watches L + R joins.
    watch_joins: bool,
    /// The mapping sheet's capture as the input owner last heard of it.
    binding_capture: Option<crate::native_input::CaptureRequest>,
    motion_monitor: Option<crate::native_input::MotionRequest>,
    /// The shortcuts the input loop last heard of.
    hotkeys: Option<crate::HotkeyBindings>,
    /// The window is in full screen, as the last tick read.
    fullscreen: bool,
    /// The window's state as the menu last heard it.
    window: WindowState,
    last_preparation_progress: Option<crate::ShaderProgress>,
    /// Whether the status bar shows with the running game, and where.
    status_bar: StatusPlacement,
    /// Where the status bar shows with the running game: the settings at
    /// its launch, then the pause menu's and Settings' changes.
    status_bar_choice: StatusBarChoice,
    /// The window size the bar's current content was last drawn at, while
    /// the frontend draws nothing else; none when that drawing is out of
    /// date.
    status_bar_drawn: Option<[u32; 2]>,
    #[cfg(feature = "test-support")]
    test: TestState,
}
impl<'surface, 'host> FrontendLoop<'surface, 'host> {
    fn new(owners: Owners<'host>, graphics: Graphics<'surface>) -> Result<Self> {
        let Graphics {
            surface,
            mut queue,
            compiler,
            images,
            staging,
            renderdoc,
        } = graphics;
        let Owners {
            mailbox,
            options,
            input,
            profile: _,
            frontend,
            proxy,
        } = owners;
        let device = queue.device().clone();
        let background = images.upload_rgba_for_startup(
            &staging,
            &mut queue,
            [1, 1],
            &super::IDLE_BACKGROUND,
        )?;
        // The idle background fills the window: the translucent backdrop shows
        // what lies under the library, so a letterboxed square would show bars.
        let background =
            Frame::full(background.full_view()?)?.with_aspect(jinnxd_vulkan::Aspect::Stretch)?;
        // One renderer for the frontend's lifetime: its one producer passes
        // from guest to guest, and the presenter records on its queue.
        let (producer, consumer) = jinnxd_vulkan::gal::ThreadedRenderer::with_domains(
            queue,
            compiler.clone(),
            images,
            staging,
        )?;
        let presenter = Presenter::new(
            producer.device(),
            surface,
            background.clone(),
            producer.image_domain().clone(),
            producer.buffer_domain().clone(),
        )?;
        let ui = jinnxd_vulkan::ui::UiRenderer::new(device.clone())?;
        let burner = jinnxd_vulkan::ui::BurnRenderer::new(&ui)?;
        let mut native = FrontendWindow {
            presenter,
            compiler: compiler.clone(),
            mailbox,
            options,
            ui,
            ui_visible: true,
            mist: crate::mist::Mist::new(device.clone(), options.motion_effects)?,
            tile: None,
            guest: None,
            size: [0, 0],
            vsync: options.vsync,
            color_space_passthrough: !options.color_space_passthrough,
            recreate: false,
            presented: 0,
            guest_frames: 0,
            confirmed_launch: None,
            last_guest_frame: Instant::now(),
            game_captured: false,
            screenshot_saved: ScreenshotSaved::default(),
            // The boot intro plays first, then hands over to whatever the
            // frontend shows next.
            intro: options
                .intro
                .then(|| {
                    crate::intro::BootIntro::start(
                        &device,
                        &frontend.assets,
                        jinnxd_vulkan::intro::Opening::Smoke,
                    )
                })
                .flatten(),
        };
        native.configure(None)?;
        mailbox
            .render_thread
            .set(thread::current())
            .map_err(|_| Error::Unsupported("frontend render owner already bound"))?;
        #[cfg(feature = "test-support")]
        let identity = Identity {
            device: Arc::as_ptr(&device) as usize,
            compiler: Arc::as_ptr(&compiler) as usize,
            renderer: &consumer as *const RenderLoop as usize,
        };
        let mut document =
            Document::new_frontend(frontend.assets.clone(), frontend.library.clone())?;
        document.set_motion_effects(options.motion_effects);
        document.frontend_connect(&frontend)?;
        document.frontend_update(FrontendUpdate::Gpu(
            crate::frontend::services::GpuIdentity {
                key: jinnxd_vulkan::compute::shader_binary_key(&device),
                driver: device.hardware().driver.clone(),
                driver_version: device.hardware().driver_version.clone(),
            },
        ))?;
        Ok(Self {
            native,
            consumer,
            spare: Some(producer),
            background,
            burner,
            device,
            intro_sound: None,
            launch: crate::intro::Launch::None,
            load_stage: None,
            compiler,
            mailbox,
            options,
            frontend,
            proxy,
            input,
            document,
            active: None,
            preparations: Preparations::default(),
            launch_after_stop: None,
            deferred_shaders: None,
            explicit_stop: false,
            failure: None,
            threads_left_running: false,
            closing: false,
            redraw: Redraw {
                now: true,
                ..Default::default()
            },
            next_frame: Instant::now(),
            frame_due: false,
            display: Default::default(),
            initial_notice: false,
            capture: RenderDocState {
                renderdoc,
                ..RenderDocState::default()
            },
            capture_state: true,
            text_input: false,
            watch_joins: false,
            binding_capture: None,
            motion_monitor: None,
            hotkeys: None,
            fullscreen: mailbox.fullscreen(),
            window: WindowState::default(),
            last_preparation_progress: None,
            status_bar: StatusPlacement::default(),
            status_bar_choice: StatusBarChoice::default(),
            status_bar_drawn: None,
            #[cfg(feature = "test-support")]
            test: TestState {
                identity,
                pending_capture: None,
                last_view: String::new(),
                last_artwork: 0,
            },
        })
    }

    fn run(&mut self) -> Result<()> {
        loop {
            self.wait();
            let Tick {
                desired,
                dirty,
                events,
                controllers,
                raw,
                host_pause,
                display,
                fullscreen,
            } = self.take_tick();
            self.display = display;
            self.fullscreen = fullscreen;
            self.collect_preparation()?;
            if self.closing {
                self.begin_close();
            }
            if dirty {
                self.redraw.request(self.native.presenter.frame_pending());
            }
            let (raw, events) = match &mut self.native.intro {
                Some(intro) => {
                    self.redraw.request(self.native.presenter.frame_pending());
                    intro.input(raw, events)
                }
                None => (raw, events),
            };
            // The roster stays current whatever takes input.
            if !controllers.is_empty() && self.document.frontend_controllers(controllers)? {
                self.redraw.request(self.native.presenter.frame_pending());
            }
            // A retiring guest takes no input, except that B can cancel the
            // launch waiting for it to end. The menu follows what is held,
            // though: the key that chose Stop game is often released while
            // the game retires, and a key left held would swallow its next
            // press.
            let retiring = self.active.as_ref().is_some_and(|guest| !guest.running());
            if !self.closing && (!retiring || self.launch_after_stop.is_some()) {
                self.handle_input(raw, events)?;
            } else if !self.closing {
                self.document.frontend_held_input(&raw, &events);
            }
            if let Some(prepared) = self
                .preparations
                .current
                .as_mut()
                .and_then(Preparation::take)
            {
                self.take_prepared(prepared)?;
                self.end_taken_preparation();
            }
            // After input and preparation results, so that a launch they
            // start shows its tile or the still wordmark from its first frame.
            let launch = self.starting_game();
            self.follow_tile(launch)?;
            self.follow_intro(launch);
            self.request_frontend_frame();
            let ui_pause = self.active.is_some() && self.document.frontend_model().pauses_game();
            // Shader preparation runs behind the library; focus loss and the
            // pause hotkey leave it running.
            let host_pause = host_pause && !self.document.frontend_model().preparing_shaders();
            self.publish_window_state(dirty);
            // After the view's input capture is posted, so that keys a test
            // presses once it sees the view reach the menu.
            #[cfg(feature = "test-support")]
            self.notify_views();
            self.poll_guest(ui_pause, host_pause)?;
            self.follow_game()?;
            self.follow_status_bar()?;
            self.follow_window()?;
            self.poll_render()?;
            if self.advance_retirement()? {
                // The menu shows again once the guest's frames are released.
                continue;
            }
            if self.closing && self.active.is_none() && self.preparations.current.is_none() {
                break;
            }
            if self.closing {
                thread::sleep(Duration::from_millis(1));
                continue;
            }
            self.present_own(desired)?;
        }
        Ok(())
    }

    /// The game that is starting, as the intro shows it. A shader part's
    /// preparation is not a game starting, and a screen the frontend shows
    /// over the start, such as a game's user prompt or error, counts as the
    /// game showing.
    fn starting_game(&self) -> crate::intro::Launch {
        use crate::intro::Launch;
        let model = self.document.frontend_model();
        if model.preparing_shaders() {
            return Launch::None;
        }
        let launching = model.layer() == crate::ui::frontend::Layer::Launching;
        if launching && model.awaiting_start() {
            return Launch::Opening;
        }
        if let Some(preparation) = self.preparations.wanted() {
            return if launching {
                preparation
                    .status
                    .load_stage()
                    .map_or(Launch::Opening, Launch::Loading)
            } else {
                Launch::Shown
            };
        }
        match &self.active {
            Some(guest) if guest.running() && !launching => Launch::Shown,
            Some(guest) if guest.running() && guest.frame_ready => Launch::Shown,
            Some(guest) if guest.running() => {
                Launch::Loading(self.load_stage.unwrap_or(crate::LoadStage::Starting))
            }
            _ => Launch::None,
        }
    }

    /// Moves the tile of a starting game, and lets the game show or go on
    /// once the tile burns.
    fn follow_tile(&mut self, launch: crate::intro::Launch) -> Result<()> {
        let now = Instant::now();
        let model = self.document.frontend_model();
        if model.tile_launches()
            && let Some(tile) = model.launch_tile()
            && !self
                .native
                .tile
                .as_mut()
                .is_some_and(|burning| burning.leaves_again(tile))
        {
            self.native.tile = Some(BurningTile::new(
                &self.burner,
                tile,
                model.library().place_of(tile),
                self.options.motion_effects,
                now,
            )?);
        }
        let Some(burning) = &mut self.native.tile else {
            return Ok(());
        };
        let departure = model.launch_tile().map(|tile| tile.departure);
        let ready = departure == Some(Departure::Resume)
            || self
                .active
                .as_ref()
                .is_some_and(|guest| guest.running() && guest.frame_ready);
        let stage = launch.stage();
        let scene = match model.page() {
            FrontendPage::Launching if departure.is_none() => Scene::Elsewhere,
            FrontendPage::Launching if ready => Scene::Ready,
            FrontendPage::Launching => Scene::Loading(stage),
            FrontendPage::Gameplay => Scene::Game,
            FrontendPage::Library if model.library_shown() => Scene::Library,
            FrontendPage::Library | FrontendPage::Pause => Scene::Elsewhere,
        };
        let home = model
            .launch_tile()
            .map(|tile| model.library().place_of(tile));
        let burns = burning.advance(scene, home, now);
        let released = burning.released();
        if burning.gone() {
            self.native.tile = None;
        }
        if burns {
            self.show_game(departure)?;
        } else if released && self.document.frontend_model().launch_tile().is_some() {
            self.document
                .frontend_update(FrontendUpdate::TileReturned)?;
        } else if self
            .document
            .frontend_model()
            .launch_tile()
            .is_some_and(|tile| tile.stage != stage)
        {
            self.document
                .frontend_update(FrontendUpdate::Loading(stage))?;
        }
        Ok(())
    }

    /// The running game shows and takes the input, and goes on unless it has
    /// only started.
    fn show_game(&mut self, departure: Option<Departure>) -> Result<()> {
        self.document.frontend_update(FrontendUpdate::Resumed)?;
        if departure == Some(Departure::Start) {
            return Ok(());
        }
        // Resuming clears both hotkey and focus-loss pauses.
        post(&self.proxy, Event::FrontendResume);
        #[cfg(feature = "test-support")]
        phase(
            self.mailbox,
            "resumed",
            &self.test.identity,
            &self.native.presenter,
        );
        Ok(())
    }

    /// A game starts under the still wordmark when the intro is absent or
    /// exiting. An intro hands over once its exit has played, and its sound
    /// plays out after it.
    fn follow_intro(&mut self, launch: crate::intro::Launch) {
        let launch = if self.native.tile.is_some() {
            crate::intro::Launch::None
        } else {
            launch
        };
        if crate::intro::BootIntro::needed_for(self.launch, launch, self.native.intro.as_ref()) {
            if let Some(intro) = self.native.intro.take() {
                intro.stop();
            }
            if let Some(sound) = self.intro_sound.take() {
                sound.stop();
            }
            self.native.intro = crate::intro::BootIntro::start(
                &self.device,
                &self.frontend.assets,
                jinnxd_vulkan::intro::Opening::Still,
            );
        }
        self.launch = launch;
        if let Some(intro) = &mut self.native.intro {
            intro.follow(launch);
        }
        if self
            .native
            .intro
            .as_ref()
            .is_some_and(crate::intro::BootIntro::ended)
        {
            self.intro_sound = self
                .native
                .intro
                .take()
                .and_then(crate::intro::BootIntro::hand_over);
        }
    }

    fn wait(&self) {
        let state = self.mailbox.state.lock().unwrap_or_else(|e| e.into_inner());
        let due = state.dirty || state.stop || self.closing;
        drop(state);
        if !due {
            let mut timeout = Duration::from_millis(if self.active.is_some() { 2 } else { 16 });
            if self.animates() {
                timeout = timeout.min(self.next_frame.saturating_duration_since(Instant::now()));
            }
            // GAL commands, native completions, the GPU thread and the
            // window all unpark this owner.
            thread::park_timeout(timeout);
        }
    }
    /// The frontend's own drawing changes with every refresh.
    fn animates(&self) -> bool {
        self.document.frontend_drawn() || self.native.tile.is_some() || self.native.mist.clears()
    }
    /// While the frontend shows, it draws a frame every refresh of the
    /// window's display whether or not input arrives, so its transitions and
    /// animations run to their end.
    fn request_frontend_frame(&mut self) {
        let now = Instant::now();
        if self.animates() && now >= self.next_frame {
            self.next_frame = (self.next_frame + self.display.refresh).max(now);
            self.frame_due = true;
            self.redraw.request(self.native.presenter.frame_pending());
        }
    }

    fn take_tick(&mut self) -> Tick {
        let (desired, dirty, events, controllers, raw, stop, host_pause, display, fullscreen) = {
            let mut state = self.mailbox.state.lock().unwrap_or_else(|e| e.into_inner());
            let desired = if state.suspended { [0, 0] } else { state.size };
            (
                desired,
                std::mem::take(&mut state.dirty),
                std::mem::take(&mut state.frontend_input),
                std::mem::take(&mut state.frontend_controllers),
                std::mem::take(&mut state.frontend_raw),
                state.stop,
                state.frontend_host_pause,
                state.display,
                state.fullscreen,
            )
        };
        #[cfg(feature = "test-support")]
        {
            let mut state = self.mailbox.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(path) = state.frontend_capture.take() {
                self.test.pending_capture = Some(path);
            }
        }
        self.closing |= stop;
        Tick {
            desired,
            dirty,
            events,
            controllers,
            raw,
            host_pause,
            display,
            fullscreen,
        }
    }

    /// Joins an ended preparation thread and starts a queued launch.
    fn collect_preparation(&mut self) -> Result<()> {
        if let Some(current) = &mut self.preparations.current
            && !current.wanted()
            && current.finished()
        {
            self.preparation_ended();
        }
        if !self.closing
            && self.preparations.current.is_none()
            && let Some((entry, job)) = self.preparations.queued_next.take()
        {
            self.document
                .frontend_update(FrontendUpdate::Preparing(entry.clone()))?;
            self.start_preparation(&entry.path, job)?;
        }
        if !self.closing
            && self.active.is_none()
            && self.preparations.current.is_none()
            && let Some(part) = self.deferred_shaders.take()
        {
            self.handle_action(FrontendAction::PrepareShaders(part), None)?;
        }
        Ok(())
    }

    /// Joins a preparation whose result was taken. Unless it drops a game
    /// given back to it, its thread has nothing left to do and ends at once,
    /// so the next launch finds no preparation running.
    fn end_taken_preparation(&mut self) {
        let Some(current) = &mut self.preparations.current else {
            return;
        };
        if current.dropping {
            return;
        }
        while !current.finished() {
            thread::park_timeout(Duration::from_millis(1));
        }
        self.preparation_ended();
    }

    fn preparation_ended(&mut self) {
        self.forget_preparation();
        #[cfg(feature = "test-support")]
        phase(
            self.mailbox,
            "preparation_cleaned",
            &self.test.identity,
            &self.native.presenter,
        );
    }

    fn forget_preparation(&mut self) {
        if let Some(ended) = self.preparations.current.take() {
            self.threads_left_running |= ended.threads_left_running;
        }
    }

    /// Runs `job` on its own thread; the game at `path` shows a launch error
    /// if the thread cannot start or an earlier game's threads may still run.
    fn start_preparation(&mut self, path: &std::path::Path, job: GuestPreparation) -> Result<()> {
        if self.threads_left_running {
            return self.document.frontend_update(FrontendUpdate::FailedAt {
                path: path.to_owned(),
                error:
                    "The last game didn't stop completely. Restart jinnxd to start another game."
                        .into(),
            });
        }
        // Preparations run while no game does, so what an earlier game left is no cause of
        // this one's failure.
        self.device.reset_mapped_memory_shortfall();
        match Preparation::start(job, self.mailbox.waker()) {
            Ok(preparation) => {
                self.preparations.current = Some(preparation);
                Ok(())
            }
            Err(error) => self.document.frontend_update(FrontendUpdate::FailedAt {
                path: path.to_owned(),
                error: format!("Couldn't start preparing the game: {error}"),
            }),
        }
    }

    fn begin_close(&mut self) {
        if let Some(applets) = &self.frontend.applets {
            applets.cancel_guests();
        }
        self.cancel_preparation();
        if self.active.as_ref().is_some_and(ActiveGuest::running) {
            if let Err(error) = self.stop_guest() {
                log::error!(target: "Hid", "Couldn't detach the game's input: {error}");
            }
            self.explicit_stop = true;
        }
    }

    /// Stops the running guest's producers: its input, its presentation and
    /// its execution, then its session's threads. The guest retires over the
    /// next loop passes (`advance_retirement`).
    fn stop_guest(&mut self) -> Result<()> {
        if !self.active.as_ref().is_some_and(ActiveGuest::running) {
            return Ok(());
        }
        let detached = self.detach_input();
        self.native.guest = None;
        let guest = self.active.as_mut().expect("a running guest");
        guest.control.request_stop();
        let Some(GuestState::Running(session)) = guest.session.take() else {
            unreachable!("a running guest has its session");
        };
        jinnxd_common::allocator::return_memory_as_it_is_freed();
        guest.session = Some(GuestState::Stopping(session.stop()));
        detached
    }

    /// Feeds service events, raw window input and navigation to the menu
    /// and carries out the actions it returns.
    fn handle_input(&mut self, raw: Vec<Input>, events: Vec<NavigationEvent>) -> Result<()> {
        let mut service_actions = Vec::new();
        for effect in self.document.frontend_poll()? {
            use crate::frontend::services::Event as ServiceEvent;
            match effect {
                ServiceEvent::PrepareShaders(part) => {
                    service_actions.push((FrontendAction::PrepareShaders(part), None))
                }
                // A fix installed what the selected game lacked.
                ServiceEvent::Launch(entry) => {
                    service_actions.push((FrontendAction::Launch(entry), None))
                }
                ServiceEvent::Start {
                    entry,
                    application_id,
                } => service_actions.push((FrontendAction::Launch(entry), Some(application_id))),
                ServiceEvent::InputOperation { request, operation } => {
                    post(
                        &self.proxy,
                        Event::FrontendInputOperation { request, operation },
                    );
                }
                // As the window's close button.
                ServiceEvent::Quit => post(&self.proxy, Event::Stop),
                _ => {}
            }
            self.redraw.request(self.native.presenter.frame_pending());
        }
        // The frontend lays out in pixels; pointer positions arrive in window
        // coordinates.
        let density = f64::from(self.display.pixel_density);
        self.document
            .frontend_raw(raw.into_iter().map(|input| match input {
                Input::Pointer(x, y) => Input::Pointer(x * density, y * density),
                input => input,
            }))?;
        let mut actions = service_actions;
        let (input_actions, acted) = self.document.frontend_input(events)?;
        actions.extend(input_actions.into_iter().map(|action| (action, None)));
        if acted {
            self.redraw.request(self.native.presenter.frame_pending());
        }
        for (action, application_id) in actions {
            self.handle_action(action, application_id)?;
            self.redraw.request(self.native.presenter.frame_pending());
        }
        Ok(())
    }

    fn handle_action(&mut self, action: FrontendAction, application_id: Option<u64>) -> Result<()> {
        let idle = self.active.is_none() && self.preparations.current.is_none();
        // A launch stops the precompile queue: a shader part waiting for the
        // frontend is no longer wanted, and its job refuses its launch.
        if matches!(action, FrontendAction::Launch(_)) {
            self.deferred_shaders = None;
        }
        match action {
            FrontendAction::PrepareShaders(part)
                if idle && self.frontend.prepare_shaders.is_some() =>
            {
                if let Some(prepare) = &self.frontend.prepare_shaders {
                    self.last_preparation_progress = None;
                    let job = prepare(part.clone());
                    self.document
                        .frontend_update(FrontendUpdate::PreparingShaders(part.clone()))?;
                    self.start_preparation(&part.entry.path, job)?;
                }
            }
            // The precompile queue hears that its shader part cannot run.
            FrontendAction::PrepareShaders(part) if self.frontend.prepare_shaders.is_none() => {
                self.document
                    .frontend_update(FrontendUpdate::PreparingShaders(part))?;
                self.document
                    .frontend_update(FrontendUpdate::PreparationFinished(Err(
                        "Shader preparation is unavailable.".into(),
                    )))?;
            }
            FrontendAction::PrepareShaders(part) => self.deferred_shaders = Some(part),
            FrontendAction::Launch(entry) if idle => {
                self.document
                    .frontend_update(FrontendUpdate::Preparing(entry.clone()))?;
                let path = entry.path.clone();
                let job = (self.frontend.launch)(entry, application_id);
                self.start_preparation(&path, job)?;
                #[cfg(feature = "test-support")]
                phase(
                    self.mailbox,
                    "preparing",
                    &self.test.identity,
                    &self.native.presenter,
                );
            }
            // Before the preparation arms: a guest that attached while its
            // preparation thread still ends is running, not failed.
            FrontendAction::Launch(entry) if self.active.is_some() => {
                self.stop()?;
                self.launch_after_stop = Some(AfterStop::Launch {
                    entry: entry.clone(),
                    application_id,
                });
                self.document
                    .frontend_update(FrontendUpdate::Preparing(entry))?;
            }
            // A shader part still being prepared is cancelled; the game starts
            // once its preparation thread has ended.
            FrontendAction::Launch(entry)
                if self.preparations.wanted().is_some()
                    && self.document.frontend_model().preparing_shaders() =>
            {
                self.stop()?;
                self.document
                    .frontend_update(FrontendUpdate::Preparing(entry.clone()))?;
                let job = (self.frontend.launch)(entry.clone(), application_id);
                self.preparations.queued_next = Some((entry, job));
            }
            FrontendAction::Launch(_) if self.preparations.wanted().is_some() => {}
            FrontendAction::Launch(entry) if self.preparations.current.is_some() => {
                self.document.frontend_update(FrontendUpdate::FailedAt {
                    path: entry.path,
                    error: "Waiting for cancelled application preparation to finish.".into(),
                })?;
                #[cfg(feature = "test-support")]
                phase(
                    self.mailbox,
                    "prepare_busy",
                    &self.test.identity,
                    &self.native.presenter,
                );
            }
            // The game goes on already.
            FrontendAction::Resume if self.document.frontend_model().tile_launches() => {}
            FrontendAction::Resume if self.active.is_some() => {
                if self.document.frontend_model().resumes_with_tile() {
                    self.document.frontend_update(FrontendUpdate::Resuming)?;
                } else {
                    self.show_game(None)?;
                }
            }
            FrontendAction::ShowLibrary if self.active.is_some() => {
                self.document.frontend_update(FrontendUpdate::Library)?;
                #[cfg(feature = "test-support")]
                phase(
                    self.mailbox,
                    "active_library",
                    &self.test.identity,
                    &self.native.presenter,
                );
            }
            FrontendAction::Stop => self.stop()?,
            FrontendAction::GameOperation(operation) => self.game_operation(operation)?,
            FrontendAction::ToggleFullscreen => post(&self.proxy, Event::FrontendToggleFullscreen),
            FrontendAction::Exit => post(&self.proxy, Event::Stop),
            FrontendAction::ShowStatusBar(choice) => self.status_bar_choice = choice,
            _ => {}
        }
        Ok(())
    }

    /// Carries out a Game controls operation on the running guest. A turbo
    /// or console mode switch completes once the runtime applies it, a
    /// screenshot once its file is written (`follow_game`).
    fn game_operation(&mut self, operation: GameOperation) -> Result<()> {
        let Some(guest) = self.active.as_mut().filter(|guest| guest.running()) else {
            return self
                .document
                .frontend_update(FrontendUpdate::GameOperationDone(Err(
                    "The game is no longer running.".into(),
                )));
        };
        let result = match operation {
            GameOperation::ConsoleMode => {
                let toggled = self.input.as_ref().map(SessionInput::toggle_docked_mode);
                match toggled.unwrap_or(Err(InputError::Invalid("the window has no input"))) {
                    // Done once the runtime applies it (`follow_game`).
                    Ok(docked) => {
                        guest.docked_request = Some(docked);
                        self.redraw.request(self.native.presenter.frame_pending());
                        return Ok(());
                    }
                    Err(error) => {
                        log::warn!(target: "Application", "Couldn't switch console mode: {error}");
                        Err("That didn't work. Try again.".to_string())
                    }
                }
            }
            GameOperation::Turbo => {
                let turbo = !guest.control.turbo();
                match (guest.actions)(crate::HostAction::Turbo(turbo)) {
                    // Done once the runtime applies it (`follow_game`).
                    Ok(()) => {
                        guest.turbo_request = Some(turbo);
                        self.redraw.request(self.native.presenter.frame_pending());
                        return Ok(());
                    }
                    Err(error) => {
                        log::warn!(target: "Application", "Couldn't switch turbo: {error}");
                        Err("That didn't work. Try again.".to_string())
                    }
                }
            }
            GameOperation::Restart => {
                // The game relaunches as a launch made over it: Preparing
                // shows at once and B cancels while the guest retires.
                guest.control.request_restart();
                let entry = guest.entry.clone();
                self.stop()?;
                self.explicit_stop = false;
                self.launch_after_stop = Some(AfterStop::Restart);
                // As a launch, the restart stops the precompile queue.
                self.deferred_shaders = None;
                return self
                    .document
                    .frontend_update(FrontendUpdate::Preparing(entry));
            }
            GameOperation::Screenshot if guest.screenshot.is_some() => {
                Err("A screenshot is still being saved. Try again shortly.".into())
            }
            GameOperation::Screenshot => {
                // The presenter captures the guest's next frame, or the
                // retained one while the guest is paused (`present_own`).
                guest.screenshot = Some(Instant::now() + SCREENSHOT_TIMEOUT);
                self.native.game_captured = false;
                self.native.screenshot_saved.take();
                self.native.presenter.request_game_capture();
                self.redraw.request(self.native.presenter.frame_pending());
                return Ok(());
            }
        };
        self.document
            .frontend_update(FrontendUpdate::GameOperationDone(result))
    }

    /// Reports the running guest's status to the menu when it changes, and
    /// completes a pending turbo switch or screenshot.
    fn follow_game(&mut self) -> Result<()> {
        let Some(guest) = self.active.as_mut().filter(|guest| guest.running()) else {
            return Ok(());
        };
        let status = GameStatus {
            paused: guest.pause,
            docked: guest.native_control.game_modes().map(|modes| modes.docked),
            turbo: guest.control.turbo(),
            turbo_percent: guest.turbo_percent,
        };
        if guest.status != Some(status) {
            guest.status = Some(status);
            self.document
                .frontend_update(FrontendUpdate::GameStatus(status))?;
            self.redraw.request(self.native.presenter.frame_pending());
        }
        match guest.turbo_request {
            Some(turbo) if turbo == status.turbo => {
                guest.turbo_request = None;
                self.document
                    .frontend_update(FrontendUpdate::GameOperationDone(Ok(None)))?;
                self.redraw.request(self.native.presenter.frame_pending());
            }
            Some(_) => self.redraw.request(self.native.presenter.frame_pending()),
            None => {}
        }
        // Like a turbo request, a mode the runtime never applies stays
        // pending until the guest ends, which drops both requests.
        match guest.docked_request {
            Some(docked) if Some(docked) == status.docked => {
                guest.docked_request = None;
                let notice = format!(
                    "{} until the game stops. The Console mode setting still sets the mode at launch.",
                    if docked { "Docked" } else { "Handheld" }
                );
                self.document
                    .frontend_update(FrontendUpdate::GameOperationDone(Ok(Some(notice))))?;
                self.redraw.request(self.native.presenter.frame_pending());
            }
            Some(_) => self.redraw.request(self.native.presenter.frame_pending()),
            None => {}
        }
        let Some(deadline) = guest.screenshot else {
            return Ok(());
        };
        // Once its frame is captured, a screenshot waits for its write.
        let saved = self.native.screenshot_saved.take();
        let result = match saved {
            Some(Some(file)) => Ok(Some(format!(
                "Saved to screenshots: {}",
                file.file_name().unwrap_or_default().to_string_lossy()
            ))),
            Some(None) => Err("Couldn't save screenshot.".into()),
            None if !self.native.game_captured && Instant::now() >= deadline => {
                self.native.presenter.cancel_game_capture();
                Err("Nothing to capture yet.".into())
            }
            None => {
                self.redraw.request(self.native.presenter.frame_pending());
                return Ok(());
            }
        };
        guest.screenshot = None;
        self.document
            .frontend_update(FrontendUpdate::GameOperationDone(result))?;
        self.redraw.request(self.native.presenter.frame_pending());
        Ok(())
    }

    fn stop(&mut self) -> Result<()> {
        self.launch_after_stop = None;
        self.preparations.queued_next = None;
        if let Some(applets) = &self.frontend.applets {
            applets.cancel_guests();
        }
        self.cancel_preparation();
        if self.active.is_some() {
            self.explicit_stop = true;
            return self.stop_guest();
        }
        let update = if self.document.frontend_model().preparing_shaders() {
            FrontendUpdate::PreparationFinished(Err("Shader preparation cancelled.".into()))
        } else {
            FrontendUpdate::Stopped
        };
        self.document.frontend_update(update)?;
        #[cfg(feature = "test-support")]
        phase(
            self.mailbox,
            "cancelled",
            &self.test.identity,
            &self.native.presenter,
        );
        Ok(())
    }

    /// Stops wanting the running preparation's result and tells its job to
    /// stop early.
    fn cancel_preparation(&mut self) {
        if let Some(current) = &mut self.preparations.current {
            current.cancel();
        }
    }

    /// Takes the preparation's result: a launch error or a failure to show,
    /// or a guest to attach.
    fn take_prepared(&mut self, prepared: Prepared) -> Result<()> {
        let update = match prepared {
            Ok(Ok(prepared)) => return self.attach(prepared),
            Ok(Err(LaunchError::MissingKey(message))) => FrontendUpdate::MissingKey(message),
            Ok(Err(LaunchError::StopTheGameFirst)) => FrontendUpdate::Failed(
                jinnxd_diagnostics::saves::SaveError::StopTheGameFirst.to_string(),
            ),
            Ok(Err(LaunchError::Failed(message))) => FrontendUpdate::Failed(message),
            Err(failure) => {
                #[cfg(feature = "test-support")]
                test_support::notify(self.mailbox, test_support::game_failed(&failure));
                failure.frontend_update(&self.device)
            }
        };
        self.document.frontend_update(update)?;
        #[cfg(feature = "test-support")]
        phase(
            self.mailbox,
            "failed",
            &self.test.identity,
            &self.native.presenter,
        );
        self.redraw.request(self.native.presenter.frame_pending());
        Ok(())
    }

    /// Hands a prepared guest that was not attached back to its preparation
    /// thread, which drops it there, and shows why.
    fn refuse(&mut self, prepared: PreparedGuest, error: String) -> Result<()> {
        let path = prepared.entry.path.clone();
        if let Some(current) = &mut self.preparations.current {
            current.give_back(prepared);
        }
        self.document
            .frontend_update(FrontendUpdate::FailedAt { path, error })?;
        #[cfg(feature = "test-support")]
        phase(
            self.mailbox,
            "failed",
            &self.test.identity,
            &self.native.presenter,
        );
        Ok(())
    }

    /// Delivers input to a prepared guest and binds its session controls.
    fn attach_input(&self, prepared: &PreparedGuest) -> Result<()> {
        let Some(input) = &self.input else {
            return Ok(());
        };
        let binding = ControlBinding {
            actions: Some(prepared.actions.clone()),
            paused: Some(prepared.pause_state.clone()),
            muted: Some(prepared.mute_state.clone()),
            turbo: Some({
                let control = prepared.control.clone();
                Arc::new(move || control.turbo())
            }),
        };
        input
            .attach(&prepared.input, binding, self.mailbox)
            .map_err(|error| Error::Message(error.to_string()))
    }

    fn attach(&mut self, prepared: PreparedGuest) -> Result<()> {
        if let Err(error) = self.native.configure(prepared.presentation.as_ref()) {
            if let Some(current) = &mut self.preparations.current {
                current.give_back(prepared);
            }
            return Err(error);
        }
        if let Err(error) = self.attach_input(&prepared) {
            self.native.configure(None)?;
            return self.refuse(prepared, error.to_string());
        }
        // The renderer's producer: the previous guest's commands were all
        // consumed when it retired. One left with a guest that never
        // released it cannot serve another.
        let Some(renderer) = self.spare.take() else {
            self.detach_input()?;
            self.native.configure(None)?;
            return self.refuse(
                prepared,
                "The last game didn't release the GPU. Restart jinnxd to start another game."
                    .into(),
            );
        };
        let PreparedGuest {
            entry,
            title: _,
            input: _,
            control,
            native_control,
            attach,
            presentation,
            next_launch,
            actions,
            turbo_percent,
            pause_state: _,
            mute_state: _,
        } = prepared;
        // A failed attachment frees the game here.
        jinnxd_common::allocator::return_memory_as_it_is_freed();
        let runtime = match attach(GuestNative {
            renderer,
            compiler: self.compiler.clone(),
            control: native_control.clone(),
        }) {
            Ok(runtime) => runtime,
            Err(failure) => {
                let AttachFailure {
                    error,
                    guest_memory,
                } = *failure;
                self.spare = Some(guest_window::finish_then_release(guest_memory, || {
                    self.consumer.retire_producer(&mut self.native)
                })?);
                start_allocator_trim();
                self.native.configure(None)?;
                self.detach_input()?;
                if crate::frontend::is_device_lost(&error) {
                    return Err(error);
                }
                self.document.frontend_update(FrontendUpdate::FailedAt {
                    path: entry.path.clone(),
                    error: error.to_string(),
                })?;
                #[cfg(feature = "test-support")]
                phase(
                    self.mailbox,
                    "failed",
                    &self.test.identity,
                    &self.native.presenter,
                );
                return Ok(());
            }
        };
        jinnxd_common::allocator::keep_freed_memory();
        self.document.connect_amiibo(control.amiibo());
        if let Some(presentation) = &presentation {
            self.status_bar_choice = presentation.status_bar;
        }
        let status_bar = presentation
            .is_some()
            .then(|| StatusSampler::for_game(&runtime, &self.device));
        let session = GuestSession::start(runtime, self.mailbox.waker());
        self.native.guest = Some(native_control.clone());
        self.native.guest_frames = 0;
        self.native.confirmed_launch = None;
        self.load_stage = None;
        self.active = Some(ActiveGuest {
            session: Some(GuestState::Running(session)),
            control,
            native_control,
            entry: entry.clone(),
            next_launch,
            actions,
            turbo_percent,
            status: None,
            screenshot: None,
            turbo_request: None,
            docked_request: None,
            pause: false,
            frame_ready: false,
            status_bar,
        });
        let capture = &mut self.capture;
        if !capture.attempted
            && let Some(controller) = &mut capture.renderdoc
        {
            let status = controller.status();
            log::info!(
                target: "Gpu",
                "RenderDoc API {:?}, capturing {}",
                status.api_version,
                status.capturing
            );
            capture.capturing =
                controller.start(self.options.renderdoc.as_deref().expect("capture title"))?;
            capture.attempted = true;
            log::info!(
                target: "Gpu",
                "RenderDoc capture request {}",
                if capture.capturing {
                    "started"
                } else {
                    "skipped"
                }
            );
        }
        self.document
            .frontend_update(FrontendUpdate::Attached(entry))?;
        #[cfg(feature = "test-support")]
        phase(
            self.mailbox,
            "attached",
            &self.test.identity,
            &self.native.presenter,
        );
        self.redraw.request(self.native.presenter.frame_pending());
        Ok(())
    }

    /// Detaches the guest's input; the menu takes the window's input back.
    fn detach_input(&mut self) -> Result<()> {
        if self.input.is_none() {
            return Ok(());
        }
        self.capture_menu();
        let input = self.input.as_ref().expect("the window's input");
        input
            .detach(self.mailbox)
            .map_err(|error| Error::Message(error.to_string()))
    }

    #[cfg(feature = "test-support")]
    fn notify_views(&mut self) {
        let mailbox = self.mailbox;
        let document = &self.document;
        let test = &mut self.test;
        if document.artwork_count() != test.last_artwork {
            test.last_artwork = document.artwork_count();
            test_support::notify(
                mailbox,
                test_support::Notice::ArtworkLoaded(test.last_artwork),
            );
        }
        let title = document.frontend_model().view_title();
        if test.last_view != title {
            test_support::notify(mailbox, test_support::Notice::FrontendView(title.clone()));
            test.last_view = title;
        }
    }

    /// Gives the window's input to the menu. Posted before the phase that
    /// follows, it reaches the event thread ahead of input sent after that
    /// phase; `publish_window_state` may post the menu's own capture state
    /// again on a later pass.
    fn capture_menu(&mut self) {
        self.capture_state = true;
        post(&self.proxy, Event::FrontendCapture(true));
    }
    /// Tells the event thread whether the menu wants text input and captures
    /// input.
    fn publish_window_state(&mut self, dirty: bool) {
        let wants_text = self.document.frontend_model().text_input();
        if wants_text != self.text_input {
            self.text_input = wants_text;
            post(&self.proxy, Event::FrontendTextInput(self.text_input));
        }
        let watch_joins = self.document.frontend_model().watches_joins();
        if watch_joins != self.watch_joins {
            self.watch_joins = watch_joins;
            post(&self.proxy, Event::FrontendWatchJoins(watch_joins));
        }
        let binding_capture = self.document.frontend_model().binding_capture();
        if binding_capture != self.binding_capture {
            self.binding_capture = binding_capture.clone();
            post(&self.proxy, Event::FrontendBindingCapture(binding_capture));
        }
        let motion_monitor = self.document.frontend_model().motion_monitor();
        if motion_monitor != self.motion_monitor {
            self.motion_monitor = motion_monitor.clone();
            post(&self.proxy, Event::FrontendMotionMonitor(motion_monitor));
        }
        if let Some(hotkeys) = self
            .document
            .frontend_model()
            .saved_hotkeys()
            .filter(|hotkeys| Some(*hotkeys) != self.hotkeys)
        {
            self.hotkeys = Some(hotkeys);
            post(&self.proxy, Event::FrontendHotkeys(hotkeys));
        }
        let captured = self.document.frontend_visible();
        if captured != self.capture_state || dirty {
            self.capture_state = captured;
            post(&self.proxy, Event::FrontendCapture(captured));
        }
    }

    /// Applies the combined pause request to a running guest, stops it once
    /// its session ended, and forwards its load stage and preparation
    /// progress.
    fn poll_guest(&mut self, ui_pause: bool, host_pause: bool) -> Result<()> {
        if let Some(ending) = self.poll_session(ui_pause, host_pause) {
            // A failed game does not launch what it asked for next.
            self.explicit_stop |= ending == Ending::Failed;
            self.stop_guest()?;
        }
        if let Some(guest) = &self.active
            && let Some(stage) = guest.native_control.take_load_stage()
        {
            self.load_stage = Some(stage);
        }
        if let Some(guest) = &self.active
            && let Some(progress) = guest.native_control.take_preparation_progress()
            && self.last_preparation_progress.as_ref() != Some(&progress)
        {
            #[cfg(feature = "test-support")]
            test_support::notify(
                self.mailbox,
                test_support::Notice::PreparationProgress(progress),
            );
            self.document
                .frontend_update(FrontendUpdate::PreparationProgress(progress))?;
            self.last_preparation_progress = Some(progress);
            self.redraw.request(self.native.presenter.frame_pending());
        }
        Ok(())
    }

    /// Applies the combined pause request to a running guest and reads how
    /// its session ended, once it did.
    fn poll_session(&mut self, ui_pause: bool, host_pause: bool) -> Option<Ending> {
        let guest = self.active.as_mut().filter(|guest| guest.running())?;
        let mut ending = None;
        // One pause request: the menu's, the pause hotkey's and focus loss's
        // reasons combined.
        let pause = ui_pause || host_pause;
        if !self.closing && guest.pause != pause {
            if guest.control.request_pause(pause).is_err() {
                // Natural exit can win the event/menu race.
                ending = Some(Ending::Exited);
            } else {
                guest.pause = pause;
                #[cfg(feature = "test-support")]
                if ui_pause
                    && self.document.frontend_model().layer() == crate::ui::frontend::Layer::Pause
                {
                    phase(
                        self.mailbox,
                        "pause",
                        &self.test.identity,
                        &self.native.presenter,
                    );
                }
            }
            self.redraw.request(self.native.presenter.frame_pending());
        }
        let Some(GuestState::Running(session)) = &mut guest.session else {
            unreachable!("a running guest has its session");
        };
        session.poll().or(ending)
    }

    /// Shows the status bar, while it is chosen for the window or for full
    /// screen, whichever the window is in, once the running game has drawn,
    /// updates it when its figures are due, and hides it when the game
    /// stops. In a window it takes a band under the game; in full screen it
    /// covers the game's bottom, so the game keeps its size.
    fn follow_status_bar(&mut self) -> Result<()> {
        if let Some(choice) = self
            .active
            .as_ref()
            .and_then(|guest| guest.native_control.take_status_bar())
        {
            self.status_bar_choice = choice;
        }
        let shown = self.status_bar_choice.shown(self.fullscreen);
        let sampler = self
            .active
            .as_mut()
            .filter(|guest| guest.running() && guest.frame_ready && shown)
            .and_then(|guest| guest.status_bar.as_mut());
        let document = &mut self.document;
        if self.status_bar.follow(
            sampler,
            Band::for_mode(self.fullscreen),
            &mut self.native.presenter,
            self.mailbox,
            |line| document.status_bar(line),
        )? {
            self.status_bar_drawn = None;
            self.redraw.request(self.native.presenter.frame_pending());
        }
        Ok(())
    }

    /// Reports the window's full screen state, the Full screen shortcut and
    /// how the running game's image is drawn to the menu when they change.
    fn follow_window(&mut self) -> Result<()> {
        let key = self
            .hotkeys
            .unwrap_or(self.options.hotkeys)
            .toggle_fullscreen
            .0;
        let window = WindowState {
            fullscreen: self.fullscreen,
            fullscreen_key: key.and_then(crate::native_input::hotkey_name),
            status_bar: self.status_bar_choice,
            picture: self
                .active
                .as_ref()
                .filter(|guest| guest.running() && guest.frame_ready)
                .and_then(|_| self.native.presenter.game_picture()),
        };
        if window != self.window {
            self.window = window;
            self.document
                .frontend_update(FrontendUpdate::Window(window))?;
            self.redraw.request(self.native.presenter.frame_pending());
        }
        Ok(())
    }

    /// Runs the render loop once; guest frames present from inside it.
    fn poll_render(&mut self) -> Result<()> {
        // The menu over a running guest, and the guest's status bar, present
        // with the guest's frames.
        let drawn = self.document.frontend_drawn();
        self.native.ui_visible = drawn || self.status_bar.shown();
        self.native
            .mist
            .follow(self.document.frontend_model(), self.native.tile.as_ref());
        let drawable = !self.native.size.contains(&0) && !self.native.presenter.frame_pending();
        if drawn && self.redraw.now && self.frame_due && drawable {
            self.native
                .ui
                .set_frame(self.document.frame(self.native.size)?)?;
            // The guest's next present carries this frame.
            if self.guest_presents() {
                self.frame_due = false;
            }
        }
        if drawn {
            // The frontend's frames replace the bar's own; once they stop,
            // the bar draws again without what they showed.
            self.status_bar_drawn = None;
        } else if self.status_bar.shown()
            && drawable
            && self.status_bar_drawn != Some(self.native.size)
        {
            self.native
                .ui
                .set_frame(self.document.frame(self.native.size)?)?;
            self.status_bar_drawn = Some(self.native.size);
        }
        let guest_frames = self.native.guest_frames;
        if !self.consumer.poll(&mut self.native)? {
            return Err(Error::Unsupported("GAL renderer closed"));
        }
        if self.native.guest_frames != guest_frames {
            self.redraw.presented(false);
        }
        if let Some(guest) = &mut self.active
            && !guest.frame_ready
            && self.native.guest_frames > 0
        {
            guest.frame_ready = true;
            let launch = self.native.confirmed_launch.take();
            if self.capture.capturing {
                if !self
                    .capture
                    .renderdoc
                    .as_mut()
                    .expect("capture owner")
                    .end()
                {
                    return Err(Error::Message("RenderDoc failed to end capture".into()));
                }
                self.capture.capturing = false;
                self.capture.finished = true;
                log::info!(target: "Gpu", "RenderDoc capture completed");
            }
            self.document
                .frontend_update(FrontendUpdate::GuestFrameReady(launch))?;
            self.redraw.request(false);
            #[cfg(feature = "test-support")]
            phase(
                self.mailbox,
                "frame",
                &self.test.identity,
                &self.native.presenter,
            );
        }
        Ok(())
    }

    /// Advances a retiring guest's teardown one step. `true` while
    /// presentation lets the guest's frames go: a frame presented then would
    /// read them again, so this iteration presents none.
    fn advance_retirement(&mut self) -> Result<bool> {
        let Some(guest) = self.active.as_mut().filter(|guest| !guest.running()) else {
            return Ok(false);
        };
        let Some(GuestState::Stopping(stopping)) = guest.session.take() else {
            unreachable!("a guest that does not run is stopping");
        };
        let mut window =
            StoppingWindow::new(&mut self.consumer, &mut self.native, &self.background);
        let mut outcome = match stopping.step(&mut window) {
            Step::Pending(stopping) => {
                let releasing_frames = stopping.releasing_frames();
                guest.session = Some(GuestState::Stopping(stopping));
                return Ok(releasing_frames);
            }
            Step::Done(outcome) => outcome,
        };
        let guest = self.active.take().expect("a retiring guest");
        self.release_renderer(&mut outcome)?;
        start_allocator_trim();
        self.capture_menu();
        if self.capture.capturing {
            let _ = self
                .capture
                .renderdoc
                .as_mut()
                .expect("capture owner")
                .discard();
            self.capture.capturing = false;
            if !self.capture.finished {
                self.capture.attempted = false;
            }
        }
        if let Some(failure) = outcome.failure {
            #[cfg(feature = "test-support")]
            test_support::notify(self.mailbox, test_support::game_failed(&failure));
            self.failure = Some(failure);
        }
        self.report_retired(guest)?;
        Ok(false)
    }

    /// Completes the commands a retired guest left with the renderer and
    /// gives its memory back, unless it left a thread running. Takes the
    /// renderer's producer back from a guest that released it, and restores
    /// the frontend's presentation.
    fn release_renderer(&mut self, outcome: &mut Outcome) -> Result<()> {
        self.threads_left_running |= outcome.threads_left_running;
        if !self.threads_left_running {
            guest_window::finish_then_release(outcome.guest_memory.take(), || {
                if outcome.producer_released {
                    self.spare = Some(self.consumer.retire_producer(&mut self.native)?);
                    Ok(())
                } else {
                    self.consumer.finish_commands(&mut self.native)
                }
            })?;
        }
        self.native.configure(None)
    }

    /// Shows a retired guest's outcome and queues the launch it asked for.
    fn report_retired(&mut self, guest: ActiveGuest) -> Result<()> {
        self.document.connect_amiibo(None);
        let preparation_result = guest.native_control.take_preparation_result().or_else(|| {
            self.document.frontend_model().preparing_shaders().then(|| {
                Err(if self.explicit_stop {
                    "Shader preparation cancelled."
                } else {
                    "Shader preparation ended without a result."
                }
                .into())
            })
        });
        #[cfg(feature = "test-support")]
        if let Some(result) = &preparation_result {
            test_support::notify(
                self.mailbox,
                test_support::Notice::PreparationFinished(result.clone()),
            );
        }
        // A shader part the close retires is not the job's result: the
        // services put the job back in the queue as they close.
        let closing_shaders = self.closing && self.document.frontend_model().preparing_shaders();
        let after_stop = self.launch_after_stop.take().filter(|_| !self.closing);
        // A launch that follows keeps its Preparing page: no library comes
        // between the guest's end and the launch.
        let update = if closing_shaders {
            Some(FrontendUpdate::Stopped)
        } else if let Some(failure) = self.failure.take() {
            Some(failure.frontend_update(&self.device))
        } else if let Some(result) = preparation_result {
            Some(match result {
                Ok(result) => FrontendUpdate::PreparationFinished(Ok(result)),
                Err(error) => FrontendUpdate::PreparationFailed {
                    path: guest.entry.path.clone(),
                    error,
                },
            })
        } else {
            after_stop.is_none().then_some(FrontendUpdate::Stopped)
        };
        if let Some(update) = update {
            self.document.frontend_update(update)?;
        }
        #[cfg(feature = "test-support")]
        phase(
            self.mailbox,
            "retired",
            &self.test.identity,
            &self.native.presenter,
        );
        let restart = matches!(after_stop, Some(AfterStop::Restart));
        if let Some(AfterStop::Launch {
            entry,
            application_id,
        }) = after_stop
        {
            self.document
                .frontend_update(FrontendUpdate::Preparing(entry.clone()))?;
            let job = (self.frontend.launch)(entry.clone(), application_id);
            self.preparations.queued_next = Some((entry, job));
        } else if restart || (!self.closing && !self.explicit_stop) {
            match (guest.next_launch)() {
                Ok(Some(job)) => {
                    if restart {
                        self.document
                            .frontend_update(FrontendUpdate::Preparing(guest.entry.clone()))?;
                    }
                    self.preparations.queued_next = Some((guest.entry, job));
                }
                Ok(None) if restart => self.document.frontend_update(FrontendUpdate::Stopped)?,
                Ok(None) => {}
                Err(error) => self.document.frontend_update(FrontendUpdate::FailedAt {
                    path: guest.entry.path.clone(),
                    error,
                })?,
            }
        }
        self.explicit_stop = false;
        self.redraw.request(false);
        #[cfg(feature = "test-support")]
        phase(
            self.mailbox,
            "library",
            &self.test.identity,
            &self.native.presenter,
        );
        Ok(())
    }

    /// A running guest's frames carry the menu.
    fn guest_presents(&self) -> bool {
        self.active.as_ref().is_some_and(|guest| {
            guest.frame_ready
                && !guest.pause
                && !guest.native_control.paused()
                && self.native.last_guest_frame.elapsed() < GUEST_FRAME_GAP
        })
    }
    /// The frontend's own present: without a guest, before its first frame,
    /// while it is paused or not presenting, and for a frontend capture.
    fn present_own(&mut self, desired: [u32; 2]) -> Result<()> {
        #[cfg(feature = "test-support")]
        let capture = self.test.pending_capture.is_some();
        #[cfg(not(feature = "test-support"))]
        let capture = false;
        if self.guest_presents() && !capture {
            return Ok(());
        }
        let finishing_resize = self.resize_own(desired)?;
        if self.native.size.contains(&0) || (!self.redraw.now && self.options.frames.is_none()) {
            return Ok(());
        }
        // The frontend presents once per refresh, whatever input arrives.
        if self.animates() && !self.frame_due && !finishing_resize {
            return Ok(());
        }
        if !self.native.presenter.frame_pending() && self.native.ui_visible {
            self.native
                .ui
                .set_frame(self.document.frame(self.native.size)?)?;
        }
        // A screenshot of a guest that does not present reads back its
        // retained frame.
        let screenshot = self
            .active
            .as_ref()
            .filter(|guest| guest.screenshot.is_some())
            .map(|guest| guest.native_control.clone());
        let FrontendWindow {
            presenter,
            ui,
            ui_visible,
            mist,
            tile,
            size,
            game_captured,
            screenshot_saved,
            intro,
            ..
        } = &mut self.native;
        let mut mist = mist.overlay(Instant::now());
        let mut tile = tile
            .as_ref()
            .map(|tile| tile.overlay(crate::ui::dp_ratio(*size)));
        let mut next = under_intro(mist.as_mut(), tile.as_mut(), ui_visible.then_some(ui));
        let mut layers = crate::intro::Layers::new(
            intro.as_mut(),
            next.as_mut().map(|next| next as &mut dyn Overlay),
        );
        let overlay = layers.overlay();
        let outcome = self.consumer.with_queue(|queue| {
            if finishing_resize {
                presenter.try_finish_present(queue, overlay)
            } else if let Some(control) = &screenshot {
                presenter
                    .try_present_capturing(queue, overlay, capture, |game| {
                        *game_captured = true;
                        control.deliver_capture(&game);
                        control.deliver_owned_capture(game, screenshot_saved.reply());
                        Ok(())
                    })
                    .map(Some)
            } else {
                presenter.try_present_ui(queue, overlay, capture).map(Some)
            }
        })?;
        match outcome {
            Some(PresentOutcome::Presented {
                suboptimal,
                capture,
            }) => self.presented(suboptimal, capture, finishing_resize)?,
            Some(PresentOutcome::Recreate) => {
                self.native.recreate = true;
                self.redraw.request(false);
            }
            Some(PresentOutcome::Retry) | None => self.redraw.request(false),
        }
        if self
            .options
            .frames
            .is_some_and(|frames| self.native.presented >= u64::from(frames))
        {
            self.closing = true;
        }
        Ok(())
    }

    /// Resizes the frontend's swapchain to `desired`. `true` while a resize
    /// waits for its last present.
    fn resize_own(&mut self, desired: [u32; 2]) -> Result<bool> {
        let mut finishing_resize = false;
        if self.native.size != desired || self.native.recreate {
            let vsync = self.native.vsync;
            let presenter = &mut self.native.presenter;
            if self
                .consumer
                .with_queue(|queue| presenter.try_resize(queue, desired, vsync))?
            {
                self.native.size = desired;
                self.native.recreate = false;
                #[cfg(feature = "test-support")]
                test_support::notify(
                    self.mailbox,
                    test_support::Notice::Resized(self.native.size),
                );
            } else {
                finishing_resize = true;
            }
            self.redraw.request(false);
        }
        Ok(finishing_resize)
    }

    fn presented(
        &mut self,
        suboptimal: bool,
        capture: Option<Capture>,
        finishing_resize: bool,
    ) -> Result<()> {
        #[cfg(feature = "test-support")]
        if let Some(capture) = capture
            && let Some(path) = self.test.pending_capture.take()
        {
            write_capture(&path, capture)?;
            test_support::notify(self.mailbox, test_support::Notice::FrontendCaptured(path));
        }
        #[cfg(not(feature = "test-support"))]
        let _ = capture;
        self.native.presented += 1;
        self.frame_due = false;
        #[cfg(feature = "test-support")]
        test_support::notify(self.mailbox, test_support::Notice::Presented);
        self.redraw.presented(finishing_resize);
        #[cfg(feature = "test-support")]
        if self.test.pending_capture.is_some() {
            self.redraw.request(false);
        }
        self.native.recreate |= suboptimal;
        if !self.initial_notice {
            self.initial_notice = true;
            #[cfg(feature = "test-support")]
            phase(
                self.mailbox,
                "library",
                &self.test.identity,
                &self.native.presenter,
            );
        }
        Ok(())
    }

    /// Ends the frontend after its loop: releases the event thread's hooks,
    /// waits for the preparation thread, retires a remaining guest and closes
    /// the renderer and the shared compiler.
    fn shut_down(mut self, rendering: Result<()>, profile: &AllocationProfile) -> Result<()> {
        #[cfg(feature = "test-support")]
        if let Err(error) = &rendering {
            test_support::notify(
                self.mailbox,
                test_support::Notice::FrontendError(error.to_string()),
            );
        }
        if let Err(error) = &rendering {
            log::error!(target: "Gpu", "Frontend render loop failed: {error}");
        }
        post(&self.proxy, Event::FrontendTextInput(false));
        if let Some(applets) = &self.frontend.applets {
            applets.close();
            applets.set_wake(None);
        }
        if let Some(services) = &self.frontend.services {
            services.set_waker(None);
        }
        self.drain_preparation();
        let retired = self.retire_remaining();
        if self.threads_left_running {
            exit_with_threads_left_running();
        }
        if self.capture.capturing {
            let _ = self
                .capture
                .renderdoc
                .as_mut()
                .expect("capture owner")
                .discard();
        }
        let Self {
            mut native,
            mut consumer,
            spare,
            compiler,
            document,
            background,
            capture,
            ..
        } = self;
        // As a guest session's shutdown: the renderer closes, the render loop
        // drains it, then the shared compiler shuts down.
        drop(spare);
        let closed = guest_window::close_renderer(&mut consumer, &mut native);
        drop(native);
        compiler.shutdown_shared();
        let result = rendering.and(retired).and(closed);
        if result.is_ok()
            && let Err(error) = profile.close()
        {
            log::warn!(target: "Gpu", "Allocation profile not saved: {error}");
        }
        // The rest drops as the render function's locals did: the menu
        // document, then the renderer, then the capture owner.
        drop(document);
        drop(consumer);
        drop(background);
        drop(capture);
        result
    }

    /// Refuses the preparation's result and waits for its thread to end, up
    /// to its deadline.
    fn drain_preparation(&mut self) {
        let Some(current) = &mut self.preparations.current else {
            return;
        };
        current.cancel();
        while !current.finished() {
            thread::park_timeout(Duration::from_millis(1));
        }
        self.forget_preparation();
    }

    /// Stops a guest still attached, and runs its teardown to the end while
    /// the render loop runs its last commands.
    fn retire_remaining(&mut self) -> Result<()> {
        if let Err(error) = self.stop_guest() {
            log::error!(target: "Hid", "Couldn't detach the game's input: {error}");
        }
        let Some(mut guest) = self.active.take() else {
            return Ok(());
        };
        let Some(GuestState::Stopping(stopping)) = guest.session.take() else {
            unreachable!("a stopped guest is stopping");
        };
        let mut window =
            StoppingWindow::new(&mut self.consumer, &mut self.native, &self.background);
        let mut outcome = stopping.run_to_end(&mut window);
        let rendered = window.rendered;
        let released = self.release_renderer(&mut outcome);
        rendered.and(released)?;
        outcome
            .failure
            .map_or(Ok(()), |failure| Err(Error::Session(Box::new(failure))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gameplay_controller_buttons_do_not_become_menu_commands() {
        use crate::native_input::PadButton;
        for button in [PadButton::East, PadButton::South, PadButton::Right] {
            assert!(!route_navigation(false, NavigationEvent::Press(button)));
            assert!(route_navigation(true, NavigationEvent::Press(button)));
            assert!(route_navigation(false, NavigationEvent::Release(button)));
        }
        assert!(route_navigation(false, NavigationEvent::PauseChord));
    }
}
