use crate::{
    input::{Input, Recipient},
    input_adapter::InputAdapter,
    native_input::{NativeInput, SdlDriver},
    platform::{self, EventLoop, EventLoopProxy, Handler, LoopEvent, PlatformEvent, WindowEvent},
    surface::WindowSurface,
};
use jinnxd_vulkan::graphics::{MemoryAllocationDomain, MemoryPoolClass};
use jinnxd_vulkan::{
    AllocationProfile, Capture, Device, Error, Frame, Overlay, OverlayContext, OverlayResources,
    PresentOutcome, PresentationSettings, Presenter, Result, SubmissionService,
};
use std::{
    io::Write,
    path::PathBuf,
    sync::{Arc, Condvar, Mutex},
    thread,
    time::{Duration, Instant},
};

#[derive(Clone)]
pub struct Options {
    pub width: u32,
    pub height: u32,
    pub fullscreen: crate::StartFullscreen,
    pub vsync: bool,
    pub color_space_passthrough: bool,
    pub validation: bool,
    pub overlay: bool,
    pub frames: Option<u32>,
    /// Optional process-wide telemetry for successful guest presentations.
    pub frame_events: Option<crate::frame_events::FrameEventSink>,
    pub capture: Option<PathBuf>,
    pub renderdoc: Option<String>,
    pub allocation: jinnxd_vulkan::graphics::AllocationSettings,
    pub title_directory: Option<PathBuf>,
    /// Where the saved binaries of the renderer programs (blits, format
    /// conversions, presentation effects) are kept for every game. None
    /// compiles them on each start.
    pub renderer_shader_cache: Option<PathBuf>,
    pub compute_probe: bool,
    pub presentation: PresentationSettings,
    pub window_policy: crate::WindowPolicy,
    pub hotkeys: crate::HotkeyBindings,
    pub actions: Option<crate::ActionSink>,
    pub pause_state: Option<Arc<dyn Fn() -> bool + Send + Sync>>,
    pub mute_state: Option<Arc<dyn Fn() -> bool + Send + Sync>>,
    pub device: jinnxd_vulkan::DeviceSettings,
    pub touch_aspect: Option<f32>,
    #[cfg(feature = "rmlui")]
    pub ui_preview: Option<crate::ui::Preview>,
    #[cfg(feature = "rmlui")]
    pub frontend: Option<Arc<crate::frontend::Frontend>>,
    /// The frontend opens with the boot intro.
    #[cfg(feature = "rmlui")]
    pub intro: bool,
    /// Whether the frontend's decorations move.
    #[cfg(feature = "rmlui")]
    pub motion_effects: crate::ui::MotionEffects,
    /// The UI assets a game window without the frontend draws its status
    /// bar with; none shows no bar.
    #[cfg(feature = "rmlui")]
    pub status_bar_assets: Option<PathBuf>,
    /// Where a game window without the frontend shows its status bar.
    #[cfg(feature = "rmlui")]
    pub status_bar: crate::frontend::StatusBarChoice,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            width: 1280,
            height: 720,
            fullscreen: crate::StartFullscreen::Off,
            vsync: true,
            color_space_passthrough: false,
            validation: false,
            overlay: false,
            frames: None,
            frame_events: None,
            capture: None,
            renderdoc: None,
            allocation: jinnxd_vulkan::graphics::AllocationSettings::default(),
            title_directory: None,
            renderer_shader_cache: None,
            compute_probe: false,
            presentation: PresentationSettings::default(),
            window_policy: crate::WindowPolicy::default(),
            hotkeys: crate::HotkeyBindings::default(),
            actions: None,
            pause_state: None,
            mute_state: None,
            device: jinnxd_vulkan::DeviceSettings::default(),
            touch_aspect: Some(16.0 / 9.0),
            #[cfg(feature = "rmlui")]
            ui_preview: None,
            #[cfg(feature = "rmlui")]
            frontend: None,
            #[cfg(feature = "rmlui")]
            intro: false,
            #[cfg(feature = "rmlui")]
            motion_effects: crate::ui::MotionEffects::default(),
            #[cfg(feature = "rmlui")]
            status_bar_assets: None,
            #[cfg(feature = "rmlui")]
            status_bar: crate::frontend::StatusBarChoice::default(),
        }
    }
}
struct Control {
    size: [u32; 2],
    dirty: bool,
    suspended: bool,
    stop: bool,
    overlay: bool,
    touch_aspect: Option<f32>,
    /// The share of the window's height at its bottom that the game image
    /// leaves to the status bar, as `jinnxd_vulkan::game_rows` rounds it.
    reserved_bottom: f32,
    #[cfg(feature = "rmlui")]
    /// Window input for the Library preview.
    ui_input: Vec<Input>,
    #[cfg(feature = "rmlui")]
    frontend_input: Vec<crate::native_input::NavigationEvent>,
    #[cfg(feature = "rmlui")]
    frontend_controllers: Vec<crate::native_input::ControllerEvent>,
    #[cfg(feature = "rmlui")]
    frontend_raw: Vec<Input>,
    /// The frontend's host pause: the pause hotkey or focus loss. The render
    /// owner combines it with the menu's pause into one guest request.
    #[cfg(feature = "rmlui")]
    frontend_host_pause: bool,
    #[cfg(all(feature = "rmlui", feature = "test-support"))]
    frontend_capture: Option<PathBuf>,
    /// The refresh and pixel density of the window's display.
    #[cfg(feature = "rmlui")]
    display: platform::WindowDisplay,
    /// The window is in full screen, as its last event reported.
    #[cfg(feature = "rmlui")]
    fullscreen: bool,
}
struct Mailbox {
    state: Mutex<Control>,
    wake: Condvar,
    render_thread: std::sync::OnceLock<thread::Thread>,
    #[cfg(feature = "test-support")]
    notices: Option<std::sync::mpsc::Sender<test_support::Notice>>,
    #[cfg(feature = "test-support")]
    settings: test_support::Settings,
}
impl Mailbox {
    /// Hands the window's pixel size, and the frontend the window's display,
    /// to the presentation; call it on the event thread.
    fn publish_window(&self, window: &sdl3::video::Window) {
        let (width, height) = window.size_in_pixels();
        #[cfg(feature = "rmlui")]
        let display = platform::WindowDisplay::of(window);
        self.update(|c| {
            c.size = [width, height];
            #[cfg(feature = "rmlui")]
            {
                c.display = display;
            }
            c.dirty = true;
        });
    }
    /// Hands the window's full screen state to the frontend and the status
    /// bar, which shows in a window only.
    fn publish_fullscreen(&self, fullscreen: bool) {
        #[cfg(feature = "rmlui")]
        self.update(|c| {
            c.fullscreen = fullscreen;
            c.dirty = true;
        });
        #[cfg(not(feature = "rmlui"))]
        let _ = fullscreen;
    }
    /// The window is in full screen, as the event thread last published.
    #[cfg(feature = "rmlui")]
    fn fullscreen(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .fullscreen
    }
    fn wait_attempt(&self, next: &mut Instant, interval: Duration) -> bool {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while !state.stop {
            if state.dirty {
                *next = Instant::now() + interval;
                return true;
            }
            let Some(delay) = next.checked_duration_since(Instant::now()) else {
                *next = Instant::now() + interval;
                return true;
            };
            state = self
                .wake
                .wait_timeout(state, delay)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        false
    }
    fn signal_work(&self) {
        if let Some(owner) = self.render_thread.get() {
            owner.unpark();
        }
    }
    fn waker(self: &Arc<Self>) -> crate::guest::Waker {
        let mailbox = Arc::downgrade(self);
        Arc::new(move || {
            if let Some(mailbox) = mailbox.upgrade() {
                mailbox.signal_work();
            }
        })
    }
    fn update(&self, update: impl FnOnce(&mut Control)) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        update(&mut state);
        self.wake.notify_one();
        if let Some(owner) = self.render_thread.get() {
            owner.unpark();
        }
    }
}
#[cfg(feature = "test-support")]
pub mod test_support;
#[derive(Debug)]
enum Event {
    #[cfg(feature = "rmlui")]
    FrontendCapture(bool),
    #[cfg(feature = "rmlui")]
    FrontendPrompt,
    #[cfg(feature = "rmlui")]
    FrontendTextInput(bool),
    /// A controller screen opened or closed: watch L + R joins or stop.
    #[cfg(feature = "rmlui")]
    FrontendWatchJoins(bool),
    /// The mapping sheet's capture started, changed or ended.
    #[cfg(feature = "rmlui")]
    FrontendBindingCapture(Option<crate::native_input::CaptureRequest>),
    /// The Motion page starts, changes or stops reading a controller.
    #[cfg(feature = "rmlui")]
    FrontendMotionMonitor(Option<crate::native_input::MotionRequest>),
    /// The frontend saved new shortcuts.
    #[cfg(feature = "rmlui")]
    FrontendHotkeys(crate::HotkeyBindings),
    /// The frontend's Full screen control: enter full screen, or leave it.
    #[cfg(feature = "rmlui")]
    FrontendToggleFullscreen,
    #[cfg(feature = "rmlui")]
    FrontendInputOperation {
        request: u64,
        operation: crate::native_input::InputOperation,
    },
    /// The frontend returned to the game: the host pause ends as well.
    #[cfg(feature = "rmlui")]
    FrontendResume,
    #[cfg(feature = "rmlui")]
    FrontendNavigation(crate::native_input::NavigationEvent),
    #[cfg(feature = "rmlui")]
    FrontendControllers(crate::native_input::ControllerEvent),
    #[cfg(feature = "test-support")]
    Test(test_support::Command),
    Stop,
    CursorVisible(bool),
    Finished(Result<()>),
}
/// Posts `event` to the event thread. Posting fails only after the event loop
/// has exited, when no handler remains for any event, so the event is dropped.
fn post(proxy: &EventLoopProxy<Event>, event: Event) {
    drop(proxy.send_event(event));
}
#[cfg(feature = "rmlui")]
mod frontend_loop;
mod guest_loop;
mod guest_window;
mod input_loop;
#[cfg(feature = "rmlui")]
mod status_bar;
#[cfg(not(feature = "rmlui"))]
#[path = "session/no_status_bar.rs"]
mod status_bar;

/// A running guest that has not presented for this long no longer carries
/// what the window draws over it; the window presents that itself, over the
/// guest's last frame.
const GUEST_FRAME_GAP: Duration = Duration::from_millis(100);

/// The frontend's surface where no game image exists, as RGBA8 bytes: the
/// menu ground, #0B0B0E. The UI blends over it in encoded values.
const IDLE_BACKGROUND: [u8; 4] = [11, 11, 14, 255];

type GuestFactory = Box<dyn FnOnce(crate::GuestNative) -> crate::AttachResult + Send>;

struct App {
    options: Options,
    window: Option<sdl3::video::Window>,
    /// Whether the window is covered, minimized or hidden; any of them
    /// suspends presentation.
    visibility: Visibility,
    mailbox: Arc<Mailbox>,
    worker: Option<thread::JoinHandle<()>>,
    proxy: EventLoopProxy<Event>,
    input: InputAdapter,
    result: Option<Result<()>>,
    /// The run ends after the current events.
    exit: bool,
    guest_factory: Option<GuestFactory>,
    guest_control: Option<crate::GuestControl>,
    input_loop: Option<input_loop::InputLoop>,
    /// The input owner's handle, which the render owner takes to attach and
    /// detach guests.
    guest_input: Option<input_loop::SessionInput>,
    sdl_driver: Option<SdlDriver>,
    input_error: Option<Error>,
    cursor_inside: bool,
    last_cursor_move: Instant,
    /// Full screen as last requested, or as the window last reported when
    /// that came later; the shortcut toggles this, so presses that come
    /// before the window manager answers each change the request.
    fullscreen: bool,
    /// The mapping sheet captures a key, so the full screen shortcut is a
    /// key to bind rather than a command.
    #[cfg(feature = "rmlui")]
    binding_capture: bool,
    #[cfg(feature = "rmlui")]
    service_acks: std::collections::VecDeque<crate::frontend::services::Command>,
    /// A frontend's input delivery, which attaches each guest's sink.
    #[cfg(feature = "rmlui")]
    frontend_input: Option<Arc<Mutex<crate::native_input::InputDelivery>>>,
}
#[derive(Default)]
struct Visibility {
    occluded: bool,
    minimized: bool,
    hidden: bool,
}
impl Visibility {
    fn suspended(&self) -> bool {
        self.occluded || self.minimized || self.hidden
    }
}
impl Handler<Event> for App {
    fn handle(&mut self, event: LoopEvent<Event>) {
        match event {
            LoopEvent::User(event) => self.user_event(event),
            LoopEvent::Platform(PlatformEvent::Window(id, event)) => self.window_event(id, event),
            LoopEvent::Platform(PlatformEvent::Joystick(event)) => {
                let Some(driver) = &mut self.sdl_driver else {
                    return;
                };
                if let Err(error) = driver.handle(event) {
                    self.input_error = Some(Error::Message(error.to_string()));
                    self.stop_input();
                    self.mailbox.update(|state| state.stop = true);
                }
            }
            LoopEvent::Platform(PlatformEvent::DisplayModeChanged) => self.publish_size(),
            LoopEvent::Platform(PlatformEvent::Quit) => self.close(),
            LoopEvent::Platform(PlatformEvent::Other) => {}
        }
    }
    fn resizing(&mut self) {
        self.publish_size();
    }
}
impl App {
    /// Opens the window and its surface, then starts the render owner with
    /// them.
    fn open_window(&mut self, video: &sdl3::VideoSubsystem) {
        let title = if is_ui_preview(&self.options) {
            "jinnxd Library preview"
        } else if self.guest_control.is_some() || is_frontend(&self.options) {
            "jinnxd"
        } else {
            "jinnxd presentation diagnostic"
        };
        let placement = platform::Placement {
            display: self.options.window_policy.display,
            fullscreen: self
                .fullscreen
                .then(|| fullscreen_mode(&self.options.window_policy)),
        };
        let window = match platform::create_window(
            video,
            title,
            [self.options.width, self.options.height],
            &placement,
        ) {
            Ok(window) => window,
            Err(error) => {
                self.result = Some(Err(Error::Message(error)));
                self.exit = true;
                return;
            }
        };
        let surface = match WindowSurface::new(&window, self.options.validation) {
            Ok(surface) => surface,
            Err(error) => {
                self.result = Some(Err(error));
                self.exit = true;
                return;
            }
        };
        self.mailbox.publish_window(&window);
        let mailbox = self.mailbox.clone();
        let proxy = self.proxy.clone();
        let options = self.options.clone();
        let guest_factory = self.guest_factory.take();
        let guest_control = self.guest_control.clone();
        let guest_input = self.guest_input.take();
        self.worker = Some(thread::spawn(move || {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                render(
                    surface,
                    &mailbox,
                    options,
                    guest_input,
                    guest_factory,
                    guest_control,
                    #[cfg(feature = "rmlui")]
                    proxy.clone(),
                )
            }))
            .unwrap_or_else(|_| Err(Error::Message("presentation thread panicked".into())));
            post(&proxy, Event::Finished(result));
        }));
        self.window = Some(window);
        self.publish_input_size();
    }
    fn user_event(&mut self, event: Event) {
        match event {
            #[cfg(feature = "rmlui")]
            Event::FrontendCapture(capture) => self.input.capture(capture),
            #[cfg(feature = "rmlui")]
            Event::FrontendPrompt => {
                if self
                    .options
                    .frontend
                    .as_ref()
                    .and_then(|f| f.applets.as_ref())
                    .is_some_and(|a| a.snapshot().captures_input)
                {
                    self.input.capture(true);
                }
                self.mailbox.update(|state| state.dirty = true);
            }
            #[cfg(feature = "rmlui")]
            Event::FrontendTextInput(enabled) => {
                if let Some(window) = &self.window {
                    platform::set_text_input(window, enabled);
                }
            }
            #[cfg(feature = "rmlui")]
            Event::FrontendWatchJoins(watch) => {
                if let Some(delivery) = &self.frontend_input {
                    delivery.lock().unwrap().watch_joins(watch);
                }
            }
            #[cfg(feature = "rmlui")]
            Event::FrontendBindingCapture(request) => {
                self.binding_capture = request.is_some();
                if let Some(delivery) = &self.frontend_input {
                    delivery.lock().unwrap().capture_bindings(request);
                }
            }
            #[cfg(feature = "rmlui")]
            Event::FrontendMotionMonitor(request) => {
                if let Some(delivery) = &self.frontend_input {
                    delivery.lock().unwrap().monitor_motion(request);
                }
            }
            #[cfg(feature = "rmlui")]
            Event::FrontendHotkeys(hotkeys) => {
                self.options.hotkeys = hotkeys;
                if let Some(input) = &self.input_loop {
                    input.set_hotkeys(hotkeys);
                }
            }
            #[cfg(feature = "rmlui")]
            Event::FrontendToggleFullscreen => self.toggle_fullscreen(),
            #[cfg(feature = "rmlui")]
            Event::FrontendInputOperation { request, operation } => {
                let result = self
                    .frontend_input
                    .as_ref()
                    .ok_or_else(|| "Controller input is unavailable.".to_string())
                    .and_then(|delivery| {
                        delivery
                            .lock()
                            .unwrap()
                            .service_operation(operation)
                            .map_err(|e| e.to_string())
                    });
                self.service_acks
                    .push_back(crate::frontend::services::Command::InputCompleted {
                        request,
                        result,
                    });
                self.flush_service_acks();
            }
            #[cfg(feature = "rmlui")]
            Event::FrontendResume => {
                if let Some(input) = &self.input_loop {
                    input.release_host_pause(&self.mailbox);
                }
            }
            #[cfg(feature = "rmlui")]
            Event::FrontendNavigation(event) => {
                if frontend_loop::route_navigation(self.input.is_captured(), event) {
                    if event == crate::native_input::NavigationEvent::PauseChord {
                        self.input.capture(true);
                    }
                    self.mailbox.update(|state| {
                        state.frontend_input.push(event);
                        state.dirty = true;
                    });
                }
            }
            #[cfg(feature = "rmlui")]
            // The frontend asks for a frame when an event changes what it
            // shows.
            Event::FrontendControllers(event) => self.mailbox.update(|state| {
                state.frontend_controllers.push(event);
            }),
            #[cfg(feature = "test-support")]
            Event::Test(command) => {
                use test_support::{Command, Notice};
                let Some(id) = self.window.as_ref().map(|window| window.id()) else {
                    return;
                };
                match command {
                    #[cfg(feature = "rmlui")]
                    Command::Text(text) => self.window_event(id, WindowEvent::Text(text)),
                    #[cfg(feature = "rmlui")]
                    Command::FrontendCapture(path) => self.mailbox.update(|state| {
                        state.frontend_capture = Some(path);
                        state.dirty = true;
                    }),
                    Command::Resize([width, height]) => {
                        if let Some(window) = &mut self.window
                            && let Err(error) = window.set_size(width, height)
                        {
                            eprintln!("test resize to {width}x{height} failed: {error}");
                        }
                    }
                    Command::Minimize => self.window_event(id, WindowEvent::Minimized(true)),
                    Command::Restore => self.window_event(id, WindowEvent::Minimized(false)),
                    Command::Pointer => {
                        self.window_event(id, WindowEvent::PointerMoved([21., 34.]))
                    }
                    Command::Ping => test_support::notify(&self.mailbox, Notice::Pong),
                    Command::KeyLayout(scancode, keycode, down) => self.window_event(
                        id,
                        WindowEvent::Key {
                            scancode,
                            keycode,
                            down,
                            repeat: false,
                        },
                    ),
                    Command::Focus(focused) => self.window_event(id, WindowEvent::Focus(focused)),
                }
            }
            Event::CursorVisible(visible) => {
                if self.window.is_some() {
                    platform::set_cursor_visible(visible);
                }
            }
            Event::Stop => {
                self.stop_input();
                self.mailbox.update(|c| c.stop = true);
            }
            Event::Finished(result) => {
                self.stop_input();
                self.result = Some(result);
                self.exit = true;
            }
        }
    }
    fn window_event(&mut self, id: u32, event: WindowEvent) {
        if self.window.as_ref().is_none_or(|window| window.id() != id) {
            return;
        }
        #[cfg(feature = "rmlui")]
        if let WindowEvent::Key {
            scancode,
            down,
            repeat,
            ..
        } = event
        {
            capture_frontend_menu_key(&mut self.input, &self.options, scancode, down && !repeat);
        }
        if let WindowEvent::Key {
            scancode,
            down: true,
            repeat: false,
            ..
        } = event
            && Some(scancode) == self.options.hotkeys.toggle_fullscreen.0
            && !self.captures_binding()
        {
            self.toggle_fullscreen();
        }
        if let Some(captured) = self.input.window_event(&event) {
            self.mailbox.update(|c| {
                c.overlay = captured;
                c.dirty = true;
            });
        }
        if let Some(input) = &self.input_loop {
            input.record_cursor(&event);
        }
        match event {
            WindowEvent::PointerEntered if self.input_loop.is_none() => self.cursor_inside = true,
            WindowEvent::PointerLeft if self.input_loop.is_none() => self.cursor_inside = false,
            WindowEvent::PointerMoved(_) if self.input_loop.is_none() => {
                self.last_cursor_move = Instant::now()
            }
            WindowEvent::CloseRequested => self.close(),
            WindowEvent::Resized => self.publish_size(),
            WindowEvent::Occluded(occluded) => self.set_visibility(|v| v.occluded = occluded),
            WindowEvent::Minimized(minimized) => self.set_visibility(|v| v.minimized = minimized),
            WindowEvent::Hidden(hidden) => self.set_visibility(|v| v.hidden = hidden),
            WindowEvent::Fullscreen(fullscreen) => {
                self.fullscreen = fullscreen;
                self.mailbox.publish_fullscreen(fullscreen);
            }
            _ => {}
        }
    }
    /// Hands the window's pixel size and display to the presentation and its
    /// window size to input.
    fn publish_size(&mut self) {
        if let Some(window) = &self.window {
            self.mailbox.publish_window(window);
        }
        self.publish_input_size();
    }
    /// Enters full screen as the window policy sets it, or leaves it. A
    /// window that cannot change stays as it is.
    fn toggle_fullscreen(&mut self) {
        let Some(window) = &mut self.window else {
            return;
        };
        let request = !self.fullscreen;
        let mode = request.then(|| fullscreen_mode(&self.options.window_policy));
        match platform::set_fullscreen(window, mode.as_ref()) {
            Ok(()) => self.fullscreen = request,
            Err(error) => {
                log::warn!(target: "Application", "The window did not change full screen: {error}");
            }
        }
    }
    fn captures_binding(&self) -> bool {
        #[cfg(feature = "rmlui")]
        {
            self.binding_capture
        }
        #[cfg(not(feature = "rmlui"))]
        {
            false
        }
    }
    fn set_visibility(&mut self, change: impl FnOnce(&mut Visibility)) {
        change(&mut self.visibility);
        let suspended = self.visibility.suspended();
        self.mailbox.update(|c| {
            c.suspended = suspended;
            c.dirty = true;
        });
    }
    /// The window's close button or the system asks to end the run.
    fn close(&mut self) {
        self.stop_input();
        self.mailbox.update(|c| c.stop = true);
    }
    /// Work between event batches; returns when the loop must wake next.
    fn before_wait(&mut self) -> Option<Instant> {
        #[cfg(feature = "rmlui")]
        self.flush_service_acks();
        if self.input_loop.is_none() && self.window.is_some() {
            platform::set_cursor_visible(
                self.options
                    .window_policy
                    .cursor_visible(self.cursor_inside, self.last_cursor_move.elapsed()),
            );
        }
        let mut wake = self
            .input_loop
            .as_ref()
            .and_then(|input| input.window_input().update_scroll());
        if self.input_loop.is_none()
            && self.options.window_policy.cursor == crate::CursorMode::OnIdle
            && self.last_cursor_move.elapsed() < Duration::from_secs(5)
        {
            let cursor = self.last_cursor_move + Duration::from_secs(5);
            wake = Some(wake.map_or(cursor, |wake| wake.min(cursor)));
        }
        wake
    }
    #[cfg(feature = "rmlui")]
    fn flush_service_acks(&mut self) {
        use crate::frontend::services::SendError;
        let Some(port) = self
            .options
            .frontend
            .as_ref()
            .and_then(|f| f.services.as_ref())
        else {
            self.service_acks.clear();
            return;
        };
        while let Some(command) = self.service_acks.front() {
            match port.try_send(command.clone()) {
                Err(SendError::Full) => break,
                _ => {
                    self.service_acks.pop_front();
                }
            }
        }
    }
    /// Publishes the window's client size in window coordinates, the
    /// pointer's coordinates, to the input update thread.
    fn publish_input_size(&self) {
        if let (Some(input), Some(window)) = (&self.input_loop, &self.window) {
            let (width, height) = window.size();
            input.set_client_size([width.max(1), height.max(1)]);
        }
    }
    /// Ends host input: the update thread publishes released controls and
    /// stops, then SDL's controller owner closes.
    fn stop_input(&mut self) {
        if let Some(input) = self.input_loop.take()
            && let Err(error) = input.stop()
        {
            self.input_error
                .get_or_insert(Error::Message(error.to_string()));
        }
        self.input.focus(false);
        // The update thread has ended, so the driver holds the last gamepads.
        self.sdl_driver = None;
    }
}

/// A fresh Escape press, not repeated, on a frontend's
/// window captures input for its menu.
#[cfg(feature = "rmlui")]
fn capture_frontend_menu_key(
    input: &mut InputAdapter,
    options: &Options,
    key: crate::input::Scancode,
    fresh_press: bool,
) {
    if is_frontend(options)
        && !input.is_captured()
        && fresh_press
        && key == crate::input::Scancode::ESCAPE
    {
        input.capture(true);
    }
}
/// The full screen the window policy asks for: the desktop's, or the
/// display switched to the exclusive resolution. Inside gamescope it is the
/// desktop's: a mode switch there changes only the size the window renders
/// at, which gamescope scales to the display again.
fn fullscreen_mode(policy: &crate::WindowPolicy) -> platform::Fullscreen {
    if policy.exclusive_fullscreen && !platform::inside_gamescope() {
        platform::Fullscreen::Exclusive([policy.exclusive_width, policy.exclusive_height])
    } else {
        platform::Fullscreen::Desktop
    }
}
fn is_frontend(options: &Options) -> bool {
    #[cfg(feature = "rmlui")]
    {
        options.frontend.is_some()
    }
    #[cfg(not(feature = "rmlui"))]
    {
        let _ = options;
        false
    }
}
fn is_ui_preview(options: &Options) -> bool {
    #[cfg(feature = "rmlui")]
    {
        options.ui_preview.is_some()
    }
    #[cfg(not(feature = "rmlui"))]
    {
        let _ = options;
        false
    }
}

#[cfg(feature = "rmlui")]
pub fn run_frontend(mut options: Options, frontend: crate::frontend::Frontend) -> Result<()> {
    options.frontend = Some(Arc::new(frontend));
    run(options)
}
pub fn run(options: Options) -> Result<()> {
    run_with_input(options, |_, _| {})
}

pub fn run_with_input(
    options: Options,
    sink: impl FnMut(Recipient, Input) + 'static,
) -> Result<()> {
    let events = EventLoop::new().map_err(|e| Error::Message(e.to_string()))?;
    run_events(
        options,
        sink,
        events,
        #[cfg(feature = "test-support")]
        None,
        #[cfg(feature = "test-support")]
        test_support::Settings::default(),
    )
}
/// Compose guest owners on the renderer thread using its sole Vulkan queue.
/// Content loading and firmware/configuration remain the launcher's responsibility.
pub fn run_guest(
    options: Options,
    control: crate::GuestControl,
    factory: impl FnOnce(crate::GuestNative) -> crate::AttachResult + Send + 'static,
    sink: impl FnMut(Recipient, Input) + 'static,
) -> Result<()> {
    WindowSession::new()?.run_guest_owner(options, control, None, factory, sink)
}
pub fn run_guest_with_delivery(
    options: Options,
    control: crate::GuestControl,
    input: NativeInput,
    factory: impl FnOnce(crate::GuestNative) -> crate::AttachResult + Send + 'static,
    sink: impl FnMut(Recipient, Input) + 'static,
) -> Result<()> {
    WindowSession::new()?.run_guest_with_delivery(options, control, input, factory, sink)
}
/// Retains SDL video and its event loop across orderly application restarts;
/// each run opens and closes its own window. Create it on the thread that
/// runs it, the process's main thread in the application.
pub struct WindowSession {
    events: EventLoop<Event>,
}
impl WindowSession {
    pub fn new() -> Result<Self> {
        Ok(Self {
            events: EventLoop::new().map_err(|error| Error::Message(error.to_string()))?,
        })
    }
    /// Open another presentation or preview owner on this retained event loop.
    pub fn run(&mut self, options: Options) -> Result<()> {
        run_events_owner(
            options,
            |_, _| {},
            &mut self.events,
            None,
            None,
            None,
            #[cfg(feature = "test-support")]
            None,
            #[cfg(feature = "test-support")]
            test_support::Settings::default(),
        )
    }
    #[cfg(feature = "rmlui")]
    pub fn run_frontend(
        &mut self,
        mut options: Options,
        frontend: crate::frontend::Frontend,
    ) -> Result<()> {
        options.frontend = Some(Arc::new(frontend));
        self.run(options)
    }
    pub fn run_guest_with_delivery(
        &mut self,
        options: Options,
        control: crate::GuestControl,
        input: NativeInput,
        factory: impl FnOnce(crate::GuestNative) -> crate::AttachResult + Send + 'static,
        sink: impl FnMut(Recipient, Input) + 'static,
    ) -> Result<()> {
        self.run_guest_owner(options, control, Some(input), factory, sink)
    }
    fn run_guest_owner(
        &mut self,
        options: Options,
        control: crate::GuestControl,
        input: Option<NativeInput>,
        factory: impl FnOnce(crate::GuestNative) -> crate::AttachResult + Send + 'static,
        sink: impl FnMut(Recipient, Input) + 'static,
    ) -> Result<()> {
        run_events_owner(
            options,
            sink,
            &mut self.events,
            input,
            Some(Box::new(factory)),
            Some(control),
            #[cfg(feature = "test-support")]
            None,
            #[cfg(feature = "test-support")]
            test_support::Settings::default(),
        )
    }
}
fn run_events(
    options: Options,
    sink: impl FnMut(Recipient, Input) + 'static,
    mut events: EventLoop<Event>,
    #[cfg(feature = "test-support")] notices: Option<std::sync::mpsc::Sender<test_support::Notice>>,
    #[cfg(feature = "test-support")] settings: test_support::Settings,
) -> Result<()> {
    run_events_owner(
        options,
        sink,
        &mut events,
        None,
        None,
        None,
        #[cfg(feature = "test-support")]
        notices,
        #[cfg(feature = "test-support")]
        settings,
    )
}

#[cfg_attr(
    feature = "test-support",
    expect(
        clippy::too_many_arguments,
        reason = "test-support adds event notices and injected window settings to the event-loop owners"
    )
)]
fn run_events_owner(
    options: Options,
    mut sink: impl FnMut(Recipient, Input) + 'static,
    events: &mut EventLoop<Event>,
    input: Option<NativeInput>,
    guest_factory: Option<GuestFactory>,
    guest_control: Option<crate::GuestControl>,
    #[cfg(feature = "test-support")] notices: Option<std::sync::mpsc::Sender<test_support::Notice>>,
    #[cfg(feature = "test-support")] settings: test_support::Settings,
) -> Result<()> {
    #[cfg(feature = "rmlui")]
    let input = if let Some(frontend) = &options.frontend {
        Some(
            NativeInput::open_detached(frontend.input.clone())
                .map_err(|error| Error::Message(error.to_string()))?,
        )
    } else {
        input
    };
    let fullscreen = options.fullscreen.opens_fullscreen();
    let proxy = events.create_proxy();
    let _ctrl_c = {
        let proxy = proxy.clone();
        crate::CtrlC::attach(move || post(&proxy, Event::Stop))?
    };
    let mailbox = Arc::new(Mailbox {
        state: Mutex::new(Control {
            size: [options.width, options.height],
            dirty: true,
            suspended: false,
            stop: false,
            overlay: options.overlay,
            touch_aspect: options.touch_aspect,
            reserved_bottom: 0.0,
            #[cfg(feature = "rmlui")]
            display: Default::default(),
            #[cfg(feature = "rmlui")]
            fullscreen,
            #[cfg(feature = "rmlui")]
            ui_input: Vec::new(),
            #[cfg(feature = "rmlui")]
            frontend_input: Vec::new(),
            #[cfg(feature = "rmlui")]
            frontend_controllers: Vec::new(),
            #[cfg(feature = "rmlui")]
            frontend_raw: Vec::new(),
            #[cfg(feature = "rmlui")]
            frontend_host_pause: false,
            #[cfg(all(feature = "rmlui", feature = "test-support"))]
            frontend_capture: None,
        }),
        wake: Condvar::new(),
        render_thread: Default::default(),
        #[cfg(feature = "test-support")]
        notices,
        #[cfg(feature = "test-support")]
        settings,
    });
    // A game session holds a 1 ms process timer resolution.
    let _timer_resolution = guest_control
        .as_ref()
        .map(|_| jinnxd_common::timer_resolution::MultimediaTimerResolution::new(1));
    #[cfg(feature = "rmlui")]
    if let Some(frontend) = &options.frontend {
        let service_mailbox = mailbox.clone();
        if let Some(services) = &frontend.services {
            services.set_waker(Some(Arc::new(move || {
                service_mailbox.update(|state| state.dirty = true)
            })));
        }
        let applet_mailbox = mailbox.clone();
        let applet_proxy = proxy.clone();
        if let Some(applets) = &frontend.applets {
            let weak = Arc::downgrade(applets);
            applets.set_wake(Some(Arc::new(move || {
                if weak.upgrade().is_some_and(|a| a.snapshot().captures_input) {
                    post(&applet_proxy, Event::FrontendPrompt);
                }
                applet_mailbox.update(|state| state.dirty = true);
            })));
        }
    }
    // A frontend's delivery stays open across guests; the update thread hands
    // its navigation edges to this event thread.
    #[cfg(feature = "rmlui")]
    let frontend_input = is_frontend(&options)
        .then(|| input.as_ref().map(|input| input.delivery.clone()))
        .flatten();
    #[cfg(feature = "rmlui")]
    let after_update: Option<input_loop::AfterUpdate> = frontend_input.as_ref().map(|_| {
        let navigation = proxy.clone();
        Box::new(move |delivery: &mut crate::native_input::InputDelivery| {
            for event in delivery.drain_navigation() {
                post(&navigation, Event::FrontendNavigation(event));
            }
            for event in delivery.drain_controller_events() {
                post(&navigation, Event::FrontendControllers(event));
            }
        }) as input_loop::AfterUpdate
    });
    #[cfg(not(feature = "rmlui"))]
    let after_update = None;
    let (input_loop, guest_input, sdl_driver) = match input {
        Some(NativeInput { delivery, driver }) => {
            let size = [options.width, options.height];
            let input_loop = input_loop::InputLoop::start(
                delivery.clone(),
                mailbox.clone(),
                size,
                &options,
                guest_control.is_some() || is_frontend(&options),
                proxy.clone(),
                after_update,
            )
            .map_err(|error| Error::Message(error.to_string()))?;
            let guest_input = input_loop.session_input(delivery);
            (Some(input_loop), Some(guest_input), Some(driver))
        }
        None => (None, None, None),
    };
    let window_input = input_loop
        .as_ref()
        .map(|input| input.window_input().clone());
    #[cfg(feature = "rmlui")]
    let frontend_delivery = frontend_input.clone();
    #[cfg(feature = "rmlui")]
    let ui_mailbox = is_ui_preview(&options).then(|| mailbox.clone());
    #[cfg(feature = "rmlui")]
    let frontend_mailbox = is_frontend(&options).then(|| mailbox.clone());
    let diagnostic_overlay =
        guest_control.is_none() && !is_ui_preview(&options) && !is_frontend(&options);
    let mut app = App {
        options,
        window: None,
        visibility: Visibility::default(),
        mailbox,
        worker: None,
        proxy,
        input: InputAdapter::with_diagnostic_overlay(
            diagnostic_overlay,
            move |recipient, input| {
                #[cfg(feature = "rmlui")]
                if recipient == Recipient::Overlay
                    && let Some(mailbox) = &ui_mailbox
                {
                    mailbox.update(|state| {
                        state.ui_input.push(input.clone());
                        state.dirty = true;
                    });
                }
                #[cfg(feature = "rmlui")]
                if recipient == Recipient::Overlay
                    && let Some(mailbox) = &frontend_mailbox
                {
                    mailbox.update(|state| {
                        state.frontend_raw.push(input.clone());
                        state.dirty = true;
                    });
                }
                #[cfg(feature = "rmlui")]
                if let Some(delivery) = &frontend_delivery {
                    delivery.lock().unwrap().on_frontend_input(&input);
                }
                if let Some(window_input) = &window_input {
                    window_input.on_input(recipient, &input);
                }
                sink(recipient, input);
            },
        ),
        result: None,
        exit: false,
        guest_factory,
        guest_control,
        input_loop,
        guest_input,
        sdl_driver,
        cursor_inside: false,
        last_cursor_move: Instant::now(),
        fullscreen,
        #[cfg(feature = "rmlui")]
        binding_capture: false,
        #[cfg(feature = "rmlui")]
        service_acks: std::collections::VecDeque::new(),
        input_error: None,
        #[cfg(feature = "rmlui")]
        frontend_input,
    };
    app.input
        .capture(app.options.overlay || is_ui_preview(&app.options) || is_frontend(&app.options));
    app.open_window(events.video());
    while !app.exit {
        let wake = app.before_wait();
        events.dispatch(wake, &mut app);
    }
    app.stop_input();
    app.mailbox.update(|c| c.stop = true);
    // The render owner drops the surface before the window closes with `app`.
    if let Some(worker) = app.worker.take() {
        worker
            .join()
            .map_err(|_| Error::Message("presentation thread panicked".into()))?;
    }
    if let Some(error) = app.input_error {
        return Err(error);
    }
    app.result.unwrap_or_else(|| {
        Err(Error::Message(
            "window loop exited before renderer shutdown".into(),
        ))
    })
}
// Requests received while an older presentation is pending must survive its
// completion. Window events and timed UI navigation share this state.
#[derive(Default)]
struct Redraw {
    now: bool,
    after_present: bool,
}
impl Redraw {
    fn request(&mut self, frame_pending: bool) {
        self.now = true;
        self.after_present |= frame_pending;
    }
    fn presented(&mut self, finishing_resize: bool) {
        self.now = std::mem::take(&mut self.after_present) || finishing_resize;
    }
}

struct DiagnosticOverlay;
impl Overlay for DiagnosticOverlay {
    fn record(&mut self, context: OverlayContext<'_>) -> Result<Option<OverlayResources>> {
        let [w, h] = context.extent;
        context.solid_rect(
            [w / 4, h / 4, (w / 2).max(1), (h / 2).max(1)],
            [0., 1., 0., 0.5],
        )?;
        Ok(None)
    }
}
fn render(
    surface: WindowSurface,
    mailbox: &Arc<Mailbox>,
    options: Options,
    guest_input: Option<input_loop::SessionInput>,
    guest_factory: Option<GuestFactory>,
    guest_control: Option<crate::GuestControl>,
    #[cfg(feature = "rmlui")] proxy: EventLoopProxy<Event>,
) -> Result<()> {
    let log = surface.instance().validation_log();
    let result = (|| {
        let (device, mut queue) =
            Device::for_surface_with(surface.borrow(), options.device.clone())?;
        eprintln!("presentation: {}", device.name());
        log::info!(
            target: "Gpu",
            "Matrix multiply-adds: {}",
            if device.capabilities().shader_host().mixed_dot_product {
                "mixed dot products"
            } else {
                "fused multiply-adds"
            }
        );
        jinnxd_vulkan::graphics::log_uma_vram_cap(&device, &options.allocation);
        let profile = AllocationProfile::new(&device, &options.allocation)?;
        if let Some(directory) = &options.title_directory {
            std::fs::create_dir_all(directory).map_err(|e| {
                Error::Message(format!("title directory {}: {e}", directory.display()))
            })?;
            profile.use_title_profile(directory)?;
        }
        // Guest presentation shares the renderer's allocation profile and
        // startup-frame storage; other presentation uses its own domains.
        let images = Arc::new(MemoryAllocationDomain::new_profiled(
            device.clone(),
            MemoryPoolClass::OptimalImage,
            options.allocation.clone(),
            profile.clone(),
        ));
        let staging = Arc::new(MemoryAllocationDomain::new_profiled(
            device.clone(),
            MemoryPoolClass::Buffer,
            options.allocation.clone(),
            profile.clone(),
        ));
        let compiler = jinnxd_vulkan::compute::ComputeCompiler::new(
            device.clone(),
            jinnxd_vulkan::compute::CompileLimits::default(),
        )?;
        if let Some(directory) = &options.renderer_shader_cache {
            configure_renderer_shader_cache(&compiler, directory);
        }
        // The presenter is dropped before capture cleanup, while its window and
        // instance still live. An interrupted owned capture is discarded.
        let mut renderdoc = options
            .renderdoc
            .as_ref()
            .map(|_| surface.renderdoc())
            .transpose()?;
        #[cfg(feature = "rmlui")]
        if let Some(frontend) = &options.frontend {
            return frontend_loop::render_frontend(
                frontend_loop::Owners {
                    mailbox,
                    options: &options,
                    input: guest_input,
                    profile: &profile,
                    frontend: frontend.clone(),
                    proxy,
                },
                frontend_loop::Graphics {
                    surface: surface.borrow(),
                    queue,
                    compiler: Arc::new(compiler),
                    images,
                    staging,
                    renderdoc,
                },
            );
        }
        if let Some(factory) = guest_factory {
            let compiler = Arc::new(compiler);
            let image = images.upload_rgba_for_startup(&staging, &mut queue, [1, 1], &[0; 4])?;
            let background = Frame::full(image.full_view()?)?;
            let (renderer, consumer) = jinnxd_vulkan::gal::ThreadedRenderer::with_domains(
                queue,
                compiler.clone(),
                images,
                staging,
            )?;
            // The presenter records on the renderer's queue; its effects
            // share the renderer's allocation domains and staging ring.
            let presenter = Presenter::new(
                renderer.device(),
                surface.borrow(),
                background.clone(),
                renderer.image_domain().clone(),
                renderer.buffer_domain().clone(),
            )?;
            let runtime = factory(crate::GuestNative {
                renderer,
                compiler,
                control: guest_control.as_ref().expect("guest control").clone(),
            })
            // The launch ends with this error, and its process then frees the
            // guest memory that the renderer's queued commands may still use.
            .map_err(|failure| failure.error)?;
            let status_bar = status_bar::WindowStatusBar::open(&options, &runtime, &device);
            return guest_loop::render_guest(
                mailbox,
                &options,
                guest_input,
                runtime,
                consumer,
                presenter,
                background,
                status_bar,
                &profile,
                renderdoc,
            );
        }
        let submissions = SubmissionService::new(device.clone());
        let effects_compiler = Arc::new(compiler);
        let preview = is_ui_preview(&options);
        let mut pixels = Vec::with_capacity(16 * 9 * 4);
        for y in 0..9 {
            for x in 0..16 {
                pixels.extend_from_slice(if preview {
                    &IDLE_BACKGROUND
                } else {
                    match (x < 8, y < 4) {
                        (true, true) => &[255, 0, 0, 255],
                        (false, true) => &[0, 255, 0, 255],
                        (true, false) => &[0, 0, 255, 255],
                        (false, false) => &[255, 255, 255, 255],
                    }
                });
            }
        }
        let image = images.upload_rgba_for_startup(&staging, &mut queue, [16, 9], &pixels)?;
        let mut frame = Frame::full(image.full_view()?)?;
        if preview {
            // The preview's backdrop is translucent: fill the window at any aspect.
            frame = frame.with_aspect(jinnxd_vulkan::Aspect::Stretch)?;
        }
        let mut presenter = Presenter::new(
            queue.device(),
            surface.borrow(),
            frame,
            images.clone(),
            staging.clone(),
        )?;
        presenter.set_color_space_passthrough(options.color_space_passthrough);
        presenter.set_postprocessing(effects_compiler.clone(), options.presentation)?;
        #[cfg(feature = "test-support")]
        if mailbox.settings.gate_submission {
            let gate = jinnxd_vulkan::fault::SubmissionGate::new(
                device.clone(),
                Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            )?;
            test_support::notify(mailbox, test_support::Notice::SubmissionGate(gate));
        }
        let mut compute = options
            .compute_probe
            .then(|| crate::compute_probe::Probe::new(device.clone()))
            .transpose()?;
        let mut size = [0, 0];
        let mut count = 0;
        let mut overlay = DiagnosticOverlay;
        #[cfg(feature = "rmlui")]
        let mut document = options
            .ui_preview
            .clone()
            .map(crate::ui::Document::new)
            .transpose()?;
        // Whether the preview's focused screen takes typed text.
        #[cfg(feature = "rmlui")]
        let mut preview_text_input = false;
        #[cfg(feature = "rmlui")]
        let mut ui_renderer = if document.is_some() {
            Some(jinnxd_vulkan::ui::UiRenderer::new(device.clone())?)
        } else {
            None
        };
        let mut redraw = Redraw {
            now: true,
            ..Default::default()
        };
        let mut recreate = false;
        let mut next_attempt = Instant::now();
        let mut capturing = false;
        if let Some(controller) = &mut renderdoc {
            let status = controller.status();
            eprintln!(
                "RenderDoc: API {:?}, capturing {}",
                status.api_version, status.capturing
            );
            capturing = controller.start(options.renderdoc.as_deref().unwrap())?;
            eprintln!(
                "RenderDoc: capture request {}",
                if capturing { "started" } else { "skipped" }
            );
        }
        let rendering: Result<()> = (|| {
            loop {
                let pending = compute.as_ref().is_some_and(|p| p.pending())
                    || presenter.postprocessing_pending();
                let interval =
                    Duration::from_millis(if pending || submissions.pending() || recreate {
                        2
                    } else {
                        16
                    });
                if !mailbox.wait_attempt(&mut next_attempt, interval) {
                    break;
                }
                let mut state = mailbox.state.lock().unwrap_or_else(|e| e.into_inner());
                if state.stop {
                    break;
                }
                let desired = if state.suspended { [0, 0] } else { state.size };
                let show_overlay = state.overlay;
                #[cfg(feature = "rmlui")]
                let ui_input = std::mem::take(&mut state.ui_input);
                // Completing an older frame does not consume a newer redraw
                // request. Retries alone must not schedule another paused frame.
                if state.dirty || pending {
                    redraw.request(presenter.frame_pending());
                }
                state.dirty = false;
                drop(state);
                #[cfg(feature = "rmlui")]
                if let Some(document) = &mut document {
                    #[cfg(feature = "test-support")]
                    let had_input = !ui_input.is_empty();
                    // Esc closes the preview; everything else operates the Library.
                    if ui_input.iter().any(|input| {
                        matches!(input, Input::Key(key, true) if *key == crate::input::Scancode::ESCAPE)
                    })
                    {
                        mailbox.update(|state| state.stop = true);
                        break;
                    }
                    let raw_changed = document.frontend_raw(ui_input)?;
                    // The preview has no host: launches and other requests are not taken.
                    let (_requests, acted) = document.frontend_input([])?;
                    if raw_changed || acted || document.frontend_animating() {
                        redraw.request(presenter.frame_pending());
                    }
                    let wants_text = document.frontend_model().text_input();
                    if wants_text != preview_text_input {
                        preview_text_input = wants_text;
                        post(&proxy, Event::FrontendTextInput(wants_text));
                    }
                    #[cfg(feature = "test-support")]
                    if count == 0 || had_input || acted {
                        test_support::notify(
                            mailbox,
                            test_support::Notice::UiSelection(document.selected()),
                        );
                    }
                }
                if let Some(probe) = &mut compute {
                    let _progress = probe.service(&submissions, |_index, _values| {
                        #[cfg(feature = "test-support")]
                        test_support::notify(
                            mailbox,
                            test_support::Notice::Completed(_index, _values),
                        );
                    })?;
                    submissions.poll(&mut queue)?;
                    #[cfg(feature = "test-support")]
                    if _progress.submitted != 0 {
                        test_support::notify(mailbox, test_support::Notice::Submitted);
                    }
                    if probe.marker_pending() {
                        #[cfg(feature = "test-support")]
                        test_support::notify(mailbox, test_support::Notice::PendingMarker);
                    }
                    if !probe.pending() && options.frames.is_none_or(|limit| count >= limit) {
                        break;
                    }
                }
                // This owner polls native completion even when no frame is due.
                // Callback clients never depend on a window or shader wakeup.
                if compute.is_none() {
                    submissions.poll(&mut queue)?;
                }
                let mut finishing_resize = false;
                if size != desired || recreate {
                    if !presenter.try_resize(&mut queue, desired, options.vsync)? {
                        redraw.request(false);
                        finishing_resize = true;
                    } else {
                        recreate = false;
                        size = desired;
                        #[cfg(feature = "test-support")]
                        test_support::notify(mailbox, test_support::Notice::Resized(size));
                        redraw.request(false);
                    }
                }
                if size.contains(&0) {
                    continue;
                }
                if !redraw.now && options.frames.is_none() {
                    continue;
                }
                let final_frame = options.frames.is_some_and(|n| count + 1 >= n);
                #[cfg(feature = "rmlui")]
                if !presenter.frame_pending()
                    && let (Some(document), Some(renderer)) = (&mut document, &mut ui_renderer)
                {
                    renderer.set_frame(document.frame(size)?)?;
                }
                let overlay = show_overlay.then_some(&mut overlay as &mut dyn Overlay);
                #[cfg(feature = "rmlui")]
                let overlay = if let Some(renderer) = &mut ui_renderer {
                    Some(renderer as &mut dyn Overlay)
                } else {
                    overlay
                };
                let outcome = if finishing_resize {
                    let Some(outcome) = presenter.try_finish_present(&mut queue, overlay)? else {
                        continue;
                    };
                    outcome
                } else {
                    presenter.try_present(
                        &mut queue,
                        overlay,
                        options.capture.is_some() && final_frame,
                    )?
                };
                match outcome {
                    PresentOutcome::Retry => {
                        redraw.request(false);
                    }
                    PresentOutcome::Recreate => {
                        recreate = true;
                        redraw.request(false);
                    }
                    PresentOutcome::Presented {
                        capture,
                        suboptimal,
                    } => {
                        count += 1;
                        if capturing {
                            if !renderdoc.as_mut().unwrap().end() {
                                return Err(Error::Message(
                                    "RenderDoc failed to end capture".into(),
                                ));
                            }
                            capturing = false;
                            eprintln!("RenderDoc: capture completed");
                        }
                        #[cfg(feature = "test-support")]
                        {
                            test_support::notify(mailbox, test_support::Notice::Presented);
                            test_support::notify(
                                mailbox,
                                test_support::Notice::PresentationStatus(
                                    presenter.postprocessing_status(),
                                ),
                            );
                        }
                        redraw.presented(finishing_resize);
                        if let Some(capture) = capture {
                            write_capture(options.capture.as_ref().unwrap(), capture)?;
                        }
                        if final_frame && !compute.as_ref().is_some_and(|p| p.pending()) {
                            break;
                        }
                        if suboptimal {
                            recreate = true;
                            redraw.request(false);
                        }
                    }
                }
            }
            Ok(())
        })();
        #[cfg(feature = "test-support")]
        test_support::notify(mailbox, test_support::Notice::Teardown);
        // Close admission before teardown can wait for a fence or compiler.
        // Every client is woken while the window and sole queue still live.
        effects_compiler.close();
        let native_shutdown = submissions.shutdown(&mut queue);
        let shutdown = compute
            .as_mut()
            .map_or(Ok(()), |p| p.shutdown(&submissions));
        let drain = presenter.drain(&mut queue);
        rendering?;
        native_shutdown?;
        shutdown?;
        drain?;
        if let Err(error) = profile.close() {
            eprintln!("allocation profile not saved: {error}");
        }
        eprintln!(
            "presentation: {count} frames, {} swapchain generations",
            presenter.generation()
        );
        Ok(())
    })();
    drop(surface);
    if options.validation && !log.messages().is_empty() {
        return Err(Error::Message("Vulkan validation reported messages".into()));
    }
    result
}
/// Makes `directory` the compiler's default shader cache, which the
/// renderer programs use. Games bind their own caches, so the default holds
/// only programs that are the same for every game.
fn configure_renderer_shader_cache(
    compiler: &jinnxd_vulkan::compute::ComputeCompiler,
    directory: &std::path::Path,
) {
    let configuration = jinnxd_vulkan::compute::ShaderCacheConfig::new(directory, "renderer");
    if let Err(error) = compiler.configure_cache(configuration) {
        log::warn!(
            target: "Gpu",
            "Renderer programs are compiled on every start: shader cache {}: {error}",
            directory.display()
        );
    }
}
fn write_capture(path: &std::path::Path, capture: Capture) -> Result<()> {
    let file = std::fs::File::create(path)
        .map_err(|e| Error::Message(format!("capture {}: {e}", path.display())))?;
    let mut file = std::io::BufWriter::new(file);
    write!(file, "P6\n{} {}\n255\n", capture.width, capture.height)
        .map_err(|e| Error::Message(e.to_string()))?;
    for pixel in capture.rgba.chunks_exact(4) {
        file.write_all(&pixel[..3])
            .map_err(|e| Error::Message(e.to_string()))?;
    }
    file.flush().map_err(|e| Error::Message(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn navigation_redraw_survives_completion_of_a_pending_frame() {
        let mut redraw = Redraw::default();
        redraw.request(false);
        redraw.presented(false);
        assert!(!redraw.now);
        // A held-arrow repeat is serviced while the presenter retains an older
        // frame. Completing that frame must leave another presentation due.
        redraw.request(true);
        redraw.presented(false);
        assert!(redraw.now);
        redraw.presented(false);
        assert!(!redraw.now);
    }
    pub(super) fn mailbox() -> Arc<Mailbox> {
        Arc::new(Mailbox {
            state: Mutex::new(Control {
                size: [1, 1],
                dirty: false,
                suspended: false,
                stop: false,
                overlay: false,
                touch_aspect: Some(16.0 / 9.0),
                reserved_bottom: 0.0,
                #[cfg(feature = "rmlui")]
                display: Default::default(),
                #[cfg(feature = "rmlui")]
                fullscreen: false,
                #[cfg(feature = "rmlui")]
                ui_input: Vec::new(),
                #[cfg(feature = "rmlui")]
                frontend_input: Vec::new(),
                #[cfg(feature = "rmlui")]
                frontend_controllers: Vec::new(),
                #[cfg(feature = "rmlui")]
                frontend_raw: Vec::new(),
                #[cfg(feature = "rmlui")]
                frontend_host_pause: false,
                #[cfg(all(feature = "rmlui", feature = "test-support"))]
                frontend_capture: None,
            }),
            wake: Condvar::new(),
            render_thread: Default::default(),
            #[cfg(feature = "test-support")]
            notices: None,
            #[cfg(feature = "test-support")]
            settings: test_support::Settings::default(),
        })
    }
    /// A control request releases the parked render owner.
    #[test]
    fn control_request_ends_the_render_wait() {
        use std::sync::atomic::{AtomicBool, Ordering};

        let mailbox = mailbox();
        let control = crate::GuestControl::default();
        control.set_waker(Some(mailbox.waker()));
        let signaled = Arc::new(AtomicBool::new(false));
        let worker_signaled = signaled.clone();
        let waiting = mailbox.clone();
        let (bound, ready) = std::sync::mpsc::sync_channel(0);
        let (send, receive) = std::sync::mpsc::sync_channel(1);
        let worker = thread::spawn(move || {
            waiting.render_thread.set(thread::current()).unwrap();
            bound.send(()).unwrap();
            // The channel parks this thread too and can take the control
            // request's unpark, so the request is read before each park.
            while !worker_signaled.load(Ordering::Acquire) {
                thread::park();
            }
            send.send(()).unwrap();
        });
        ready.recv().unwrap();
        signaled.store(true, Ordering::Release);
        control.set_paused(true);
        let woken = receive.recv_timeout(Duration::from_secs(20));
        // Reap the worker even when the wake contract fails.
        worker.thread().unpark();
        worker.join().unwrap();
        assert_eq!(woken, Ok(()));
    }
    #[test]
    fn retry_attempts_are_paced_and_control_interrupts_the_wait() {
        let mailbox = mailbox();
        let pending = mailbox.clone();
        let worker = thread::spawn(move || {
            let start = Instant::now();
            let mut next = start;
            let mut attempts = 0;
            let mut resized = false;
            while pending.wait_attempt(&mut next, Duration::from_millis(16)) {
                attempts += 1;
                resized |= pending.state.lock().unwrap().size == [320, 240];
            }
            (attempts, resized)
        });
        thread::sleep(Duration::from_millis(50));
        mailbox.update(|c| c.size = [320, 240]);
        thread::sleep(Duration::from_millis(150));
        let stop = Instant::now();
        mailbox.update(|c| c.stop = true);
        let (attempts, resized) = worker.join().unwrap();
        assert!(
            (2..=20).contains(&attempts),
            "{attempts} attempts in 200 ms"
        );
        assert!(resized);
        assert!(stop.elapsed() < Duration::from_millis(100));
    }
}
