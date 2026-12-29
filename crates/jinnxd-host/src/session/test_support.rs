//! Feature-gated controls for exercising the actual session and event thread.
use super::*;
use crate::input::{Keycode, Scancode};
use std::sync::mpsc::{self, Receiver};
pub enum Notice {
    #[cfg(feature = "rmlui")]
    FrontendView(String),
    #[cfg(feature = "rmlui")]
    ArtworkLoaded(usize),
    #[cfg(feature = "rmlui")]
    PreparationFinished(std::result::Result<String, String>),
    #[cfg(feature = "rmlui")]
    PreparationProgress(crate::ShaderProgress),
    #[cfg(feature = "rmlui")]
    FrontendError(String),
    /// A game's session failed; the library shows its notice.
    #[cfg(feature = "rmlui")]
    GameFailed {
        /// The failed thread's name.
        thread: &'static str,
        /// What the thread was doing, as its stage's variant name.
        stage: String,
        panicked: bool,
    },
    #[cfg(feature = "rmlui")]
    FrontendCaptured(PathBuf),
    #[cfg(feature = "rmlui")]
    FrontendPhase {
        phase: &'static str,
        compiler: usize,
        renderer: usize,
        device: usize,
        presenter: usize,
        generation: u64,
    },
    #[cfg(feature = "rmlui")]
    UiSelection(Option<usize>),
    Presented,
    PresentationStatus(jinnxd_vulkan::PresentationEffectStatus),
    SubmissionGate(Arc<jinnxd_vulkan::fault::SubmissionGate>),

    Submitted,
    Resized([u32; 2]),
    PendingMarker,
    Completed(usize, Vec<u32>),
    Input,
    Teardown,
    Pong,
}
#[cfg(feature = "rmlui")]
pub(super) fn game_failed(failure: &crate::guest::failure::SessionFailure) -> Notice {
    Notice::GameFailed {
        thread: failure.thread.name(),
        stage: format!("{:?}", failure.stage),
        panicked: failure.is_panic(),
    }
}
#[derive(Debug)]
pub(super) enum Command {
    #[cfg(feature = "rmlui")]
    FrontendCapture(PathBuf),
    #[cfg(feature = "rmlui")]
    Text(String),
    Resize([u32; 2]),
    Minimize,
    Restore,
    Pointer,
    Ping,
    KeyLayout(Scancode, Keycode, bool),
    Focus(bool),
}
pub struct Control(EventLoopProxy<Event>);
impl Control {
    #[cfg(feature = "rmlui")]
    pub fn text(&self, text: impl Into<String>) {
        self.0
            .send_event(Event::Test(Command::Text(text.into())))
            .unwrap();
    }
    #[cfg(feature = "rmlui")]
    pub fn capture_frontend(&self, path: PathBuf) {
        self.0
            .send_event(Event::Test(Command::FrontendCapture(path)))
            .unwrap();
    }
    /// Delivers `event` to the frontend as the input owner does.
    #[cfg(feature = "rmlui")]
    pub fn controllers(&self, event: crate::native_input::ControllerEvent) {
        self.0
            .send_event(Event::FrontendControllers(event))
            .unwrap();
    }
    #[cfg(feature = "rmlui")]
    pub fn frontend_confirm(&self) {
        self.press(Scancode::RETURN, Keycode::RETURN);
    }
    #[cfg(feature = "rmlui")]
    pub fn frontend_up(&self) {
        self.press(Scancode::UP, Keycode::UP);
    }
    #[cfg(feature = "rmlui")]
    pub fn frontend_down(&self) {
        self.press(Scancode::DOWN, Keycode::DOWN);
    }
    #[cfg(feature = "rmlui")]
    pub fn frontend_right(&self) {
        self.press(Scancode::RIGHT, Keycode::RIGHT);
    }
    #[cfg(feature = "rmlui")]
    pub fn frontend_back(&self) {
        self.press(Scancode::ESCAPE, Keycode::ESCAPE);
    }
    /// Plus / Space: the selected game's details.
    #[cfg(feature = "rmlui")]
    pub fn frontend_details(&self) {
        self.press(Scancode::SPACE, Keycode::SPACE);
    }
    /// Minus / Tab: the menu over the library.
    #[cfg(feature = "rmlui")]
    pub fn frontend_menu(&self) {
        self.press(Scancode::TAB, Keycode::TAB);
    }
    #[cfg(feature = "rmlui")]
    pub fn frontend_backspace(&self) {
        self.press(Scancode::BACKSPACE, Keycode::BACKSPACE);
    }
    #[cfg(feature = "rmlui")]
    fn press(&self, physical: Scancode, logical: Keycode) {
        for down in [true, false] {
            self.key_with_layout(physical, logical, down);
        }
    }
    pub fn resize(&self, size: [u32; 2]) {
        self.0
            .send_event(Event::Test(Command::Resize(size)))
            .unwrap();
    }
    pub fn minimize(&self) {
        self.0.send_event(Event::Test(Command::Minimize)).unwrap();
    }
    pub fn restore(&self) {
        self.0.send_event(Event::Test(Command::Restore)).unwrap();
    }
    pub fn pointer(&self) {
        self.0.send_event(Event::Test(Command::Pointer)).unwrap();
    }
    pub fn ping(&self) {
        self.0.send_event(Event::Test(Command::Ping)).unwrap();
    }
    pub fn key_with_layout(&self, physical: Scancode, logical: Keycode, down: bool) {
        self.0
            .send_event(Event::Test(Command::KeyLayout(physical, logical, down)))
            .unwrap();
    }
    pub fn focus(&self, focused: bool) {
        self.0
            .send_event(Event::Test(Command::Focus(focused)))
            .unwrap();
    }
    pub fn stop(&self) {
        let _ = self.0.send_event(Event::Stop);
    }
}
#[derive(Default)]
pub struct Settings {
    pub gate_submission: bool,
}
pub fn run(
    options: Options,
    settings: Settings,
    check: impl FnOnce(Control, Receiver<Notice>) + Send + 'static,
) -> Result<()> {
    run_owner(options, settings, None, check)
}
#[cfg(feature = "rmlui")]
pub fn run_frontend(
    mut options: Options,
    frontend: crate::frontend::Frontend,
    check: impl FnOnce(Control, Receiver<Notice>) + Send + 'static,
) -> Result<()> {
    options.frontend = Some(Arc::new(frontend));
    run(options, Settings::default(), check)
}
pub fn run_with_delivery(
    options: Options,
    settings: Settings,
    input: NativeInput,
    check: impl FnOnce(Control, Receiver<Notice>) + Send + 'static,
) -> Result<()> {
    run_owner(options, settings, Some(input), check)
}
/// An event loop on the calling thread. Linux sessions use X11, the backend
/// the presentation checks run under Xvfb.
fn event_loop() -> Result<EventLoop<Event>> {
    #[cfg(target_os = "linux")]
    sdl3::hint::set_with_priority("SDL_VIDEO_DRIVER", "x11", &sdl3::hint::Hint::Override);
    EventLoop::new().map_err(|e| Error::Message(e.to_string()))
}
#[cfg(feature = "rmlui")]
pub fn window_session() -> Result<WindowSession> {
    Ok(WindowSession {
        events: event_loop()?,
    })
}
fn run_owner(
    options: Options,
    settings: Settings,
    input: Option<NativeInput>,
    check: impl FnOnce(Control, Receiver<Notice>) + Send + 'static,
) -> Result<()> {
    let (send, receive) = mpsc::channel();
    let input_send = send.clone();
    let mut events = event_loop()?;
    let control = Control(events.create_proxy());
    let stop = events.create_proxy();
    let worker = thread::spawn(move || {
        let outcome =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| check(control, receive)));
        let _ = stop.send_event(Event::Stop);
        outcome
    });
    let result = run_events_owner(
        options,
        move |_, input| {
            if matches!(input, Input::Pointer(..)) {
                let _ = input_send.send(Notice::Input);
            }
        },
        &mut events,
        input,
        None,
        None,
        Some(send),
        settings,
    );
    // A session that fails before its teardown starts ends the gate's
    // waits here.
    jinnxd_vulkan::fault::build_gate_session_ended();
    if let Err(panic) = worker.join().unwrap() {
        std::panic::resume_unwind(panic);
    }
    result
}
pub(super) fn notify(mailbox: &Mailbox, notice: Notice) {
    // Teardown waits for workers parked at a build gate. A check still
    // waiting at the gate for more compiles fails now, and its dropped gate
    // frees the workers.
    if matches!(notice, Notice::Teardown) {
        jinnxd_vulkan::fault::build_gate_session_ended();
    }
    if let Some(send) = &mailbox.notices {
        let _ = send.send(notice);
    }
}
