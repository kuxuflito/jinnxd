//! The input update thread: it reads the controllers and publishes a sample to
//! the guest at the console's sampling period.
use super::{Event, Mailbox, Options};
use crate::{
    native_input::{InputDelivery, InputError, ShortcutKeys, WindowInput, read_controllers},
    platform::{EventLoopProxy, WindowEvent},
};
use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

/// The period at which the console's HID service samples its controllers. A
/// shorter one wakes a core for samples no game on the console gets.
const UPDATE_PERIOD: Duration = Duration::from_millis(4);

struct CursorActivity {
    origin: Instant,
    inside: AtomicBool,
    last_move: AtomicU64,
}
impl CursorActivity {
    fn new() -> Self {
        Self {
            origin: Instant::now(),
            inside: AtomicBool::new(false),
            last_move: AtomicU64::new(0),
        }
    }
    fn moved(&self) {
        self.last_move
            .store(self.origin.elapsed().as_nanos() as u64, Ordering::Release);
    }
    fn idle(&self) -> Duration {
        let last = self.last_move.load(Ordering::Acquire);
        Duration::from_nanos((self.origin.elapsed().as_nanos() as u64).saturating_sub(last))
    }
}
struct Shared {
    stop: AtomicBool,
    client_size: Mutex<[u32; 2]>,
    cursor: CursorActivity,
}
impl Shared {
    /// The window's part the game image fits in, and the image's aspect.
    fn geometry(&self, mailbox: &Mailbox) -> ([u32; 2], f32) {
        let [width, height] = *self.client_size.lock().unwrap();
        let (aspect, reserved_bottom) = {
            let state = mailbox.state.lock().unwrap_or_else(|e| e.into_inner());
            (state.touch_aspect, state.reserved_bottom)
        };
        let height = jinnxd_vulkan::game_rows(height, reserved_bottom);
        let aspect = aspect.unwrap_or(width as f32 / height.max(1) as f32);
        ([width, height], aspect)
    }
}

/// Runs after each update while the delivery is locked, such as a frontend
/// taking the update's navigation edges.
pub(super) type AfterUpdate = Box<dyn FnMut(&mut InputDelivery) + Send>;

pub(super) struct InputLoop {
    shared: Arc<Shared>,
    window: Arc<WindowInput>,
    #[cfg(feature = "rmlui")]
    controls: Arc<Mutex<ControlSlot>>,
    worker: JoinHandle<Result<(), InputError>>,
}

impl InputLoop {
    /// Starts updating the delivery on a new thread.
    pub(super) fn start(
        delivery: Arc<Mutex<InputDelivery>>,
        mailbox: Arc<Mailbox>,
        client_size: [u32; 2],
        options: &Options,
        guest_controls: bool,
        proxy: EventLoopProxy<Event>,
        after_update: Option<AfterUpdate>,
    ) -> std::io::Result<Self> {
        let shared = Arc::new(Shared {
            stop: AtomicBool::new(false),
            client_size: Mutex::new(client_size),
            cursor: CursorActivity::new(),
        });
        let window = delivery.lock().unwrap().window_input();
        let worker_shared = shared.clone();
        let controls = Arc::new(Mutex::new(ControlSlot {
            binding: ControlBinding {
                actions: options.actions.clone(),
                paused: options.pause_state.clone(),
                muted: options.mute_state.clone(),
                turbo: None,
            },
            reset: false,
            hotkeys: None,
            #[cfg(feature = "rmlui")]
            generation: 0,
        }));
        let frontend = super::is_frontend(options).then(|| mailbox.clone());
        let mut update = Update {
            window: window.clone(),
            controls: guest_controls
                .then(|| HostControls::new(options, controls.clone(), frontend)),
            policy: options.window_policy.clone(),
            cursor_visible: None,
            proxy,
            after_update,
        };
        let worker = thread::Builder::new()
            .name("input-update".into())
            .spawn(move || run(&delivery, &worker_shared, &mailbox, &mut update))?;
        Ok(Self {
            shared,
            window,
            #[cfg(feature = "rmlui")]
            controls,
            worker,
        })
    }

    /// The handle through which the render owner attaches and detaches a
    /// guest's input on `delivery`, this loop's delivery.
    pub(super) fn session_input(&self, delivery: Arc<Mutex<InputDelivery>>) -> SessionInput {
        SessionInput {
            delivery,
            #[cfg(feature = "rmlui")]
            controls: self.controls.clone(),
        }
    }

    /// The frontend saved new shortcuts; the next update uses them.
    #[cfg(feature = "rmlui")]
    pub(super) fn set_hotkeys(&self, hotkeys: crate::HotkeyBindings) {
        self.controls.lock().unwrap().hotkeys = Some(hotkeys);
    }

    /// The frontend returned to the game, which ends the host pause.
    #[cfg(feature = "rmlui")]
    pub(super) fn release_host_pause(&self, frontend: &Mailbox) {
        self.controls.lock().unwrap().release_host_pause(frontend);
    }

    /// The window state this loop samples.
    pub(super) fn window_input(&self) -> &Arc<WindowInput> {
        &self.window
    }

    pub(super) fn set_client_size(&self, size: [u32; 2]) {
        *self.shared.client_size.lock().unwrap() = size;
    }

    pub(super) fn record_cursor(&self, event: &WindowEvent) {
        match event {
            WindowEvent::PointerEntered => self.shared.cursor.inside.store(true, Ordering::Release),
            WindowEvent::PointerLeft => self.shared.cursor.inside.store(false, Ordering::Release),
            WindowEvent::PointerMoved(_) => self.shared.cursor.moved(),
            _ => {}
        }
    }

    /// Publishes released controls and ends the thread.
    pub(super) fn stop(self) -> Result<(), InputError> {
        self.shared.stop.store(true, Ordering::Release);
        self.worker
            .join()
            .unwrap_or(Err(InputError::Invalid("input update thread panicked")))
    }
}

/// The window's input owner as the render owner reaches it: a guest's input
/// attaches here, and detaches before the guest's session stops.
pub(super) struct SessionInput {
    delivery: Arc<Mutex<InputDelivery>>,
    #[cfg(feature = "rmlui")]
    controls: Arc<Mutex<ControlSlot>>,
}
impl SessionInput {
    /// Delivers input to a frontend's guest and binds its session controls.
    #[cfg(feature = "rmlui")]
    pub(super) fn attach(
        &self,
        input: &crate::frontend::GuestInput,
        binding: ControlBinding,
        frontend: &Mailbox,
    ) -> Result<(), InputError> {
        self.delivery
            .lock()
            .unwrap()
            .attach_sink(input.sink.clone(), input.config.clone())?;
        self.controls.lock().unwrap().bind(binding, frontend);
        Ok(())
    }
    /// Docks or undocks the attached guest from the frontend's menu, as the
    /// Console mode shortcut does; returns the mode asked for.
    #[cfg(feature = "rmlui")]
    pub(super) fn toggle_docked_mode(&self) -> Result<bool, InputError> {
        let sink = self.controls.lock().unwrap().binding.actions.clone();
        let sink = sink.ok_or(InputError::Invalid("session controls are unavailable"))?;
        toggle_docked_mode(&self.delivery, |action| {
            sink(action).map_err(|error| InputError::Sink(std::io::Error::other(error).into()))?;
            Ok(true)
        })
    }
    /// Publishes released controls to the guest and detaches it. Every input
    /// update holds the delivery's lock, so none writes to the guest after
    /// this returns.
    pub(super) fn detach(
        &self,
        #[cfg_attr(
            not(feature = "rmlui"),
            expect(
                unused_variables,
                reason = "only the frontend's menu takes the controls back"
            )
        )]
        frontend: &Mailbox,
    ) -> Result<(), InputError> {
        let detached = self.delivery.lock().unwrap().detach_sink();
        #[cfg(feature = "rmlui")]
        self.controls
            .lock()
            .unwrap()
            .bind(ControlBinding::default(), frontend);
        detached
    }
}

/// Docks or undocks the guest and the input's seats together: Player 1 is
/// the handheld place while undocked, if the game accepts Handheld. `send`
/// gives the guest the change and says whether it took it. The delivery's lock
/// spans both, so a shortcut and the menu cannot interleave their toggles.
/// Returns the mode asked for.
fn toggle_docked_mode(
    delivery: &Mutex<InputDelivery>,
    send: impl FnOnce(crate::HostAction) -> Result<bool, InputError>,
) -> Result<bool, InputError> {
    let mut delivery = delivery.lock().unwrap();
    let docked = !delivery.docked();
    if send(crate::HostAction::DockedMode(docked))? {
        delivery.set_docked(docked)?;
    }
    Ok(docked)
}

/// Updates until stopped, then publishes released controls. Each update reads
/// the controllers and samples them under the delivery's lock; a failed update
/// stops the session.
fn run(
    delivery: &Mutex<InputDelivery>,
    shared: &Shared,
    mailbox: &Mailbox,
    update: &mut Update,
) -> Result<(), InputError> {
    let mut result = Ok(());
    let mut next = Instant::now();
    while !shared.stop.load(Ordering::Acquire) {
        // Outside the delivery's lock, which the event thread needs: a
        // controller that has just connected can answer slowly.
        read_controllers();
        let (size, aspect) = shared.geometry(mailbox);
        result = update.poll(delivery, size, aspect, &shared.cursor);
        if result.is_err() {
            mailbox.update(|state| state.stop = true);
            break;
        }
        // An update that ran past the next one's time moves the schedule: the
        // missed updates are not made up.
        next = (next + UPDATE_PERIOD).max(Instant::now());
        thread::sleep(next.saturating_duration_since(Instant::now()));
    }
    let (size, aspect) = shared.geometry(mailbox);
    result.and(delivery.lock().unwrap().release(size, aspect))
}

/// A guest's session controls: the action sink and the pause and mute reads.
#[derive(Clone, Default)]
pub(super) struct ControlBinding {
    pub(super) actions: Option<crate::ActionSink>,
    pub(super) paused: Option<Arc<dyn Fn() -> bool + Send + Sync>>,
    pub(super) muted: Option<Arc<dyn Fn() -> bool + Send + Sync>>,
    /// The guest's turbo, which a turbo toggle starts from.
    pub(super) turbo: Option<Arc<dyn Fn() -> bool + Send + Sync>>,
}
struct ControlSlot {
    binding: ControlBinding,
    /// The next update starts the controls afresh.
    reset: bool,
    /// Shortcuts saved since the start, which replace the options' ones.
    hotkeys: Option<crate::HotkeyBindings>,
    /// Counts bindings. A frontend's host pause is written under the slot's
    /// lock and only for the binding it was computed for.
    #[cfg(feature = "rmlui")]
    generation: u64,
}
#[cfg(feature = "rmlui")]
impl ControlSlot {
    /// The next update starts the controls afresh, so the window's focus
    /// applies to the new guest, and the previous guest's host pause clears.
    fn bind(&mut self, binding: ControlBinding, frontend: &Mailbox) {
        self.binding = binding;
        self.reset = true;
        self.generation += 1;
        frontend.update(|state| state.frontend_host_pause = false);
    }

    /// Ends the host pause; the controls resync from it on their next
    /// hotkey press. Called with the slot's lock held, as `bind`.
    fn release_host_pause(&self, frontend: &Mailbox) {
        frontend.update(|state| state.frontend_host_pause = false);
    }
}

/// A frontend's host pause as the render owner last saw it.
fn host_pause(frontend: &Mailbox) -> bool {
    #[cfg(feature = "rmlui")]
    {
        frontend
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .frontend_host_pause
    }
    #[cfg(not(feature = "rmlui"))]
    {
        let _ = frontend;
        false
    }
}

struct HostControls {
    state: crate::window_policy::Controls,
    hotkeys: crate::HotkeyBindings,
    focus: crate::FocusLostAction,
    slot: Arc<Mutex<ControlSlot>>,
    /// A frontend's mailbox. A frontend has session controls only while a
    /// guest is attached, and its host pause goes to the render owner.
    frontend: Option<Arc<Mailbox>>,
    /// The slot generation of the binding the last update copied.
    #[cfg(feature = "rmlui")]
    generation: u64,
}
impl HostControls {
    fn new(
        options: &Options,
        slot: Arc<Mutex<ControlSlot>>,
        frontend: Option<Arc<Mailbox>>,
    ) -> Self {
        Self {
            state: Default::default(),
            hotkeys: options.hotkeys,
            focus: options.window_policy.focus_lost,
            slot,
            frontend,
            #[cfg(feature = "rmlui")]
            generation: 0,
        }
    }
    /// Runs the shortcuts; whether the docked mode one fired, which the
    /// caller applies as it owns the input's seats.
    fn poll(
        &mut self,
        window: &WindowInput,
        keys: &ShortcutKeys,
        focused: bool,
    ) -> Result<bool, InputError> {
        let binding = {
            let mut slot = self.slot.lock().unwrap();
            if std::mem::take(&mut slot.reset) {
                self.state = Default::default();
            }
            if let Some(hotkeys) = slot.hotkeys.filter(|hotkeys| *hotkeys != self.hotkeys) {
                self.hotkeys = hotkeys;
                self.state.shortcuts_changed();
            }
            #[cfg(feature = "rmlui")]
            {
                self.generation = slot.generation;
            }
            slot.binding.clone()
        };
        if self.frontend.is_some() && binding.actions.is_none() {
            return Ok(false);
        }
        let sample = crate::window_policy::HotkeySample::new(&self.hotkeys, keys, window, focused);
        // A frontend's controls track its host pause alone, which returning
        // to the game ends; the guest's state also holds the menu's pause.
        let frontend = self.frontend.as_deref();
        let paused = binding.paused.as_ref();
        let muted = binding.muted.as_ref();
        let turbo = binding.turbo.as_ref();
        let update = self.state.update(
            sample,
            self.focus,
            || match frontend {
                Some(mailbox) => Some(host_pause(mailbox)),
                None => paused.map(|read| read()),
            },
            || muted.map(|read| read()),
            || turbo.map(|read| read()),
        );
        update.map_or(Ok(false), |update| self.dispatch(update, &binding, window))
    }
    fn dispatch(
        &self,
        update: crate::window_policy::ControlUpdate,
        binding: &ControlBinding,
        window: &WindowInput,
    ) -> Result<bool, InputError> {
        // Open menu opens the frontend's menu as the pause chord does; the
        // command line has none.
        #[cfg(feature = "rmlui")]
        if update.show_ui
            && let Some(mailbox) = &self.frontend
        {
            mailbox.update(|state| {
                state
                    .frontend_input
                    .push(crate::native_input::NavigationEvent::PauseChord);
                state.dirty = true;
            });
        }
        for action in update.actions {
            #[cfg(feature = "rmlui")]
            if let Some(mailbox) = &self.frontend {
                // One pause request reaches a frontend's guest: the render
                // owner combines this host pause with the menu's.
                if let crate::HostAction::Pause(paused) = action {
                    let slot = self.slot.lock().unwrap();
                    if slot.generation == self.generation {
                        mailbox.update(|state| state.frontend_host_pause = paused);
                    }
                    continue;
                }
            }
            self.send(binding, action)?;
        }
        if update.clear_keyboard {
            window.clear_semantic_keyboard();
        }
        Ok(update.toggle_docked_mode)
    }
    fn toggle_docked_mode(&self, delivery: &Mutex<InputDelivery>) -> Result<(), InputError> {
        let binding = self.slot.lock().unwrap().binding.clone();
        toggle_docked_mode(delivery, |action| self.send(&binding, action)).map(drop)
    }
    /// Sends `action` to the guest; whether it took it. A frontend's guest
    /// can end at any time, so its controls failing does not close the
    /// frontend; the command line's do.
    fn send(
        &self,
        binding: &ControlBinding,
        action: crate::HostAction,
    ) -> Result<bool, InputError> {
        #[cfg(feature = "rmlui")]
        if self.frontend.is_some() {
            return Ok(match &binding.actions {
                Some(sink) => match sink(action) {
                    Ok(()) => true,
                    Err(error) => {
                        log::warn!(target: "Application", "Host action {action:?} failed: {error}");
                        false
                    }
                },
                None => false,
            });
        }
        let sink = binding
            .actions
            .as_ref()
            .ok_or(InputError::Invalid("session controls are unavailable"))?;
        sink(action).map_err(|error| InputError::Sink(std::io::Error::other(error).into()))?;
        Ok(true)
    }
}

struct Update {
    window: Arc<WindowInput>,
    controls: Option<HostControls>,
    policy: crate::WindowPolicy,
    cursor_visible: Option<bool>,
    proxy: EventLoopProxy<Event>,
    after_update: Option<AfterUpdate>,
}
impl Update {
    fn poll(
        &mut self,
        delivery: &Mutex<InputDelivery>,
        size: [u32; 2],
        aspect: f32,
        cursor: &CursorActivity,
    ) -> Result<(), InputError> {
        let mut owner = delivery.lock().unwrap();
        let polled = owner.poll(size, aspect);
        // The shortcuts see the keys the guest sample did, including a tap
        // the sample took from the window.
        let keys = self.controls.is_some().then(|| owner.shortcut_keys());
        if let Some(after_update) = &mut self.after_update {
            after_update(&mut owner);
        }
        drop(owner);
        polled?;
        let focused = self.window.focused();
        if focused {
            let inside = cursor.inside.load(Ordering::Acquire);
            let idle = if inside
                && self.policy.cursor == crate::CursorMode::OnIdle
                && !self.policy.mouse_enabled
            {
                cursor.idle()
            } else {
                Duration::ZERO
            };
            let visible = self.policy.cursor_visible(inside, idle);
            if self.cursor_visible != Some(visible) {
                self.proxy
                    .send_event(Event::CursorVisible(visible))
                    .map_err(|_| InputError::Invalid("window dispatcher closed"))?;
                self.cursor_visible = Some(visible);
            }
        }
        if let (Some(controls), Some(keys)) = (&mut self.controls, &keys)
            && controls.poll(&self.window, keys, focused)?
        {
            controls.toggle_docked_mode(delivery)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        HostAction,
        input_adapter::InputAdapter,
        native_input::{InputConfiguration, NativeInput},
    };
    use crate::{input::Scancode, platform::EventLoop};
    use jinnxd_kernel::{MemoryPages, Permission, SharedMemory};
    use jinnxd_services::hid::HidState;

    /// A HID state over fresh shared memory, with the scheduler it wakes.
    fn hid() -> (Arc<jinnxd_kernel::SchedulerLock>, Arc<HidState>) {
        let memory = |size| {
            Arc::new(SharedMemory::new(
                MemoryPages::new(size).unwrap(),
                0,
                Permission::None,
                Permission::Read,
            ))
        };
        let kernel = jinnxd_kernel::ProcessRegistry::configured(
            Default::default(),
            jinnxd_kernel::GuestPlatform::for_target(jinnxd_content::GuestTarget::Nx1),
        )
        .unwrap()
        .kernel
        .scheduler
        .clone();
        let hid = HidState::new(&kernel.wake_handle(), memory(0x40000), memory(0x8000)).unwrap();
        (kernel, hid)
    }

    struct FirstSampleGate {
        hid: Arc<HidState>,
        entered: std::sync::mpsc::SyncSender<()>,
        resume: Mutex<std::sync::mpsc::Receiver<()>>,
        samples: Arc<std::sync::atomic::AtomicUsize>,
    }
    impl jinnxd_common::input::InputSink for FirstSampleGate {
        fn configure(
            &self,
            assignments: &[jinnxd_common::input::ControllerAssignment],
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            jinnxd_common::input::InputSink::configure(self.hid.as_ref(), assignments)
        }
        fn joy_hold(&self) -> u64 {
            jinnxd_common::input::InputSink::joy_hold(self.hid.as_ref())
        }
        fn accepts_handheld(&self) -> bool {
            self.hid.accepts_handheld()
        }
        fn vibration(&self, player: u32) -> [jinnxd_common::input::Vibration; 2] {
            self.hid.vibration(player)
        }
        fn sample(
            &self,
            keyboard: Option<jinnxd_common::input::KeyboardSample>,
            mouse: jinnxd_common::input::MouseSample,
            touch: &[&[jinnxd_common::input::TouchPoint]],
            controllers: &[jinnxd_common::input::ControllerSample],
            motion: &[jinnxd_common::input::MotionSample],
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            if self.samples.fetch_add(1, Ordering::SeqCst) == 0 {
                self.entered.send(()).map_err(std::io::Error::other)?;
                self.resume
                    .lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(5))
                    .map_err(std::io::Error::other)?;
            }
            jinnxd_common::input::InputSink::sample(
                self.hid.as_ref(),
                keyboard,
                mouse,
                touch,
                controllers,
                motion,
            )
        }
    }

    #[test]
    #[ignore = "requires SDL3 video on an X11 display"]
    fn input_update_owns_hotkeys_and_releases_turbo_on_capture() {
        let _serial = crate::platform::tests::SDL_TEST
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let (_kernel, hid) = hid();
        let (first, entered) = std::sync::mpsc::sync_channel(1);
        let (resume, continued) = std::sync::mpsc::channel();
        let samples = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let sink = Arc::new(FirstSampleGate {
            hid,
            entered: first,
            resume: Mutex::new(continued),
            samples: samples.clone(),
        });
        let NativeInput { delivery, driver } =
            NativeInput::open(sink, InputConfiguration::default()).unwrap();
        #[cfg(target_os = "linux")]
        sdl3::hint::set_with_priority("SDL_VIDEO_DRIVER", "x11", &sdl3::hint::Hint::Override);
        let events = EventLoop::<Event>::new().unwrap();
        let mailbox = Arc::new(Mailbox {
            state: Mutex::new(super::super::Control {
                size: [64, 64],
                dirty: false,
                suspended: false,
                stop: false,
                overlay: false,
                touch_aspect: Some(1.),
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
            wake: Default::default(),
            render_thread: Default::default(),
            #[cfg(feature = "test-support")]
            notices: None,
            #[cfg(feature = "test-support")]
            settings: Default::default(),
        });
        let (send, actions) = std::sync::mpsc::channel();
        let observed_samples = samples.clone();
        let options = Options {
            hotkeys: serde_json::from_str(r#"{"turbo_mode":"F6","turbo_mode_while_held":true}"#)
                .unwrap(),
            window_policy: crate::WindowPolicy {
                focus_lost: crate::FocusLostAction::MuteAudio,
                ..Default::default()
            },
            actions: Some(Arc::new(move |action| {
                send.send((
                    thread::current().id(),
                    action,
                    observed_samples.load(Ordering::SeqCst),
                ))
                .map_err(|error| error.to_string())
            })),
            ..Default::default()
        };
        let owner = InputLoop::start(
            delivery,
            mailbox,
            [64, 64],
            &options,
            true,
            events.create_proxy(),
            None,
        )
        .unwrap();
        let expected_owner = owner.worker.thread().id();
        assert_ne!(expected_owner, thread::current().id());
        let window = owner.window_input().clone();
        let mut adapter = InputAdapter::with_diagnostic_overlay(false, move |recipient, input| {
            window.on_input(recipient, &input)
        });
        let next = || {
            let (owner, action, samples) = actions.recv_timeout(Duration::from_secs(5)).unwrap();
            assert_eq!(owner, expected_owner);
            (action, samples)
        };
        let checks = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            entered.recv_timeout(Duration::from_secs(5)).unwrap();
            resume.send(()).unwrap();
            adapter.keyboard(Scancode::F6, true, false);
            let (turbo, samples) = next();
            assert_eq!(turbo, HostAction::Turbo(true));
            assert!(samples >= 1);
            adapter.focus(false);
            assert_eq!(next().0, HostAction::Turbo(false));
            assert_eq!(next().0, HostAction::Mute(true));
            adapter.focus(true);
            assert_eq!(next().0, HostAction::Mute(false));
            adapter.keyboard(Scancode::F6, true, false);
            assert_eq!(next().0, HostAction::Turbo(true));
            adapter.capture(true);
            assert_eq!(next().0, HostAction::Turbo(false));
        }));
        drop(resume);
        let stopped = owner.stop();
        let pending = actions.try_recv();
        drop(driver);
        drop(events);
        if let Err(panic) = checks {
            std::panic::resume_unwind(panic);
        }
        stopped.unwrap();
        assert!(pending.is_err());
    }

    /// A hotkey tap that ends before a delayed update fires once, although
    /// the update's guest sample takes it from the window first.
    #[test]
    fn hotkey_taps_between_updates_fire_once() {
        use crate::input::{Input, Recipient};
        let (_kernel, hid) = hid();
        let NativeInput { delivery, driver } =
            NativeInput::open(hid, InputConfiguration::default()).unwrap();
        let (send, actions) = std::sync::mpsc::channel();
        let options = Options {
            hotkeys: serde_json::from_str(r#"{"screenshot":"F8"}"#).unwrap(),
            ..Default::default()
        };
        let slot = Arc::new(Mutex::new(ControlSlot {
            binding: ControlBinding {
                actions: Some(Arc::new(move |action| {
                    send.send(action).map_err(|error| error.to_string())
                })),
                ..Default::default()
            },
            reset: false,
            hotkeys: None,
            #[cfg(feature = "rmlui")]
            generation: 0,
        }));
        let mut controls = HostControls::new(&options, slot, None);
        let window = delivery.lock().unwrap().window_input();
        // One update as `Update::poll` runs it: the guest sample, then the
        // shortcuts with the keys it sampled.
        let update = |controls: &mut HostControls| {
            let keys = {
                let mut owner = delivery.lock().unwrap();
                owner.poll([64, 64], 1.).unwrap();
                owner.shortcut_keys()
            };
            controls.poll(&window, &keys, true).unwrap();
        };
        update(&mut controls);
        for down in [true, false] {
            window.on_input(Recipient::Guest, &Input::Key(Scancode::F8, down));
        }
        update(&mut controls);
        assert_eq!(actions.try_recv(), Ok(HostAction::Capture));
        update(&mut controls);
        assert!(actions.try_recv().is_err());
        drop(delivery);
        drop(driver);
    }

    /// The guest memory a HID request's pointer buffer is read from.
    struct GuestBytes(Vec<u8>);
    impl jinnxd_ipc::ServiceHost for GuestBytes {
        fn read(&mut self, address: u64, output: &mut [u8]) -> Result<(), u32> {
            let start = address as usize;
            output.copy_from_slice(&self.0[start..start + output.len()]);
            Ok(())
        }
        fn write(&mut self, _: u64, _: &[u8]) -> Result<(), u32> {
            unreachable!("the requests have no output buffer")
        }
        fn export_session(
            &mut self,
            _: jinnxd_ipc::ServiceSession,
            _: jinnxd_ipc::SessionExport,
        ) -> Result<u32, jinnxd_ipc::ServiceFault> {
            unreachable!("the requests return no session")
        }
    }

    /// Sends a HID request with `data` and `words` in its pointer buffer.
    fn hid_request(
        server: &jinnxd_services::hid::HidServer,
        command_id: u32,
        data: &[u8],
        words: &[u32],
    ) {
        use jinnxd_ipc::Service;
        let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        // One pointer descriptor at address 0, and a special header without
        // handles.
        let message: Vec<u8> = [4 | 1 << 16, 1 << 31, 0, (bytes.len() as u32) << 16, 0]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let reply = server.dispatch(&mut jinnxd_ipc::RequestContext {
            protocol: jinnxd_ipc::Protocol::Cmif,
            command_id,
            data,
            message: &jinnxd_ipc::Message::decode(&message).unwrap(),
            objects: Vec::new(),
            buffers: Vec::new(),
            receive_buffers: Vec::new(),
            host: &mut GuestBytes(bytes),
            publication: None,
        });
        assert!(reply.fault.is_none(), "{:?}", reply.fault);
        assert_eq!(reply.result, 0);
    }

    /// FINAL FANTASY RESONANCE narrows its players to Player 1 with the
    /// console undocked. Its controller has to move there: left at the
    /// handheld place it disconnects, and the game asks for one forever.
    #[test]
    fn undocked_pad_is_player_1_when_game_refuses_handheld() {
        use crate::native_input::ControllerSettings;
        use jinnxd_services::{applet::seams::NpadAssignment, hid::HidServer};
        const SET_STYLES: u32 = 100;
        const SET_PLAYERS: u32 = 102;
        const HANDHELD: u32 = 1 << 1;
        const ALL_PLAYERS: [u32; 9] = [0, 1, 2, 3, 4, 5, 6, 7, 0x20];
        let (_kernel, hid) = hid();
        let server = HidServer::new(hid.clone(), jinnxd_content::GuestTarget::Nx1);
        let NativeInput { delivery, driver } = NativeInput::open(
            hid.clone(),
            InputConfiguration {
                controllers: ControllerSettings::Saved {
                    setups: Vec::new(),
                    order: Vec::new(),
                },
                docked: false,
                ..Default::default()
            },
        )
        .unwrap();
        // The styles connected as Player 1 and at the handheld place after an
        // input update.
        let connected = || {
            delivery.lock().unwrap().poll([64, 64], 1.).unwrap();
            [0, 8].map(|player| {
                let mut style = [0; 4];
                hid.shared_memory
                    .pages()
                    .read(0x9a00 + player * 0x5000, &mut style)
                    .unwrap();
                u32::from_le_bytes(style)
            })
        };
        let request = |styles: u32, players: &[u32]| {
            let mut data = [0; 16];
            data[..4].copy_from_slice(&styles.to_le_bytes());
            hid_request(&server, SET_STYLES, &data, &[]);
            hid_request(&server, SET_PLAYERS, &[0; 8], players);
        };
        assert_eq!(connected(), [0, HANDHELD]);

        request(0x7, &[0]);
        let [player_1, handheld] = connected();
        assert_ne!(player_1, 0);
        assert_eq!(handheld, 0);
        // The controller applet's answer in single mode.
        let answer = hid.validate(1, 1, 0x7);
        assert!(answer.valid);
        assert_eq!((answer.configured_count, answer.primary_index), (1, 0));

        for docked in [true, false] {
            hid.set_docked(docked);
            delivery.lock().unwrap().set_docked(docked).unwrap();
            assert_eq!(connected(), [player_1, 0]);
        }

        // The handheld place is back once the game accepts it, and gone again
        // when only the Handheld style is refused.
        request(0x7, &ALL_PLAYERS);
        assert_eq!(connected(), [0, HANDHELD]);
        request(0x5, &ALL_PLAYERS);
        assert_eq!(connected(), [player_1, 0]);
        drop(delivery);
        drop(driver);
    }

    /// A frontend's session controls exist only while a guest is attached, a
    /// guest's failing action leaves the frontend running, and a pause
    /// computed for a guest that detached meanwhile does not reach the next
    /// guest.
    #[cfg(feature = "rmlui")]
    #[test]
    fn frontend_host_pause_follows_the_attached_guest() {
        use std::iter::empty;
        use std::sync::mpsc;
        let mailbox = super::super::tests::mailbox();
        let host_pause = || mailbox.state.lock().unwrap().frontend_host_pause;
        let slot = Arc::new(Mutex::new(ControlSlot {
            binding: ControlBinding::default(),
            reset: false,
            hotkeys: None,
            generation: 0,
        }));
        let options = Options {
            hotkeys: serde_json::from_str(r#"{"turbo_mode":"F6","turbo_mode_while_held":true}"#)
                .unwrap(),
            window_policy: crate::WindowPolicy {
                focus_lost: crate::FocusLostAction::PauseEmulation,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut controls = HostControls::new(&options, slot.clone(), Some(mailbox.clone()));
        let window = WindowInput::new();
        let none: ShortcutKeys = empty().collect();
        let f6: ShortcutKeys = [Scancode::F6].into_iter().collect();

        controls.poll(&window, &none, false).unwrap();
        assert!(!host_pause());

        // The guest's actions fail, as an ended guest's do. Its turbo release
        // detaches it in the middle of an update, after the update copied its
        // binding and before the update's focus pause is written.
        let (send, actions) = mpsc::channel();
        let detach_slot = slot.clone();
        let detach_mailbox = mailbox.clone();
        let sink: crate::ActionSink = Arc::new(move |action| {
            send.send(action).unwrap();
            match action {
                HostAction::Turbo(false) => {
                    detach_slot
                        .lock()
                        .unwrap()
                        .bind(ControlBinding::default(), &detach_mailbox);
                    Ok(())
                }
                _ => Err("guest ended".into()),
            }
        });
        slot.lock().unwrap().bind(
            ControlBinding {
                actions: Some(sink),
                ..Default::default()
            },
            &mailbox,
        );
        controls.poll(&window, &none, false).unwrap();
        assert!(host_pause());
        assert!(actions.try_recv().is_err());

        // A key held while the window was unfocused acts only once pressed
        // again.
        controls.poll(&window, &f6, true).unwrap();
        assert!(!host_pause());
        assert!(actions.try_recv().is_err());
        controls.poll(&window, &none, true).unwrap();
        controls.poll(&window, &f6, true).unwrap();
        assert_eq!(actions.try_recv(), Ok(HostAction::Turbo(true)));

        controls.poll(&window, &f6, false).unwrap();
        assert_eq!(actions.try_recv(), Ok(HostAction::Turbo(false)));
        assert!(!host_pause());
    }

    /// Returning to the game ends a pause the pause hotkey holds, and the
    /// next press pauses again.
    #[cfg(feature = "rmlui")]
    #[test]
    fn returning_to_the_game_ends_the_hotkey_pause() {
        use std::iter::empty;
        use std::sync::mpsc;
        let mailbox = super::super::tests::mailbox();
        let host_pause = || mailbox.state.lock().unwrap().frontend_host_pause;
        let slot = Arc::new(Mutex::new(ControlSlot {
            binding: ControlBinding::default(),
            reset: false,
            hotkeys: None,
            generation: 0,
        }));
        let options = Options {
            hotkeys: serde_json::from_str(r#"{"pause":"F5"}"#).unwrap(),
            ..Default::default()
        };
        let mut controls = HostControls::new(&options, slot.clone(), Some(mailbox.clone()));
        let window = WindowInput::new();
        let none: ShortcutKeys = empty().collect();
        let f5: ShortcutKeys = [Scancode::F5].into_iter().collect();
        let (send, actions) = mpsc::channel();
        let sink: crate::ActionSink = Arc::new(move |action| {
            send.send(action).unwrap();
            Ok(())
        });
        slot.lock().unwrap().bind(
            ControlBinding {
                actions: Some(sink),
                paused: Some(Arc::new(|| true)),
                ..Default::default()
            },
            &mailbox,
        );
        controls.poll(&window, &none, true).unwrap();

        controls.poll(&window, &f5, true).unwrap();
        assert!(host_pause());
        controls.poll(&window, &none, true).unwrap();

        slot.lock().unwrap().release_host_pause(&mailbox);
        assert!(!host_pause());

        controls.poll(&window, &f5, true).unwrap();
        assert!(host_pause());
        assert!(actions.try_recv().is_err());
    }

    /// The turbo hotkey toggles the guest's turbo as it stands, which the
    /// menu may have changed since the last press.
    #[cfg(feature = "rmlui")]
    #[test]
    fn the_turbo_hotkey_toggles_the_guest_turbo() {
        use std::iter::empty;
        use std::sync::mpsc;
        let mailbox = super::super::tests::mailbox();
        let slot = Arc::new(Mutex::new(ControlSlot {
            binding: ControlBinding::default(),
            reset: false,
            hotkeys: None,
            generation: 0,
        }));
        let options = Options {
            hotkeys: serde_json::from_str(r#"{"turbo_mode":"F6"}"#).unwrap(),
            ..Default::default()
        };
        let mut controls = HostControls::new(&options, slot.clone(), Some(mailbox.clone()));
        let window = WindowInput::new();
        let none: ShortcutKeys = empty().collect();
        let f6: ShortcutKeys = [Scancode::F6].into_iter().collect();
        let turbo = Arc::new(AtomicBool::new(false));
        let (send, actions) = mpsc::channel();
        let applied = turbo.clone();
        let sink: crate::ActionSink = Arc::new(move |action| {
            if let HostAction::Turbo(enabled) = action {
                applied.store(enabled, Ordering::Release);
            }
            send.send(action).unwrap();
            Ok(())
        });
        let state = turbo.clone();
        slot.lock().unwrap().bind(
            ControlBinding {
                actions: Some(sink),
                turbo: Some(Arc::new(move || state.load(Ordering::Acquire))),
                ..Default::default()
            },
            &mailbox,
        );
        let toggle = |controls: &mut HostControls| {
            for keys in [&f6, &none] {
                controls.poll(&window, keys, true).unwrap();
            }
        };
        controls.poll(&window, &none, true).unwrap();

        toggle(&mut controls);
        assert_eq!(actions.try_recv(), Ok(HostAction::Turbo(true)));
        // The menu turns turbo off; the next press turns it back on.
        turbo.store(false, Ordering::Release);
        toggle(&mut controls);
        assert_eq!(actions.try_recv(), Ok(HostAction::Turbo(true)));
        toggle(&mut controls);
        assert_eq!(actions.try_recv(), Ok(HostAction::Turbo(false)));
        assert!(actions.try_recv().is_err());
    }
}
