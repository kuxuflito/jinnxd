#![cfg(all(feature = "rmlui", feature = "test-support"))]
#[path = "frontend/content.rs"]
mod content;
#[path = "frontend/game_tools.rs"]
mod game_tools;
#[path = "../../jinnxd-gpu/tests/common/mod.rs"]
mod process;
#[path = "frontend/status_bar.rs"]
mod status_bar;
use jinnxd_common::input::*;
use jinnxd_gpu::*;
use jinnxd_host::input::{Keycode, Scancode};
use jinnxd_host::{
    frontend::*,
    test_support::{self, Notice},
    ui::{Entry, Library},
    *,
};
use jinnxd_memory::GuestMemory;
use std::{
    collections::VecDeque,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

#[derive(Default)]
struct Sink;
impl InputSink for Sink {
    fn configure(
        &self,
        _: &[ControllerAssignment],
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        Ok(())
    }
    fn joy_hold(&self) -> u64 {
        0
    }
    fn accepts_handheld(&self) -> bool {
        true
    }
    fn vibration(&self, _: u32) -> [Vibration; 2] {
        [Vibration::NEUTRAL; 2]
    }
    fn sample(
        &self,
        _: Option<KeyboardSample>,
        _: MouseSample,
        _: &[&[TouchPoint]],
        _: &[ControllerSample],
        _: &[MotionSample],
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        Ok(())
    }
}
#[derive(Default)]
struct State {
    amiibo: Option<Arc<jinnxd_services::nfc::NfcState>>,
    stopped: AtomicBool,
    paused: AtomicBool,
    /// The guest's main loop panics on its next update.
    main_loop_panic: AtomicBool,
    /// The guest's GPU thread panics when it next takes a frame.
    gpu_panic: AtomicBool,
    /// The guest's shutdown returns an error.
    shutdown_error: AtomicBool,
    /// The guest's main loop keeps running after a stop request until cleared.
    hold_stop: AtomicBool,
    capture: Mutex<Option<(u32, u32, Vec<u8>)>>,
    /// The attached runtime's statistics, which its executor holds until the
    /// GPU thread has ended.
    runtime: Mutex<std::sync::Weak<jinnxd_common::statistics::PerformanceStatistics>>,
}
impl State {
    fn runtime_released(&self) -> bool {
        self.runtime.lock().unwrap().strong_count() == 0
    }
}
impl ShellGuestControl for State {
    fn amiibo(&self) -> Option<Arc<jinnxd_services::nfc::NfcState>> {
        self.amiibo.clone()
    }
    fn request_pause(&self, paused: bool) -> jinnxd_vulkan::Result<()> {
        self.paused.store(paused, Ordering::Release);
        Ok(())
    }
    fn request_stop(&self) {
        self.stopped.store(true, Ordering::Release);
    }
    fn request_restart(&self) {
        self.request_stop();
    }
    fn turbo(&self) -> bool {
        false
    }
}
#[path = "frontend/amiibo.rs"]
mod amiibo;
struct Life(Arc<State>);
impl GuestLifecycle for Life {
    fn start(&mut self) -> jinnxd_vulkan::Result<()> {
        Ok(())
    }
    fn update(&mut self) -> jinnxd_vulkan::Result<bool> {
        assert!(
            !self.0.main_loop_panic.load(Ordering::Acquire),
            "intentional MainLoop panic"
        );
        Ok(self.0.stopped.load(Ordering::Acquire) && !self.0.hold_stop.load(Ordering::Acquire))
    }
    fn shutdown(&mut self) -> jinnxd_vulkan::Result<()> {
        if self.0.shutdown_error.load(Ordering::Acquire) {
            return Err(jinnxd_vulkan::Error::Unsupported(
                "intentional shutdown failure",
            ));
        }
        Ok(())
    }
}
/// A display frame whose fence signals once the test allows it.
struct Lease(Arc<AtomicBool>);
impl DisplayFrameLease for Lease {
    fn wait(&mut self) -> Result<(), DisplayError> {
        while !self.0.load(Ordering::Acquire) {
            std::thread::sleep(Duration::from_millis(1));
        }
        Ok(())
    }
    fn release(&mut self) {}
}
struct Frames(VecDeque<DisplayFrame>, Arc<State>);
impl DisplayFrameSource for Frames {
    fn acquire(&mut self) -> Result<Option<DisplayFrame>, DisplayError> {
        assert!(
            !self.1.gpu_panic.load(Ordering::Acquire),
            "intentional GPU.MainThread panic"
        );
        Ok(self.0.pop_front())
    }
}
fn assets() -> std::path::PathBuf {
    std::env::var_os("JINNXD_UI_TEST_ASSETS")
        .map(Into::into)
        .unwrap_or_else(|| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/ui"))
}
fn validation() -> bool {
    std::env::var("JINNXD_UI_TEST_VALIDATION").as_deref() != Ok("0")
}
fn entry() -> Entry {
    Entry {
        path: "host-rendering-fixture.nro".into(),
        application_id: 0x1234,
        name: "Host rendering fixture".into(),
        publisher: "Test fixture".into(),
        display_version: "1".into(),
        file_size: 16,
        own_update: false,
        target: jinnxd_content::GuestTarget::Nx1,
        facts: Default::default(),
    }
}
fn prepared(
    entry: Entry,
    state: Arc<State>,
    ready: Arc<AtomicBool>,
    fail_attach: bool,
) -> PreparedGuest {
    let native_control = GuestControl::default();
    let proof = state.clone();
    native_control.set_capture_sink(Some(Arc::new(move |capture| {
        *proof.capture.lock().unwrap() =
            Some((capture.width, capture.height, capture.data().to_vec()));
    })));
    native_control.request_capture();
    let runtime_control = native_control.clone();
    let life = state.clone();
    let frames = state.clone();
    let pause = state.clone();
    PreparedGuest {
        presentation: None,
        title: entry.name.clone(),
        entry,
        input: GuestInput {
            sink: Arc::new(Sink),
            config: Default::default(),
        },
        control: state,
        native_control,
        actions: Arc::new(|_| Ok(())),
        turbo_percent: 250,
        pause_state: Arc::new(move || pause.paused.load(Ordering::Acquire)),
        mute_state: Arc::new(|| false),
        next_launch: Box::new(|| Ok(None)),
        attach: Box::new(move |native| {
            if fail_attach {
                return Err(Box::new(jinnxd_host::AttachFailure {
                    error: jinnxd_vulkan::Error::Unsupported("intentional attach failure"),
                    guest_memory: None,
                }));
            }
            let (memory, cpu) = process::process(16);
            memory.write(cpu, &[255, 0, 0, 255].repeat(4)).unwrap();
            let frame = DisplayFrame::new(
                DisplayFrameInfo {
                    process_id: 1,
                    cpu_address: cpu,
                    width: 2,
                    height: 2,
                    stride: 8,
                    is_linear: true,
                    gob_blocks_y: 1,
                    gob: jinnxd_gpu::GobArrangement::Tegra,
                    format: DisplayFormat::Rgba8,
                    crop: DisplayCrop::default(),
                    swap_interval: 1,
                    timestamp: 0,
                    frame_number: 1,
                    host_driver_fence: None,
                },
                memory.retained_owner(),
                Box::new(Lease(ready)),
            );
            let (_, queue) = GpuRuntime::new();
            let executor = NativeEngineExecutor::new_with_settings(
                queue,
                native.renderer,
                native.compiler,
                Default::default(),
            )
            .unwrap();
            let statistics = Arc::default();
            *life.runtime.lock().unwrap() = Arc::downgrade(&statistics);
            Ok(GuestRuntime {
                executor,
                frames: Box::new(Frames(VecDeque::from([frame]), frames)),
                statistics,
                control: runtime_control,
                firmware: None,
                lifecycle: Some(Box::new(Life(life))),
            })
        }),
    }
}
/// Waits until a screen that opened has faded in, or until presentation
/// stops because nothing is drawn. Fades run on RmlUi's animation clock,
/// which advances at most 100 ms a frame, so this waits for frames whose
/// capped gaps add up to more than the longest transition (180 ms).
fn settle(notices: &std::sync::mpsc::Receiver<Notice>) {
    const STEP: Duration = Duration::from_millis(100);
    const SETTLED: Duration = Duration::from_millis(300);
    let until = Instant::now() + Duration::from_secs(20);
    let mut last = Instant::now();
    let mut clock = Duration::ZERO;
    while clock < SETTLED {
        let Ok(notice) = notices.recv_timeout(Duration::from_millis(500)) else {
            return;
        };
        assert!(Instant::now() < until, "the frontend never settles");
        if matches!(notice, Notice::Presented) {
            let now = Instant::now();
            clock += now.duration_since(last).min(STEP);
            last = now;
        }
    }
}
/// A virtual gamepad with an accelerometer and a gyroscope, read by the
/// frontend's input owner as it reads a connected controller.
struct MotionPad {
    id: sdl3_sys::joystick::SDL_JoystickID,
    joystick: *mut sdl3_sys::joystick::SDL_Joystick,
}
impl MotionPad {
    fn attach() -> Self {
        use sdl3_sys::{gamepad::SDL_GAMEPAD_BUTTON_SOUTH, joystick::*, sensor::*};
        let sensors = [
            SDL_VirtualJoystickSensorDesc {
                r#type: SDL_SENSOR_ACCEL,
                rate: 100.,
            },
            SDL_VirtualJoystickSensorDesc {
                r#type: SDL_SENSOR_GYRO,
                rate: 100.,
            },
        ];
        let mut description = SDL_VirtualJoystickDesc::new();
        description.r#type = SDL_JOYSTICK_TYPE_GAMEPAD.0 as u16;
        description.name = c"Motion fixture".as_ptr();
        description.nbuttons = 1;
        description.button_mask = 1 << SDL_GAMEPAD_BUTTON_SOUTH.0;
        description.nsensors = 2;
        description.sensors = sensors.as_ptr();
        // SAFETY: the description and its sensors outlive the call, which
        // copies them.
        let id = unsafe { SDL_AttachVirtualJoystick(&description) };
        assert_ne!(id.0, 0, "{}", sdl3::get_error());
        // SAFETY: `id` names the joystick just attached.
        let joystick = unsafe { SDL_OpenJoystick(id) };
        assert!(!joystick.is_null(), "{}", sdl3::get_error());
        Self { id, joystick }
    }
    /// The input owner's ID for the pad, its first of this kind.
    fn driver_id(&self) -> String {
        // SAFETY: `self.id` stays attached while the pad lives.
        let b = unsafe { sdl3_sys::joystick::SDL_GetJoystickGUIDForID(self.id) }.data;
        format!(
            "0-0000{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
            b[1],
            b[0],
            b[5],
            b[4],
            b[6],
            b[7],
            b[8],
            b[9],
            b[10],
            b[11],
            b[12],
            b[13],
            b[14],
            b[15]
        )
    }
    /// The sensors read `acceleration` in g and `gyroscope` in °/s from now.
    fn hold(&self, acceleration: [f32; 3], gyroscope: [f32; 3]) {
        use sdl3_sys::{joystick::SDL_SendJoystickVirtualSensorData, sensor::*};
        let acceleration = acceleration.map(|v| v * 9.80665);
        let gyroscope = gyroscope.map(f32::to_radians);
        for (sensor, data) in [
            (SDL_SENSOR_ACCEL, acceleration),
            (SDL_SENSOR_GYRO, gyroscope),
        ] {
            // SAFETY: the joystick is open and `data` holds three values.
            let sent = unsafe {
                SDL_SendJoystickVirtualSensorData(self.joystick, sensor, 0, data.as_ptr(), 3)
            };
            assert!(sent, "{}", sdl3::get_error());
        }
    }
}
impl Drop for MotionPad {
    fn drop(&mut self) {
        // SAFETY: the handle and the attachment are this pad's own.
        unsafe {
            sdl3_sys::joystick::SDL_CloseJoystick(self.joystick);
            sdl3_sys::joystick::SDL_DetachVirtualJoystick(self.id);
        }
    }
}
fn press(control: &test_support::Control, code: Scancode, named: Keycode) {
    control.key_with_layout(code, named, true);
    control.key_with_layout(code, named, false);
}
/// Presses a key and waits for a frame drawn after the frontend took it.
/// The frontend presents continuously, so the first frame after the press can
/// come from a loop pass that read its input before the key: the pong follows
/// the key into the mailbox, and the second frame after it comes from a pass
/// that read the key.
fn press_shown(
    control: &test_support::Control,
    notices: &std::sync::mpsc::Receiver<Notice>,
    code: Scancode,
    named: Keycode,
) {
    let next = || {
        notices
            .recv_timeout(Duration::from_secs(30))
            .expect("frontend watchdog")
    };
    press(control, code, named);
    control.ping();
    while !matches!(next(), Notice::Pong) {}
    for _ in 0..2 {
        while !matches!(next(), Notice::Presented) {}
    }
}
#[test]
#[ignore = "requires native WSI and shader objects"]
fn frontend_recovers_and_relaunches_with_one_presenter() {
    let attempts = Arc::new(AtomicUsize::new(0));
    let ready = Arc::new(AtomicBool::new(false));
    let states = Arc::new(Mutex::new(Vec::<Arc<State>>::new()));
    let factory_attempts = attempts.clone();
    let factory_ready = ready.clone();
    let factory_states = states.clone();
    let frontend = Frontend {
        starting: false,
        prepare_shaders: None,
        services: None,
        applets: None,
        assets: assets(),
        library: Library::new(vec![entry()], vec![]),
        input: Default::default(),
        launch: Arc::new(move |entry, _| {
            let attempt = factory_attempts.fetch_add(1, Ordering::AcqRel);
            let state = Arc::new(State::default());
            factory_states.lock().unwrap().push(state.clone());
            let ready = factory_ready.clone();
            Box::new(move |_| {
                if attempt == 0 {
                    Err("intentional preparation failure".into())
                } else {
                    Ok(prepared(entry, state, ready, attempt == 1))
                }
            })
        }),
    };
    test_support::run_frontend(
        Options {
            width: 1280,
            height: 720,
            validation: validation(),
            renderdoc: Some("persistent frontend lifecycle".into()),
            presentation: PresentationSettings {
                anti_aliasing: AntiAliasing::Smaa(SmaaQuality::Low),
                ..Default::default()
            },
            ..Default::default()
        },
        frontend,
        move |control, notices| {
            let identity = std::cell::Cell::new(None);
            let wait = |wanted| loop {
                if let Notice::FrontendPhase {
                    phase,
                    compiler,
                    renderer,
                    device,
                    presenter,
                    generation,
                } = notices
                    .recv_timeout(Duration::from_secs(30))
                    .expect("frontend lifecycle watchdog")
                {
                    eprintln!("frontend phase {phase}, generation {generation}");
                    let current = (device, presenter, compiler, renderer);
                    if let Some(previous) = identity.get() {
                        assert_eq!(current, previous);
                    } else {
                        identity.set(Some(current));
                    }
                    if phase == wanted {
                        break generation;
                    }
                }
            };
            let captures = std::env::var_os("JINNXD_UI_TEST_OUTPUT")
                .map(std::path::PathBuf::from)
                .unwrap_or_else(|| std::env::temp_dir().join("jinnxd-frontend-evidence"));
            std::fs::create_dir_all(&captures).unwrap();
            let snapshot = |name: &str| {
                let path = captures.join(name);
                control.capture_frontend(path.clone());
                loop {
                    if let Notice::FrontendCaptured(actual) =
                        notices.recv_timeout(Duration::from_secs(20)).unwrap()
                    {
                        assert_eq!(actual, path);
                        eprintln!("frontend capture {}", actual.display());
                        break;
                    }
                }
            };
            let generation = wait("library");
            snapshot("session-library.ppm");
            control.frontend_confirm();
            wait("failed");
            control.frontend_confirm();
            wait("failed");
            control.frontend_confirm();
            assert_eq!(wait("attached"), generation);
            control.ping();
            while !matches!(
                notices.recv_timeout(Duration::from_secs(20)).unwrap(),
                Notice::Pong
            ) {}
            // The Loading page remains presentable while the actual display lease is unready.
            while !matches!(
                notices.recv_timeout(Duration::from_secs(20)).unwrap(),
                Notice::Presented
            ) {}
            snapshot("session-loading.ppm");
            ready.store(true, Ordering::Release);
            wait("frame");
            press(&control, Scancode::ESCAPE, Keycode::ESCAPE);
            wait("pause");
            // A screen that opens fades in without further input.
            settle(&notices);
            // A screen that is up keeps drawing without input, so its
            // transitions run to their end.
            for _ in 0..3 {
                while !matches!(
                    notices.recv_timeout(Duration::from_secs(5)).unwrap(),
                    Notice::Presented
                ) {}
            }
            snapshot("session-pause.ppm");
            // Up from Resume wraps to the Status bar row; Game controls is
            // four rows above.
            for _ in 0..5 {
                press(&control, Scancode::UP, Keycode::UP);
            }
            control.frontend_confirm();
            settle(&notices);
            snapshot("session-game-controls.ppm");
            // A screenshot of the paused game reads back its last frame.
            let screenshot = || states.lock().unwrap()[2].capture.lock().unwrap().take();
            assert!(screenshot().is_some(), "the guest's own screenshot");
            // Screenshot is below Pause, Console mode and Turbo.
            for _ in 0..3 {
                press(&control, Scancode::DOWN, Keycode::DOWN);
            }
            control.frontend_confirm();
            let until = Instant::now() + Duration::from_secs(20);
            let (width, height, bytes) = loop {
                if let Some(capture) = screenshot() {
                    break capture;
                }
                assert!(Instant::now() < until, "paused screenshot watchdog");
                std::thread::sleep(Duration::from_millis(10));
            };
            assert_eq!((width, height), (2, 2));
            assert!(bytes.chunks_exact(4).all(|pixel| pixel == [255, 0, 0, 255]));
            // Back to the menu, the game, and the menu again.
            press(&control, Scancode::ESCAPE, Keycode::ESCAPE);
            press(&control, Scancode::ESCAPE, Keycode::ESCAPE);
            wait("resumed");
            press(&control, Scancode::ESCAPE, Keycode::ESCAPE);
            wait("pause");
            control.resize([800, 600]);
            while !matches!(
                notices.recv_timeout(Duration::from_secs(20)).unwrap(),
                Notice::Resized([800, 600])
            ) {}
            press(&control, Scancode::DOWN, Keycode::DOWN);
            control.frontend_confirm();
            wait("active_library");
            snapshot("session-active-library.ppm");
            press(&control, Scancode::ESCAPE, Keycode::ESCAPE);
            wait("resumed");
            press(&control, Scancode::ESCAPE, Keycode::ESCAPE);
            wait("pause");
            press(&control, Scancode::DOWN, Keycode::DOWN);
            press(&control, Scancode::DOWN, Keycode::DOWN);
            control.frontend_confirm();
            wait("retired");
            // The retired guest's executor, with its GPU resources, is gone
            // before the renderer takes its next producer.
            assert!(states.lock().unwrap()[2].runtime_released());
            wait("library");
            control.frontend_confirm();
            wait("attached");
            wait("frame");
            states.lock().unwrap().last().unwrap().request_stop();
            wait("retired");
            assert!(states.lock().unwrap()[3].runtime_released());
            wait("library");
            snapshot("session-relaunched-library.ppm");
            assert_eq!(attempts.load(Ordering::Acquire), 4);
            control.stop();
        },
    )
    .unwrap();
}

/// A game started or resumed from its tile: the tile burns before the game
/// takes the window, and a resumed game waits for that.
#[test]
#[ignore = "requires native WSI and shader objects"]
fn tile_burns_before_a_started_or_resumed_game_shows() {
    let ready = Arc::new(AtomicBool::new(false));
    let state = Arc::new(State::default());
    let port = Arc::new(Scripted::default());
    let (guest, lease) = (state.clone(), ready.clone());
    let frontend = Frontend {
        starting: false,
        prepare_shaders: None,
        services: Some(port.clone()),
        applets: None,
        assets: assets(),
        library: Library::new(vec![], vec![]),
        input: Default::default(),
        launch: Arc::new(move |entry, _| {
            let (state, ready) = (guest.clone(), lease.clone());
            Box::new(move |_| Ok(prepared(entry, state, ready, false)))
        }),
    };
    test_support::run_frontend(
        Options {
            width: 1280,
            height: 720,
            validation: validation(),
            ..Default::default()
        },
        frontend,
        move |control, notices| {
            let next = || {
                notices
                    .recv_timeout(Duration::from_secs(30))
                    .expect("tile launch watchdog")
            };
            let view = |wanted: &str| {
                while !matches!(next(), Notice::FrontendView(shown) if shown == wanted) {}
            };
            let game = entry();
            let picture = tga(256, |x, y| [(x * 255.) as u8, (y * 255.) as u8, 200]);
            port.show(services::Event::Catalog {
                generation: 1,
                library: Box::new(Library::new(vec![game.clone()], vec![])),
            });
            port.show(services::Event::Artwork {
                generation: 1,
                entries: vec![
                    services::Artwork::decode(1, game.path, game.application_id, &picture).unwrap(),
                ],
            });
            while !matches!(next(), Notice::ArtworkLoaded(1)) {}

            control.frontend_confirm();
            view("Launching");
            ready.store(true, Ordering::Release);
            view("Gameplay");

            control.frontend_back();
            view("Pause");
            control.frontend_down();
            control.frontend_confirm();
            view("Library");
            // Back while the tile leaves again keeps the game paused.
            control.frontend_confirm();
            view("Launching");
            control.frontend_back();
            view("Library");
            settle(&notices);
            assert!(state.paused.load(Ordering::Acquire));

            control.frontend_confirm();
            view("Gameplay");
            let until = Instant::now() + Duration::from_secs(20);
            while state.paused.load(Ordering::Acquire) {
                assert!(Instant::now() < until, "the resumed game stays paused");
                std::thread::sleep(Duration::from_millis(5));
            }
            control.stop();
        },
    )
    .unwrap();
}

struct PreparedOwner(Arc<AtomicBool>);
impl Drop for PreparedOwner {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}
#[test]
#[ignore = "requires native WSI and shader objects"]
fn cancelled_preparation_is_cleaned_before_another_job_or_close() {
    let entered = Arc::new(AtomicUsize::new(0));
    let attaches = Arc::new(AtomicUsize::new(0));
    let release = Arc::new(AtomicBool::new(false));
    let cleaned = Arc::new(AtomicBool::new(false));
    // Whether the cancelled job saw its cancellation from its own thread.
    let job_cancelled = Arc::new(AtomicBool::new(false));
    let seen = job_cancelled.clone();
    let start = entered.clone();
    let gate = release.clone();
    let done = cleaned.clone();
    let attached = attaches.clone();
    let frontend = Frontend {
        starting: false,
        prepare_shaders: None,
        services: None,
        applets: None,
        assets: assets(),
        library: Library::new(vec![entry()], vec![]),
        input: Default::default(),
        launch: Arc::new(move |entry, _| {
            let start = start.clone();
            let gate = gate.clone();
            let done = done.clone();
            let attached = attached.clone();
            let seen = seen.clone();
            Box::new(move |status| {
                let attempt = start.fetch_add(1, Ordering::AcqRel);
                if attempt == 0 {
                    while !gate.load(Ordering::Acquire) {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    seen.store(status.cancelled(), Ordering::Release);
                } else {
                    assert!(
                        done.load(Ordering::Acquire),
                        "new preparation raced old provider cleanup"
                    );
                }
                let mut result = prepared(
                    entry,
                    Arc::default(),
                    Arc::new(AtomicBool::new(true)),
                    false,
                );
                let inner = result.attach;
                let owner = (attempt == 0).then(|| PreparedOwner(done));
                result.attach = Box::new(move |native| {
                    let _owner = owner;
                    attached.fetch_add(1, Ordering::AcqRel);
                    inner(native)
                });
                Ok(result)
            })
        }),
    };
    test_support::run_frontend(
        Options {
            width: 640,
            height: 360,
            validation: validation(),
            ..Default::default()
        },
        frontend,
        move |control, notices| {
            let wait = |wanted| loop {
                if let Notice::FrontendPhase { phase, .. } =
                    notices.recv_timeout(Duration::from_secs(20)).unwrap()
                    && phase == wanted
                {
                    break;
                }
            };
            wait("library");
            control.frontend_confirm();
            wait("preparing");
            let deadline = Instant::now() + Duration::from_secs(5);
            while entered.load(Ordering::Acquire) == 0 {
                assert!(Instant::now() < deadline);
                std::thread::yield_now();
            }
            press(&control, Scancode::ESCAPE, Keycode::ESCAPE);
            wait("cancelled");
            control.frontend_confirm();
            wait("prepare_busy");
            assert_eq!(entered.load(Ordering::Acquire), 1);
            release.store(true, Ordering::Release);
            wait("preparation_cleaned");
            assert_eq!(
                attaches.load(Ordering::Acquire),
                0,
                "cancelled guest attached late"
            );
            assert!(cleaned.load(Ordering::Acquire));
            assert!(
                job_cancelled.load(Ordering::Acquire),
                "cancelled job never saw its cancellation"
            );
            control.frontend_confirm();
            wait("attached");
            wait("frame");
            assert_eq!(entered.load(Ordering::Acquire), 2);
            assert_eq!(attaches.load(Ordering::Acquire), 1);
            control.stop();
        },
    )
    .unwrap();
}

#[test]
#[ignore = "requires native WSI and shader objects"]
fn frontend_pumps_gui_while_waiting_for_error_cleanup() {
    let entered = Arc::new(AtomicBool::new(false));
    let release = Arc::new(AtomicBool::new(false));
    let cleaned = Arc::new(AtomicBool::new(false));
    let ready = entered.clone();
    let gate = release.clone();
    let done = cleaned.clone();
    let frontend = Frontend {
        starting: false,
        prepare_shaders: None,
        services: None,
        applets: None,
        assets: assets(),
        library: Library::new(vec![entry()], vec![]),
        input: Default::default(),
        launch: Arc::new(move |entry, _| {
            let ready = ready.clone();
            let gate = gate.clone();
            let done = done.clone();
            Box::new(move |_| {
                ready.store(true, Ordering::Release);
                while !gate.load(Ordering::Acquire) {
                    std::thread::sleep(Duration::from_millis(1));
                }
                let mut result = prepared(
                    entry,
                    Arc::default(),
                    Arc::new(AtomicBool::new(true)),
                    false,
                );
                let inner = result.attach;
                let owner = PreparedOwner(done);
                result.attach = Box::new(move |native| {
                    let _owner = owner;
                    inner(native)
                });
                Ok(result)
            })
        }),
    };
    let result = test_support::run_frontend(
        Options {
            width: 640,
            height: 360,
            validation: validation(),
            ..Default::default()
        },
        frontend,
        move |control, notices| {
            while !matches!(
                notices.recv_timeout(Duration::from_secs(20)).unwrap(),
                Notice::FrontendPhase {
                    phase: "library",
                    ..
                }
            ) {}
            control.frontend_confirm();
            let deadline = Instant::now() + Duration::from_secs(5);
            while !entered.load(Ordering::Acquire) {
                assert!(Instant::now() < deadline);
                std::thread::sleep(Duration::from_millis(1));
            }
            jinnxd_vulkan::fault::fail_once(jinnxd_vulkan::fault::FaultPoint::Swapchain);
            control.resize([800, 600]);
            while !matches!(
                notices.recv_timeout(Duration::from_secs(20)).unwrap(),
                Notice::FrontendError(_)
            ) {}
            control.ping();
            while !matches!(
                notices.recv_timeout(Duration::from_secs(20)).unwrap(),
                Notice::Pong
            ) {}
            release.store(true, Ordering::Release);
        },
    );
    assert!(result.is_err(), "injected native failure must propagate");
    assert!(
        cleaned.load(Ordering::Acquire),
        "error returned before preparation cleanup"
    );
}

struct DropTrace {
    name: &'static str,
    trace: Arc<Mutex<Vec<&'static str>>>,
}
impl Drop for DropTrace {
    fn drop(&mut self) {
        self.trace.lock().unwrap().push(self.name);
    }
}

#[test]
#[ignore = "requires native WSI and shader objects"]
fn presentation_failure_retires_session_before_launch_guard() {
    let trace = Arc::new(Mutex::new(Vec::new()));
    let launch_trace = trace.clone();
    let frontend = Frontend {
        starting: false,
        prepare_shaders: None,
        services: None,
        applets: None,
        assets: assets(),
        library: Library::new(vec![entry()], vec![]),
        input: Default::default(),
        launch: Arc::new(move |entry, _| {
            let trace = launch_trace.clone();
            Box::new(move |_| {
                let mut result = prepared(
                    entry,
                    Arc::default(),
                    Arc::new(AtomicBool::new(true)),
                    false,
                );
                let session = DropTrace {
                    name: "session",
                    trace: trace.clone(),
                };
                let lease = DropTrace {
                    name: "lease",
                    trace,
                };
                let attach = result.attach;
                result.attach = Box::new(move |native| {
                    let _session = session;
                    attach(native)
                });
                result.next_launch = Box::new(move || {
                    let _lease = lease;
                    Ok(None)
                });
                result.presentation = Some(jinnxd_host::frontend::GuestPresentation {
                    postprocessing: jinnxd_vulkan::PresentationSettings {
                        scaling_level: f32::NAN,
                        ..Default::default()
                    },
                    vsync: true,
                    color_space_passthrough: false,
                    status_bar: Default::default(),
                });
                Ok(result)
            })
        }),
    };
    let result = test_support::run_frontend(
        Options {
            width: 640,
            height: 360,
            validation: validation(),
            ..Default::default()
        },
        frontend,
        move |control, notices| {
            while !matches!(
                notices.recv_timeout(Duration::from_secs(20)).unwrap(),
                Notice::FrontendPhase {
                    phase: "library",
                    ..
                }
            ) {}
            control.frontend_confirm();
            while !matches!(
                notices.recv_timeout(Duration::from_secs(20)).unwrap(),
                Notice::FrontendError(_)
            ) {}
        },
    );
    assert!(matches!(
        result,
        Err(jinnxd_vulkan::Error::Unsupported(
            "presentation scaling level"
        ))
    ));
    assert_eq!(*trace.lock().unwrap(), ["session", "lease"]);
}

/// A panic or an error on a session thread fails the session: the library
/// shows its notice, keeps presenting and launches again. A failed shutdown
/// still lets the session drop at once. A GPU thread that panicked keeps the
/// renderer's producer, so the next launch fails instead.
#[test]
#[ignore = "requires native WSI and shader objects"]
fn session_thread_failure_returns_to_a_presenting_library() {
    let states = Arc::new(Mutex::new(Vec::<Arc<State>>::new()));
    let factory_states = states.clone();
    let frontend = Frontend {
        starting: false,
        prepare_shaders: None,
        services: None,
        applets: None,
        assets: assets(),
        library: Library::new(vec![entry()], vec![]),
        input: Default::default(),
        launch: Arc::new(move |entry, _| {
            let state = Arc::new(State::default());
            factory_states.lock().unwrap().push(state.clone());
            Box::new(move |_| {
                Ok(prepared(
                    entry,
                    state,
                    Arc::new(AtomicBool::new(true)),
                    false,
                ))
            })
        }),
    };
    test_support::run_frontend(
        Options {
            width: 640,
            height: 360,
            validation: validation(),
            ..Default::default()
        },
        frontend,
        move |control, notices| {
            let mut failures = Vec::new();
            let mut wait = |wanted: &str| loop {
                match notices.recv_timeout(Duration::from_secs(30)).unwrap() {
                    Notice::FrontendPhase { phase, .. } if phase == wanted => break,
                    Notice::FrontendView(view) if view == wanted => break,
                    Notice::GameFailed {
                        thread,
                        stage,
                        panicked,
                    } => failures.push((thread, stage, panicked)),
                    _ => {}
                }
            };
            let fail = |thread, run: &dyn Fn(&State), wait: &mut dyn FnMut(&str)| {
                control.frontend_confirm();
                wait("attached");
                wait("frame");
                run(states.lock().unwrap().last().unwrap());
                wait("retired");
                wait("GameFailed");
                // OK closes the notice over the library.
                control.frontend_confirm();
                wait("Library");
                thread
            };
            let main_loop = fail(
                "MainLoop",
                &|state| state.main_loop_panic.store(true, Ordering::Release),
                &mut wait,
            );
            assert!(states.lock().unwrap()[0].runtime_released());
            let shutdown = fail(
                "MainLoop",
                &|state| {
                    state.shutdown_error.store(true, Ordering::Release);
                    state.request_stop();
                },
                &mut wait,
            );
            assert!(states.lock().unwrap()[1].runtime_released());
            let gpu = fail(
                "GPU.MainThread",
                &|state| state.gpu_panic.store(true, Ordering::Release),
                &mut wait,
            );
            control.frontend_confirm();
            wait("failed");
            // The frontend still presents its own frames.
            let path = std::env::temp_dir().join("jinnxd-frontend-after-panic.ppm");
            control.capture_frontend(path.clone());
            while !matches!(
                notices.recv_timeout(Duration::from_secs(20)).unwrap(),
                Notice::FrontendCaptured(ref actual) if *actual == path
            ) {}
            control.stop();
            let running = |thread| (thread, "Running".to_owned(), true);
            assert_eq!(
                failures,
                [
                    running(main_loop),
                    (shutdown, "ShuttingDown".to_owned(), false),
                    running(gpu)
                ]
            );
        },
    )
    .unwrap();
}

#[test]
#[ignore = "requires native WSI and shader objects"]
fn launch_waits_for_retirement_and_b_cancels_pending_launch() {
    let states = Arc::new(Mutex::new(Vec::<Arc<State>>::new()));
    let factory_states = states.clone();
    let other = Entry {
        path: "other-fixture.nro".into(),
        application_id: 0x5678,
        name: "Other fixture".into(),
        ..entry()
    };
    let frontend = Frontend {
        starting: false,
        prepare_shaders: None,
        services: None,
        applets: None,
        assets: assets(),
        library: Library::new(vec![entry(), other], vec![]),
        input: Default::default(),
        launch: Arc::new(move |entry, _| {
            let state = Arc::new(State::default());
            factory_states.lock().unwrap().push(state.clone());
            Box::new(move |_| {
                Ok(prepared(
                    entry,
                    state,
                    Arc::new(AtomicBool::new(true)),
                    false,
                ))
            })
        }),
    };
    test_support::run_frontend(
        Options {
            width: 640,
            height: 360,
            validation: validation(),
            ..Default::default()
        },
        frontend,
        move |control, notices| {
            let next = || notices.recv_timeout(Duration::from_secs(30)).unwrap();
            let wait = |wanted| loop {
                if let Notice::FrontendPhase { phase, .. } = next()
                    && phase == wanted
                {
                    break;
                }
            };
            let launched = || states.lock().unwrap().len();
            // Runs the selected game, then shows the library over it.
            let run_selected = || {
                control.frontend_confirm();
                wait("attached");
                wait("frame");
                press(&control, Scancode::ESCAPE, Keycode::ESCAPE);
                wait("pause");
                press(&control, Scancode::DOWN, Keycode::DOWN);
                control.frontend_confirm();
                wait("active_library");
            };
            // Launches the game beside the running one while that game's
            // retirement is held, so input reaches the frontend meanwhile.
            let launch_over = |key, named| {
                let running = states.lock().unwrap().last().unwrap().clone();
                running.hold_stop.store(true, Ordering::Release);
                press(&control, key, named);
                control.frontend_confirm();
                while !matches!(next(), Notice::FrontendView(view) if view == "Launching") {}
                running
            };
            wait("library");
            run_selected();
            let running = launch_over(Scancode::RIGHT, Keycode::RIGHT);
            press(&control, Scancode::ESCAPE, Keycode::ESCAPE);
            control.ping();
            while !matches!(next(), Notice::Pong) {}
            running.hold_stop.store(false, Ordering::Release);
            wait("retired");
            wait("library");
            // The queued launch would have been built at the retirement.
            control.ping();
            while !matches!(next(), Notice::Pong) {}
            assert_eq!(launched(), 1, "B cancelled the waiting launch");

            run_selected();
            let running = launch_over(Scancode::LEFT, Keycode::LEFT);
            running.hold_stop.store(false, Ordering::Release);
            wait("retired");
            wait("attached");
            wait("frame");
            assert_eq!(launched(), 3);
            control.stop();
        },
    )
    .unwrap();
}

/// Makes `result`'s session hold its shutdown while `state.hold_stop` is set.
fn hold_retirement(mut result: PreparedGuest, state: Arc<State>) -> PreparedGuest {
    let attach = result.attach;
    result.attach = Box::new(move |native| {
        let mut runtime = attach(native)?;
        let owner = runtime.lifecycle.take().expect("fixture has a lifecycle");
        runtime.lifecycle = Some(Box::new(HeldShutdown { owner, state }));
        Ok(runtime)
    });
    result
}

/// Holds retirement in shutdown: the GPU stop flag can bypass lifecycle updates.
struct HeldShutdown {
    owner: Box<dyn GuestLifecycle>,
    state: Arc<State>,
}
impl GuestLifecycle for HeldShutdown {
    fn start(&mut self) -> jinnxd_vulkan::Result<()> {
        self.owner.start()
    }
    fn update(&mut self) -> jinnxd_vulkan::Result<bool> {
        self.owner.update()
    }
    fn shutdown(&mut self) -> jinnxd_vulkan::Result<()> {
        while self.state.hold_stop.load(Ordering::Acquire) {
            std::thread::sleep(Duration::from_millis(1));
        }
        self.owner.shutdown()
    }
}

/// The key that chooses Stop game is released while the game retires. The
/// menu sees the release, so the next press of that key in the library
/// launches the game again instead of finding the key held.
#[test]
#[ignore = "requires native WSI and shader objects"]
fn key_released_during_retirement_presses_again_in_library() {
    let states = Arc::new(Mutex::new(Vec::<Arc<State>>::new()));
    let factory_states = states.clone();
    let frontend = Frontend {
        starting: false,
        prepare_shaders: None,
        services: None,
        applets: None,
        assets: assets(),
        library: Library::new(vec![entry()], vec![]),
        input: Default::default(),
        launch: Arc::new(move |entry, _| {
            let state = Arc::new(State::default());
            factory_states.lock().unwrap().push(state.clone());
            Box::new(move |_| {
                let ready = Arc::new(AtomicBool::new(true));
                Ok(hold_retirement(
                    prepared(entry, state.clone(), ready, false),
                    state,
                ))
            })
        }),
    };
    test_support::run_frontend(
        Options {
            width: 640,
            height: 360,
            validation: validation(),
            ..Default::default()
        },
        frontend,
        move |control, notices| {
            let wait = |wanted| {
                let deadline = Instant::now() + Duration::from_secs(30);
                loop {
                    assert!(Instant::now() < deadline, "missing frontend phase {wanted}");
                    if let Ok(Notice::FrontendPhase { phase, .. }) =
                        notices.recv_timeout(Duration::from_secs(1))
                        && phase == wanted
                    {
                        break;
                    }
                }
            };
            wait("library");
            control.frontend_confirm();
            wait("attached");
            wait("frame");
            let running = states.lock().unwrap()[0].clone();
            running.hold_stop.store(true, Ordering::Release);
            press(&control, Scancode::ESCAPE, Keycode::ESCAPE);
            wait("pause");
            press(&control, Scancode::DOWN, Keycode::DOWN);
            press(&control, Scancode::DOWN, Keycode::DOWN);
            // Return chooses Stop game; it is released only once the stop
            // has reached the game, while the held shutdown keeps it retiring.
            control.key_with_layout(Scancode::RETURN, Keycode::RETURN, true);
            let deadline = Instant::now() + Duration::from_secs(30);
            while !running.stopped.load(Ordering::Acquire) {
                assert!(Instant::now() < deadline, "Stop game did not stop the game");
                std::thread::sleep(Duration::from_millis(1));
            }
            // The pass that takes this capture takes the release queued
            // before it, while the game still retires.
            control.key_with_layout(Scancode::RETURN, Keycode::RETURN, false);
            let path = std::env::temp_dir().join("jinnxd-frontend-retiring.ppm");
            control.capture_frontend(path.clone());
            while !matches!(
                notices.recv_timeout(Duration::from_secs(30)).unwrap(),
                Notice::FrontendCaptured(ref actual) if *actual == path
            ) {}
            running.hold_stop.store(false, Ordering::Release);
            wait("retired");
            press(&control, Scancode::RETURN, Keycode::RETURN);
            wait("preparing");
            assert_eq!(states.lock().unwrap().len(), 2);
            control.stop();
        },
    )
    .unwrap();
}

#[test]
#[ignore = "requires native WSI and shader objects"]
fn startup_selectors_stay_with_their_launch_jobs() {
    let selectors = Arc::new(Mutex::new(Vec::new()));
    let states = Arc::new(Mutex::new(Vec::<Arc<State>>::new()));
    let release = Arc::new(AtomicBool::new(false));
    let factory_selectors = selectors.clone();
    let factory_states = states.clone();
    let gate = release.clone();
    let services = Arc::new(Scripted::default());
    let port = services.clone();
    let frontend = Frontend {
        starting: false,
        prepare_shaders: None,
        services: Some(services),
        applets: None,
        assets: assets(),
        library: Library::new(
            vec![
                entry(),
                Entry {
                    path: "other-fixture.nro".into(),
                    application_id: 0x5678,
                    name: "Other fixture".into(),
                    ..entry()
                },
            ],
            vec![],
        ),
        input: Default::default(),
        launch: Arc::new(move |entry, selector| {
            let first = {
                let mut selectors = factory_selectors.lock().unwrap();
                let first = selectors.is_empty();
                selectors.push(selector);
                first
            };
            let state = Arc::new(State::default());
            {
                let mut states = factory_states.lock().unwrap();
                if let Some(previous) = states.last() {
                    assert!(
                        previous.runtime_released(),
                        "new job started before the previous runtime retired"
                    );
                }
                states.push(state.clone());
            }
            let gate = gate.clone();
            Box::new(move |_| {
                while first && !gate.load(Ordering::Acquire) {
                    std::thread::sleep(Duration::from_millis(1));
                }
                let ready = Arc::new(AtomicBool::new(true));
                Ok(hold_retirement(
                    prepared(entry, state.clone(), ready, false),
                    state,
                ))
            })
        }),
    };
    test_support::run_frontend(
        Options {
            width: 640,
            height: 360,
            validation: validation(),
            ..Default::default()
        },
        frontend,
        move |control, notices| {
            struct Release {
                gate: Arc<AtomicBool>,
                states: Arc<Mutex<Vec<Arc<State>>>>,
            }
            impl Drop for Release {
                fn drop(&mut self) {
                    self.gate.store(true, Ordering::Release);
                    for state in self.states.lock().unwrap().iter() {
                        state.hold_stop.store(false, Ordering::Release);
                    }
                }
            }
            let _release = Release {
                gate: release.clone(),
                states: states.clone(),
            };
            let phases = std::cell::RefCell::new(VecDeque::new());
            let next = || {
                let notice = notices
                    .recv_timeout(Duration::from_secs(30))
                    .expect("startup selector watchdog");
                if let Notice::FrontendPhase { phase, .. } = &notice {
                    phases.borrow_mut().push_back(*phase);
                }
                notice
            };
            let wait = |wanted| {
                let deadline = Instant::now() + Duration::from_secs(30);
                loop {
                    let seen = phases.borrow().iter().position(|phase| *phase == wanted);
                    if let Some(index) = seen {
                        drop(phases.borrow_mut().drain(..=index));
                        break;
                    }
                    assert!(
                        Instant::now() < deadline,
                        "missing frontend phase {wanted}; requests {:?}",
                        selectors.lock().unwrap()
                    );
                    next();
                }
            };
            let start = |application_id| services::Event::Start {
                entry: entry(),
                application_id,
            };
            let show_library = || {
                control.frontend_back();
                wait("pause");
                control.frontend_down();
                control.frontend_confirm();
                wait("active_library");
            };
            wait("library");
            port.show(start(0));
            wait("preparing");
            port.show(start(77));
            control.frontend_back();
            wait("cancelled");
            release.store(true, Ordering::Release);
            wait("preparation_cleaned");
            control.frontend_confirm();
            wait("attached");
            wait("frame");
            assert_eq!(*selectors.lock().unwrap(), [Some(0), None]);

            show_library();
            let running = states.lock().unwrap().last().unwrap().clone();
            running.hold_stop.store(true, Ordering::Release);
            port.show(start(99));
            assert_eq!(
                *selectors.lock().unwrap(),
                [Some(0), None],
                "startup while active is dropped"
            );
            control.frontend_right();
            control.frontend_confirm();
            while !matches!(next(), Notice::FrontendView(view) if view == "Launching") {}
            assert_eq!(
                *selectors.lock().unwrap(),
                [Some(0), None],
                "retirement still owns the running guest"
            );
            assert!(!running.runtime_released());
            running.hold_stop.store(false, Ordering::Release);
            wait("attached");
            assert!(running.runtime_released());
            wait("frame");
            assert_eq!(*selectors.lock().unwrap(), [Some(0), None, None]);
            states.lock().unwrap().last().unwrap().request_stop();
            wait("library");
            port.events.lock().unwrap().extend([start(0), start(55)]);
            if let Some(wake) = port.waker.lock().unwrap().clone() {
                wake();
            }
            wait("attached");
            wait("frame");
            assert_eq!(*selectors.lock().unwrap(), [Some(0), None, None, Some(0)]);
            states.lock().unwrap().last().unwrap().request_stop();
            wait("library");
            control.frontend_confirm();
            wait("attached");
            wait("frame");
            assert_eq!(
                *selectors.lock().unwrap(),
                [Some(0), None, None, Some(0), None]
            );
            control.stop();
        },
    )
    .unwrap();
}

/// A guest whose restart prepares the same game again.
fn restartable(entry: Entry, states: Arc<Mutex<Vec<Arc<State>>>>) -> PreparedGuest {
    let state = Arc::new(State::default());
    states.lock().unwrap().push(state.clone());
    let mut guest = prepared(entry.clone(), state, Arc::new(AtomicBool::new(true)), false);
    guest.next_launch =
        Box::new(move || Ok(Some(Box::new(move |_| Ok(restartable(entry, states))))));
    guest
}

#[test]
#[ignore = "requires native WSI and shader objects"]
fn restart_prepares_the_game_at_once_and_b_cancels_it() {
    let states = Arc::new(Mutex::new(Vec::<Arc<State>>::new()));
    let factory_states = states.clone();
    let frontend = Frontend {
        starting: false,
        prepare_shaders: None,
        services: None,
        applets: None,
        assets: assets(),
        library: Library::new(vec![entry()], vec![]),
        input: Default::default(),
        launch: Arc::new(move |entry, _| {
            let states = factory_states.clone();
            Box::new(move |_| Ok(restartable(entry, states)))
        }),
    };
    test_support::run_frontend(
        Options {
            width: 640,
            height: 360,
            validation: validation(),
            ..Default::default()
        },
        frontend,
        move |control, notices| {
            let next = || notices.recv_timeout(Duration::from_secs(30)).unwrap();
            let wait = |wanted| loop {
                if let Notice::FrontendPhase { phase, .. } = next()
                    && phase == wanted
                {
                    break;
                }
            };
            let launched = || states.lock().unwrap().len();
            // Restarts the running game from Game controls while its
            // retirement is held, so input reaches the frontend meanwhile.
            let restart = || {
                wait("attached");
                wait("frame");
                press(&control, Scancode::ESCAPE, Keycode::ESCAPE);
                wait("pause");
                for _ in 0..5 {
                    press(&control, Scancode::UP, Keycode::UP);
                }
                control.frontend_confirm();
                // Restart is below Pause, Console mode, Turbo and Screenshot.
                for _ in 0..4 {
                    press(&control, Scancode::DOWN, Keycode::DOWN);
                }
                control.frontend_confirm();
                let running = states.lock().unwrap().last().unwrap().clone();
                running.hold_stop.store(true, Ordering::Release);
                press(&control, Scancode::UP, Keycode::UP);
                control.frontend_confirm();
                while !matches!(next(), Notice::FrontendView(view) if view == "Launching") {}
                running
            };
            wait("library");
            control.frontend_confirm();
            let running = restart();
            press(&control, Scancode::ESCAPE, Keycode::ESCAPE);
            control.ping();
            while !matches!(next(), Notice::Pong) {}
            running.hold_stop.store(false, Ordering::Release);
            wait("retired");
            wait("library");
            control.ping();
            while !matches!(next(), Notice::Pong) {}
            assert_eq!(launched(), 1, "B cancelled the restart");

            control.frontend_confirm();
            let running = restart();
            running.hold_stop.store(false, Ordering::Release);
            // The game prepares again without the library between.
            loop {
                match next() {
                    Notice::FrontendView(view) => assert_eq!(view, "Launching"),
                    Notice::FrontendPhase {
                        phase: "attached", ..
                    } => break,
                    _ => {}
                }
            }
            wait("frame");
            assert_eq!(launched(), 3);
            control.stop();
        },
    )
    .unwrap();
}

/// A services port the test fills: each event is shown once the frontend
/// has read it. It keeps the last users request to answer it.
#[derive(Default)]
struct Scripted {
    events: Mutex<VecDeque<services::Event>>,
    waker: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
    users_request: Mutex<Option<u64>>,
    settings_request: Mutex<Option<u64>>,
    /// The last controllers request that reads a setup or the shortcuts.
    mapping_read: Mutex<Option<u64>>,
    /// The last controllers request.
    controllers: Mutex<Option<(u64, services::ControllersOperation)>>,
}
impl services::ServicePort for Scripted {
    fn try_send(&self, command: services::Command) -> Result<(), services::SendError> {
        match command {
            services::Command::Users { request, .. } => {
                *self.users_request.lock().unwrap() = Some(request)
            }
            services::Command::Settings { request, .. } => {
                *self.settings_request.lock().unwrap() = Some(request)
            }
            services::Command::Controllers { request, operation } => {
                if let services::ControllersOperation::Read(_) = operation {
                    *self.mapping_read.lock().unwrap() = Some(request);
                }
                *self.controllers.lock().unwrap() = Some((request, operation));
            }
            _ => {}
        }
        Ok(())
    }
    fn poll(&self) -> Option<services::Event> {
        self.events.lock().unwrap().pop_front()
    }
    fn set_waker(&self, waker: Option<Arc<dyn Fn() + Send + Sync>>) {
        *self.waker.lock().unwrap() = waker;
    }
}
impl Scripted {
    /// Returns once the frontend has read `event`; its next frame shows it.
    fn show(&self, event: services::Event) {
        self.events.lock().unwrap().push_back(event);
        let waker = self.waker.lock().unwrap().clone();
        if let Some(waker) = waker {
            waker();
        }
        let deadline = Instant::now() + Duration::from_secs(20);
        while !self.events.lock().unwrap().is_empty() {
            assert!(
                Instant::now() < deadline,
                "the frontend read no services event"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }
    /// Waits for the users request after `seen` (the services' answer to
    /// a key may come a frame after the key's).
    fn users_request_after(&self, seen: Option<u64>) -> u64 {
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            let request = *self.users_request.lock().unwrap();
            if let Some(request) = request.filter(|&request| Some(request) != seen) {
                return request;
            }
            assert!(
                Instant::now() < deadline,
                "the frontend sent no users request"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }
    /// Answers the mapping sheet's read after `seen` with `document`;
    /// returns the request answered.
    fn answer_mapping_read(&self, seen: Option<u64>, document: serde_json::Value) -> u64 {
        let deadline = Instant::now() + Duration::from_secs(20);
        let request = loop {
            let request = *self.mapping_read.lock().unwrap();
            if let Some(request) = request.filter(|&request| Some(request) != seen) {
                break request;
            }
            assert!(Instant::now() < deadline, "the mapping sheet read nothing");
            std::thread::sleep(Duration::from_millis(5));
        };
        self.show(services::Event::Controllers(
            services::ControllersEvent::Read {
                request,
                result: Ok(document),
            },
        ));
        request
    }
    /// Waits for the controllers request after `seen`.
    fn controllers_request_after(&self, seen: u64) -> (u64, services::ControllersOperation) {
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            let request = self.controllers.lock().unwrap().clone();
            if let Some(request) = request.filter(|(request, _)| *request > seen) {
                return request;
            }
            assert!(
                Instant::now() < deadline,
                "the frontend sent no controllers request"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }
    /// The last controllers request's number, 0 before the first.
    fn last_controllers_request(&self) -> u64 {
        self.controllers
            .lock()
            .unwrap()
            .as_ref()
            .map_or(0, |(request, _)| *request)
    }
    /// Answers the users request after `seen` with `result`.
    fn answer_users(&self, seen: Option<u64>, result: Result<services::UsersDone, String>) {
        let request = self.users_request_after(seen);
        self.show(services::Event::Users(services::UsersEvent::Done {
            request,
            result,
        }));
    }
}
#[test]
#[ignore = "requires native WSI and shader objects"]
fn startup_and_setup_screens_render_their_states() {
    use services::{
        DataFolderMessage, Event, PlayingUser, SettingsNotice, SetupDialog, SetupLine, SetupStep,
        SetupView, SystemFilesFailure, SystemFilesStatus,
    };
    let port = Arc::new(Scripted::default());
    let game = Entry {
        path: "Fixture game.nsp".into(),
        ..entry()
    };
    let frontend = Frontend {
        starting: false,
        prepare_shaders: None,
        services: Some(port.clone()),
        applets: None,
        assets: assets(),
        library: Library::new(vec![game], vec![]),
        input: Default::default(),
        launch: Arc::new(|_, _| Box::new(|_| Err("no launch in this test".into()))),
    };
    test_support::run_frontend(
        Options {
            width: 1280,
            height: 720,
            validation: validation(),
            ..Default::default()
        },
        frontend,
        move |control, notices| {
            let captures = std::env::var_os("JINNXD_UI_TEST_OUTPUT")
                .map(std::path::PathBuf::from)
                .unwrap_or_else(|| std::env::temp_dir().join("jinnxd-frontend-evidence"));
            std::fs::create_dir_all(&captures).unwrap();
            let next = || {
                notices
                    .recv_timeout(Duration::from_secs(30))
                    .expect("frontend watchdog")
            };
            let capture = |path: std::path::PathBuf| {
                control.capture_frontend(path.clone());
                loop {
                    if let Notice::FrontendCaptured(actual) = next() {
                        assert_eq!(actual, path);
                        break;
                    }
                }
            };
            // A sheet that just opened fades in without further input; the
            // capture follows once the fade has run.
            let snapshot = |name: &str| {
                settle(&notices);
                capture(captures.join(name));
            };
            let key = |code, named| {
                press_shown(&control, &notices, code, named);
            };
            while !matches!(
                next(),
                Notice::FrontendPhase {
                    phase: "library",
                    ..
                }
            ) {}
            let show = |event| port.show(event);
            let folder = |retry_failed| {
                Event::DataFolder(Some(DataFolderMessage {
                    folder: "/data/player/.local/share/jinnxd".into(),
                    retry_failed,
                }))
            };
            show(folder(false));
            snapshot("setup-11-data-folder.ppm");
            show(folder(true));
            snapshot("setup-11-data-folder-retry-failed.ppm");
            show(Event::DataFolder(None));
            for (notice, name) in [
                (
                    SettingsNotice::Restored(
                        std::time::UNIX_EPOCH + Duration::from_secs(1_791_582_000),
                    ),
                    "setup-10-settings-restored.ppm",
                ),
                (SettingsNotice::Defaults, "setup-10b-settings-defaults.ppm"),
                (SettingsNotice::Newer, "setup-10c-settings-newer.ppm"),
                (
                    SettingsNotice::Unreadable,
                    "setup-10d-settings-unreadable.ppm",
                ),
            ] {
                show(Event::SettingsNotice(notice));
                snapshot(name);
            }
            show(Event::PlayingUser(Some(PlayingUser {
                id: jinnxd_services::application::UserId::DEFAULT,
                name: "Player".into(),
                picture: include_bytes!("../../jinnxd-rmlui/tests/fixtures/raster-rgb.jpg")
                    .as_slice()
                    .into(),
            })));
            let step = |step, keys_installed, dialog, line| {
                Event::Setup(Some(SetupView {
                    step,
                    first_run: true,
                    keys_installed,
                    dialog,
                    line,
                }))
            };
            for (event, name) in [
                (
                    step(SetupStep::Keys, false, None, None),
                    "setup-01-keys.ppm",
                ),
                (
                    step(
                        SetupStep::Keys,
                        false,
                        None,
                        Some(SetupLine::Failed(
                            SystemFilesFailure::NoProdKeys,
                            Some("/data/player/Switch/keys".into()),
                        )),
                    ),
                    "setup-02-keys-failure.ppm",
                ),
                (
                    step(SetupStep::Firmware, false, None, Some(SetupLine::KeysFirst)),
                    "setup-03c-firmware-no-keys.ppm",
                ),
                (
                    step(
                        SetupStep::Firmware,
                        true,
                        None,
                        Some(SetupLine::KeysInstalled),
                    ),
                    "setup-03-firmware.ppm",
                ),
                (
                    step(
                        SetupStep::Firmware,
                        true,
                        Some(SetupDialog::Confirm {
                            version: "20.1.1".into(),
                            replaces: None,
                            file: "Firmware 20.1.1.zip".into(),
                        }),
                        None,
                    ),
                    "setup-03b-firmware-confirm.ppm",
                ),
                (
                    step(
                        SetupStep::Firmware,
                        true,
                        Some(SetupDialog::InstallingFirmware {
                            version: "20.1.1".into(),
                            percent: 40,
                        }),
                        None,
                    ),
                    "setup-04-firmware-progress.ppm",
                ),
                (
                    step(
                        SetupStep::GamesFolder,
                        true,
                        None,
                        Some(SetupLine::FirmwareInstalled("20.1.1".into())),
                    ),
                    "setup-05-games-folder.ppm",
                ),
                (
                    step(SetupStep::NameAndAvatar, true, None, None),
                    "setup-06-name-avatar.ppm",
                ),
            ] {
                show(event);
                snapshot(name);
            }
            show(Event::Setup(None));
            // The last notice waited for the library; it closes before the
            // banner's screens.
            key(Scancode::RETURN, Keycode::RETURN);
            show(Event::SystemFiles(SystemFilesStatus {
                keys: false,
                firmware: None,
            }));
            snapshot("setup-07-library-banner.ppm");
            key(Scancode::UP, Keycode::UP);
            snapshot("setup-07b-library-banner-focused.ppm");
            key(Scancode::DOWN, Keycode::DOWN);
            show(Event::SystemFiles(SystemFilesStatus {
                keys: true,
                firmware: None,
            }));
            key(Scancode::RETURN, Keycode::RETURN);
            snapshot("setup-08b-fix-firmware.ppm");
            control.stop();
        },
    )
    .unwrap();
}
#[test]
#[ignore = "requires native WSI and shader objects"]
fn menu_and_problems_render_their_states() {
    use jinnxd_host::ui::LibraryProblem;
    use services::{Event, PrecompileGame, PrecompileParts, PrecompileState, Preparation};
    let port = Arc::new(Scripted::default());
    let game = entry();
    let problem = |location: &str, reason: &str| LibraryProblem {
        location: location.into(),
        reason: reason.into(),
    };
    let problems = vec![
        problem("/data/player/Games/Broken backup.nsp", "Unreadable."),
        problem(
            &format!(
                "/data/player/Games/{}/Long name.xci",
                "Nested folder ".repeat(16)
            ),
            "The file could not be read: it ends before its header says it does.",
        ),
        problem("/media/usb/Games", "Folder not found."),
    ];
    let frontend = Frontend {
        starting: false,
        prepare_shaders: None,
        services: Some(port.clone()),
        applets: None,
        assets: assets(),
        library: Library::new(vec![game.clone()], problems),
        input: Default::default(),
        launch: Arc::new(|_, _| Box::new(|_| Err("no launch in this test".into()))),
    };
    test_support::run_frontend(
        Options {
            width: 1280,
            height: 720,
            validation: validation(),
            ..Default::default()
        },
        frontend,
        move |control, notices| {
            let captures = std::env::var_os("JINNXD_UI_TEST_OUTPUT")
                .map(std::path::PathBuf::from)
                .unwrap_or_else(|| std::env::temp_dir().join("jinnxd-frontend-evidence"));
            std::fs::create_dir_all(&captures).unwrap();
            let next = || {
                notices
                    .recv_timeout(Duration::from_secs(30))
                    .expect("frontend watchdog")
            };
            let capture = |path: std::path::PathBuf| {
                control.capture_frontend(path.clone());
                loop {
                    if let Notice::FrontendCaptured(actual) = next() {
                        assert_eq!(actual, path);
                        break;
                    }
                }
            };
            // As in the setup captures: one frame first, then the capture
            // once the sheet's fade has run.
            let warm = captures.join("menu-warm.ppm");
            let snapshot = |name: &str| {
                capture(warm.clone());
                std::thread::sleep(Duration::from_millis(600));
                capture(captures.join(name));
            };
            let key = |code, named, times| {
                for _ in 0..times {
                    press_shown(&control, &notices, code, named);
                }
            };
            while !matches!(
                next(),
                Notice::FrontendPhase {
                    phase: "library",
                    ..
                }
            ) {}
            key(Scancode::TAB, Keycode::TAB, 1);
            snapshot("menu-01.ppm");
            key(Scancode::DOWN, Keycode::DOWN, 5);
            snapshot("menu-02-trim-games-focused.ppm");
            port.show(Event::Preparation(Preparation {
                games: [(
                    game.application_id,
                    PrecompileGame {
                        name: String::new(),
                        target: jinnxd_content::GuestTarget::Nx1,
                        state: PrecompileState::Running,
                        reason: None,
                        reason_detail: None,
                        parts: PrecompileParts::default(),
                        cpu: None,
                        shaders: None,
                    },
                )]
                .into(),
                running: Some(game.application_id),
                ..Default::default()
            }));
            key(Scancode::UP, Keycode::UP, 2);
            snapshot("menu-03-refresh-disabled.ppm");
            key(Scancode::UP, Keycode::UP, 1);
            key(Scancode::RETURN, Keycode::RETURN, 1);
            snapshot("menu-04-search.ppm");
            key(Scancode::ESCAPE, Keycode::ESCAPE, 1);
            key(Scancode::TAB, Keycode::TAB, 1);
            key(Scancode::DOWN, Keycode::DOWN, 4);
            key(Scancode::RETURN, Keycode::RETURN, 1);
            snapshot("problems-01-first.ppm");
            // Next is the fourth control; the second problem takes two pages.
            key(Scancode::RIGHT, Keycode::RIGHT, 3);
            key(Scancode::RETURN, Keycode::RETURN, 2);
            snapshot("problems-02-long-second-page.ppm");
            port.show(Event::Catalog {
                generation: 1,
                library: Box::new(Library::new(vec![game.clone()], vec![])),
            });
            snapshot("problems-03-none.ppm");
            std::fs::remove_file(&warm).unwrap();
            control.stop();
        },
    )
    .unwrap();
}

#[test]
#[ignore = "requires native WSI and shader objects"]
fn keyboards_render_their_layouts() {
    use jinnxd_services::applet::provider::*;
    let applets = applets::InteractiveApplets::new();
    let guest = applets.guest();
    let state = Arc::new(State::default());
    let launched = state.clone();
    let frontend = Frontend {
        starting: false,
        prepare_shaders: None,
        services: Some(Arc::new(Scripted::default())),
        applets: Some(applets),
        assets: assets(),
        library: Library::new(vec![entry()], vec![]),
        input: Default::default(),
        launch: Arc::new(move |entry, _| {
            let state = launched.clone();
            Box::new(move |_| {
                Ok(prepared(
                    entry,
                    state,
                    Arc::new(AtomicBool::new(true)),
                    false,
                ))
            })
        }),
    };
    test_support::run_frontend(
        Options {
            width: 1280,
            height: 720,
            validation: validation(),
            ..Default::default()
        },
        frontend,
        move |control, notices| {
            let captures = std::env::var_os("JINNXD_UI_TEST_OUTPUT")
                .map(std::path::PathBuf::from)
                .unwrap_or_else(|| std::env::temp_dir().join("jinnxd-frontend-evidence"));
            std::fs::create_dir_all(&captures).unwrap();
            let next = || {
                notices
                    .recv_timeout(Duration::from_secs(30))
                    .expect("frontend watchdog")
            };
            let phase = |wanted: &str| {
                while !matches!(next(), Notice::FrontendPhase { phase, .. } if phase == wanted) {}
            };
            let capture = |path: std::path::PathBuf| {
                control.capture_frontend(path.clone());
                while !matches!(next(), Notice::FrontendCaptured(actual) if actual == path) {}
            };
            // One frame first, then the capture once the sheet's fade has run.
            let warm = captures.join("keyboard-warm.ppm");
            let snapshot = |name: &str| {
                capture(warm.clone());
                std::thread::sleep(Duration::from_millis(600));
                capture(captures.join(name));
            };
            let key = |code, named| {
                press_shown(&control, &notices, code, named);
            };
            phase("library");
            // The menu's Search, typed into, then its edit-text sheet.
            key(Scancode::TAB, Keycode::TAB);
            key(Scancode::DOWN, Keycode::DOWN);
            key(Scancode::DOWN, Keycode::DOWN);
            key(Scancode::RETURN, Keycode::RETURN);
            control.text("User");
            snapshot("keyboard-01-search.ppm");
            key(Scancode::TAB, Keycode::TAB);
            snapshot("keyboard-02-edit-text.ppm");
            key(Scancode::ESCAPE, Keycode::ESCAPE);
            key(Scancode::ESCAPE, Keycode::ESCAPE);
            // The guest's text prompt, empty under its minimum.
            guest.provider().text_input(
                TextInputRequest {
                    keyboard_mode: 0,
                    header: "Player name".into(),
                    subtitle: "Enter Link to verify the guest result".into(),
                    guide: String::new(),
                    submit: "Done".into(),
                    initial_text: String::new(),
                    min_length: 1,
                    max_length: 12,
                    invalid_chars: 0,
                    password: false,
                    utf8: true,
                    max_encoded_bytes: 48,
                    start_at_beginning: false,
                    numeric_symbols: String::new(),
                    text_box: false,
                    multiline: false,
                    cancel_disabled: false,
                    validation_attempt: 0,
                },
                Reply::new(|answer| assert_eq!(answer, TextInputAnswer::Cancelled)),
            );
            snapshot("keyboard-03-guest.ppm");
            key(Scancode::ESCAPE, Keycode::ESCAPE);
            // The inline keyboard over the running game, then its number pad
            // without Cancel.
            control.frontend_confirm();
            phase("frame");
            let mut inline = guest.provider().inline_keyboard(InlineKeyboardOpen {
                lib_mode: 0,
                five_plus: false,
            });
            let events = InlineEvents::new(|_| {});
            let show = |keyboard: &mut Box<dyn InlineKeyboardFrontend>, view| {
                keyboard.update(&view, &events);
            };
            show(
                &mut inline,
                InlineKeyboardView {
                    active: true,
                    text: "link".into(),
                    cursor: 4,
                    utf8: true,
                    appearance: InlineKeyboardAppearance {
                        ok_text: "Confirm".into(),
                        max_length: 12,
                        ..Default::default()
                    },
                },
            );
            snapshot("keyboard-04-inline.ppm");
            show(
                &mut inline,
                InlineKeyboardView {
                    active: true,
                    text: "4512".into(),
                    cursor: 4,
                    utf8: true,
                    appearance: InlineKeyboardAppearance {
                        keyboard_mode: 1,
                        ok_text: "OK".into(),
                        max_length: 6,
                        cancel_disabled: true,
                        ..Default::default()
                    },
                },
            );
            snapshot("keyboard-05-inline-number.ppm");
            std::fs::remove_file(&warm).unwrap();
            drop(inline);
            control.stop();
        },
    )
    .unwrap();
}

#[test]
#[ignore = "requires native WSI and shader objects"]
fn error_screen_renders_over_the_game() {
    use jinnxd_services::applet::provider::*;
    let applets = applets::InteractiveApplets::new();
    let guest = applets.guest();
    let state = Arc::new(State::default());
    let launched = state.clone();
    let frontend = Frontend {
        starting: false,
        prepare_shaders: None,
        services: Some(Arc::new(Scripted::default())),
        applets: Some(applets),
        assets: assets(),
        library: Library::new(vec![entry()], vec![]),
        input: Default::default(),
        launch: Arc::new(move |entry, _| {
            let state = launched.clone();
            Box::new(move |_| {
                Ok(prepared(
                    entry,
                    state,
                    Arc::new(AtomicBool::new(true)),
                    false,
                ))
            })
        }),
    };
    test_support::run_frontend(
        Options {
            width: 1280,
            height: 720,
            validation: validation(),
            ..Default::default()
        },
        frontend,
        move |control, notices| {
            let captures = std::env::var_os("JINNXD_UI_TEST_OUTPUT")
                .map(std::path::PathBuf::from)
                .unwrap_or_else(|| std::env::temp_dir().join("jinnxd-frontend-evidence"));
            std::fs::create_dir_all(&captures).unwrap();
            let next = || {
                notices
                    .recv_timeout(Duration::from_secs(30))
                    .expect("frontend watchdog")
            };
            let phase = |wanted: &str| {
                while !matches!(next(), Notice::FrontendPhase { phase, .. } if phase == wanted) {}
            };
            let capture = |path: std::path::PathBuf| {
                control.capture_frontend(path.clone());
                while !matches!(next(), Notice::FrontendCaptured(actual) if actual == path) {}
            };
            // One frame first, then the capture once the sheet's fade has run.
            let warm = captures.join("dialogs-warm.ppm");
            let snapshot = |name: &str| {
                capture(warm.clone());
                std::thread::sleep(Duration::from_millis(600));
                capture(captures.join(name));
            };
            let key = |code, named| {
                press_shown(&control, &notices, code, named);
            };
            control.frontend_confirm();
            phase("frame");
            // The error screen, its Details page (paged), and back.
            let closed = Arc::new(AtomicUsize::new(0));
            let sink = closed.clone();
            let page = |message: &str, buttons: &[&str]| ErrorPage {
                title: String::new(),
                message: format!("\n{message}"),
                buttons: buttons.iter().map(|&b| b.into()).collect(),
            };
            guest.provider().show_error(
                ErrorReport {
                    kind: ErrorKind::Common {
                        module: 2110,
                        description: 3127,
                    },
                    message: page(
                        "Unable to connect to the Internet.\nCould not perform DNS name resolution.\nPlease try again later.",
                        &["Details", "Close"],
                    ),
                    details: page(
                        &"The connection to the server was closed before the request completed. The server may be undergoing maintenance, or a firewall or proxy on your network may be blocking the connection.\n\nCheck that the console is connected to the Internet, then try again.\n\n".repeat(2),
                        &["OK"],
                    ),
                    language: "en-US".into(),
                },
                Reply::new(move |_| {
                    sink.fetch_add(1, Ordering::SeqCst);
                }),
            );
            snapshot("dialogs-01-error.ppm");
            key(Scancode::LEFT, Keycode::LEFT);
            key(Scancode::RETURN, Keycode::RETURN);
            snapshot("dialogs-02-error-details.ppm");
            key(Scancode::ESCAPE, Keycode::ESCAPE);
            assert_eq!(closed.load(Ordering::SeqCst), 0, "B on Details goes back");
            key(Scancode::ESCAPE, Keycode::ESCAPE);
            assert_eq!(closed.load(Ordering::SeqCst), 1);
            std::fs::remove_file(&warm).unwrap();
            control.stop();
        },
    )
    .unwrap();
}

/// An uncompressed top-down TGA of `size` square pixels coloured by `paint`.
/// A pad's setup body with its buttons on their own names.
fn pad_mappings() -> serde_json::Value {
    serde_json::json!({
        "left_joycon": {"button_minus": "Minus", "button_l": "LeftShoulder", "button_zl": "LeftTrigger",
            "dpad_up": "DpadUp", "dpad_down": "DpadDown", "dpad_left": "DpadLeft", "dpad_right": "DpadRight"},
        "right_joycon": {"button_a": "A", "button_b": "B", "button_x": "X", "button_y": "Y",
            "button_plus": "Plus", "button_r": "RightShoulder", "button_zr": "RightTrigger"},
        "left_joycon_stick": {"joystick": "Left", "stick_button": "LeftStick"},
        "right_joycon_stick": {"joystick": "Right", "stick_button": "RightStick"},
    })
}
fn tga(size: u16, paint: impl Fn(f32, f32) -> [u8; 3]) -> Arc<[u8]> {
    let mut out = vec![0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    out.extend_from_slice(&size.to_le_bytes());
    out.extend_from_slice(&size.to_le_bytes());
    out.extend_from_slice(&[32, 0x28]);
    for y in 0..size {
        for x in 0..size {
            let [r, g, b] = paint(
                f32::from(x) / f32::from(size),
                f32::from(y) / f32::from(size),
            );
            out.extend_from_slice(&[b, g, r, 255]);
        }
    }
    out.into()
}
/// A default-avatar look: a white head and shoulders on `background`.
fn person(background: [u8; 3]) -> Arc<[u8]> {
    tga(64, move |x, y| {
        let head = (x - 0.5).powi(2) + (y - 0.35).powi(2) < 0.025;
        let body = y > 0.55 && (x - 0.5).powi(2) + (y - 0.85).powi(2) < 0.1;
        if head || body { [255; 3] } else { background }
    })
}

#[test]
#[ignore = "requires native WSI and shader objects"]
fn users_screens_render_their_states() {
    use jinnxd_services::{applet::provider::*, application::UserId};
    use services::{AvatarSource, AvatarView, Event, UserCard, UsersDone, UsersEvent, UsersView};
    let applets = applets::InteractiveApplets::new();
    let guest = applets.guest();
    let port = Arc::new(Scripted::default());
    let frontend = Frontend {
        starting: false,
        prepare_shaders: None,
        services: Some(port.clone()),
        applets: Some(applets),
        assets: assets(),
        library: Library::new(vec![entry()], vec![]),
        input: Default::default(),
        launch: Arc::new(|_, _| Box::new(|_| Err("no launch in this test".into()))),
    };
    let card = |id: u64, name: &str, picture: Arc<[u8]>, plays: bool| UserCard {
        id: UserId([id, 0]),
        name: name.into(),
        picture,
        plays,
        deletable: !plays && id != 1,
    };
    let sunset = tga(64, |_, y| {
        if y < 0.55 {
            [(80.0 + 160.0 * y) as u8, 90, (150.0 - 60.0 * y) as u8]
        } else if y < 0.8 {
            [44, 110, 150]
        } else {
            [232, 210, 160]
        }
    });
    let mut users = vec![
        card(1, "User 1", person([0xf0, 0xb4, 0x4c]), true),
        card(2, "User 2", person([0x3a, 0x8b, 0xe8]), false),
        card(3, "User 3", sunset, false),
    ];
    let face = |fill: &str| -> Arc<str> {
        format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 64 64\"><rect width=\"64\" height=\"64\" fill=\"#f0b44c\"/><circle cx=\"32\" cy=\"28\" r=\"15\" fill=\"{fill}\"/><rect x=\"18\" y=\"46\" width=\"28\" height=\"18\" fill=\"{fill}\"/></svg>"
        )
        .into()
    };
    let picker = AvatarView {
        picker: 0,
        name: "User 3".into(),
        source: AvatarSource::Generated,
        switch: Vec::new(),
        switch_chosen: None,
        styles: vec![
            "Lorelei",
            "Notionists",
            "Adventurer",
            "Pixel art",
            "Thumbs",
            "Rings",
            "Shapes",
        ],
        style_svgs: ["#111", "#fff", "#c97", "#e9c", "#f84", "#7cf", "#000"]
            .map(face)
            .into(),
        style: 0,
        picture: None,
        file_name: String::new(),
        backgrounds: &[
            0xF0B44C, 0xEF7A6A, 0xE8463A, 0xB39DDB, 0x7CC4F5, 0x3A8BE8, 0x8FD19E, 0xF3F2E9,
            0x4A5146,
        ],
        background: 0,
    };
    test_support::run_frontend(
        Options {
            width: 1280,
            height: 720,
            validation: validation(),
            ..Default::default()
        },
        frontend,
        move |control, notices| {
            let captures = std::env::var_os("JINNXD_UI_TEST_OUTPUT")
                .map(std::path::PathBuf::from)
                .unwrap_or_else(|| std::env::temp_dir().join("jinnxd-frontend-evidence"));
            std::fs::create_dir_all(&captures).unwrap();
            let next = || {
                notices
                    .recv_timeout(Duration::from_secs(30))
                    .expect("frontend watchdog")
            };
            let capture = |path: std::path::PathBuf| {
                control.capture_frontend(path.clone());
                while !matches!(next(), Notice::FrontendCaptured(actual) if actual == path) {}
            };
            // One frame first, then the capture once the sheet's fade has run.
            let warm = captures.join("users-warm.ppm");
            let snapshot = |name: &str| {
                capture(warm.clone());
                std::thread::sleep(Duration::from_millis(600));
                capture(captures.join(name));
            };
            let key = |code, named, times| {
                for _ in 0..times {
                    press_shown(&control, &notices, code, named);
                }
            };
            let list = |users: &[UserCard]| {
                port.show(Event::Users(UsersEvent::Users(UsersView {
                    users: users.to_vec(),
                    can_add: true,
                })));
            };
            while !matches!(
                next(),
                Notice::FrontendPhase {
                    phase: "library",
                    ..
                }
            ) {}
            // Users is under Settings in the menu.
            key(Scancode::TAB, Keycode::TAB, 1);
            key(Scancode::DOWN, Keycode::DOWN, 1);
            key(Scancode::RETURN, Keycode::RETURN, 1);
            // The Users page lists the users the services send for its open.
            let opened = port.users_request_after(None);
            list(&users);
            key(Scancode::RIGHT, Keycode::RIGHT, 2);
            snapshot("users-01-list.ppm");
            key(Scancode::RETURN, Keycode::RETURN, 1);
            snapshot("users-02-user-page.ppm");
            key(Scancode::DOWN, Keycode::DOWN, 2);
            key(Scancode::RETURN, Keycode::RETURN, 1);
            let picker = AvatarView {
                picker: port.users_request_after(Some(opened)),
                ..picker
            };
            port.answer_users(Some(opened), Ok(UsersDone::Picker(picker)));
            snapshot("users-03-avatar-generated.ppm");
            key(Scancode::ESCAPE, Keycode::ESCAPE, 1);
            key(Scancode::DOWN, Keycode::DOWN, 1);
            key(Scancode::RETURN, Keycode::RETURN, 1);
            snapshot("users-04-delete-confirmation.ppm");
            key(Scancode::ESCAPE, Keycode::ESCAPE, 2);
            key(Scancode::RIGHT, Keycode::RIGHT, 1);
            key(Scancode::RETURN, Keycode::RETURN, 1);
            control.text("User");
            snapshot("users-05-add-name.ppm");
            key(Scancode::ESCAPE, Keycode::ESCAPE, 3);
            // The guest's Select a user over the library, four users and Add user.
            users.push(card(4, "User 4", person([0xb3, 0x9d, 0xdb]), false));
            list(&users);
            guest.provider().select_user(
                UserSelectRequest {
                    mode: UserSelectMode::Select,
                    invalid_users: Vec::new(),
                    permit_creation: true,
                    show_skip: false,
                },
                Reply::new(|answer| assert_eq!(answer, UserSelection::Cancelled)),
            );
            snapshot("select-01-select-a-user.ppm");
            key(Scancode::ESCAPE, Keycode::ESCAPE, 1);
            std::fs::remove_file(&warm).unwrap();
            control.stop();
        },
    )
    .unwrap();
}
#[test]
#[ignore = "requires native WSI and shader objects"]
fn controllers_screens_render_their_states() {
    use jinnxd_host::native_input::{
        CaptureState, ConnectedController, ControllerEvent, ControllerInfo, ControllerList,
        ControllerRow,
    };
    use services::{Event, SettingEditor, SettingField, SettingsDocument, SettingsEvent};
    let port = Arc::new(Scripted::default());
    let frontend = Frontend {
        starting: false,
        prepare_shaders: None,
        services: Some(port.clone()),
        applets: None,
        assets: assets(),
        library: Library::new(vec![entry()], vec![]),
        input: Default::default(),
        launch: Arc::new(|_, _| Box::new(|_| Err("no launch in this test".into()))),
    };
    let row = |identity: &str, driver: Option<&str>, player, name: &str| ControllerRow {
        identity: identity.into(),
        driver_id: driver.map(Into::into),
        player,
        held: false,
        sitting_out: false,
        keyboard: false,
        model: identity.starts_with("model:"),
        name: name.into(),
        device_name: name.into(),
        style: ControllerStyle::Pro,
    };
    // A DualSense and an 8BitDo Pro 2 without a
    // serial number play; the Pro Controller is away.
    let dualsense = row("serial:054c:0ce6:D5", Some("0-ds"), 1, "DualSense");
    let pro = row("serial:057e:2009:P1", None, 0, "Pro Controller");
    let eightbitdo = row("model:2dc8:6006", Some("1-8b"), 2, "8BitDo Pro 2");
    let keyboard = ControllerRow {
        keyboard: true,
        ..row("keyboard", Some("0"), 0, "Keyboard")
    };
    let list = |rows: Vec<ControllerRow>, damaged| {
        ControllerEvent::Controllers(ControllerList { rows, damaged })
    };
    test_support::run_frontend(
        Options {
            width: 1280,
            height: 720,
            validation: validation(),
            ..Default::default()
        },
        frontend,
        move |control, notices| {
            let captures = std::env::var_os("JINNXD_UI_TEST_OUTPUT")
                .map(std::path::PathBuf::from)
                .unwrap_or_else(|| std::env::temp_dir().join("jinnxd-frontend-evidence"));
            std::fs::create_dir_all(&captures).unwrap();
            let next = || {
                notices
                    .recv_timeout(Duration::from_secs(30))
                    .expect("frontend watchdog")
            };
            let capture = |path: std::path::PathBuf| {
                control.capture_frontend(path.clone());
                while !matches!(next(), Notice::FrontendCaptured(actual) if actual == path) {}
            };
            // One frame first, then the capture once the focus has faded in.
            let warm = captures.join("controllers-warm.ppm");
            let snapshot = |name: &str| {
                settle(&notices);
                capture(warm.clone());
                std::thread::sleep(Duration::from_millis(600));
                capture(captures.join(name));
            };
            let key = |code, named, times| {
                for _ in 0..times {
                    press_shown(&control, &notices, code, named);
                }
            };
            let send = |event| {
                control.controllers(event);
                settle(&notices);
            };
            while !matches!(
                next(),
                Notice::FrontendPhase {
                    phase: "library",
                    ..
                }
            ) {}
            // The DualSense's motion comes from a virtual pad the input owner
            // reads; the service response supplies the controller list below.
            let motion_pad = MotionPad::attach();
            std::thread::sleep(Duration::from_millis(300));
            settle(&notices);
            let dualsense = ControllerRow {
                driver_id: Some(motion_pad.driver_id()),
                ..dualsense
            };
            send(list(
                vec![dualsense.clone(), pro.clone(), eightbitdo.clone(), keyboard.clone()],
                false,
            ));
            // All-games Settings: its one category, each console's defaults,
            // then the Controllers row.
            port.show(Event::Settings(SettingsEvent::Open(None)));
            let deadline = Instant::now() + Duration::from_secs(20);
            let request = loop {
                if let Some(request) = *port.settings_request.lock().unwrap() {
                    break request;
                }
                assert!(Instant::now() < deadline, "Settings sent no request");
                std::thread::sleep(Duration::from_millis(5));
            };
            port.show(Event::Settings(SettingsEvent::Done {
                request,
                result: Ok(SettingsDocument {
                    has_override: false,
                    custom_consoles: Vec::new(),
                    changes: 0,
                    game_running: false,
                    restart_game: false,
                    fields: vec![SettingField {
                        key: "KeysAndFirmware",
                        category: "System",
                        label: "Keys and firmware",
                        value: String::new(),
                        display: String::new(),
                        help: String::new(),
                        editor: SettingEditor::SystemFiles,
                        applies: None,
                    }],
                    notice: String::new(),
                }),
            }));
            key(
                Scancode::DOWN,
                Keycode::DOWN,
                1 + jinnxd_content::GuestTarget::ALL.len(),
            );
            key(Scancode::RETURN, Keycode::RETURN, 1);
            snapshot("controllers-01-list.ppm");
            // During a game the Pro Controller's spot is held as Player 2.
            let held = ControllerRow {
                player: 2,
                held: true,
                ..pro.clone()
            };
            let third = ControllerRow {
                player: 3,
                ..eightbitdo.clone()
            };
            send(list(
                vec![dualsense.clone(), held, third, keyboard.clone()],
                false,
            ));
            key(Scancode::DOWN, Keycode::DOWN, 2);
            snapshot("controllers-01b-held-spot.ppm");
            send(list(
                vec![dualsense.clone(), pro.clone(), eightbitdo.clone(), keyboard.clone()],
                false,
            ));
            // The DualSense's page, then the 8BitDo's on Mappings.
            key(Scancode::UP, Keycode::UP, 1);
            key(Scancode::RETURN, Keycode::RETURN, 1);
            snapshot("controllers-02-setup-this-controller.ppm");
            key(Scancode::DOWN, Keycode::DOWN, 1);
            key(Scancode::RETURN, Keycode::RETURN, 1);
            snapshot("controllers-04-type-list.ppm");
            key(Scancode::ESCAPE, Keycode::ESCAPE, 2);
            key(Scancode::DOWN, Keycode::DOWN, 2);
            key(Scancode::RETURN, Keycode::RETURN, 1);
            key(Scancode::DOWN, Keycode::DOWN, 2);
            snapshot("controllers-03-setup-model.ppm");
            // Its mappings, as an Xbox-layout pad, each view in turn.
            send(ControllerEvent::Roster(vec![ConnectedController {
                info: ControllerInfo {
                    id: "1-8b".into(),
                    name: "8BitDo Pro 2".into(),
                    vendor_id: Some(0x2dc8),
                    identity: "model:2dc8:6006".into(),
                    model_identity: "model:2dc8:6006".into(),
                },
                playing: None,
            }]));
            key(Scancode::RETURN, Keycode::RETURN, 1);
            let read = port.answer_mapping_read(None, pad_mappings());
            snapshot("mapping-01-bindings.ppm");
            key(Scancode::TAB, Keycode::TAB, 1);
            snapshot("mapping-02-options.ppm");
            key(Scancode::DOWN, Keycode::DOWN, 1);
            key(Scancode::RETURN, Keycode::RETURN, 1);
            snapshot("mapping-03-values.ppm");
            key(Scancode::DOWN, Keycode::DOWN, 1);
            key(Scancode::RETURN, Keycode::RETURN, 1);
            snapshot("mapping-04-conflict.ppm");
            key(Scancode::ESCAPE, Keycode::ESCAPE, 1);
            // A pad that has gone ends its capture at once.
            key(Scancode::RETURN, Keycode::RETURN, 1);
            snapshot("mapping-05-disconnected.ppm");
            key(Scancode::PAGEDOWN, Keycode::PAGEDOWN, 3);
            snapshot("mapping-06-stick-group.ppm");
            key(Scancode::ESCAPE, Keycode::ESCAPE, 2);
            // Damaged settings: the notice and Reset controller settings.
            send(list(
                vec![dualsense.clone(), pro.clone(), eightbitdo.clone(), keyboard.clone()],
                true,
            ));
            key(Scancode::UP, Keycode::UP, 4);
            snapshot("controllers-05-damaged.ppm");
            key(Scancode::RETURN, Keycode::RETURN, 1);
            snapshot("controllers-06-reset.ppm");
            // Keyboard shortcuts, above Reset controller settings.
            key(Scancode::ESCAPE, Keycode::ESCAPE, 1);
            key(Scancode::UP, Keycode::UP, 1);
            key(Scancode::RETURN, Keycode::RETURN, 1);
            let shortcuts_read = port.answer_mapping_read(
                Some(read),
                serde_json::json!({"show_ui": "F4", "pause": "F5", "screenshot": "F8", "toggle_mute": "F2",
                    "toggle_vsync_mode": "F1", "turbo_mode_while_held": false}),
            );
            snapshot("mapping-07-shortcuts.ppm");
            // The keyboard's mappings: the input owner listens to its keys,
            // and Esc cancels.
            key(Scancode::ESCAPE, Keycode::ESCAPE, 1);
            key(Scancode::UP, Keycode::UP, 1);
            key(Scancode::RETURN, Keycode::RETURN, 1);
            key(Scancode::DOWN, Keycode::DOWN, 1);
            key(Scancode::RETURN, Keycode::RETURN, 1);
            port.answer_mapping_read(
                Some(shortcuts_read),
                serde_json::json!({"right_joycon": {"button_a": "Z", "button_b": "X", "button_x": "S",
                    "button_y": "A", "button_plus": "Plus"}, "left_joycon": {"button_minus": "Minus"}}),
            );
            key(Scancode::RETURN, Keycode::RETURN, 1);
            snapshot("mapping-08-capture.ppm");
            key(Scancode::ESCAPE, Keycode::ESCAPE, 1);
            key(Scancode::F5, Keycode::F5, 1);
            settle(&notices);
            send(ControllerEvent::Capture {
                sequence: 2,
                state: CaptureState::Listening { ready: true, inputs: vec!["Z", "X"] },
            });
            snapshot("mapping-09-test-inputs.ppm");
            key(Scancode::ESCAPE, Keycode::ESCAPE, 1);
            snapshot("mapping-10-test-finished.ppm");
            // The DualSense's Sticks & vibration, Motion and Profiles pages.
            send(list(
                vec![dualsense.clone(), pro.clone(), eightbitdo.clone(), keyboard.clone()],
                false,
            ));
            key(Scancode::ESCAPE, Keycode::ESCAPE, 2);
            key(Scancode::UP, Keycode::UP, 3);
            key(Scancode::RETURN, Keycode::RETURN, 1);
            key(Scancode::DOWN, Keycode::DOWN, 3);
            let pad = serde_json::json!({"backend": "GamepadSDL3", "name": "DualSense", "deadzone_left": 0.1,
                "deadzone_right": 0.1, "range_left": 1.0, "range_right": 1.0, "trigger_threshold": 0.5,
                "left_joycon_stick": {"invert_stick_x": false}, "right_joycon_stick": {"invert_stick_x": false},
                "motion": {"motion_backend": "GamepadDriver", "enable_motion": true, "sensitivity": 100, "gyro_deadzone": 1.0},
                "rumble": {"enable_rumble": true, "strong_rumble": 1.0, "weak_rumble": 1.0, "use_hd_rumble": false},
                "led": null});
            let seen = *port.mapping_read.lock().unwrap();
            key(Scancode::RETURN, Keycode::RETURN, 1);
            port.answer_mapping_read(seen, pad.clone());
            snapshot("tuning-01-groups.ppm");
            key(Scancode::RETURN, Keycode::RETURN, 1);
            snapshot("tuning-02-left-stick.ppm");
            key(Scancode::ESCAPE, Keycode::ESCAPE, 1);
            key(Scancode::DOWN, Keycode::DOWN, 3);
            key(Scancode::RETURN, Keycode::RETURN, 1);
            snapshot("tuning-03-vibration.ppm");
            key(Scancode::ESCAPE, Keycode::ESCAPE, 1);
            key(Scancode::DOWN, Keycode::DOWN, 1);
            key(Scancode::RETURN, Keycode::RETURN, 1);
            snapshot("tuning-04-lights.ppm");
            // Motion, with the DualSense's readings: still, then tilted.
            key(Scancode::ESCAPE, Keycode::ESCAPE, 2);
            key(Scancode::DOWN, Keycode::DOWN, 1);
            let seen = *port.mapping_read.lock().unwrap();
            key(Scancode::RETURN, Keycode::RETURN, 1);
            port.answer_mapping_read(seen, pad.clone());
            motion_pad.hold([0., 1., 0.], [0.2, -0.1, 0.]);
            snapshot("motion-01-rows.ppm");
            key(Scancode::DOWN, Keycode::DOWN, 1);
            key(Scancode::RETURN, Keycode::RETURN, 1);
            motion_pad.hold([0.5, 0.866, 0.], [28.6, 11.5, 5.7]);
            snapshot("motion-02-test.ppm");
            key(Scancode::ESCAPE, Keycode::ESCAPE, 1);
            key(Scancode::DOWN, Keycode::DOWN, 1);
            let before = port.last_controllers_request();
            key(Scancode::RETURN, Keycode::RETURN, 1);
            // The pad lies still; at 3 s steady the bias is written. The
            // capture comes 1.5 s in, a third into the steady time once the
            // first half second has passed.
            motion_pad.hold([0., 1., 0.], [0.2, -0.1, 0.]);
            std::thread::sleep(Duration::from_millis(1500));
            capture(warm.clone());
            capture(captures.join("motion-03-calibrating.ppm"));
            let deadline = Instant::now() + Duration::from_secs(20);
            while port.last_controllers_request() == before {
                assert!(Instant::now() < deadline, "calibration wrote nothing");
                std::thread::sleep(Duration::from_millis(40));
            }
            let (request, operation) = port.controllers_request_after(before);
            assert!(matches!(operation, services::ControllersOperation::Write { .. }));
            port.show(Event::Controllers(services::ControllersEvent::Done { request, result: Ok(()) }));
            snapshot("motion-04-calibrated.ppm");
            // Profiles: the list, the name keyboard, the two confirmations.
            key(Scancode::ESCAPE, Keycode::ESCAPE, 1);
            key(Scancode::DOWN, Keycode::DOWN, 1);
            let seen = *port.mapping_read.lock().unwrap();
            key(Scancode::RETURN, Keycode::RETURN, 1);
            let read = port.answer_mapping_read(seen, pad.clone());
            let (request, _) = port.controllers_request_after(read);
            port.show(Event::Controllers(services::ControllersEvent::Profiles {
                request,
                result: Ok(vec!["Couch".into(), "Desk".into()]),
            }));
            snapshot("profiles-01-list.ppm");
            key(Scancode::RETURN, Keycode::RETURN, 1);
            snapshot("profiles-02-name.ppm");
            key(Scancode::ESCAPE, Keycode::ESCAPE, 1);
            key(Scancode::DOWN, Keycode::DOWN, 1);
            key(Scancode::RETURN, Keycode::RETURN, 1);
            snapshot("profiles-03-defaults-confirm.ppm");
            key(Scancode::ESCAPE, Keycode::ESCAPE, 1);
            key(Scancode::DOWN, Keycode::DOWN, 2);
            key(Scancode::RETURN, Keycode::RETURN, 1);
            key(Scancode::DOWN, Keycode::DOWN, 3);
            key(Scancode::RETURN, Keycode::RETURN, 1);
            snapshot("profiles-04-delete-confirm.ppm");
            std::fs::remove_file(&warm).unwrap();
            control.stop();
        },
    )
    .unwrap();
}
#[test]
#[ignore = "requires native WSI and shader objects"]
fn keys_and_firmware_and_a_launch_render_their_states() {
    use services::{
        Event, SettingEditor, SettingField, SettingsDocument, SettingsEvent, SetupDialog,
        SystemFilesFailure, SystemFilesResult, SystemFilesStatus, SystemFilesView,
    };
    let port = Arc::new(Scripted::default());
    // The launch waits until the test lets it end, so the library shows it.
    let (release, gate) = std::sync::mpsc::channel::<()>();
    let gate = Arc::new(Mutex::new(gate));
    let frontend = Frontend {
        starting: false,
        prepare_shaders: None,
        services: Some(port.clone()),
        applets: None,
        assets: assets(),
        library: Library::new(vec![entry()], vec![]),
        input: Default::default(),
        launch: Arc::new(move |_, _| {
            let gate = gate.clone();
            Box::new(move |_| {
                let _ = gate.lock().unwrap().recv_timeout(Duration::from_secs(60));
                Err("no launch in this test".into())
            })
        }),
    };
    test_support::run_frontend(
        Options {
            width: 1280,
            height: 720,
            validation: validation(),
            ..Default::default()
        },
        frontend,
        move |control, notices| {
            let captures = std::env::var_os("JINNXD_UI_TEST_OUTPUT")
                .map(std::path::PathBuf::from)
                .unwrap_or_else(|| std::env::temp_dir().join("jinnxd-frontend-evidence"));
            std::fs::create_dir_all(&captures).unwrap();
            let next = || {
                notices
                    .recv_timeout(Duration::from_secs(30))
                    .expect("frontend watchdog")
            };
            let snapshot = |name: &str| {
                settle(&notices);
                let path = captures.join(name);
                control.capture_frontend(path.clone());
                while !matches!(next(), Notice::FrontendCaptured(actual) if actual == path) {}
            };
            let key = |code, named| {
                press_shown(&control, &notices, code, named);
            };
            while !matches!(
                next(),
                Notice::FrontendPhase {
                    phase: "library",
                    ..
                }
            ) {}
            let show = |event| port.show(event);
            show(Event::Settings(SettingsEvent::Open(None)));
            let deadline = Instant::now() + Duration::from_secs(20);
            let request = loop {
                if let Some(request) = *port.settings_request.lock().unwrap() {
                    break request;
                }
                assert!(Instant::now() < deadline, "Settings sent no request");
                std::thread::sleep(Duration::from_millis(5));
            };
            show(Event::Settings(SettingsEvent::Done {
                request,
                result: Ok(SettingsDocument {
                    has_override: false,
                    custom_consoles: Vec::new(),
                    changes: 0,
                    game_running: false,
                    restart_game: false,
                    fields: vec![SettingField {
                        key: "KeysAndFirmware",
                        category: "System",
                        label: "Keys and firmware",
                        value: String::new(),
                        display: String::new(),
                        help: String::new(),
                        editor: SettingEditor::SystemFiles,
                        applies: None,
                    }],
                    notice: String::new(),
                }),
            }));
            // System, then its Keys and firmware row.
            key(Scancode::RETURN, Keycode::RETURN);
            key(Scancode::RETURN, Keycode::RETURN);
            // The page takes the services' views once it is open.
            settle(&notices);
            let status = SystemFilesStatus {
                keys: true,
                firmware: Some("17.0.0".into()),
            };
            let page = |dialog, result| {
                Event::SystemFilesPage(SystemFilesView {
                    status: status.clone(),
                    dialog,
                    result,
                })
            };
            for (event, name) in [
                (page(None, None), "keys-firmware-09b-page.ppm"),
                (
                    page(
                        Some(SetupDialog::Confirm {
                            version: "17.0.0".into(),
                            replaces: Some("17.0.0".into()),
                            file: "Firmware 17.0.0.zip".into(),
                        }),
                        None,
                    ),
                    "keys-firmware-09c-replace.ppm",
                ),
                (
                    page(
                        Some(SetupDialog::Confirm {
                            version: "20.1.1".into(),
                            replaces: None,
                            file: "Firmware 20.1.1.zip".into(),
                        }),
                        None,
                    ),
                    "keys-firmware-03b-confirm.ppm",
                ),
                (
                    page(
                        Some(SetupDialog::InstallingFirmware {
                            version: "20.1.1".into(),
                            percent: 40,
                        }),
                        None,
                    ),
                    "keys-firmware-04-progress.ppm",
                ),
                (
                    page(
                        None,
                        Some(SystemFilesResult::Failed(
                            SystemFilesFailure::NoProdKeys,
                            Some("/data/player/Switch/keys".into()),
                        )),
                    ),
                    "keys-firmware-02-failure.ppm",
                ),
            ] {
                show(event);
                snapshot(name);
            }
            // Back to the row, the categories, and out of Settings.
            key(Scancode::ESCAPE, Keycode::ESCAPE);
            key(Scancode::ESCAPE, Keycode::ESCAPE);
            key(Scancode::ESCAPE, Keycode::ESCAPE);
            key(Scancode::RETURN, Keycode::RETURN);
            snapshot("launch-01-starting.ppm");
            key(Scancode::ESCAPE, Keycode::ESCAPE);
            snapshot("launch-02-cancelled.ppm");
            release.send(()).unwrap();
            control.stop();
        },
    )
    .unwrap();
}
