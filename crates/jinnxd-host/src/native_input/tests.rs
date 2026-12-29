use super::*;
use crate::input::{Input, Recipient};
use crate::input::{Keycode, MouseButton, Scancode};
use crate::input_adapter::InputAdapter;
use crate::platform::{PlatformEvent, WindowEvent, decode, poll_raw, tests::SDL_TEST};
use sdl3::joystick::{JoystickType, VirtualJoystickDescription};

/// A frontend's detached delivery with SDL, as the event and input update
/// threads share them: each update first pumps SDL's events, as the event
/// thread does between updates.
struct Detached {
    /// Declared first: the delivery, with its gamepads, closes before SDL.
    owner: InputDelivery,
    joystick: sdl3::JoystickSubsystem,
    sdl: sdl_driver::Sdl,
}
impl Detached {
    fn open() -> Self {
        let sdl = sdl_driver::Sdl::start(None).unwrap();
        let mut gamepads = Gamepads::new();
        gamepads.connect_present(&sdl.gamepad).unwrap();
        Self {
            owner: InputDelivery::new(None, InputConfiguration::default(), gamepads, true).unwrap(),
            joystick: sdl3::init().unwrap().joystick().unwrap(),
            sdl,
        }
    }
    /// One read of the controllers, with their connection changes handed to the
    /// delivery.
    fn pump(&mut self) {
        for event in joystick_events() {
            sdl_driver::dispatch(&self.sdl, event, || &mut self.owner).unwrap();
        }
    }
    fn poll(&mut self, client_size: [u32; 2], touch_aspect: f32) -> Result<(), InputError> {
        self.pump();
        self.owner.poll(client_size, touch_aspect)
    }
    /// The event thread's recording of window input.
    fn on_input(&self, recipient: Recipient, input: &Input) {
        self.owner.window_input().on_input(recipient, input);
    }
}
/// Reads the controllers now, as the input update thread does in each update,
/// and takes their queued events, as the event thread does.
fn joystick_events() -> Vec<sdl_driver::JoystickEvent> {
    read_controllers();
    std::iter::from_fn(poll_raw)
        .filter_map(|event| match decode(&event) {
            PlatformEvent::Joystick(event) => Some(event),
            _ => None,
        })
        .collect()
}
/// One read of the controllers, with their connection changes handled by a
/// session's driver.
fn pump(driver: &mut SdlDriver) {
    for event in joystick_events() {
        driver.handle(event).unwrap();
    }
}
impl std::ops::Deref for Detached {
    type Target = InputDelivery;
    fn deref(&self) -> &InputDelivery {
        &self.owner
    }
}
impl std::ops::DerefMut for Detached {
    fn deref_mut(&mut self) -> &mut InputDelivery {
        &mut self.owner
    }
}

#[test]
fn duplicate_policy_checks_effective_input_assignments() {
    let assignment = |player| PlayerAssignment {
        player,
        dynamic: false,
        devices: vec![AssignedDevice {
            kind: "Controller".into(),
            id: "controller-1".into(),
            profile_name: None,
        }],
    };
    let mut config = InputConfiguration {
        assignments: vec![assignment(0), assignment(1)],
        ..Default::default()
    };
    assert!(config.validate().is_err());
    config.allow_duplicate_devices = true;
    assert!(config.validate().is_ok());
}

#[derive(Clone, Debug, Default)]
struct Sample {
    keyboard: Option<KeyboardSample>,
    mouse: MouseSample,
    touch: Vec<Vec<TouchPoint>>,
    controllers: Vec<ControllerSample>,
}
#[derive(Default)]
struct Sink {
    sample: Mutex<Sample>,
    configured: Mutex<Vec<ControllerAssignment>>,
    vibration: Mutex<[Vibration; 2]>,
    fail_configure: std::sync::atomic::AtomicBool,
    fail_sample: std::sync::atomic::AtomicBool,
}
impl InputSink for Sink {
    fn configure(
        &self,
        assignments: &[ControllerAssignment],
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        if self
            .fail_configure
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            return Err(std::io::Error::other("configure fixture failure").into());
        }
        *self.configured.lock().unwrap() = assignments.to_vec();
        Ok(())
    }
    fn joy_hold(&self) -> u64 {
        0
    }
    fn accepts_handheld(&self) -> bool {
        true
    }
    /// Player 1's vibration, docked or at the handheld place.
    fn vibration(&self, player: u32) -> [Vibration; 2] {
        match player {
            0 | 8 => *self.vibration.lock().unwrap(),
            _ => [Vibration::NEUTRAL; 2],
        }
    }
    fn sample(
        &self,
        keyboard: Option<KeyboardSample>,
        mouse: MouseSample,
        touch: &[&[TouchPoint]],
        controllers: &[ControllerSample],
        _: &[MotionSample],
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        if self.fail_sample.load(std::sync::atomic::Ordering::Relaxed) {
            return Err(std::io::Error::other("sample fixture failure").into());
        }
        *self.sample.lock().unwrap() = Sample {
            keyboard,
            mouse,
            touch: touch.iter().map(|t| t.to_vec()).collect(),
            controllers: controllers.to_vec(),
        };
        Ok(())
    }
}
#[test]
fn wheel_stop_timer_releases_the_native_mouse_sample() {
    let sink = Arc::new(Sink::default());
    let NativeInput { delivery, driver } = NativeInput::open(
        sink.clone(),
        InputConfiguration {
            enable_mouse: true,
            ..Default::default()
        },
    )
    .unwrap();
    let window = delivery.lock().unwrap().window_input();
    window.on_input(Recipient::Guest, &Input::Wheel([1., -2.]));
    delivery
        .lock()
        .unwrap()
        .poll([1280, 720], 16. / 9.)
        .unwrap();
    assert_eq!(sink.sample.lock().unwrap().mouse.wheel, [1, -2]);
    std::thread::sleep(std::time::Duration::from_millis(60));
    assert!(window.update_scroll().is_none());
    delivery
        .lock()
        .unwrap()
        .poll([1280, 720], 16. / 9.)
        .unwrap();
    assert_eq!(sink.sample.lock().unwrap().mouse.wheel, [0, 0]);
    drop(delivery);
    drop(driver);
}

/// A delayed input update still reports a tap that ended before it, once.
#[test]
fn taps_between_updates_reach_one_sample() {
    let sink = Arc::new(Sink::default());
    let NativeInput { delivery, driver } = NativeInput::open(
        sink.clone(),
        InputConfiguration {
            enable_keyboard: true,
            ..Default::default()
        },
    )
    .unwrap();
    let window = delivery.lock().unwrap().window_input();
    let poll = || {
        delivery
            .lock()
            .unwrap()
            .poll([1280, 720], 16. / 9.)
            .unwrap();
        let sample = sink.sample.lock().unwrap().clone();
        let key = sample.keyboard.unwrap().keys[0] & (1 << 0x1a) != 0;
        let touch = sample.touch.first().and_then(|points| points.first());
        (key, touch.map(|point| point.attributes))
    };
    for down in [true, false] {
        window.on_input(Recipient::Guest, &Input::Key(Scancode::W, down));
        window.on_input(Recipient::Guest, &Input::Button(MouseButton::Left, down));
    }
    assert_eq!(poll(), (true, Some(1)), "the tap is down for one sample");
    assert_eq!(poll(), (false, Some(2)), "the next sample releases it");
    drop(delivery);
    drop(driver);
}

#[test]
fn held_key_repeat_restores_semantics_without_reclaiming_owner() {
    let sink = Arc::new(Sink::default());
    let NativeInput { delivery, driver } = NativeInput::open(
        sink.clone(),
        InputConfiguration {
            enable_keyboard: true,
            ..Default::default()
        },
    )
    .unwrap();
    let window = delivery.lock().unwrap().window_input();
    let input = window.clone();
    let mut adapter = InputAdapter::with_diagnostic_overlay(false, move |recipient, event| {
        input.on_input(recipient, &event);
    });
    let key = Scancode::W;
    let pressed = || {
        delivery
            .lock()
            .unwrap()
            .poll([1280, 720], 16. / 9.)
            .unwrap();
        let keyboard = sink.sample.lock().unwrap().keyboard.unwrap();
        keyboard.keys[0] & (1 << 0x1a) != 0
    };
    adapter.keyboard(key, true, false);
    assert!(pressed());
    window.clear_semantic_keyboard();
    assert!(!pressed());
    adapter.keyboard(key, true, true);
    assert!(pressed());
    adapter.focus(false);
    adapter.focus(true);
    adapter.keyboard(key, true, true);
    assert!(!pressed());
    adapter.keyboard(key, true, false);
    assert!(pressed());
    adapter.capture(true);
    adapter.capture(false);
    adapter.keyboard(key, true, true);
    assert!(!pressed());
    adapter.keyboard(key, false, false);
    adapter.keyboard(key, true, false);
    assert!(pressed());
    drop(delivery);
    drop(driver);
}

#[test]
fn profiles_hotplug_and_capture_publish_input_and_release() {
    let _serial = SDL_TEST.lock().unwrap_or_else(|error| error.into_inner());
    let sink = Arc::new(Sink::default());
    let mut config = InputConfiguration {
        enable_keyboard: true,
        ..Default::default()
    };
    let NativeInput {
        delivery,
        mut driver,
    } = NativeInput::open(sink.clone(), config.clone()).unwrap();
    let owner = delivery;
    let joysticks = sdl3::init().unwrap().joystick().unwrap();
    let virtual_device = joysticks
        .attach_virtual_joystick(
            VirtualJoystickDescription::new()
                .name("Native input fixture")
                .joystick_type(JoystickType::Gamepad)
                .with_axes([sdl3::gamepad::Axis::LeftX, sdl3::gamepad::Axis::LeftY])
                .with_buttons([sdl3::gamepad::Button::LeftShoulder]),
        )
        .unwrap();
    let joystick = joysticks.open(virtual_device.id()).unwrap();
    assert!(
        driver
            .sdl
            .gamepad
            .mapping_for_id(virtual_device.id())
            .unwrap()
            .contains("leftshoulder:b0")
    );
    pump(&mut driver);
    owner.lock().unwrap().poll([1280, 720], 16. / 9.).unwrap();
    let infos = owner.lock().unwrap().controllers();
    let info = infos
        .iter()
        .find(|info| info.name == "Native input fixture")
        .unwrap();
    config.assignments = vec![PlayerAssignment {
        player: 0,
        dynamic: true,
        devices: vec![
            AssignedDevice {
                kind: "Keyboard".into(),
                id: "0".into(),
                profile_name: None,
            },
            AssignedDevice {
                kind: "Controller".into(),
                id: info.id.clone(),
                profile_name: None,
            },
            AssignedDevice {
                kind: "Controller".into(),
                id: info.id.clone(),
                profile_name: None,
            },
        ],
    }];
    owner
        .lock()
        .unwrap()
        .attach_sink(sink.clone(), config)
        .unwrap();
    assert_eq!(owner.lock().unwrap().players[0].controllers.len(), 1);
    let window = owner.lock().unwrap().window_input();
    let target = window.clone();
    let mut adapter = InputAdapter::new(move |r, input| target.on_input(r, &input));
    // Physical Z produces layout X: profile B and guest HID must both see X,
    // while capture releases still identify the held physical Z.
    adapter.keyboard_with_layout((Scancode::Z, Some(Keycode::X)), true, false);
    window.on_input(Recipient::Guest, &Input::Pointer(400., 300.));
    adapter.window_event(&WindowEvent::Button(MouseButton::Left, true, [400., 300.]));
    pump(&mut driver);
    owner.lock().unwrap().poll([1280, 720], 16. / 9.).unwrap();
    let sample = sink.sample.lock().unwrap().clone();
    assert_eq!(sample.controllers[0].buttons, 2);
    let keyboard = sample.keyboard.unwrap();
    assert_ne!(keyboard.keys[0] & (1 << 0x1b), 0);
    assert_eq!(keyboard.keys[0] & (1 << 0x1d), 0);
    assert_eq!(sample.touch[0][0].position, [400, 300]);
    assert_eq!(sample.touch[0][0].attributes, 1);
    adapter.keyboard(Scancode::W, true, false);
    pump(&mut driver);
    owner.lock().unwrap().poll([1280, 720], 16. / 9.).unwrap();
    assert_eq!(
        sink.sample.lock().unwrap().controllers[0].left_stick,
        [0, 32766]
    );
    adapter.keyboard(Scancode::W, false, false);
    adapter.keyboard(Scancode::S, true, false);
    pump(&mut driver);
    owner.lock().unwrap().poll([1280, 720], 16. / 9.).unwrap();
    assert_eq!(
        sink.sample.lock().unwrap().controllers[0].left_stick,
        [0, -32767]
    );
    adapter.keyboard(Scancode::S, false, false);
    joystick.set_virtual_button(0, true).unwrap();
    joystick
        .set_virtual_axis(sdl3::gamepad::Axis::LeftX as u32, 20000)
        .unwrap();
    pump(&mut driver);
    owner.lock().unwrap().poll([1280, 720], 16. / 9.).unwrap();
    let sample = sink.sample.lock().unwrap().clone();
    assert_eq!(sample.controllers[0].buttons & 0x40, 0x40);
    assert_eq!(sample.controllers[0].buttons & 2, 0);
    assert!(sample.controllers[0].left_stick[0] > 16383);
    // A controller not assigned to this player must not reset last-input
    // history and let a held keyboard button reclaim the player.
    let unrelated = joysticks
        .attach_virtual_joystick(
            VirtualJoystickDescription::new()
                .name("Unassigned controller")
                .joystick_type(JoystickType::Gamepad)
                .with_buttons([sdl3::gamepad::Button::LeftShoulder]),
        )
        .unwrap();
    pump(&mut driver);
    owner.lock().unwrap().poll([1280, 720], 16. / 9.).unwrap();
    assert_eq!(
        sink.sample.lock().unwrap().controllers[0].buttons & 0x42,
        0x40
    );
    drop(unrelated);
    pump(&mut driver);
    owner.lock().unwrap().poll([1280, 720], 16. / 9.).unwrap();
    assert_eq!(
        sink.sample.lock().unwrap().controllers[0].buttons & 0x42,
        0x40
    );
    adapter.capture(true);
    pump(&mut driver);
    owner.lock().unwrap().poll([1280, 720], 16. / 9.).unwrap();
    let sample = sink.sample.lock().unwrap().clone();
    assert_eq!(sample.controllers[0].buttons, 0);
    assert_eq!(sample.keyboard.unwrap().keys, [0; 4]);
    assert_eq!(sample.touch.len(), 2);
    assert_eq!(sample.touch[0][0].attributes, 2);
    assert!(sample.touch[1].is_empty());
    pump(&mut driver);
    owner.lock().unwrap().poll([1280, 720], 16. / 9.).unwrap();
    assert!(sink.sample.lock().unwrap().keyboard.is_none());
    adapter.capture(false);
    drop(virtual_device);
    drop(joystick);
    pump(&mut driver);
    owner.lock().unwrap().poll([1280, 720], 16. / 9.).unwrap();
    assert!(
        owner
            .lock()
            .unwrap()
            .controllers()
            .iter()
            .all(|item| item.id != info.id)
    );
    assert_eq!(sink.sample.lock().unwrap().controllers[0].buttons, 0);
    let combined = InputProfile::from_json(
        r#"{"backend":"WindowKeyboard","controller_type":"ProController, Handheld"}"#,
    )
    .unwrap();
    let numeric =
        InputProfile::from_json(r#"{"backend":"WindowKeyboard","controller_type":3}"#).unwrap();
    assert_eq!(combined.style.bits(), 3);
    assert_eq!(combined.style, numeric.style);
    let alias_profile = InputProfile::from_json(
        r#"{
        "backend":"1","id":"0","player_index":"0","controller_type":4,
        "right_joycon":{"button_a":121,"button_b":118,"button_x":119}
    }"#,
    )
    .unwrap();
    assert!(
        InputProfile::from_json(r#"{"backend":"Invalid","nested":{"backend":"WindowKeyboard"}}"#)
            .is_err()
    );
    assert!(
        InputProfile::from_json(r#"{"backend":"WindowKeyboard","player_index":4294967296}"#)
            .is_err()
    );
    let nested = InputProfile::from_json(r#"{"z":{"backend":"1"},"a":{"backend":"3"}}"#).unwrap();
    assert!(nested.keyboard);
    let controller = InputProfile::from_json(r#"{"backend":"3","right_joycon":{"button_a":7},"left_joycon_stick":{"joystick":1},"motion":{"motion_backend":"2"}}"#).unwrap();
    assert_eq!(controller.buttons[0], Binding::Pad(7));
    assert_eq!(controller.sticks[0].source, 1);
    assert_eq!(controller.motion.unwrap().motion_backend, "CemuHook");
    assert!(InputProfile::from_json(r#"{"backend":"3","motion":{"motion_backend":"Invalid","nested":{"motion_backend":"CemuHook"}}}"#).is_err());
    let root_motion = InputProfile::from_json(r#"{"backend":" WindowKeyboard ","motion":{"nested":{"motion_backend":"CemuHook"},"motion_backend":"GamepadDriver"}}"#).unwrap().motion.unwrap();
    assert_eq!(root_motion.motion_backend, "GamepadDriver");
    assert!(root_motion.cemu_config);
    let not_cemu = InputProfile::from_json(r#"{"backend":"WindowKeyboard, GamepadSDL2","motion":{"nested":{"motion_backend":"GamepadDriver"},"motion_backend":2}}"#).unwrap().motion.unwrap();
    assert_eq!(not_cemu.motion_backend, "CemuHook");
    assert!(!not_cemu.cemu_config);
    for invalid in ["-1", "256"] {
        let motion = InputProfile::from_json(&format!(r#"{{"backend":"1","motion":{{"first":{{"motion_backend":"{invalid}"}},"next":{{"motion_backend":"2"}}}}}}"#)).unwrap().motion.unwrap();
        assert!(motion.cemu_config);
        assert_eq!(motion.motion_backend, "Invalid");
    }
    let assignment = PlayerAssignment::from_json(
        r#"{"player_index":0,"devices":[{"type":0,"id":"0"},{"type":"1","id":"controller"}]}"#,
    )
    .unwrap();
    assert!(assignment.devices[0].keyboard());
    assert!(assignment.devices[1].controller());
    owner
        .lock()
        .unwrap()
        .attach_sink(
            sink.clone(),
            InputConfiguration {
                profiles: vec![alias_profile],
                enable_keyboard: true,
                ..Default::default()
            },
        )
        .unwrap();
    for (physical, logical) in [
        (Scancode::EQUALS, Keycode::PLUS),
        (Scancode::NONUSBACKSLASH, Keycode::GRAVE),
    ] {
        adapter.keyboard_with_layout((physical, Some(logical)), true, false);
    }
    pump(&mut driver);
    owner.lock().unwrap().poll([1280, 720], 16. / 9.).unwrap();
    let alias_sample = sink.sample.lock().unwrap().clone();
    assert_eq!(alias_sample.controllers[0].buttons, 7);
    let keys = alias_sample.keyboard.unwrap().keys;
    for usage in [0x2e, 0x32, 0x35] {
        assert_ne!(keys[usage / 64] & (1 << (usage % 64)), 0);
    }
    adapter.capture(true);
    pump(&mut driver);
    owner.lock().unwrap().poll([1280, 720], 16. / 9.).unwrap();
    assert_eq!(sink.sample.lock().unwrap().keyboard.unwrap().keys, [0; 4]);
    let database = std::env::temp_dir().join(format!("jinnxd-gamepad-db-{}", std::process::id()));
    assert!(mapping_database::replace_if_changed(&database, b"first").unwrap());
    assert!(!mapping_database::replace_if_changed(&database, b"first").unwrap());
    assert!(mapping_database::replace_if_changed(&database, b"second").unwrap());
    assert_eq!(std::fs::read(&database).unwrap(), b"second");
    std::fs::remove_file(database).unwrap();
    let primary_device = joysticks
        .attach_virtual_joystick(
            VirtualJoystickDescription::new()
                .name("Primary selection fixture")
                .joystick_type(JoystickType::Gamepad)
                .with_buttons([sdl3::gamepad::Button::South]),
        )
        .unwrap();
    pump(&mut driver);
    owner.lock().unwrap().poll([1280, 720], 16. / 9.).unwrap();
    let info = owner
        .lock()
        .unwrap()
        .controllers()
        .into_iter()
        .find(|info| info.name == "Primary selection fixture")
        .unwrap();
    owner
        .lock()
        .unwrap()
        .release([1280, 720], 16. / 9.)
        .unwrap();
    drop(adapter);
    drop(owner);
    drop(driver);
    // A fresh native owner can start SDL again after the first one closes.
    let root = std::env::temp_dir().join(format!("jinnxd-primary-input-{}", std::process::id()));
    std::fs::create_dir_all(root.join("controller")).unwrap();
    std::fs::write(root.join("controller/ranges.json"), r#"{"backend":"GamepadSDL3","id":"discarded","player_index":0,"controller_type":"ProController","range_left":-1,"range_right":0}"#).unwrap();
    std::fs::write(
        root.join("controller/one-range.json"),
        r#"{"backend":"GamepadSDL3","range_left":-1,"range_right":2}"#,
    )
    .unwrap();
    std::fs::write(root.join("controller/malformed.json"), "{").unwrap();
    let choice = |player, id: Option<&str>, profile: Option<&str>| PrimaryInputSelection {
        player,
        id: id.map(str::to_owned),
        profile_name: profile.map(str::to_owned),
    };
    let NativeInput {
        delivery: replacement_delivery,
        driver: _replacement_driver,
    } = NativeInput::open(
        sink,
        InputConfiguration {
            profiles_directory: root.clone(),
            primary_selections: Some(vec![
                choice(0, None, None),
                choice(1, None, None),
                choice(2, Some(&info.id), Some("ranges")),
                choice(3, Some(&info.id), Some("missing")),
                choice(4, Some(&info.id), Some("malformed")),
                choice(5, Some("not-connected"), Some("ranges")),
                choice(6, Some(&info.id), Some("one-range")),
                choice(7, Some(&info.id), Some("default")),
                choice(8, Some(""), None),
            ]),
            ..Default::default()
        },
    )
    .unwrap();
    let mut replacement = replacement_delivery.lock().unwrap();
    assert_eq!(
        replacement
            .players
            .iter()
            .map(|p| p.base.player)
            .collect::<Vec<_>>(),
        [0, 2, 6, 7]
    );
    assert_eq!(replacement.players[0].base.id, "0");
    assert!(replacement.players[0].base.keyboard);
    let selected = &replacement.players[1].base;
    assert_eq!(selected.id, info.id);
    assert_eq!(selected.style, ControllerStyle::Pro);
    assert_eq!(selected.range, [1.; 2]);
    assert_eq!(replacement.players[2].base.range, [-1., 2.]);
    assert_eq!(replacement.players[3].base.buttons[0], Binding::Pad(2));
    // Physical SDL vendor identity takes precedence over the device name.
    let mut device = info.clone();
    device.vendor_id = Some(0x057e);
    let default = choice(0, Some(&device.id), None);
    assert_eq!(
        InputProfile::primary(&default, &[device.clone()], &root)
            .unwrap()
            .unwrap()
            .buttons[0],
        Binding::Pad(1)
    );
    device.vendor_id = Some(0);
    device.name = "NINTENDO controller".into();
    assert_eq!(
        InputProfile::primary(&default, &[device.clone()], &root)
            .unwrap()
            .unwrap()
            .buttons[0],
        Binding::Pad(2)
    );
    device.vendor_id = None;
    assert_eq!(
        InputProfile::primary(&default, &[device], &root)
            .unwrap()
            .unwrap()
            .buttons[0],
        Binding::Pad(1)
    );
    std::fs::create_dir_all(root.join("keyboard")).unwrap();
    std::fs::write(
        root.join("keyboard/unsupported.json"),
        r#"{"backend":"Invalid"}"#,
    )
    .unwrap();
    assert!(matches!(
        replacement.attach_sink(
            Arc::new(Sink::default()),
            InputConfiguration {
                profiles_directory: root.clone(),
                primary_selections: Some(vec![choice(0, None, Some("unsupported"))]),
                ..Default::default()
            }
        ),
        Err(InputError::UnsupportedBackend(_))
    ));
    std::fs::write(
        root.join("controller/unsupported-motion.json"),
        r#"{"backend":"GamepadSDL3","motion":{"motion_backend":"Invalid"}}"#,
    )
    .unwrap();
    assert!(matches!(
        replacement.attach_sink(
            Arc::new(Sink::default()),
            InputConfiguration {
                profiles_directory: root.clone(),
                primary_selections: Some(vec![choice(
                    0,
                    Some(&info.id),
                    Some("unsupported-motion")
                )]),
                ..Default::default()
            }
        ),
        Err(InputError::UnsupportedBackend(_))
    ));
    for json in [
        r#"{"backend":"GamepadSDL3","motion":{"subtype":{"motion_backend":"CemuHook"},"motion_backend":"NotAName"}}"#,
        r#"{"backend":"GamepadSDL3","motion":{"subtype":{"motion_backend":"CemuHook"},"motion_backend":null}}"#,
    ] {
        std::fs::write(root.join("controller/malformed-root-motion.json"), json).unwrap();
        replacement
            .attach_sink(
                Arc::new(Sink::default()),
                InputConfiguration {
                    profiles_directory: root.clone(),
                    primary_selections: Some(vec![choice(
                        0,
                        Some(&info.id),
                        Some("malformed-root-motion"),
                    )]),
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(
            replacement.players.is_empty(),
            "malformed concrete motion fields omit the primary player"
        );
    }
    std::fs::write(
        root.join("keyboard/malformed-root-input.json"),
        r#"{"nested":{"backend":"WindowKeyboard"},"backend":"NotAName"}"#,
    )
    .unwrap();
    replacement
        .attach_sink(
            Arc::new(Sink::default()),
            InputConfiguration {
                profiles_directory: root.clone(),
                primary_selections: Some(vec![choice(0, None, Some("malformed-root-input"))]),
                ..Default::default()
            },
        )
        .unwrap();
    assert!(
        replacement.players.is_empty(),
        "malformed concrete input fields omit the primary player"
    );
    drop(replacement);
    drop(primary_device);
    std::fs::remove_dir_all(root).unwrap();
}

/// The CLI delivery has no frontend rest gate: controls held when the guest
/// starts, after a new attach and after a focus change reach it at once.
#[test]
fn cli_delivery_publishes_controls_held_at_startup() {
    let _serial = SDL_TEST.lock().unwrap_or_else(|error| error.into_inner());
    let sink = Arc::new(Sink::default());
    let NativeInput {
        delivery: owner,
        mut driver,
    } = NativeInput::open(sink.clone(), InputConfiguration::default()).unwrap();
    let joysticks = sdl3::init().unwrap().joystick().unwrap();
    let device = joysticks
        .attach_virtual_joystick(
            VirtualJoystickDescription::new()
                .name("Held at startup")
                .joystick_type(JoystickType::Gamepad)
                .with_axes([sdl3::gamepad::Axis::LeftX, sdl3::gamepad::Axis::LeftY])
                .with_buttons([sdl3::gamepad::Button::LeftShoulder]),
        )
        .unwrap();
    let joystick = joysticks.open(device.id()).unwrap();
    pump(&mut driver);
    joystick.set_virtual_button(0, true).unwrap();
    joystick
        .set_virtual_axis(sdl3::gamepad::Axis::LeftX as u32, 20000)
        .unwrap();
    let id = owner
        .lock()
        .unwrap()
        .controllers()
        .into_iter()
        .find(|info| info.name == "Held at startup")
        .unwrap()
        .id;
    let config = InputConfiguration {
        assignments: vec![PlayerAssignment {
            player: 0,
            dynamic: true,
            devices: vec![AssignedDevice {
                kind: "Controller".into(),
                id,
                profile_name: None,
            }],
        }],
        ..Default::default()
    };
    owner
        .lock()
        .unwrap()
        .attach_sink(sink.clone(), config)
        .unwrap();
    let held = |sink: &Sink| {
        let sample = sink.sample.lock().unwrap().clone();
        sample.controllers[0].buttons & 0x40 == 0x40 && sample.controllers[0].left_stick[0] > 16383
    };
    pump(&mut driver);
    owner.lock().unwrap().poll([1280, 720], 16. / 9.).unwrap();
    assert!(held(&sink));
    let window = owner.lock().unwrap().window_input();
    for focus in [false, true] {
        window.on_input(Recipient::Guest, &Input::Focus(focus));
        pump(&mut driver);
        owner.lock().unwrap().poll([1280, 720], 16. / 9.).unwrap();
    }
    assert!(held(&sink));
    drop(joystick);
    drop(device);
}

#[test]
fn detached_navigation_replacement_waits_for_physical_release() {
    let _serial = SDL_TEST.lock().unwrap_or_else(|error| error.into_inner());
    use sdl3::gamepad::{Axis, Button};
    let mut owner = Detached::open();
    let buttons = [
        Button::South,
        Button::East,
        Button::Start,
        Button::DPadUp,
        Button::DPadDown,
        Button::DPadLeft,
        Button::DPadRight,
        Button::LeftShoulder,
    ];
    let button_index = |button: Button| {
        buttons
            .iter()
            .filter(|&&candidate| (candidate as i32) < button as i32)
            .count() as u32
    };
    let first = owner
        .joystick
        .attach_virtual_joystick(
            VirtualJoystickDescription::new()
                .name("Frontend first")
                .joystick_type(JoystickType::Gamepad)
                .with_buttons(buttons)
                .with_axes([
                    Axis::LeftX,
                    Axis::LeftY,
                    Axis::RightX,
                    Axis::RightY,
                    Axis::TriggerLeft,
                    Axis::TriggerRight,
                ]),
        )
        .unwrap();
    let second = owner
        .joystick
        .attach_virtual_joystick(
            VirtualJoystickDescription::new()
                .name("Frontend second")
                .joystick_type(JoystickType::Gamepad)
                .with_buttons(buttons),
        )
        .unwrap();
    let first_pad = owner.joystick.open(first.id()).unwrap();
    let second_pad = owner.joystick.open(second.id()).unwrap();
    let poll = |owner: &mut Detached| {
        owner.poll([1280, 720], 16. / 9.).unwrap();
        owner.drain_navigation().collect::<Vec<_>>()
    };
    assert!(poll(&mut owner).is_empty());
    let sdl_instance = owner.gamepads.instances(
        &owner
            .controllers()
            .into_iter()
            .find(|info| info.name == "Frontend first")
            .unwrap()
            .id,
    );
    // Neither device belongs to the keyboard-only guest configuration.
    first_pad
        .set_virtual_button(button_index(Button::South), true)
        .unwrap();
    assert_eq!(poll(&mut owner), [NavigationEvent::Press(PadButton::South)]);
    assert!(poll(&mut owner).is_empty());
    first_pad
        .set_virtual_button(button_index(Button::South), false)
        .unwrap();
    poll(&mut owner);
    first_pad
        .set_virtual_button(button_index(Button::East), true)
        .unwrap();
    assert_eq!(poll(&mut owner), [NavigationEvent::Press(PadButton::East)]);
    first_pad
        .set_virtual_button(button_index(Button::East), false)
        .unwrap();
    poll(&mut owner);
    first_pad
        .set_virtual_button(button_index(Button::DPadUp), true)
        .unwrap();
    assert_eq!(poll(&mut owner), [NavigationEvent::Press(PadButton::Up)]);
    first_pad
        .set_virtual_button(button_index(Button::DPadUp), false)
        .unwrap();
    assert_eq!(poll(&mut owner), [NavigationEvent::Release(PadButton::Up)]);
    first_pad
        .set_virtual_axis(Axis::LeftX as u32, 20000)
        .unwrap();
    assert_eq!(poll(&mut owner), [NavigationEvent::Press(PadButton::Right)]);
    first_pad
        .set_virtual_axis(Axis::LeftX as u32, 12000)
        .unwrap();
    assert_eq!(
        poll(&mut owner),
        [NavigationEvent::Release(PadButton::Right)]
    );
    first_pad.set_virtual_axis(Axis::LeftX as u32, 0).unwrap();
    poll(&mut owner);

    let info = owner
        .controllers()
        .into_iter()
        .find(|info| info.name == "Frontend first")
        .unwrap();
    let mut config = InputConfiguration {
        enable_keyboard: true,
        enable_mouse: true,
        ..Default::default()
    };
    config.profiles = vec![InputProfile::default_controller(
        &info.id,
        &info.name,
        0,
        ControllerStyle::Pro,
        false,
    )];
    let old = Arc::new(Sink::default());
    owner.attach_sink(old.clone(), config.clone()).unwrap();
    poll(&mut owner);
    assert_eq!(owner.gamepads.instances(&info.id), sdl_instance);
    first_pad
        .set_virtual_button(button_index(Button::East), true)
        .unwrap();
    assert_eq!(poll(&mut owner), [NavigationEvent::Press(PadButton::East)]);
    assert_ne!(
        old.sample.lock().unwrap().controllers[0].buttons,
        0,
        "ordinary guest East remains delivered; only host gameplay Menu handling may capture"
    );
    first_pad
        .set_virtual_button(button_index(Button::East), false)
        .unwrap();
    poll(&mut owner);

    // A trigger's axis rests at its lowest value.
    let pull_triggers = |value| {
        for axis in [Axis::TriggerLeft, Axis::TriggerRight] {
            first_pad.set_virtual_axis(axis as u32, value).unwrap();
        }
    };
    pull_triggers(i16::MAX);
    first_pad
        .set_virtual_button(button_index(Button::Start), true)
        .unwrap();
    poll(&mut owner);
    std::thread::sleep(std::time::Duration::from_millis(1600));
    assert!(poll(&mut owner).contains(&NavigationEvent::PauseChord));
    assert_eq!(
        old.sample.lock().unwrap().controllers[0].buttons,
        0,
        "the pause chord is suppressed before the host processes capture"
    );
    owner.on_input(Recipient::Guest, &Input::Capture(true));
    poll(&mut owner);
    // A thumb resting at a quarter tilt as the menu closes is no direction
    // for the UI but is held for the guest, whose deadzone is 0.15.
    first_pad
        .set_virtual_axis(Axis::LeftX as u32, 8192)
        .unwrap();
    owner.on_input(Recipient::Guest, &Input::Capture(false));
    poll(&mut owner);
    pull_triggers(i16::MIN);
    poll(&mut owner);
    assert_eq!(
        old.sample.lock().unwrap().controllers[0].buttons,
        0,
        "partial chord release cannot reach the guest"
    );
    first_pad
        .set_virtual_button(button_index(Button::Start), false)
        .unwrap();
    poll(&mut owner);
    assert_eq!(old.sample.lock().unwrap().controllers[0].left_stick, [0, 0]);
    first_pad.set_virtual_axis(Axis::LeftX as u32, 0).unwrap();
    poll(&mut owner);
    first_pad
        .set_virtual_button(button_index(Button::LeftShoulder), true)
        .unwrap();
    poll(&mut owner);
    assert_ne!(old.sample.lock().unwrap().controllers[0].buttons, 0);
    owner.on_input(Recipient::Guest, &Input::Capture(true));
    poll(&mut owner);
    assert_eq!(old.sample.lock().unwrap().controllers[0].buttons, 0);
    owner.on_input(Recipient::Guest, &Input::Capture(false));
    poll(&mut owner);
    assert_eq!(old.sample.lock().unwrap().controllers[0].buttons, 0);
    let key = Scancode::W;
    owner.on_input(Recipient::Guest, &Input::Key(key, true));
    owner.on_input(Recipient::Guest, &Input::Button(MouseButton::Left, true));
    poll(&mut owner);
    let independent = old.sample.lock().unwrap().clone();
    assert_ne!(independent.keyboard.unwrap().keys, [0; 4]);
    assert_eq!(independent.mouse.buttons, 1);
    assert_eq!(independent.controllers[0].buttons, 0);
    owner.on_input(Recipient::Guest, &Input::Key(key, false));
    owner.on_input(Recipient::Guest, &Input::Button(MouseButton::Left, false));

    first_pad
        .set_virtual_button(button_index(Button::LeftShoulder), false)
        .unwrap();
    poll(&mut owner);
    first_pad
        .set_virtual_button(button_index(Button::LeftShoulder), true)
        .unwrap();
    poll(&mut owner);
    assert_ne!(old.sample.lock().unwrap().controllers[0].buttons, 0);
    owner.on_input(Recipient::Guest, &Input::Focus(false));
    assert!(poll(&mut owner).contains(&NavigationEvent::Reset));
    owner.on_input(Recipient::Guest, &Input::Focus(true));
    poll(&mut owner);
    assert_eq!(old.sample.lock().unwrap().controllers[0].buttons, 0);
    first_pad
        .set_virtual_button(button_index(Button::LeftShoulder), false)
        .unwrap();
    poll(&mut owner);
    first_pad
        .set_virtual_axis(Axis::LeftX as u32, 22000)
        .unwrap();
    poll(&mut owner);
    assert_ne!(old.sample.lock().unwrap().controllers[0].left_stick, [0, 0]);
    let replacement = Arc::new(Sink::default());
    let old_weak = Arc::downgrade(&old);
    owner
        .attach_sink(replacement.clone(), config.clone())
        .unwrap();
    assert_eq!(old.sample.lock().unwrap().controllers[0].buttons, 0);
    assert_eq!(old.sample.lock().unwrap().controllers[0].left_stick, [0, 0]);
    drop(old);
    assert!(old_weak.upgrade().is_none());
    poll(&mut owner);
    assert_eq!(
        replacement.sample.lock().unwrap().controllers[0].left_stick,
        [0, 0]
    );
    first_pad.set_virtual_axis(Axis::LeftX as u32, 0).unwrap();
    poll(&mut owner);
    first_pad
        .set_virtual_axis(Axis::LeftX as u32, 22000)
        .unwrap();
    assert_eq!(poll(&mut owner), [NavigationEvent::Press(PadButton::Right)]);
    assert_ne!(
        replacement.sample.lock().unwrap().controllers[0].left_stick,
        [0, 0]
    );
    owner.detach_sink().unwrap();
    assert_eq!(
        replacement.sample.lock().unwrap().controllers[0].left_stick,
        [0, 0]
    );
    let weak = Arc::downgrade(&replacement);
    drop(replacement);
    assert!(weak.upgrade().is_none());
    let rejected = Arc::new(Sink::default());
    rejected
        .fail_configure
        .store(true, std::sync::atomic::Ordering::Relaxed);
    let rejected_weak = Arc::downgrade(&rejected);
    assert!(owner.attach_sink(rejected.clone(), config.clone()).is_err());
    assert!(owner.sink.is_none());
    drop(rejected);
    assert!(rejected_weak.upgrade().is_none());
    let broken = Arc::new(Sink::default());
    owner.attach_sink(broken.clone(), config).unwrap();
    broken
        .fail_sample
        .store(true, std::sync::atomic::Ordering::Relaxed);
    let broken_weak = Arc::downgrade(&broken);
    assert!(owner.detach_sink().is_err());
    assert!(owner.sink.is_none());
    drop(broken);
    assert!(broken_weak.upgrade().is_none());
    // Disconnect releases held navigation and cannot leave a suppression latch stuck.
    drop(first_pad);
    drop(first);
    poll(&mut owner);
    second_pad
        .set_virtual_button(button_index(Button::DPadRight), true)
        .unwrap();
    assert_eq!(poll(&mut owner), [NavigationEvent::Press(PadButton::Right)]);
    drop(second_pad);
    drop(second);
    assert_eq!(
        poll(&mut owner),
        [NavigationEvent::Release(PadButton::Right)]
    );
    let reconnected = owner
        .joystick
        .attach_virtual_joystick(
            VirtualJoystickDescription::new()
                .name("Frontend reconnected")
                .joystick_type(JoystickType::Gamepad)
                .with_buttons(buttons),
        )
        .unwrap();
    let reconnected_pad = owner.joystick.open(reconnected.id()).unwrap();
    reconnected_pad
        .set_virtual_button(button_index(Button::South), true)
        .unwrap();
    assert!(
        poll(&mut owner).is_empty(),
        "a newly connected held button cannot confirm a Library action"
    );
    reconnected_pad
        .set_virtual_button(button_index(Button::South), false)
        .unwrap();
    poll(&mut owner);
    reconnected_pad
        .set_virtual_button(button_index(Button::South), true)
        .unwrap();
    assert_eq!(poll(&mut owner), [NavigationEvent::Press(PadButton::South)]);
}

/// Controls that never come to rest, as a handheld's virtual controller can
/// report them, withhold neither the pad's other controls nor another pad's.
/// Those held as the menu closes act once let go or, for a stick, used.
#[test]
fn held_controls_are_withheld_one_by_one_until_let_go() {
    let _serial = SDL_TEST.lock().unwrap_or_else(|error| error.into_inner());
    use sdl3::gamepad::{Axis, Button};
    const SOUTH: u32 = 0;
    const EAST: u32 = 1;
    const GUIDE: u32 = 2;
    let mut owner = Detached::open();
    let attach = |name: &str| {
        let device = owner
            .joystick
            .attach_virtual_joystick(
                VirtualJoystickDescription::new()
                    .name(name)
                    .joystick_type(JoystickType::Gamepad)
                    .with_buttons([Button::South, Button::East, Button::Guide])
                    .with_axes([Axis::LeftX, Axis::LeftY, Axis::RightX, Axis::RightY]),
            )
            .unwrap();
        let pad = owner.joystick.open(device.id()).unwrap();
        (device, pad)
    };
    let (_played_device, played) = attach("Played");
    let (_idle_device, idle) = attach("Idle");
    owner.pump();
    let info = owner
        .controllers()
        .into_iter()
        .find(|info| info.name == "Played")
        .unwrap();
    let sink = Arc::new(Sink::default());
    let config = InputConfiguration {
        profiles: vec![InputProfile::default_controller(
            &info.id,
            &info.name,
            0,
            ControllerStyle::Pro,
            false,
        )],
        ..Default::default()
    };
    owner.attach_sink(sink.clone(), config).unwrap();
    let poll = |owner: &mut Detached| {
        owner.poll([1280, 720], 16. / 9.).unwrap();
        let sample = sink.sample.lock().unwrap().controllers[0];
        (sample, owner.drain_navigation().collect::<Vec<_>>())
    };
    poll(&mut owner);
    played.set_virtual_button(SOUTH, true).unwrap();
    let south = poll(&mut owner).0.buttons;
    assert_ne!(south, 0);

    owner.on_input(Recipient::Guest, &Input::Capture(true));
    poll(&mut owner);
    played.set_virtual_button(GUIDE, true).unwrap();
    played
        .set_virtual_axis(Axis::RightX as u32, -32127)
        .unwrap();
    played.set_virtual_axis(Axis::LeftY as u32, 32767).unwrap();
    idle.set_virtual_button(EAST, true).unwrap();
    owner.on_input(Recipient::Guest, &Input::Capture(false));
    let (sample, navigation) = poll(&mut owner);
    assert_eq!(sample, ControllerSample::default());
    assert_eq!(navigation, [NavigationEvent::Reset]);

    played.set_virtual_button(EAST, true).unwrap();
    // The stick used in the menu is on its way back to rest.
    played.set_virtual_axis(Axis::LeftY as u32, 20000).unwrap();
    let (sample, navigation) = poll(&mut owner);
    assert_ne!(sample.buttons, 0, "a new press acts beside held controls");
    assert_eq!(sample.buttons & south, 0, "South is still held");
    assert_eq!([sample.left_stick, sample.right_stick], [[0; 2]; 2]);
    assert_eq!(navigation, [NavigationEvent::Press(PadButton::East)]);

    played.set_virtual_button(SOUTH, false).unwrap();
    played.set_virtual_axis(Axis::LeftY as u32, 0).unwrap();
    poll(&mut owner);
    played.set_virtual_button(SOUTH, true).unwrap();
    played.set_virtual_axis(Axis::LeftY as u32, 32767).unwrap();
    played.set_virtual_axis(Axis::RightX as u32, 20000).unwrap();
    let (sample, _) = poll(&mut owner);
    assert_eq!(sample.buttons & south, south);
    assert!(sample.left_stick[1] < -16383);
    assert!(
        sample.right_stick[0] > 0,
        "the stuck stick acts once it moves"
    );
}

struct RumbleDevice(sdl3_sys::joystick::SDL_JoystickID);
impl RumbleDevice {
    fn attach(writes: &Arc<Mutex<Vec<[u16; 2]>>>, name: &'static std::ffi::CStr) -> Self {
        unsafe extern "C" fn rumble(userdata: *mut std::ffi::c_void, low: u16, high: u16) -> bool {
            // The test keeps this Arc allocation alive until every SDL owner closes.
            let writes = unsafe { &*userdata.cast::<Mutex<Vec<[u16; 2]>>>() };
            writes
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .push([low, high]);
            true
        }
        let mut description = sdl3_sys::joystick::SDL_VirtualJoystickDesc::new();
        description.r#type = sdl3_sys::joystick::SDL_JOYSTICK_TYPE_GAMEPAD.0 as u16;
        description.name = name.as_ptr();
        description.nbuttons = 1;
        description.button_mask = 1 << sdl3::gamepad::Button::LeftShoulder as u32;
        description.userdata = Arc::as_ptr(writes).cast_mut().cast();
        description.Rumble = Some(rumble);
        let id = unsafe { sdl3_sys::joystick::SDL_AttachVirtualJoystick(&description) };
        assert_ne!(id.0, 0, "{}", sdl3::get_error());
        Self(id)
    }
}
impl Drop for RumbleDevice {
    fn drop(&mut self) {
        unsafe {
            sdl3_sys::joystick::SDL_DetachVirtualJoystick(self.0);
        }
    }
}

#[test]
fn rumble_stops_while_blocked_or_moved_and_then_returns() {
    let _serial = SDL_TEST.lock().unwrap_or_else(|error| error.into_inner());
    // These allocations outlive SDL handles, including panic teardown callbacks.
    let selected_writes = Arc::new(Mutex::new(Vec::new()));
    let unrelated_writes = Arc::new(Mutex::new(Vec::new()));
    let mut owner = Detached::open();
    let selected = RumbleDevice::attach(&selected_writes, c"Selected rumble fixture");
    let _unrelated = RumbleDevice::attach(&unrelated_writes, c"Unrelated rumble fixture");
    owner.poll([1280, 720], 16. / 9.).unwrap();
    let info = owner
        .controllers()
        .into_iter()
        .find(|info| info.name == "Selected rumble fixture")
        .unwrap();
    let mut profile =
        InputProfile::default_controller(&info.id, &info.name, 0, ControllerStyle::Pro, false);
    profile.rumble = Some(profile::RumbleConfig {
        strong_rumble: 1.,
        weak_rumble: 1.,
        enable_rumble: true,
        hd: false,
    });
    // The frontend plays the selected pad's setup at Player 1.
    let config = InputConfiguration {
        controllers: ControllerSettings::Saved {
            setups: vec![serde_json::json!({
                "identity": info.identity,
                "config": profile.to_value(),
            })],
            order: vec![info.identity.clone()],
        },
        ..Default::default()
    };
    let sink = Arc::new(Sink::default());
    owner.attach_sink(sink.clone(), config.clone()).unwrap();
    selected_writes.lock().unwrap().clear();
    unrelated_writes.lock().unwrap().clear();
    let active = Vibration {
        amplitude_low: 0.8,
        amplitude_high: 0.6,
        ..Vibration::NEUTRAL
    };
    // The game sends its value once; every return to it plays the value again.
    *sink.vibration.lock().unwrap() = [active; 2];
    let start = |owner: &mut Detached| {
        owner.poll([1280, 720], 16. / 9.).unwrap();
        owner.poll([1280, 720], 16. / 9.).unwrap();
        assert!(
            selected_writes
                .lock()
                .unwrap()
                .last()
                .unwrap()
                .iter()
                .any(|&motor| motor > 0)
        );
    };
    let silent = || assert_eq!(selected_writes.lock().unwrap().last(), Some(&[0, 0]));
    // Window capture and focus reach the delivery on its next update.
    start(&mut owner);
    owner.on_input(Recipient::Guest, &Input::Capture(true));
    owner.poll([1280, 720], 16. / 9.).unwrap();
    silent();
    owner.on_input(Recipient::Guest, &Input::Capture(false));
    start(&mut owner);
    owner.on_input(Recipient::Guest, &Input::Focus(false));
    owner.poll([1280, 720], 16. / 9.).unwrap();
    silent();
    owner.on_input(Recipient::Guest, &Input::Focus(true));
    // Undocking moves the pad to the handheld place.
    start(&mut owner);
    owner.set_docked(false).unwrap();
    silent();
    start(&mut owner);
    // Stop/Library retirement must silence hardware before dropping the old sink.
    owner.detach_sink().unwrap();
    silent();
    let replacement = Arc::new(Sink::default());
    owner.attach_sink(replacement.clone(), config).unwrap();
    silent();
    owner.poll([1280, 720], 16. / 9.).unwrap();
    silent();
    *replacement.vibration.lock().unwrap() = [active; 2];
    start(&mut owner);
    owner.release([1280, 720], 16. / 9.).unwrap();
    silent();
    assert!(
        unrelated_writes.lock().unwrap().is_empty(),
        "unselected output handles must not receive rumble or stop writes"
    );
    assert_eq!(owner.gamepads.instances(&info.id), [selected.0.into()]);
}

#[test]
fn background_guest_input_obeys_config_and_blocks_navigation() {
    use sdl3::gamepad::Button;
    let _serial = SDL_TEST.lock().unwrap_or_else(|error| error.into_inner());
    let mut owner = Detached::open();
    let device = owner
        .joystick
        .attach_virtual_joystick(
            VirtualJoystickDescription::new()
                .name("Background input fixture")
                .joystick_type(JoystickType::Gamepad)
                .with_buttons([Button::South]),
        )
        .unwrap();
    let pad = owner.joystick.open(device.id()).unwrap();
    let poll = |owner: &mut Detached| {
        owner.poll([1280, 720], 16. / 9.).unwrap();
        owner.drain_navigation().collect::<Vec<_>>()
    };
    poll(&mut owner);
    let info = owner
        .controllers()
        .into_iter()
        .find(|info| info.name == "Background input fixture")
        .unwrap();
    for disable_when_unfocused in [false, true] {
        let sink = Arc::new(Sink::default());
        let config = InputConfiguration {
            profiles: vec![InputProfile::default_controller(
                &info.id,
                &info.name,
                0,
                ControllerStyle::Pro,
                false,
            )],
            disable_when_unfocused,
            ..Default::default()
        };
        owner.attach_sink(sink.clone(), config).unwrap();
        poll(&mut owner);
        pad.set_virtual_button(0, true).unwrap();
        assert_eq!(poll(&mut owner), [NavigationEvent::Press(PadButton::South)]);
        assert_ne!(sink.sample.lock().unwrap().controllers[0].buttons, 0);
        owner.on_input(Recipient::Guest, &Input::Focus(false));
        assert_eq!(poll(&mut owner), [NavigationEvent::Reset]);
        assert_eq!(
            sink.sample.lock().unwrap().controllers[0].buttons,
            0,
            "a press held through focus loss must reach neutral first"
        );
        pad.set_virtual_button(0, false).unwrap();
        assert!(poll(&mut owner).is_empty());
        pad.set_virtual_button(0, true).unwrap();
        assert!(
            poll(&mut owner).is_empty(),
            "UI navigation stays unfocused under either guest policy"
        );
        assert_eq!(
            sink.sample.lock().unwrap().controllers[0].buttons == 0,
            disable_when_unfocused,
            "fresh guest background input follows its configuration"
        );
        owner.on_input(Recipient::Guest, &Input::Focus(true));
        assert_eq!(poll(&mut owner), [NavigationEvent::Reset]);
        assert_eq!(
            sink.sample.lock().unwrap().controllers[0].buttons,
            0,
            "focus regain must not transfer an already held press into UI or guest"
        );
        pad.set_virtual_button(0, false).unwrap();
        assert!(poll(&mut owner).is_empty());
        pad.set_virtual_button(0, true).unwrap();
        assert_eq!(poll(&mut owner), [NavigationEvent::Press(PadButton::South)]);
        assert_ne!(sink.sample.lock().unwrap().controllers[0].buttons, 0);
        pad.set_virtual_button(0, false).unwrap();
        poll(&mut owner);
    }
}

#[test]
fn editor_profiles_roundtrip() {
    for profile in [
        InputProfile::default_keyboard(0, ControllerStyle::JoyPair),
        InputProfile::default_controller("device", "Pad", 1, ControllerStyle::Pro, false),
    ] {
        let decoded = InputProfile::from_json(&profile.to_value().to_string()).unwrap();
        assert_eq!(profile, decoded);
    }
}

#[test]
fn join_watch_reports_held_opening_chord_and_no_closed_events() {
    use sdl3::gamepad::Button;
    let _serial = SDL_TEST.lock().unwrap_or_else(|error| error.into_inner());
    let mut owner = Detached::open();
    let device = owner
        .joystick
        .attach_virtual_joystick(
            VirtualJoystickDescription::new()
                .name("Join fixture")
                .joystick_type(JoystickType::Gamepad)
                .with_buttons([Button::LeftShoulder, Button::RightShoulder]),
        )
        .unwrap();
    let pad = owner.joystick.open(device.id()).unwrap();
    let joins = |owner: &mut Detached| {
        owner.poll([1280, 720], 16. / 9.).unwrap();
        owner
            .drain_controller_events()
            .filter_map(|event| match event {
                ControllerEvent::Joined(id) => Some(id),
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    joins(&mut owner);
    let id = owner
        .controllers()
        .into_iter()
        .find(|info| info.name == "Join fixture")
        .unwrap()
        .id;
    pad.set_virtual_button(0, true).unwrap();
    pad.set_virtual_button(1, true).unwrap();
    assert!(joins(&mut owner).is_empty(), "gameplay reports no joins");
    owner.watch_joins(true);
    assert_eq!(
        joins(&mut owner),
        std::slice::from_ref(&id),
        "held when the screen opened"
    );
    assert!(joins(&mut owner).is_empty());
    pad.set_virtual_button(1, false).unwrap();
    joins(&mut owner);
    pad.set_virtual_button(1, true).unwrap();
    assert_eq!(joins(&mut owner), [id]);
    owner.watch_joins(false);
    pad.set_virtual_button(1, false).unwrap();
    joins(&mut owner);
    pad.set_virtual_button(1, true).unwrap();
    assert!(joins(&mut owner).is_empty());
}

#[test]
fn game_screen_waits_for_input_only_while_open_and_playing() {
    let _serial = SDL_TEST.lock().unwrap_or_else(|error| error.into_inner());
    let mut owner = Detached::open();
    let updated = |owner: &mut Detached, poll: bool| {
        if poll {
            owner.poll([1280, 720], 16. / 9.).unwrap();
        }
        owner
            .drain_controller_events()
            .filter(|event| matches!(event, ControllerEvent::InputUpdated))
            .count()
    };
    let reorder = InputOperation::Reorder {
        players: Vec::new(),
        game: true,
    };
    // No game attached: answered at once.
    owner.service_operation(reorder.clone()).unwrap();
    assert_eq!(updated(&mut owner, false), 1);
    let sink = Arc::new(Sink::default());
    owner
        .attach_sink(sink, InputConfiguration::default())
        .unwrap();
    updated(&mut owner, true);
    owner.service_operation(reorder.clone()).unwrap();
    assert_eq!(updated(&mut owner, false), 0);
    assert_eq!(updated(&mut owner, true), 1, "after the next update");
    // A screen that closed, Cancel included, stops waiting.
    owner.watch_joins(true);
    owner.service_operation(reorder).unwrap();
    owner.watch_joins(false);
    assert_eq!(updated(&mut owner, true), 0);
}

/// The capture states reported by the next update.
fn capture_states(owner: &mut Detached) -> Vec<CaptureState> {
    owner.poll([1280, 720], 16. / 9.).unwrap();
    owner
        .drain_controller_events()
        .filter_map(|event| match event {
            ControllerEvent::Capture { state, .. } => Some(state),
            _ => None,
        })
        .collect()
}
fn listening(ready: bool) -> Vec<CaptureState> {
    vec![CaptureState::Listening {
        ready,
        inputs: Vec::new(),
    }]
}

#[test]
fn pad_capture_ignores_held_controls_and_holds_navigation() {
    use sdl3::gamepad::{Axis, Button};
    let _serial = SDL_TEST.lock().unwrap_or_else(|error| error.into_inner());
    let mut owner = Detached::open();
    let device = owner
        .joystick
        .attach_virtual_joystick(
            VirtualJoystickDescription::new()
                .name("Capture fixture")
                .joystick_type(JoystickType::Gamepad)
                .with_buttons([Button::South, Button::East])
                .with_axes([Axis::RightX, Axis::RightY]),
        )
        .unwrap();
    let pad = owner.joystick.open(device.id()).unwrap();
    owner.poll([1280, 720], 16. / 9.).unwrap();
    let id = owner
        .controllers()
        .into_iter()
        .find(|info| info.name == "Capture fixture")
        .unwrap()
        .id;
    // The button that opened the capture is still held, and a stick is stuck.
    pad.set_virtual_button(0, true).unwrap();
    pad.set_virtual_axis(0, -32127).unwrap();
    owner.capture_bindings(Some(CaptureRequest {
        sequence: 1,
        device: CaptureDevice::Pad(id),
        kind: CaptureKind::Button,
    }));
    assert_eq!(
        capture_states(&mut owner),
        listening(true),
        "neither the opening button nor the stuck stick holds the capture"
    );
    pad.set_virtual_button(0, false).unwrap();
    assert!(
        capture_states(&mut owner).is_empty(),
        "the opening button does not bind"
    );
    pad.set_virtual_button(1, true).unwrap();
    assert!(matches!(
        capture_states(&mut owner)[..],
        [CaptureState::Ended(Ok(name))] if name != "Unbound"
    ));
    assert!(
        capture_states(&mut owner).is_empty(),
        "an ended capture reports once"
    );
    assert!(
        !owner
            .drain_navigation()
            .any(|event| matches!(event, NavigationEvent::Press(_))),
        "no navigation while capturing"
    );
    // Withdrawn with the button held: it navigates only after its release.
    owner.capture_bindings(None);
    owner.poll([1280, 720], 16. / 9.).unwrap();
    assert!(
        !owner
            .drain_navigation()
            .any(|event| matches!(event, NavigationEvent::Press(_)))
    );
    pad.set_virtual_button(1, false).unwrap();
    owner.poll([1280, 720], 16. / 9.).unwrap();
    pad.set_virtual_button(1, true).unwrap();
    owner.poll([1280, 720], 16. / 9.).unwrap();
    assert!(
        owner
            .drain_navigation()
            .any(|event| matches!(event, NavigationEvent::Press(_)))
    );
}

#[test]
fn the_keyboard_holds_and_cancels_a_pad_input_test() {
    use sdl3::gamepad::Button;
    let _serial = SDL_TEST.lock().unwrap_or_else(|error| error.into_inner());
    let mut owner = Detached::open();
    let device = owner
        .joystick
        .attach_virtual_joystick(
            VirtualJoystickDescription::new()
                .name("Keyboard cancel fixture")
                .joystick_type(JoystickType::Gamepad)
                .with_buttons([Button::South]),
        )
        .unwrap();
    let _pad = owner.joystick.open(device.id()).unwrap();
    owner.poll([1280, 720], 16. / 9.).unwrap();
    let id = owner
        .controllers()
        .into_iter()
        .find(|info| info.name == "Keyboard cancel fixture")
        .unwrap()
        .id;
    let key = |owner: &mut Detached, code, down| owner.on_frontend_input(&Input::Key(code, down));
    // The Enter that started the test is still held: the test waits for it.
    key(&mut owner, Scancode::RETURN, true);
    owner.capture_bindings(Some(CaptureRequest {
        sequence: 1,
        device: CaptureDevice::Pad(id),
        kind: CaptureKind::Test,
    }));
    assert_eq!(capture_states(&mut owner), listening(false));
    key(&mut owner, Scancode::RETURN, false);
    assert_eq!(capture_states(&mut owner), listening(true));
    key(&mut owner, Scancode::ESCAPE, true);
    key(&mut owner, Scancode::ESCAPE, false);
    assert_eq!(
        capture_states(&mut owner),
        [CaptureState::Ended(Err(CaptureError::Cancelled))]
    );
}

#[test]
fn keyboard_capture_binds_next_key_or_tap_and_escape_cancels() {
    let _serial = SDL_TEST.lock().unwrap_or_else(|error| error.into_inner());
    let mut owner = Detached::open();
    let key = |owner: &mut Detached, code, down| owner.on_frontend_input(&Input::Key(code, down));
    let request = |sequence| {
        Some(CaptureRequest {
            sequence,
            device: CaptureDevice::Keyboard,
            kind: CaptureKind::Key,
        })
    };
    key(&mut owner, Scancode::RETURN, true);
    owner.capture_bindings(request(1));
    assert_eq!(capture_states(&mut owner), listening(false));
    key(&mut owner, Scancode::RETURN, false);
    assert_eq!(capture_states(&mut owner), listening(true));
    key(&mut owner, Scancode::GRAVE, true);
    assert_eq!(
        capture_states(&mut owner),
        [CaptureState::Ended(Ok("Grave"))]
    );
    key(&mut owner, Scancode::GRAVE, false);
    // A tap shorter than an update is seen all the same; one before the
    // capture is not.
    key(&mut owner, Scancode::ESCAPE, true);
    key(&mut owner, Scancode::ESCAPE, false);
    owner.capture_bindings(request(2));
    capture_states(&mut owner);
    key(&mut owner, Scancode::Z, true);
    key(&mut owner, Scancode::Z, false);
    assert_eq!(capture_states(&mut owner), [CaptureState::Ended(Ok("Z"))]);
    owner.capture_bindings(request(3));
    capture_states(&mut owner);
    key(&mut owner, Scancode::ESCAPE, true);
    key(&mut owner, Scancode::ESCAPE, false);
    assert_eq!(
        capture_states(&mut owner),
        [CaptureState::Ended(Err(CaptureError::Cancelled))]
    );
}
