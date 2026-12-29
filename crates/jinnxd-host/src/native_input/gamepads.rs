use super::{
    InputError,
    hd_rumble::{HdPolicy, HdRumble},
    navigation::{DIRECTION_TILT, PadButton},
    profile::{InputProfile, LedConfig, TRIGGER_THRESHOLD},
    roster::KEYBOARD_ID,
    seats::identity,
    steam::{StandIn, SteamMotion, SteamRole, VirtualGamepad, steam_reported},
    withheld::WithheldControls,
};
use jinnxd_common::input::Vibration;
use sdl3::{
    GamepadSubsystem,
    gamepad::{Axis, Button, ButtonLabel, Gamepad},
    joystick::JoystickId,
    sensor::SensorType,
};
use std::time::{Duration, Instant};

const LEFT: &str = "Nintendo Switch Joy-Con (L)";
const RIGHT: &str = "Nintendo Switch Joy-Con (R)";
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ControllerInfo {
    /// The driver ID: it follows the connection order and is never saved.
    pub id: String,
    pub name: String,
    /// SDL gamepad vendor identity; Joy-Con handles use name-based detection.
    pub vendor_id: Option<u16>,
    /// The stable identity: its serial number, else its model (see
    /// `seats::identity`); empty for a controller that reports neither.
    pub identity: String,
    /// The identity of every controller of its model.
    pub model_identity: String,
}
impl ControllerInfo {
    /// The keyboard, as the controller screens list it.
    pub(super) fn keyboard_device() -> Self {
        Self {
            id: KEYBOARD_ID.into(),
            name: "Keyboard".into(),
            vendor_id: None,
            identity: identity::KEYBOARD.into(),
            model_identity: identity::KEYBOARD.into(),
        }
    }
    pub fn keyboard(&self) -> bool {
        self.id == KEYBOARD_ID
    }
}
/// What a controller's motion sensors read.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Sensors {
    /// The controller is not connected.
    Missing,
    /// It has no accelerometer and gyroscope.
    Unsupported,
    /// A Steam virtual gamepad whose physical pad is not identified yet, or
    /// whose Deck-style controller has sent no state report yet or went
    /// away.
    Waiting,
    Reading([f32; 3], [f32; 3]),
}
/// Tells this process's per-connection motion identities from another's.
fn session_identity() -> u64 {
    static SESSION: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *SESSION.get_or_init(|| {
        use std::hash::{BuildHasher, Hasher};
        let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
        hasher.write_u32(std::process::id());
        hasher.finish()
    })
}
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct PadState {
    pub buttons: u32,
    pub sticks: [[f32; 2]; 2],
}
impl PadState {
    pub fn active(&self) -> bool {
        self.buttons != 0 || self.sticks.iter().flatten().any(|v| v.abs() > 0.2)
    }
    pub fn new_input(&self, previous: &Self) -> bool {
        self.buttons & !previous.buttons != 0
            || self.sticks.iter().zip(previous.sticks).any(|(now, old)| {
                now.iter().any(|v| v.abs() > 0.2)
                    && (old.iter().all(|v| v.abs() <= 0.2)
                        || now.iter().zip(old).any(|(a, b)| (a - b).abs() > 0.1))
            })
    }
}
/// SDL's stick and trigger range, which its readings are divided by.
pub(super) const AXIS_RANGE: f32 = 32767.5;
/// A gamepad's controls as SDL reads them, by physical position, before a
/// profile applies.
#[derive(Clone, Copy)]
pub(super) struct Controls {
    /// The held buttons, each at its `Button` value's bit.
    pub buttons: u32,
    /// The left stick, the right stick, the left trigger and the right
    /// trigger, of full scale; a trigger's pull is the first axis.
    pub positions: [[f32; 2]; 4],
}
impl Controls {
    pub(super) fn read(gamepad: &Gamepad) -> Self {
        let buttons = (0..sdl3::sys::gamepad::SDL_GAMEPAD_BUTTON_COUNT.0)
            .filter(|&index| {
                Button::from_ll(sdl3::sys::gamepad::SDL_GamepadButton(index))
                    .is_some_and(|button| gamepad.button(button))
            })
            .fold(0, |buttons, index| buttons | 1 << index);
        let axis = |axis| f32::from(gamepad.axis(axis)) / AXIS_RANGE;
        Self {
            buttons,
            positions: [
                [axis(Axis::LeftX), axis(Axis::LeftY)],
                [axis(Axis::RightX), axis(Axis::RightY)],
                [axis(Axis::TriggerLeft), 0.],
                [axis(Axis::TriggerRight), 0.],
            ],
        }
    }
    fn pressed(&self, button: Button) -> bool {
        self.buttons & (1 << button as i32) != 0
    }
}
pub(super) struct NavigationSample {
    /// The controller, by its device; a Joy-Con pair by its left half.
    pub id: JoystickId,
    /// `PadButton` bits, with the left stick read as directions.
    pub buttons: u16,
}
struct Device {
    info: ControllerInfo,
    /// The identity and model as SDL reports them, before the driver ID
    /// fallbacks, for a Joy-Con pair's.
    reported: (String, String),
    instance: JoystickId,
    hd: Option<HdRumble>,
    hd_initialized: bool,
    sdl_rumbling: bool,
    gamepad: Gamepad,
    motion: bool,
    buttons: [Option<Button>; 28],
    /// Set for a Steam virtual gamepad.
    steam: Option<StandIn>,
    withheld: WithheldControls,
}
/// The pad whose sensors a controller reads: the physical pad or Deck-style
/// controller that supplies a Steam virtual gamepad's motion, else the
/// controller itself.
struct SensorSource<'a> {
    reader: SensorReader<'a>,
    name: &'a str,
    /// Its identity as SDL reports it (see `seats::identity::of`).
    identity: &'a str,
    instance: JoystickId,
}
/// Where a controller's sensor readings come from.
enum SensorReader<'a> {
    /// No accelerometer and gyroscope.
    NoSensors,
    Sdl(&'a Gamepad),
    /// What a Deck-style controller that supplies a Steam virtual
    /// gamepad's motion reads.
    Deck(Sensors),
}
/// The open gamepads, owned by the `InputDelivery`. The SDL driver opens and
/// closes them on the main thread for connection events. The input update
/// thread reads state and sensors, plays rumble, sets LEDs and closes the
/// physical pads that `SteamMotion` no longer needs.
pub(super) struct Gamepads {
    devices: Vec<Device>,
    pairs: Vec<(String, String)>,
    steam: SteamMotion,
    hd_policy: HdPolicy,
    rainbow: [u8; 3],
    rainbow_tick: Instant,
    rainbow_enabled: bool,
    rainbow_speed: f32,
}
// SAFETY: SDL documents gamepad open, close, state, sensor, rumble and LED
// calls as safe from any thread, and the sdl3 subsystem reference counts each
// `Gamepad` holds are atomic. The set is only reached through the delivery's
// mutex, so the hidapi handle in `HdRumble` is used by one thread at a time.
// The SDL driver keeps the last delivery reference, so the set, with its
// controllers' and motion pads' gamepads, closes on the main thread before SDL
// shuts down.
unsafe impl Send for Gamepads {}
impl Gamepads {
    pub(super) fn new() -> Self {
        Self {
            devices: Vec::new(),
            pairs: Vec::new(),
            steam: SteamMotion::new(),
            hd_policy: HdPolicy::default(),
            rainbow: [0, 0, 255],
            rainbow_tick: Instant::now(),
            rainbow_enabled: false,
            rainbow_speed: 1.0,
        }
    }
    pub fn enable_rainbow(&mut self) {
        self.rainbow_enabled = true;
        self.rainbow_tick = Instant::now();
    }
    pub fn set_rainbow_speed(&mut self, speed: f32) {
        self.rainbow_speed = speed;
    }
    /// Opens every gamepad already connected, as the gamepad driver does on
    /// creation.
    pub(super) fn connect_present(
        &mut self,
        subsystem: &GamepadSubsystem,
    ) -> Result<(), InputError> {
        for instance in subsystem.gamepads().map_err(InputError::sdl)? {
            self.open(subsystem, instance)?;
        }
        // Once all are known: which pairings are clear depends on every one.
        self.pair_motion_pads(subsystem);
        Ok(())
    }
    /// Closes a disconnected gamepad and unpairs its Joy-Con partner. Returns
    /// whether the gamepad was a controller.
    pub(super) fn disconnect(
        &mut self,
        subsystem: &GamepadSubsystem,
        instance: JoystickId,
    ) -> bool {
        let closed = self.close(instance);
        self.pair_motion_pads(subsystem);
        closed
    }
    /// `disconnect` without pairing motion pads.
    fn close(&mut self, instance: JoystickId) -> bool {
        let count = self.devices.len();
        self.devices.retain(|device| device.instance != instance);
        self.steam.remove(instance);
        self.pairs.retain(|(left, right)| {
            self.devices.iter().any(|d| d.info.id == *left)
                && self.devices.iter().any(|d| d.info.id == *right)
        });
        self.devices.len() != count
    }
    /// Opens a newly connected gamepad. Returns whether it was opened as a
    /// controller; joysticks that are not gamepads, repeated connections and
    /// physical pads Steam stands in for are not.
    pub(super) fn connect(
        &mut self,
        subsystem: &GamepadSubsystem,
        instance: JoystickId,
    ) -> Result<bool, InputError> {
        let opened = self.open(subsystem, instance);
        self.pair_motion_pads(subsystem);
        opened
    }
    /// `connect` without pairing motion pads.
    fn open(
        &mut self,
        subsystem: &GamepadSubsystem,
        instance: JoystickId,
    ) -> Result<bool, InputError> {
        if !subsystem.is_gamepad(instance)
            || self.devices.iter().any(|d| d.instance == instance)
            || self.steam.contains(instance)
        {
            return Ok(false);
        }
        let guid = subsystem.guid_for_id(instance);
        if guid.is_zero() {
            return Ok(false);
        }
        let stands_for = match self.steam.role(subsystem, instance) {
            SteamRole::PhysicalPad(pad) => {
                self.steam.add(instance, pad)?;
                return Ok(false);
            }
            SteamRole::VirtualGamepad(pad) => Some(pad),
            SteamRole::None => None,
        };
        let gamepad = subsystem.open(instance).map_err(InputError::sdl)?;
        let name = gamepad.name().unwrap_or_default();
        let (vendor, product) = (
            gamepad.vendor_id().unwrap_or(0),
            gamepad.product_id().unwrap_or(0),
        );
        let guid = stable_guid(guid.raw().data);
        let mut index = 0;
        let id = loop {
            let candidate = format!("{index}-{guid}");
            if self.devices.iter().all(|d| d.info.id != candidate) {
                break candidate;
            }
            index += 1;
        };
        let motion = enable_motion(&gamepad);
        let buttons = button_map(&gamepad, &name);
        let reported = (
            identity::of(vendor, product, gamepad.serial_number().as_deref()),
            if identity::has_model(vendor, product) {
                identity::model(vendor, product)
            } else {
                String::new()
            },
        );
        let (identity, model_identity) =
            identity::complete(&id, reported.0.clone(), reported.1.clone());
        let vendor_id = if name == LEFT || name == RIGHT {
            None
        } else {
            Some(gamepad.vendor_id().unwrap_or(0))
        };
        let opposite = if name == LEFT {
            Some(RIGHT)
        } else if name == RIGHT {
            Some(LEFT)
        } else {
            None
        };
        if let Some(other) = opposite.and_then(|other| {
            self.devices
                .iter()
                .find(|d| {
                    d.info.name == other
                        && self
                            .pairs
                            .iter()
                            .all(|(l, r)| d.info.id != *l && d.info.id != *r)
                })
                .map(|d| d.info.id.clone())
        }) {
            self.pairs.try_reserve(1)?;
            self.pairs.push(if name == LEFT {
                (id.clone(), other)
            } else {
                (other, id.clone())
            });
        }
        self.devices.try_reserve(1)?;
        self.devices.push(Device {
            info: ControllerInfo {
                id,
                name,
                vendor_id,
                identity,
                model_identity,
            },
            reported,
            instance,
            hd: None,
            hd_initialized: false,
            sdl_rumbling: false,
            motion,
            buttons,
            steam: stands_for.map(|pad| StandIn::new(steam_handle(&gamepad), pad)),
            gamepad,
            withheld: WithheldControls::connected(),
        });
        Ok(true)
    }
    /// Reopens the controller `instance` when Steam's information about it
    /// changed. A Steam virtual gamepad can stay connected while the
    /// physical pad it stands for changes or goes away; SDL then reports a
    /// new Steam handle, vendor, product and name for it. Reopening gives the
    /// controller its new identity and pairs its motion as a connection does.
    /// Returns whether the controllers changed.
    pub(super) fn reopen_if_steam_changed(
        &mut self,
        subsystem: &GamepadSubsystem,
        instance: JoystickId,
    ) -> Result<bool, InputError> {
        let Some(device) = self.devices.iter().find(|d| d.instance == instance) else {
            return Ok(false);
        };
        let opened_as = device
            .steam
            .as_ref()
            .map(|stand_in| (stand_in.vendor_product, stand_in.handle));
        let now =
            steam_reported(subsystem, instance).map(|pad| (pad, steam_handle(&device.gamepad)));
        if now == opened_as {
            return Ok(false);
        }
        self.close(instance);
        self.connect(subsystem, instance)?;
        Ok(true)
    }
    /// Pairs Steam's virtual gamepads with the physical pads that supply their
    /// motion.
    fn pair_motion_pads(&mut self, subsystem: &GamepadSubsystem) {
        self.steam
            .pair(subsystem, virtual_gamepads(&mut self.devices));
    }
    /// Reads the reports of the Deck-style controllers that supply motion,
    /// then, while several pads could be a virtual gamepad's, tells them apart:
    /// reads the candidates' inputs and pairs those their input identifies.
    pub(super) fn update_steam_motion(&mut self) {
        let now = Instant::now();
        for device in &mut self.devices {
            if let Some(stand_in) = &mut device.steam {
                stand_in.read_deck_reports(now);
            }
        }
        if !self.steam.identifying() {
            return;
        }
        if let Some((physical_pad, instance)) = self.steam.close_episodes(now) {
            self.steam
                .identified(physical_pad, instance, virtual_gamepads(&mut self.devices));
        }
        self.steam.poll_physical_pads(now);
        for virtual_gamepad in virtual_gamepads(&mut self.devices) {
            self.steam.poll_virtual_gamepad(now, virtual_gamepad);
        }
    }
    fn sensor_source<'a>(&'a self, device: &'a Device) -> SensorSource<'a> {
        let stand_in = device.steam.as_ref();
        if let Some(pad) = stand_in.and_then(|stand_in| self.steam.motion_pad(stand_in)) {
            return SensorSource {
                reader: SensorReader::Sdl(&pad.gamepad),
                name: &pad.name,
                identity: &pad.identity,
                instance: pad.instance,
            };
        }
        let reader = match stand_in.and_then(StandIn::deck_sensors) {
            Some(sensors) => SensorReader::Deck(sensors),
            None if device.motion => SensorReader::Sdl(&device.gamepad),
            None => SensorReader::NoSensors,
        };
        SensorSource {
            reader,
            name: &device.info.name,
            identity: &device.reported.0,
            instance: device.instance,
        }
    }
    pub(super) fn advance_rainbow(&mut self) {
        if self.rainbow_enabled {
            let ticks = (self.rainbow_tick.elapsed().as_millis() / 20) as u64;
            for _ in 0..ticks {
                self.rainbow = next_color(self.rainbow, self.rainbow_speed);
            }
            self.rainbow_tick += Duration::from_millis(ticks * 20);
        }
    }
    /// Withholds every control held at the next `update_withheld`.
    pub(super) fn withhold_held(&mut self) {
        for device in &mut self.devices {
            device.withheld.begin();
        }
    }
    /// Begins the withholding asked for and lets controls that were let go act
    /// again. The frontend's delivery calls it once per update, before any
    /// reading; without it nothing is withheld.
    pub(super) fn update_withheld(&mut self) {
        for device in &mut self.devices {
            if device.withheld.needs_update() {
                device.withheld.update(&Controls::read(&device.gamepad));
            }
        }
    }
    /// Refills `samples`, so each tick reuses its allocation, with one sample
    /// per controller: a Joy-Con pair as one, so the pause chord can span it.
    pub fn navigation_samples(&self, samples: &mut Vec<NavigationSample>) {
        samples.clear();
        samples.extend(self.devices.iter().filter_map(|device| {
            let id = &device.info.id;
            let mut buttons = device.navigation_buttons();
            if let Some((left, right)) = self.pairs.iter().find(|(l, r)| l == id || r == id) {
                if id != left {
                    return None;
                }
                let right = self.devices.iter().find(|d| d.info.id == *right)?;
                // The left half's Start position is its Minus button.
                if buttons & PadButton::Plus.bit() != 0 {
                    buttons = buttons & !PadButton::Plus.bit() | PadButton::Minus.bit();
                }
                buttons |= right.navigation_buttons();
            }
            Some(NavigationSample {
                id: device.instance,
                buttons,
            })
        }));
    }
    /// Refills `chords` with each listed controller's L + R chord, keyed by
    /// its first device's instance: a Joy-Con pair reads L on its left half
    /// and R on its right half, any other controller its shoulder buttons (SL
    /// and SR on a lone Joy-Con).
    pub(super) fn join_chords(&self, chords: &mut Vec<(JoystickId, bool)>) {
        chords.clear();
        let device = |id: &str| self.devices.iter().find(|d| d.info.id == id);
        for (left, right) in &self.pairs {
            if let (Some(left), Some(right)) = (device(left), device(right)) {
                let held = left.gamepad.button(Button::LeftPaddle1)
                    && right.gamepad.button(Button::RightPaddle1);
                chords.push((left.instance, held));
            }
        }
        let linked = |id: &str| self.pairs.iter().any(|(l, r)| id == l || id == r);
        chords.extend(
            self.devices
                .iter()
                .filter(|d| !linked(&d.info.id))
                .map(|d| {
                    let pad = &d.gamepad;
                    let held =
                        pad.button(Button::LeftShoulder) && pad.button(Button::RightShoulder);
                    (d.instance, held)
                }),
        );
    }
    /// The listed controller whose chord `join_chords` keys by `instance`.
    pub(super) fn chord_controller(&self, instance: JoystickId) -> Option<String> {
        let device = self.devices.iter().find(|d| d.instance == instance)?;
        Some(
            match self.pairs.iter().find(|(left, _)| *left == device.info.id) {
                Some((left, right)) => format!("{left}_{right}"),
                None => device.info.id.clone(),
            },
        )
    }
    pub fn infos(&self) -> Vec<ControllerInfo> {
        let linked = |id: &str| self.pairs.iter().any(|(l, r)| id == l || id == r);
        let mut result: Vec<_> = self
            .devices
            .iter()
            .filter(|d| d.info.name != LEFT && d.info.name != RIGHT)
            .map(|d| d.info.clone())
            .collect();
        result.extend(self.pairs.iter().map(|(l, r)| self.pair_info(l, r)));
        result.extend(
            self.devices
                .iter()
                .filter(|d| (d.info.name == LEFT || d.info.name == RIGHT) && !linked(&d.info.id))
                .map(|d| d.info.clone()),
        );
        result.extend(
            self.devices
                .iter()
                .filter(|d| linked(&d.info.id))
                .map(|d| d.info.clone()),
        );
        result
    }
    fn pair_info(&self, left: &str, right: &str) -> ControllerInfo {
        let reported = |id: &str| {
            self.devices
                .iter()
                .find(|d| d.info.id == id)
                .map(|d| d.reported.clone())
                .unwrap_or_default()
        };
        let (left_reported, right_reported) = (reported(left), reported(right));
        let id = format!("{left}_{right}");
        let (identity, model_identity) = identity::complete(
            &id,
            identity::pair(&left_reported.0, &right_reported.0),
            identity::pair(&left_reported.1, &right_reported.1),
        );
        ControllerInfo {
            id,
            name: "Nintendo Switch Dual Joy-Con (L/R)".into(),
            vendor_id: None,
            identity,
            model_identity,
        }
    }
    /// The controllers a player can play with, in connection order: a Joy-Con
    /// pair as one, its halves not on their own.
    pub(super) fn controllers(&self) -> Vec<ControllerInfo> {
        let mut result = Vec::new();
        for device in &self.devices {
            if let Some((left, right)) = self
                .pairs
                .iter()
                .find(|(left, right)| *left == device.info.id || *right == device.info.id)
            {
                let pair = self.pair_info(left, right);
                if result
                    .iter()
                    .all(|listed: &ControllerInfo| listed.id != pair.id)
                {
                    result.push(pair);
                }
            } else {
                result.push(device.info.clone());
            }
        }
        result
    }
    pub fn initialize_selected(&mut self, id: &str) {
        for part in id.split('_') {
            if let Some(device) = self.devices.iter_mut().find(|d| d.info.id == part)
                && !device.hd_initialized
            {
                device.hd = HdRumble::open(&device.gamepad, &mut self.hd_policy);
                device.hd_initialized = true;
            }
        }
    }
    /// Every control of `id` read through `profile`, withheld or not.
    pub fn raw(&self, id: &str, profile: &InputProfile) -> Option<PadState> {
        self.state(id, |device| {
            device.state(profile, Controls::read(&device.gamepad))
        })
    }
    /// The controls of `id` as a game gets them, read through `profile`: the
    /// withheld ones are at rest.
    pub(super) fn guest_state(&self, id: &str, profile: &InputProfile) -> Option<PadState> {
        self.state(id, |device| {
            let controls = Controls::read(&device.gamepad);
            device.state(profile, device.withheld.hide(controls))
        })
    }
    /// The state of `id`, a Joy-Con pair's joined from its halves.
    fn state(&self, id: &str, read: impl Fn(&Device) -> PadState) -> Option<PadState> {
        let device = |id: &str| self.devices.iter().find(|d| d.info.id == id);
        if let Some((left, right)) = id.split_once('_') {
            let left = read(device(left)?);
            let right = read(device(right)?);
            Some(PadState {
                buttons: left.buttons | right.buttons,
                sticks: [left.sticks[0], right.sticks[1]],
            })
        } else {
            device(id).map(read)
        }
    }
    pub fn instances(&self, id: &str) -> Vec<JoystickId> {
        id.split('_')
            .filter_map(|part| {
                self.devices
                    .iter()
                    .find(|d| d.info.id == part)
                    .map(|d| d.instance)
            })
            .collect()
    }
    /// The accelerometer (g) and gyroscope (°/s) of `id`, the right side's
    /// for a Joy-Con pair when `right`.
    pub(super) fn sensors(&self, id: &str, right: bool) -> Sensors {
        let part = if let Some((l, r)) = id.split_once('_') {
            if right { r } else { l }
        } else {
            id
        };
        let Some(device) = self.devices.iter().find(|d| d.info.id == part) else {
            return Sensors::Missing;
        };
        let source = self.sensor_source(device);
        let gamepad = match source.reader {
            SensorReader::Sdl(gamepad) => gamepad,
            SensorReader::Deck(sensors) => return sensors,
            SensorReader::NoSensors => {
                return match &device.steam {
                    Some(stand_in) if self.steam.awaits_identification(stand_in) => {
                        Sensors::Waiting
                    }
                    _ => Sensors::Unsupported,
                };
            }
        };
        let name = source.name;
        let mut accel = [0.; 3];
        let mut gyro = [0.; 3];
        let read = gamepad
            .sensor_get_data(SensorType::Accelerometer, &mut accel)
            .and_then(|()| gamepad.sensor_get_data(SensorType::Gyroscope, &mut gyro));
        if read.is_err() {
            // Report zeros: the motion status treats them as no report yet.
            return Sensors::Reading([0.; 3], [0.; 3]);
        }
        Sensors::Reading(
            sensor_vector(name, accel).map(|v| v / 9.80665),
            sensor_vector(name, gyro).map(|v| v * (180. / std::f32::consts::PI)),
        )
    }
    /// The identity a motion calibration is saved under: the serial identity
    /// of the controller whose sensors it reads, when that reports a serial
    /// number, else one for this connection only; both sides for a Joy-Con
    /// pair.
    pub(super) fn motion_identity(&self, id: &str) -> Option<String> {
        let one = |part: &str| {
            let device = self.devices.iter().find(|d| d.info.id == part)?;
            let source = self.sensor_source(device);
            Some(if identity::is_serial(source.identity) {
                source.identity.to_owned()
            } else {
                format!("connection:{}:{}", session_identity(), source.instance)
            })
        };
        match id.split_once('_') {
            Some((left, right)) => Some(identity::pair(&one(left)?, &one(right)?)),
            None => one(id),
        }
    }
    /// Whether `expected` is the motion identity of `id`, without building
    /// it: the guest's motion checks it on every update.
    pub(super) fn motion_identity_is(&self, id: &str, expected: &str) -> bool {
        let one = |part: &str, expected: &str| {
            let Some(device) = self.devices.iter().find(|d| d.info.id == part) else {
                return false;
            };
            let source = self.sensor_source(device);
            if identity::is_serial(source.identity) {
                return source.identity == expected;
            }
            expected
                .strip_prefix("connection:")
                .and_then(|rest| rest.split_once(':'))
                .is_some_and(|(session, instance)| {
                    session.parse() == Ok(session_identity())
                        && instance.parse() == Ok(source.instance.raw())
                })
        };
        match (id.split_once('_'), identity::split_pair(expected)) {
            (Some((left, right)), Some((left_expected, right_expected))) => {
                one(left, left_expected) && one(right, right_expected)
            }
            (None, None) => one(id, expected),
            _ => false,
        }
    }
    pub fn set_led(&mut self, id: &str, config: &LedConfig) {
        if !config.enable_led || id.contains('_') {
            return;
        }
        let color = if config.turn_off_led {
            [0; 3]
        } else if config.use_rainbow {
            self.rainbow
        } else {
            [
                (config.led_color >> 16) as u8,
                (config.led_color >> 8) as u8,
                config.led_color as u8,
            ]
        };
        if let Some(device) = self.devices.iter_mut().find(|d| d.info.id == id)
            // SAFETY: the device's gamepad stays open while the device is in
            // the set; the query only reads the handle.
            && unsafe { device.gamepad.has_led() }
        {
            let _ = device.gamepad.set_led(color[0], color[1], color[2]);
        }
    }
    /// Stop only outputs this owner activated; unrelated controllers are untouched.
    pub fn stop_rumble(&mut self) {
        for device in &mut self.devices {
            device.stop_rumble();
        }
    }
    /// Plays `pair` on the controller `id` until the next call or stop. Called
    /// on each update: SDL and `HdRumble` write to the controller only when the
    /// value differs from the one it plays.
    pub fn rumble(&mut self, id: &str, mut pair: [Vibration; 2], profile: &InputProfile) {
        let Some(config) = profile.rumble.as_ref().filter(|c| c.enable_rumble) else {
            return;
        };
        let low = ((pair[1].amplitude_low as f64 * 0.85 + pair[1].amplitude_high as f64 * 0.15)
            * f64::from(config.strong_rumble))
        .min(1.) as f32;
        let high = ((pair[0].amplitude_low as f64 * 0.15 + pair[0].amplitude_high as f64 * 0.85)
            * f64::from(config.weak_rumble))
        .min(1.) as f32;
        for value in &mut pair {
            value.amplitude_low *= config.weak_rumble;
            value.amplitude_high *= config.strong_rumble;
        }
        if let Some((left, right)) = id.split_once('_') {
            for (part, amount) in [(left, high), (right, low)] {
                if let Some(device) = self.devices.iter_mut().find(|d| d.info.id == part) {
                    device.rumble_sdl((amount * 65535.) as u16, (amount * 65535.) as u16);
                }
            }
        } else if let Some(device) = self.devices.iter_mut().find(|d| d.info.id == id) {
            let hd = config.hd && device.hd.is_some() && self.hd_policy.takes_rumble();
            // The two paths scale the motors differently, so one can be at rest
            // while the other is not.
            let at_rest = if hd {
                pair.iter()
                    .all(|side| side.amplitude_low == 0. && side.amplitude_high == 0.)
            } else {
                low == 0. && high == 0.
            };
            if at_rest {
                device.stop_rumble();
                return;
            }
            if hd
                && device
                    .hd
                    .as_mut()
                    .is_some_and(|hd| hd.rumble(pair, &self.hd_policy))
            {
                return;
            }
            // SAFETY: the device's gamepad stays open while the device is in
            // the set; the query only reads the handle.
            if unsafe { device.gamepad.has_rumble() } {
                device.rumble_sdl((low * 65535.) as u16, (high * 65535.) as u16);
            }
        }
    }
}
impl Device {
    fn rumble_sdl(&mut self, low: u16, high: u16) {
        if self.gamepad.set_rumble(low, high, u32::MAX).is_ok() {
            self.sdl_rumbling = low != 0 || high != 0;
        }
    }
    fn stop_rumble(&mut self) {
        if self.sdl_rumbling && self.gamepad.set_rumble(0, 0, 0).is_ok() {
            self.sdl_rumbling = false;
        }
        if let Some(hd) = &mut self.hd {
            hd.stop();
        }
    }
    /// `PadButton` bits of the controls that are not withheld. UI controls use
    /// SDL's physical positions, before guest label/profile remapping.
    fn navigation_buttons(&self) -> u16 {
        let controls = self.withheld.hide(Controls::read(&self.gamepad));
        let [x, y] = controls.positions[0];
        let [left_trigger, right_trigger] = self.triggers_pressed(&controls, TRIGGER_THRESHOLD);
        let mut buttons = 0;
        for (held, ui) in [
            (controls.pressed(Button::DPadUp), PadButton::Up),
            (controls.pressed(Button::DPadDown), PadButton::Down),
            (controls.pressed(Button::DPadLeft), PadButton::Left),
            (controls.pressed(Button::DPadRight), PadButton::Right),
            (controls.pressed(Button::South), PadButton::South),
            (controls.pressed(Button::East), PadButton::East),
            (controls.pressed(Button::West), PadButton::West),
            (controls.pressed(Button::North), PadButton::North),
            (
                controls.pressed(Button::LeftShoulder),
                PadButton::LeftShoulder,
            ),
            (
                controls.pressed(Button::RightShoulder),
                PadButton::RightShoulder,
            ),
            (controls.pressed(Button::Start), PadButton::Plus),
            (controls.pressed(Button::Back), PadButton::Minus),
            (left_trigger, PadButton::LeftTrigger),
            (right_trigger, PadButton::RightTrigger),
            (y < -DIRECTION_TILT, PadButton::Up),
            (y > DIRECTION_TILT, PadButton::Down),
            (x < -DIRECTION_TILT, PadButton::Left),
            (x > DIRECTION_TILT, PadButton::Right),
        ] {
            if held {
                buttons |= ui.bit();
            }
        }
        buttons
    }
    /// Whether ZL and ZR are pressed in `controls`: a trigger moved beyond
    /// `threshold`, or the paddle SDL reads a Joy-Con's ZL or ZR as.
    fn triggers_pressed(&self, controls: &Controls, threshold: f32) -> [bool; 2] {
        let [_, _, [left, _], [right, _]] = controls.positions;
        match self.info.name.as_str() {
            LEFT => [controls.pressed(Button::LeftPaddle2), false],
            RIGHT => [false, controls.pressed(Button::RightPaddle2)],
            _ => [left > threshold, right > threshold],
        }
    }
    /// `controls` of this device read through `profile`.
    fn state(&self, profile: &InputProfile, controls: Controls) -> PadState {
        let [left_stick, right_stick, ..] = controls.positions;
        let mut buttons = 0;
        for (index, button) in self.buttons.iter().enumerate() {
            if button.is_some_and(|button| controls.pressed(button)) {
                buttons |= 1 << index;
            }
        }
        let [left_trigger, right_trigger] = self.triggers_pressed(&controls, profile.trigger);
        if left_trigger {
            buttons |= 1 << 9;
        }
        if right_trigger {
            buttons |= 1 << 10;
        }
        let mut sticks = [[0.; 2]; 2];
        for (side, stick) in sticks.iter_mut().enumerate() {
            if self.info.name == LEFT && side == 1 || self.info.name == RIGHT && side == 0 {
                continue;
            }
            let [x, y] = if side == 0 || self.info.name == RIGHT {
                left_stick
            } else {
                right_stick
            };
            *stick = [x, -y];
            let config = if side == 0 && profile.sticks[1].source == 1 {
                &profile.sticks[1]
            } else if side == 1 && profile.sticks[0].source == 2 {
                &profile.sticks[0]
            } else {
                &profile.sticks[side]
            };
            for (axis, invert) in stick.iter_mut().zip(config.invert) {
                if invert {
                    *axis = -*axis;
                }
            }
            if config.rotate {
                *stick = [stick[1], -stick[0]];
            }
            if self.info.name == LEFT {
                *stick = [stick[1], -stick[0]];
            } else if self.info.name == RIGHT {
                *stick = [-stick[1], stick[0]];
            }
        }
        PadState { buttons, sticks }
    }
}
impl Drop for Device {
    fn drop(&mut self) {
        self.stop_rumble();
    }
}
/// The Steam virtual gamepads among `devices`.
fn virtual_gamepads(devices: &mut [Device]) -> impl Iterator<Item = VirtualGamepad<'_>> {
    devices.iter_mut().filter_map(|device| {
        let Device {
            steam,
            gamepad,
            instance,
            info,
            ..
        } = device;
        Some(VirtualGamepad {
            stand_in: steam.as_mut()?,
            gamepad,
            instance: *instance,
            name: &info.name,
        })
    })
}
/// Steam's handle of a Steam virtual gamepad; 0 for any other gamepad.
fn steam_handle(gamepad: &Gamepad) -> u64 {
    // SAFETY: the caller owns the open `gamepad`, so the handle passed to SDL
    // is live; the query only reads it.
    unsafe { sdl3_sys::gamepad::SDL_GetGamepadSteamHandle(gamepad.raw()) }
}
/// Turns on a gamepad's accelerometer and gyroscope. Returns whether it has
/// both.
pub(super) fn enable_motion(gamepad: &Gamepad) -> bool {
    // SAFETY: the caller owns the open `gamepad`, so the handle the sensor
    // queries pass to SDL is live; the queries only read it.
    let motion = unsafe {
        gamepad.has_sensor(SensorType::Accelerometer) && gamepad.has_sensor(SensorType::Gyroscope)
    };
    if motion {
        for (sensor, sdl_name) in [
            (SensorType::Accelerometer, "SDL_SENSOR_ACCEL"),
            (SensorType::Gyroscope, "SDL_SENSOR_GYRO"),
        ] {
            if gamepad.sensor_set_enabled(sensor, true).is_err() {
                log::error!(target: "Hid", "Could not enable data reporting for SensorType {sdl_name}.");
            }
        }
    }
    motion
}
fn stable_guid(bytes: [u8; 16]) -> String {
    format!(
        "0000{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        bytes[1],
        bytes[0],
        bytes[5],
        bytes[4],
        bytes[6],
        bytes[7],
        bytes[8],
        bytes[9],
        bytes[10],
        bytes[11],
        bytes[12],
        bytes[13],
        bytes[14],
        bytes[15]
    )
}
fn button_map(gamepad: &Gamepad, name: &str) -> [Option<Button>; 28] {
    use Button::*;
    let mut map = [
        None,
        Some(East),
        Some(South),
        Some(North),
        Some(West),
        Some(LeftStick),
        Some(RightStick),
        Some(LeftShoulder),
        Some(RightShoulder),
        None,
        None,
        Some(DPadUp),
        Some(DPadDown),
        Some(DPadLeft),
        Some(DPadRight),
        Some(Back),
        Some(Start),
        Some(Guide),
        Some(Misc1),
        Some(RightPaddle1),
        Some(LeftPaddle1),
        Some(RightPaddle2),
        Some(LeftPaddle2),
        Some(Touchpad),
        None,
        None,
        None,
        None,
    ];
    if name == LEFT || name == RIGHT {
        map.fill(None);
        let entries: &[(usize, Button)] = if name == LEFT {
            &[
                (5, LeftStick),
                (11, West),
                (12, East),
                (13, South),
                (14, North),
                (15, Start),
                (7, LeftPaddle1),
                (25, RightShoulder),
                (24, LeftShoulder),
            ]
        } else {
            &[
                (6, LeftStick),
                (1, South),
                (2, West),
                (3, East),
                (4, North),
                (16, Start),
                (8, RightPaddle1),
                (27, RightShoulder),
                (26, LeftShoulder),
            ]
        };
        for &(id, button) in entries {
            map[id] = Some(button);
        }
    } else {
        for button in [East, South, North, West] {
            let id = match gamepad.button_label_for_gamepad_type(button) {
                ButtonLabel::A | ButtonLabel::Cross => 1,
                ButtonLabel::B | ButtonLabel::Circle => 2,
                ButtonLabel::X | ButtonLabel::Square => 3,
                ButtonLabel::Y | ButtonLabel::Triangle => 4,
                _ => continue,
            };
            map[id] = Some(button);
        }
    }
    map
}
fn next_color(color: [u8; 3], speed: f32) -> [u8; 3] {
    let [r, g, b] = color.map(|v| f32::from(v) / 255.);
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let delta = max - min;
    let hue = if delta == 0. {
        0.
    } else if max == r {
        ((g - b) / delta).rem_euclid(6.)
    } else if max == g {
        (b - r) / delta + 2.
    } else {
        (r - g) / delta + 4.
    };
    let hue = (hue / 6. + speed / 360.).rem_euclid(1.) * 6.;
    let f = hue - hue.floor();
    let values = match hue as u8 {
        0 => [1., f, 0.],
        1 => [1. - f, 1., 0.],
        2 => [0., 1., f],
        3 => [0., 1. - f, 1.],
        4 => [f, 0., 1.],
        _ => [1., 0., 1. - f],
    };
    values.map(|v| (v * 255. + 0.5) as u8)
}
#[test]
fn led_speed_changes_cycle_and_zero_speed_preserves_color() {
    assert_eq!(next_color([0, 0, 255], 0.0), [0, 0, 255]);
    assert_ne!(next_color([0, 0, 255], 1.0), next_color([0, 0, 255], 2.0));
}

// Joy-Con sensors are mounted along different axes on the two halves.
pub(super) fn sensor_vector(name: &str, [x, y, z]: [f32; 3]) -> [f32; 3] {
    match name {
        LEFT => [-z, y, x],
        RIGHT => [z, y, -x],
        _ => [x, y, z],
    }
}
