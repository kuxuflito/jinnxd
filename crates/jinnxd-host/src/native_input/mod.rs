//! Native sampled input retained by the existing window session.
mod activity_match;
mod binding_capture;
pub use binding_capture::{CaptureDevice, CaptureError, CaptureKind, CaptureRequest, CaptureState};
mod cemuhook;
mod deck_motion;
mod gamepads;
mod hd_rumble;
mod keyboard;
mod mapping_database;
mod motion;
mod motion_monitor;
pub use motion_monitor::{MotionDevice, MotionReading, MotionRequest, MotionStatus, SensorReading};
mod navigation;
pub use navigation::{NavigationEvent, PadButton};
#[cfg(feature = "rmlui")]
pub use navigation::{PAUSE_CHORD_HINT, PAUSE_CHORD_HOLD};
mod profile;
mod roster;
#[cfg(all(test, feature = "rmlui"))]
pub(crate) use roster::KEYBOARD_ID;
pub use roster::{ConnectedController, ControllerEvent};
mod seats;
pub use seats::{
    ControllerList, ControllerRow, ControllerSave, ControllerSettings, Playing, SetupChange,
    SetupEdit,
};
mod sdl_driver;
mod service;
mod steam;
pub use service::{InputOperation, InputOperationResult};
pub use steam::lift_steam_ignore_list;
#[cfg(test)]
mod tests;
mod window;
mod withheld;
pub use gamepads::ControllerInfo;
use gamepads::{Gamepads, PadState};
use jinnxd_common::input::*;
use profile::Binding;
pub use profile::{AssignedDevice, InputProfile, PlayerAssignment, PrimaryInputSelection};
pub use sdl_driver::SdlDriver;
pub(crate) use sdl_driver::{JoystickEvent, read_controllers};
pub(crate) use window::{ShortcutKeys, WindowInput};
/// Headless device discovery uses the same SDL identity and handle owner as the
/// live input path. Temporary native handles close when enumeration returns.
pub fn list_input_devices(
    mapping_database: Option<&std::path::Path>,
) -> Result<Vec<ControllerInfo>, InputError> {
    let sdl = sdl_driver::Sdl::start(mapping_database)?;
    let mut gamepads = Gamepads::new();
    gamepads.connect_present(&sdl.gamepad)?;
    let mut devices = vec![ControllerInfo {
        name: "All keyboards".into(),
        ..ControllerInfo::keyboard_device()
    }];
    devices.extend(gamepads.infos());
    Ok(devices)
}
use crate::input::Scancode;
use std::{
    collections::HashSet,
    path::PathBuf,
    sync::{Arc, Mutex},
    time::Instant,
};

#[derive(Debug)]
pub enum InputError {
    Invalid(&'static str),
    UnsupportedBackend(&'static str),
    Sdl(String),
    Io(std::io::Error),
    Json(serde_json::Error),
    Allocation(std::collections::TryReserveError),
    Sink(Box<dyn std::error::Error + Send + Sync>),
}
impl InputError {
    fn sdl(e: impl std::fmt::Display) -> Self {
        Self::Sdl(e.to_string())
    }
}
impl std::fmt::Display for InputError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(e) => f.write_str(e),
            Self::UnsupportedBackend(context) => write!(f, "unknown {context} backend"),
            Self::Sdl(e) => f.write_str(e),
            Self::Io(e) => e.fmt(f),
            Self::Json(e) => e.fmt(f),
            Self::Allocation(e) => e.fmt(f),
            Self::Sink(e) => e.fmt(f),
        }
    }
}
impl std::error::Error for InputError {}
impl From<std::io::Error> for InputError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}
impl From<serde_json::Error> for InputError {
    fn from(e: serde_json::Error) -> Self {
        Self::Json(e)
    }
}
impl From<std::collections::TryReserveError> for InputError {
    fn from(e: std::collections::TryReserveError) -> Self {
        Self::Allocation(e)
    }
}

#[derive(Clone, Debug)]
pub struct InputConfiguration {
    pub profiles: Vec<InputProfile>,
    /// Resolve startup device/profile choices; None keeps already loaded profiles.
    pub primary_selections: Option<Vec<PrimaryInputSelection>>,
    pub assignments: Vec<PlayerAssignment>,
    pub profiles_directory: PathBuf,
    pub mapping_database: Option<PathBuf>,
    pub enable_keyboard: bool,
    pub enable_mouse: bool,
    pub disable_when_unfocused: bool,
    pub allow_duplicate_devices: bool,
    pub rainbow_speed: f32,
    /// The frontend's saved setups and player order. The frontend seats
    /// controllers by them; the command line does once setups are saved and
    /// no `primary_selections` are given, and plays `profiles` otherwise.
    pub controllers: ControllerSettings,
    /// Docked mode; off makes the frontend's Player 1 the handheld place for
    /// a game that accepts Handheld.
    pub docked: bool,
}
impl Default for InputConfiguration {
    fn default() -> Self {
        Self {
            profiles: vec![InputProfile::default_keyboard(0, ControllerStyle::JoyPair)],
            primary_selections: None,
            assignments: Vec::new(),
            profiles_directory: PathBuf::new(),
            mapping_database: None,
            enable_keyboard: false,
            enable_mouse: false,
            disable_when_unfocused: true,
            allow_duplicate_devices: false,
            rainbow_speed: 1.0,
            controllers: ControllerSettings::default(),
            docked: true,
        }
    }
}
impl InputConfiguration {
    /// The command line seats the frontend's saved setups rather than playing
    /// the per-player profiles.
    fn command_line_seats(&self) -> bool {
        matches!(self.controllers, ControllerSettings::Saved { .. })
            && self.primary_selections.is_none()
    }
    fn resolve_primary(mut self, devices: &[ControllerInfo]) -> Result<Self, InputError> {
        if let Some(selections) = self.primary_selections.take() {
            if selections.len() > 9 {
                return Err(InputError::Invalid("too many primary input selections"));
            }
            let mut profiles = Vec::new();
            profiles.try_reserve_exact(selections.len())?;
            for selection in selections {
                if let Some(profile) =
                    InputProfile::primary(&selection, devices, &self.profiles_directory)?
                {
                    profiles.push(profile);
                }
            }
            self.profiles = profiles;
        }
        Ok(self)
    }
    pub fn validate(&self) -> Result<(), InputError> {
        if !self.rainbow_speed.is_finite() || self.rainbow_speed < 0.0 {
            return Err(InputError::Invalid("invalid rainbow speed"));
        }
        let mut devices = std::collections::HashMap::new();
        for assignment in &self.assignments {
            for device in &assignment.devices {
                if !self.allow_duplicate_devices
                    && devices
                        .insert(
                            (device.kind.as_str(), device.id.as_str()),
                            assignment.player,
                        )
                        .is_some_and(|player| player != assignment.player)
                {
                    return Err(InputError::Invalid(
                        "input device is assigned to multiple players",
                    ));
                }
            }
        }
        Ok(())
    }
}
pub(crate) fn parse_hotkey(value: &serde_json::Value) -> Result<Option<Scancode>, InputError> {
    let name = if let Some(name) = value.as_str() {
        name
    } else if let Some(index) = value.as_u64() {
        keyboard::KEY_NAMES
            .get(index as usize)
            .copied()
            .ok_or(InputError::Invalid("unknown hotkey"))?
    } else {
        return Err(InputError::Invalid("invalid hotkey"));
    };
    if keyboard::unbound_key(name) {
        return Ok(None);
    }
    keyboard::physical_key(name)
        .map(Some)
        .ok_or(InputError::Invalid("unknown hotkey"))
}
pub(crate) fn hotkey_name(key: Scancode) -> Option<&'static str> {
    keyboard::KEY_NAMES
        .iter()
        .copied()
        .find(|name| keyboard::physical_key(name) == Some(key))
}
/// The key names a mapping or a shortcut may use, in profile order.
#[cfg(feature = "rmlui")]
pub(crate) fn binding_keys() -> impl Iterator<Item = &'static str> {
    keyboard::KEY_NAMES
        .iter()
        .copied()
        .filter(|name| keyboard::supported_key(name))
}
/// The controller button names a mapping may use, in profile order.
#[cfg(feature = "rmlui")]
pub(crate) fn pad_buttons() -> &'static [&'static str] {
    &profile::PAD_NAMES[1..]
}
#[derive(Clone, Copy, PartialEq)]
enum Active {
    None,
    Keyboard,
    Controller(usize),
}
struct Player {
    base: InputProfile,
    keyboard: Option<InputProfile>,
    controllers: Vec<InputProfile>,
    controller_instances: Vec<Vec<sdl3::joystick::JoystickId>>,
    previous_keyboard: PadState,
    previous_controllers: Vec<PadState>,
    active: Active,
    dynamic: bool,
    motion: [Option<motion::Motion>; 2],
}
/// The main-thread SDL driver reloads device delivery on connection changes.
/// The input update thread samples it; both serialize access with its mutex.
pub struct NativeInput {
    pub(crate) delivery: Arc<Mutex<InputDelivery>>,
    pub(crate) driver: SdlDriver,
}
impl NativeInput {
    /// Starts SDL on the calling thread, which must be the main thread.
    pub fn open(sink: Arc<dyn InputSink>, config: InputConfiguration) -> Result<Self, InputError> {
        let sdl = sdl_driver::Sdl::start(config.mapping_database.as_deref())?;
        let mut gamepads = Gamepads::new();
        gamepads.connect_present(&sdl.gamepad)?;
        let delivery = Arc::new(Mutex::new(InputDelivery::new(
            Some(sink),
            config,
            gamepads,
            false,
        )?));
        Ok(Self {
            driver: SdlDriver::new(sdl, delivery.clone()),
            delivery,
        })
    }
    /// Starts SDL without a guest for a frontend that attaches guests later and
    /// navigates with physical controller positions meanwhile. Same thread
    /// requirement as `open`.
    pub fn open_detached(config: InputConfiguration) -> Result<Self, InputError> {
        let sdl = sdl_driver::Sdl::start(config.mapping_database.as_deref())?;
        let mut gamepads = Gamepads::new();
        gamepads.connect_present(&sdl.gamepad)?;
        let delivery = Arc::new(Mutex::new(InputDelivery::new(
            None, config, gamepads, true,
        )?));
        Ok(Self {
            driver: SdlDriver::new(sdl, delivery.clone()),
            delivery,
        })
    }
    /// The delivery the input update thread samples; the event thread locks
    /// it for frontend operations.
    pub fn delivery(&self) -> &Arc<Mutex<InputDelivery>> {
        &self.delivery
    }
}
/// Samples host input into the guest sink. The window event thread records
/// into `WindowInput`. UDP receives are nonblocking; native rumble writes
/// synchronously call the device API.
pub struct InputDelivery {
    /// The attached guest; a frontend without a running guest has none.
    sink: Option<Arc<dyn InputSink>>,
    config: InputConfiguration,
    /// What `config` was when the attached game's replaced it; the game's
    /// end restores it.
    config_before_game: Option<InputConfiguration>,
    players: Vec<Player>,
    gamepads: Gamepads,
    cemu: cemuhook::CemuHook,
    window: Arc<WindowInput>,
    semantic_keys: HashSet<Scancode>,
    was_touching: bool,
    origin: Instant,
    last_motion_error: Option<String>,
    controller_samples: Vec<ControllerSample>,
    motion_samples: Vec<MotionSample>,
    navigation: navigation::Navigation,
    navigation_enabled: bool,
    navigation_events: Vec<NavigationEvent>,
    /// Physical controller positions of the last navigation update, kept to
    /// reuse the allocation.
    navigation_samples: Vec<gamepads::NavigationSample>,
    /// Frontend delivery only: the mapping sheet's capture or input test.
    binding_capture: Option<binding_capture::BindingCapture>,
    /// Frontend delivery only: the Motion page's live readings.
    motion_monitor: Option<motion_monitor::MotionMonitor>,
    /// Frontend delivery only: the keys held in the frontend's window, which
    /// a keyboard capture reads.
    frontend_keys: Vec<Scancode>,
    /// Keys pressed since the last capture update, so a tap shorter than
    /// an update is still seen.
    frontend_taps: Vec<Scancode>,
    /// Window focus and capture of the previous update, to reset controllers
    /// on a change.
    window_focus: (bool, bool),
    /// Frontend delivery only: what the controller screens learn, drained
    /// after each update.
    controller_events: Vec<roster::ControllerEvent>,
    /// L + R edges while a controller screen watches for joins.
    joins: Option<roster::JoinChords>,
    /// Frontend delivery only: the players, seated by the saved setups and
    /// order.
    seats: Option<seats::Seats>,
    /// A game's L + R screen applied its players; the next input update is
    /// reported.
    await_update: bool,
}
impl InputDelivery {
    fn new(
        sink: Option<Arc<dyn InputSink>>,
        config: InputConfiguration,
        mut gamepads: Gamepads,
        navigation_enabled: bool,
    ) -> Result<Self, InputError> {
        let plays_seats = navigation_enabled || config.command_line_seats();
        let config = config.resolve_primary(&gamepads.infos())?;
        config.validate()?;
        gamepads.set_rainbow_speed(config.rainbow_speed);
        if config
            .profiles
            .iter()
            .any(|p| !p.keyboard && p.led.as_ref().is_some_and(|led| led.use_rainbow))
        {
            gamepads.enable_rainbow();
        }
        let mut owner = Self {
            sink,
            config,
            config_before_game: None,
            players: Vec::new(),
            gamepads,
            cemu: Default::default(),
            window: Arc::new(WindowInput::new()),
            semantic_keys: HashSet::new(),
            was_touching: false,
            origin: Instant::now(),
            last_motion_error: None,
            controller_samples: Vec::new(),
            motion_samples: Vec::new(),
            navigation: Default::default(),
            navigation_enabled,
            navigation_events: Vec::new(),
            navigation_samples: Vec::new(),
            binding_capture: None,
            motion_monitor: None,
            frontend_keys: Vec::new(),
            frontend_taps: Vec::new(),
            window_focus: (true, false),
            controller_events: Vec::new(),
            joins: None,
            seats: None,
            await_update: false,
        };
        if plays_seats {
            let (mut seats, mut seated) = seats::Seats::start(
                &owner.config.controllers,
                &owner.config.profiles,
                owner.connected(),
                owner.config.docked,
            );
            // The command line runs its game from the start.
            if owner.sink.is_some() {
                seated = seats.game_started();
            }
            owner.seats = Some(seats);
            owner.seated(seated);
        }
        owner.rebuild()?;
        Ok(owner)
    }
    /// Takes the navigation edges of the updates since the last call.
    pub fn drain_navigation(&mut self) -> impl Iterator<Item = NavigationEvent> + '_ {
        self.navigation_events.drain(..)
    }
    /// Frontend delivery only: withholds the controls held at the next update
    /// from navigation and the guest, each until it is let go. The CLI
    /// delivery keeps its controllers across focus and configuration changes.
    fn reset_controllers(&mut self) {
        if self.navigation_enabled {
            self.navigation.reset(&mut self.navigation_events);
            self.gamepads.withhold_held();
        }
    }
    fn neutral_sink(&self, sink: &dyn InputSink) -> Result<(), InputError> {
        let controllers: Vec<_> = self
            .players
            .iter()
            .map(|player| ControllerSample {
                player: player.base.player,
                ..Default::default()
            })
            .collect();
        let motion: Vec<_> = self
            .players
            .iter()
            .map(|player| MotionSample {
                player: player.base.player,
                ..Default::default()
            })
            .collect();
        sink.sample(
            Some(KeyboardSample::default()),
            MouseSample::default(),
            &[&[]],
            &controllers,
            &motion,
        )
        .map_err(InputError::Sink)
    }
    /// Publishes released controls to the retired guest before dropping its
    /// sink, even when the guest has already failed.
    pub fn detach_sink(&mut self) -> Result<(), InputError> {
        let sink = self.sink.take();
        self.window.release_held();
        self.semantic_keys.clear();
        self.was_touching = false;
        self.await_update = false;
        self.reset_controllers();
        self.gamepads.stop_rumble();
        let released = sink.map_or(Ok(()), |sink| self.neutral_sink(sink.as_ref()));
        released.and(self.leave_game())
    }
    /// Restores the configuration from before the game and tells the seats
    /// that it stopped.
    fn leave_game(&mut self) -> Result<(), InputError> {
        self.cemu = Default::default();
        if let Some(config) = self.config_before_game.take() {
            self.config = config;
            self.gamepads.set_rainbow_speed(self.config.rainbow_speed);
        }
        if let Some(seats) = &mut self.seats {
            let seated = seats.game_stopped();
            self.seated(seated);
        }
        self.rebuild()
    }
    /// Attaches a guest without restarting SDL. The configuration is
    /// validated before the previous sink retires; a failure after that
    /// leaves this owner detached.
    pub fn attach_sink(
        &mut self,
        sink: Arc<dyn InputSink>,
        config: InputConfiguration,
    ) -> Result<(), InputError> {
        let config = config.resolve_primary(&self.gamepads.infos())?;
        config.validate()?;
        self.detach_sink()?;
        self.config_before_game = Some(std::mem::replace(&mut self.config, config));
        self.sink = Some(sink.clone());
        self.gamepads.set_rainbow_speed(self.config.rainbow_speed);
        self.reseat_for_game();
        let result = self
            .rebuild()
            .and_then(|()| self.neutral_sink(sink.as_ref()));
        if let Err(error) = result {
            self.sink = None;
            // The game's own failure is the one to return.
            let (Ok(()) | Err(_)) = self.leave_game();
            return Err(error);
        }
        Ok(())
    }
    /// Whether the console is docked; undocked, Player 1 can be the handheld
    /// place.
    pub fn docked(&self) -> bool {
        self.config.docked
    }
    /// Docks or undocks the console: the seats take the new mode at once.
    pub fn set_docked(&mut self, docked: bool) -> Result<(), InputError> {
        self.config.docked = docked;
        if self.seats.is_none() {
            return Ok(());
        }
        self.reseat_for_game();
        self.rebuild_keeping_history()
    }
    /// Seats the players from the configuration, as a running game uses
    /// them.
    fn reseat_for_game(&mut self) {
        self.follow_handheld_acceptance();
        if let Some(seats) = &mut self.seats {
            seats.read(
                &self.config.controllers,
                &self.config.profiles,
                self.config.docked,
            );
            let seated = seats.game_started();
            self.seated(seated);
        }
    }
    /// Tells the seats whether the attached game accepts Handheld, which it can
    /// change at any time. True when Player 1 moved, so the players need a
    /// rebuild.
    fn follow_handheld_acceptance(&mut self) -> bool {
        let (Some(seats), Some(sink)) = (&mut self.seats, &self.sink) else {
            return false;
        };
        seats.set_handheld_accepted(sink.accepts_handheld())
    }
    pub fn controllers(&self) -> Vec<ControllerInfo> {
        self.gamepads.infos()
    }
    pub fn take_motion_error(&mut self) -> Option<String> {
        self.last_motion_error.take()
    }
    /// The window state this owner samples, shared with the event thread.
    pub(crate) fn window_input(&self) -> Arc<WindowInput> {
        self.window.clone()
    }
    /// The semantic keys the last update sampled, for that update's
    /// shortcuts.
    pub(crate) fn shortcut_keys(&self) -> ShortcutKeys {
        self.semantic_keys.iter().copied().collect()
    }
    fn rebuild(&mut self) -> Result<(), InputError> {
        self.rebuild_players(false)
    }
    /// Opens a connected gamepad and reloads the players for it.
    fn connect_gamepad(
        &mut self,
        subsystem: &sdl3::GamepadSubsystem,
        instance: sdl3::joystick::JoystickId,
    ) -> Result<(), InputError> {
        if self.gamepads.connect(subsystem, instance)? {
            self.seat_connected();
            self.rebuild_keeping_history()?;
        }
        Ok(())
    }
    /// Closes a disconnected gamepad and reloads the players without it.
    fn disconnect_gamepad(
        &mut self,
        subsystem: &sdl3::GamepadSubsystem,
        instance: sdl3::joystick::JoystickId,
    ) -> Result<(), InputError> {
        if self.gamepads.disconnect(subsystem, instance) {
            self.seat_connected();
            self.rebuild_keeping_history()?;
        }
        Ok(())
    }
    /// Reopens a controller Steam's information changed for and reloads the
    /// players for it.
    fn reopen_if_steam_changed(
        &mut self,
        subsystem: &sdl3::GamepadSubsystem,
        instance: sdl3::joystick::JoystickId,
    ) -> Result<(), InputError> {
        let reopened = self.gamepads.reopen_if_steam_changed(subsystem, instance);
        // A failed reopen has closed the controller; seat without it.
        if !matches!(reopened, Ok(false)) {
            // It keeps its instance but can stand for another physical pad,
            // whose orientation starts afresh.
            for player in &mut self.players {
                if player
                    .controller_instances
                    .iter()
                    .flatten()
                    .any(|&i| i == instance)
                {
                    player.motion = [None, None];
                }
            }
            self.seat_connected();
            self.rebuild_keeping_history()?;
        }
        reopened.map(drop)
    }
    /// Seats the connected controllers again after a connection change.
    fn seat_connected(&mut self) {
        let connected = self.connected();
        if let Some(seats) = &mut self.seats {
            let seated = seats.update(connected);
            self.seated(seated);
        }
    }
    /// Reloads the players after a gamepad connects or disconnects or Player 1
    /// moves to or from the handheld place, keeping the history of players
    /// whose place and devices did not change.
    fn rebuild_keeping_history(&mut self) -> Result<(), InputError> {
        self.rebuild_players(true)
    }
    fn rebuild_players(&mut self, preserve_history: bool) -> Result<(), InputError> {
        let gamepads = &mut self.gamepads;
        let infos = gamepads.infos();
        // The frontend plays its seats; the command line its profiles and
        // assignments.
        let seated;
        let (profiles, assignments) = match &self.seats {
            Some(seats) => {
                seated = seats.profiles();
                (&seated[..], &[][..])
            }
            None => (&self.config.profiles[..], &self.config.assignments[..]),
        };
        let mut players = Vec::new();
        players.try_reserve_exact(profiles.len())?;
        for profile in profiles {
            if profile.player >= 9 {
                return Err(InputError::Invalid("invalid input player"));
            }
            let saved = assignments
                .iter()
                .find(|a| a.player == profile.player)
                .cloned()
                .map(|a| a.normalize(profile));
            let assignment =
                if let Some(saved) = saved.filter(|a| a.dynamic || !a.devices.is_empty()) {
                    saved
                } else {
                    let mut devices = Vec::new();
                    if !profile.id.trim().is_empty() {
                        devices.push(AssignedDevice {
                            kind: if profile.keyboard {
                                "Keyboard"
                            } else {
                                "Controller"
                            }
                            .into(),
                            id: profile.id.clone(),
                            profile_name: None,
                        });
                    }
                    if profile.dynamic && !profile.keyboard {
                        devices.push(AssignedDevice {
                            kind: "Keyboard".into(),
                            id: "0".into(),
                            profile_name: None,
                        });
                    }
                    PlayerAssignment {
                        player: profile.player,
                        dynamic: profile.dynamic,
                        devices,
                    }
                };
            let mut keyboard = None;
            let mut controllers = Vec::new();
            if assignment.dynamic {
                if let Some(device) = assignment
                    .devices
                    .iter()
                    .find(|d| d.keyboard() && d.id == "0")
                {
                    keyboard = Some(profile.for_device(
                        device,
                        "All keyboards",
                        &self.config.profiles_directory,
                    )?);
                }
                for device in assignment.devices.iter().filter(|d| d.controller()) {
                    if let Some(info) = infos.iter().find(|info| info.id == device.id) {
                        controllers.try_reserve(1)?;
                        controllers.push(profile.for_device(
                            device,
                            &info.name,
                            &self.config.profiles_directory,
                        )?);
                    }
                }
            } else if profile.keyboard {
                if profile.id == "0" {
                    keyboard = Some(profile.clone());
                }
            } else if infos.iter().any(|info| info.id == profile.id) {
                controllers.push(profile.clone());
            } else {
                let mut fallback = InputProfile::default_keyboard(profile.player, profile.style);
                fallback.dynamic = profile.dynamic;
                keyboard = Some(fallback);
            }
            if keyboard.is_none() && controllers.is_empty() {
                continue;
            }
            for controller in &controllers {
                gamepads.initialize_selected(&controller.id);
            }
            let mut previous = Vec::new();
            previous.try_reserve_exact(controllers.len())?;
            previous.resize(controllers.len(), PadState::default());
            let controller_instances = controllers
                .iter()
                .map(|profile| gamepads.instances(&profile.id))
                .collect();
            players.push(Player {
                base: profile.clone(),
                keyboard,
                controllers,
                controller_instances,
                previous_keyboard: Default::default(),
                previous_controllers: previous,
                active: Active::None,
                dynamic: assignment.dynamic,
                motion: [None, None],
            });
        }
        let mut assignments = Vec::new();
        assignments.try_reserve_exact(players.len())?;
        assignments.extend(players.iter().map(|p| ControllerAssignment {
            player: p.base.player,
            style: p.base.style,
        }));
        let motion_capacity = players
            .len()
            .checked_mul(2)
            .ok_or(InputError::Invalid("input sample size overflow"))?;
        self.controller_samples
            .try_reserve(players.len().saturating_sub(self.controller_samples.len()))?;
        self.motion_samples
            .try_reserve(motion_capacity.saturating_sub(self.motion_samples.len()))?;
        if let Some(sink) = &self.sink {
            sink.configure(&assignments).map_err(InputError::Sink)?;
        }
        // Controllers can have changed players or lost theirs; the next update
        // starts the rumble each one plays now.
        gamepads.stop_rumble();
        if preserve_history {
            for player in &mut players {
                let Some(old) = self
                    .players
                    .iter_mut()
                    .find(|old| old.base == player.base && old.dynamic == player.dynamic)
                else {
                    continue;
                };
                // Preserve a player's history only while its assigned devices match.
                if old.keyboard == player.keyboard
                    && old.controllers == player.controllers
                    && old.controller_instances == player.controller_instances
                {
                    player.previous_keyboard = old.previous_keyboard;
                    player.previous_controllers = std::mem::take(&mut old.previous_controllers);
                    player.active = old.active;
                    player.motion = std::mem::take(&mut old.motion);
                }
            }
        }
        self.players = players;
        self.publish_roster();
        Ok(())
    }
    /// Client dimensions use the same logical pixels as the window pointer.
    /// Mouse coordinates use a square aspect; touch uses the view aspect.
    pub fn poll(&mut self, client_size: [u32; 2], touch_aspect: f32) -> Result<(), InputError> {
        if self.follow_handheld_acceptance() {
            self.rebuild_keeping_history()?;
        }
        let window = self.window.sample(&mut self.semantic_keys);
        if self.window_focus != (window.focused, window.captured) {
            self.window_focus = (window.focused, window.captured);
            self.reset_controllers();
        }
        if self.navigation_enabled {
            self.gamepads.update_withheld();
            if self.binding_capture.is_some() {
                self.update_binding_capture();
            } else {
                self.update_navigation(window.focused);
            }
            self.update_joins();
            self.update_motion_monitor();
        }
        let blocked = self.sink.is_none()
            || self.binding_capture.is_some()
            || window.captured
            || !window.focused && self.config.disable_when_unfocused;
        if blocked {
            self.gamepads.stop_rumble();
            self.pause_motion();
        }
        let gamepads = &mut self.gamepads;
        gamepads.advance_rainbow();
        gamepads.update_steam_motion();
        self.controller_samples.clear();
        self.motion_samples.clear();
        for player in &mut self.players {
            let mut sample = ControllerSample {
                player: player.base.player,
                ..Default::default()
            };
            let mut left = MotionSample {
                player: player.base.player,
                ..Default::default()
            };
            let mut right = None;
            if !blocked {
                let active_before = player.active;
                let key = player.keyboard.as_ref().map_or(PadState::default(), |p| {
                    mapped_keyboard(p, &self.semantic_keys)
                });
                let keyboard_new =
                    player.keyboard.is_some() && key.new_input(&player.previous_keyboard);
                let keyboard_held = player.keyboard.is_some() && key.active();
                let mut new = None;
                let mut held = None;
                for (index, profile) in player.controllers.iter().enumerate() {
                    let state = gamepads
                        .guest_state(&profile.id, profile)
                        .map_or(PadState::default(), |raw| mapped_controller(profile, raw));
                    if state.new_input(&player.previous_controllers[index]) {
                        new = Some(index);
                    }
                    if held.is_none() && state.active() {
                        held = Some(index);
                    }
                    player.previous_controllers[index] = state;
                    if let Some(led) = &profile.led {
                        gamepads.set_led(&profile.id, led);
                    }
                }
                if player.dynamic {
                    if keyboard_new && new.is_none() {
                        player.active = Active::Keyboard;
                    } else if let Some(index) = new.filter(|_| !keyboard_new) {
                        player.active = Active::Controller(index);
                    } else if player.active == Active::Keyboard
                        && !keyboard_held
                        && let Some(index) = held
                    {
                        player.active = Active::Controller(index);
                    } else if matches!(player.active, Active::Controller(_))
                        && held.is_none()
                        && keyboard_held
                    {
                        player.active = Active::Keyboard;
                    } else if player.active == Active::None {
                        player.active = if player.base.keyboard && player.keyboard.is_some() {
                            Active::Keyboard
                        } else if !player.base.keyboard && !player.controllers.is_empty() {
                            Active::Controller(held.unwrap_or(0))
                        } else if player.keyboard.is_some() {
                            Active::Keyboard
                        } else {
                            Active::Controller(held.unwrap_or(0))
                        };
                    }
                } else {
                    player.active = if player.keyboard.is_some() {
                        Active::Keyboard
                    } else {
                        Active::Controller(0)
                    };
                }
                player.previous_keyboard = key;
                let (state, profile) = match player.active {
                    Active::Keyboard => (key, player.keyboard.as_ref()),
                    Active::Controller(index) => (
                        player
                            .previous_controllers
                            .get(index)
                            .copied()
                            .unwrap_or_default(),
                        player.controllers.get(index),
                    ),
                    Active::None => (PadState::default(), None),
                };
                if let Some(profile) = profile {
                    sample = hle_state(profile, state);
                    sample.player = player.base.player;
                    if !profile.keyboard {
                        update_motion(
                            &mut player.motion,
                            &mut self.cemu,
                            gamepads,
                            profile,
                            self.origin.elapsed().as_micros() as u64,
                            &mut self.last_motion_error,
                        );
                        if let Some(motion) = &player.motion[0] {
                            left = motion.sample(player.base.player);
                        }
                        if player.base.style == ControllerStyle::JoyPair {
                            right = player.motion[1]
                                .as_ref()
                                .map(|m| m.sample(player.base.player));
                        }
                    } else {
                        player.motion = [None, None];
                    }
                }
                if player.active != active_before {
                    // The controller played before gets no more rumble.
                    gamepads.stop_rumble();
                }
                let target = match player.active {
                    Active::Controller(i) => player.controllers.get(i),
                    // A keyboard has no physical rumble target.
                    Active::Keyboard => None,
                    Active::None => player.controllers.first(),
                };
                if let Some(target) = target
                    && let Some(sink) = &self.sink
                {
                    let pair = sink.vibration(player.base.player);
                    gamepads.rumble(&target.id, pair, target);
                }
            }
            self.controller_samples.push(sample);
            self.motion_samples.push(left);
            if let Some(right) = right {
                self.motion_samples.push(right);
            }
        }
        let keyboard = ((!blocked || window.keyboard_release) && self.config.enable_keyboard)
            .then(|| keyboard::sample(&self.semantic_keys));
        let mouse = if self.config.enable_mouse {
            let p = screen_position(window.pointer, client_size, 1.);
            MouseSample {
                position: [p[0] as i32, p[1] as i32],
                wheel: window.scroll.map(|v| v as i32),
                buttons: window.buttons,
                connected: true,
            }
        } else {
            MouseSample::default()
        };
        let mut touch = [TouchPoint::default(); 1];
        let mut updates: [&[TouchPoint]; 2] = [&[], &[]];
        let touches;
        let clicking = window.buttons & 1 != 0 && !blocked && !self.config.enable_mouse;
        let focused = window.focused && !window.captured && !self.config.enable_mouse;
        let p = screen_position(window.pointer, client_size, touch_aspect);
        let point = |attributes| TouchPoint {
            position: p.map(|v| v as u32),
            diameter: [10, 10],
            angle: 90,
            attributes,
        };
        if !focused || !self.was_touching && !clicking {
            if self.was_touching && !clicking {
                touch[0] = point(2);
                updates[0] = &touch;
                touches = 2;
            } else {
                touches = 1;
            }
            self.was_touching = false;
        } else if touch_aspect > 0. {
            touch[0] = point(if !self.was_touching && clicking {
                1
            } else if self.was_touching && !clicking {
                2
            } else {
                0
            });
            updates[0] = &touch;
            self.was_touching = clicking;
            touches = 1;
        } else {
            touches = 1;
            self.was_touching = false;
        }
        if let Some(sink) = &self.sink {
            sink.sample(
                keyboard,
                mouse,
                &updates[..touches],
                &self.controller_samples,
                &self.motion_samples,
            )
            .map_err(InputError::Sink)?;
            if std::mem::take(&mut self.await_update) {
                self.controller_events.push(ControllerEvent::InputUpdated);
            }
        }
        Ok(())
    }
    /// Frontend delivery only: turns physical controller positions into
    /// navigation edges. The controls held when the pause chord completes, its
    /// own among them, are withheld at once: the menu it opens captures input
    /// only at a later update.
    fn update_navigation(&mut self, focused: bool) {
        self.gamepads
            .navigation_samples(&mut self.navigation_samples);
        let start = self.navigation_events.len();
        self.navigation.update(
            &self.navigation_samples,
            focused,
            Instant::now(),
            &mut self.navigation_events,
        );
        if self.navigation_events[start..].contains(&NavigationEvent::PauseChord) {
            self.gamepads.withhold_held();
            self.gamepads.update_withheld();
        }
    }
    /// Motion is not read while guest input is blocked; the blocked time must
    /// not turn the controller once it is read again.
    fn pause_motion(&mut self) {
        self.cemu.pause();
        for motion in self
            .players
            .iter_mut()
            .flat_map(|p| &mut p.motion)
            .flatten()
        {
            motion.pause();
        }
    }
    /// Session shutdown publishes released controls before dropping its guest
    /// sample owner. Controller styles remain configured during the final tick.
    pub fn release(&mut self, client_size: [u32; 2], touch_aspect: f32) -> Result<(), InputError> {
        self.window.release();
        let released = self.poll(client_size, touch_aspect);
        self.gamepads.stop_rumble();
        released
    }
}
fn pressed(binding: Binding, keys: &HashSet<Scancode>, buttons: u32) -> bool {
    match binding {
        Binding::None => false,
        Binding::Key(key) => keys.contains(&key),
        Binding::Pad(id) => buttons & (1 << id) != 0,
    }
}
fn mapped_keyboard(profile: &InputProfile, keys: &HashSet<Scancode>) -> PadState {
    let mut state = PadState::default();
    for (index, binding) in profile.buttons.iter().enumerate() {
        if pressed(*binding, keys, 0) {
            state.buttons |= 1 << (index + 1);
        }
    }
    for (stick, config) in state.sticks.iter_mut().zip(&profile.sticks) {
        let [up, down, left, right] = config
            .directions
            .map(|b| i32::from(pressed(b, keys, 0)) as f32);
        let x = right - left;
        let y = up - down;
        let length = (x * x + y * y).sqrt();
        if length != 0. {
            *stick = [
                (x / length * 32767.) as i16 as f32 * (1. / 32767.5),
                (y / length * 32767.) as i16 as f32 * (1. / 32767.5),
            ];
        }
    }
    state
}
fn mapped_controller(profile: &InputProfile, raw: PadState) -> PadState {
    let mut state = PadState::default();
    // A paired controller samples its members directly, bypassing their
    // user button/stick remap tables while retaining per-axis transforms.
    if profile.id.contains('_') {
        for (target, source) in [
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 16, 15, 13, 11, 14, 12, 24, 25, 26, 27,
        ]
        .into_iter()
        .enumerate()
        {
            if raw.buttons & (1 << source) != 0 {
                state.buttons |= 1 << (target + 1);
            }
        }
        state.sticks = raw.sticks;
        return state;
    }
    for (index, binding) in profile.buttons.iter().enumerate() {
        if let Binding::Pad(id) = binding
            && raw.buttons & (1 << id) != 0
        {
            state.buttons |= 1 << (index + 1);
        }
    }
    for (stick, config) in state.sticks.iter_mut().zip(&profile.sticks) {
        if config.source != 0 {
            *stick = raw.sticks[config.source - 1];
        }
    }
    state
}
fn hle_state(profile: &InputProfile, state: PadState) -> ControllerSample {
    const BITS: [u32; 20] = [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27,
    ];
    let mut buttons = 0;
    for (index, bit) in BITS.into_iter().enumerate() {
        if state.buttons & (1 << (index + 1)) != 0 {
            buttons |= 1u64 << bit;
        }
    }
    let axis = |v: f32| -> i32 {
        if v < 0. {
            (v * 32768.).max(-32768.) as i16 as i32
        } else {
            (v * 32767.).min(32767.) as i16 as i32
        }
    };
    let mut sticks = [[0; 2]; 2];
    for (side, target) in sticks.iter_mut().enumerate() {
        let [x, y] = state.sticks[side];
        if profile.keyboard {
            *target = [axis(x), axis(y)];
        } else {
            let magnitude = (x * x + y * y).sqrt().min(1.);
            let deadzone = profile.deadzone[side];
            if magnitude > deadzone {
                let scale = (magnitude - deadzone) / (1. - deadzone);
                let mut point = [
                    axis(x / magnitude * scale) as f32 * profile.range[side],
                    axis(y / magnitude * scale) as f32 * profile.range[side],
                ];
                let length = (point[0] * point[0] + point[1] * point[1]).sqrt();
                if length > 32767. {
                    point = point.map(|v| v / length * 32767.);
                }
                *target = point.map(|v| v as i32);
            }
        }
        let base = 16 + side * 4;
        for (value, neg, pos) in [(target[0], base, base + 2), (target[1], base + 3, base + 1)] {
            if value < -16383 {
                buttons |= 1 << neg;
            }
            if value > 16383 {
                buttons |= 1 << pos;
            }
        }
    }
    ControllerSample {
        player: profile.player,
        buttons,
        left_stick: sticks[0],
        right_stick: sticks[1],
    }
}
fn screen_position(position: [f32; 2], size: [u32; 2], aspect: f32) -> [f32; 2] {
    if aspect <= 0. || size[0] == 0 || size[1] == 0 {
        return [0.; 2];
    }
    let aspect_width = 720. * aspect;
    let mut width = size[0] as i32;
    let mut height = size[1] as i32;
    if size[0] as f32 > size[1] as f32 * aspect_width / 720. {
        width = (size[1] as f32 * aspect_width) as i32 / 720;
    } else {
        height = size[0] as i32 * 720 / aspect_width as i32;
    }
    if width == 0 || height == 0 {
        return [0.; 2];
    }
    let x = (size[0] as i32 - width) >> 1;
    let y = (size[1] as i32 - height) >> 1;
    if position[0] >= x as f32
        && position[1] >= y as f32
        && position[0] < (x + width) as f32
        && position[1] < (y + height) as f32
    {
        [
            (position[0] as i32 - x) * aspect_width as i32 / width,
            (position[1] as i32 - y) * 720 / height,
        ]
        .map(|v| v as f32)
    } else {
        [0.; 2]
    }
}
fn update_motion(
    motion: &mut [Option<motion::Motion>; 2],
    cemu: &mut cemuhook::CemuHook,
    gamepads: &Gamepads,
    profile: &InputProfile,
    timestamp: u64,
    error: &mut Option<String>,
) {
    let Some(config) = profile.motion.as_ref().filter(|c| c.enable_motion) else {
        *motion = [None, None];
        return;
    };
    if config.motion_backend == "GamepadDriver" {
        // A calibration applies only to the controller it was measured on.
        let calibrated = config
            .calibration_device_id
            .as_deref()
            .is_some_and(|expected| gamepads.motion_identity_is(&profile.id, expected));
        let paired = profile.id.contains('_');
        for (side, state) in motion.iter_mut().enumerate() {
            if let gamepads::Sensors::Reading(accel, mut gyro) =
                gamepads.sensors(&profile.id, side != 0)
            {
                if calibrated {
                    let bias = config.gyro_bias.side(paired && side != 0);
                    gyro = std::array::from_fn(|axis| gyro[axis] - bias[axis]);
                }
                let accel = [accel[0], -accel[2], accel[1]];
                let gyro = [gyro[0], -gyro[2], gyro[1]];
                state
                    .get_or_insert_with(Default::default)
                    .update(accel, gyro, timestamp, config);
            } else {
                *state = None;
            }
        }
    } else if config.motion_backend == "CemuHook" && config.cemu_config {
        let endpoint = config
            .dsu_server_host
            .parse::<std::net::IpAddr>()
            .map(|ip| std::net::SocketAddr::new(ip, config.dsu_server_port));
        let result = (|| -> Result<(), InputError> {
            let endpoint =
                endpoint.map_err(|_| InputError::Invalid("invalid CemuHook IP address"))?;
            let player = profile.player as usize;
            cemu.register(player, endpoint)?;
            cemu.request_data(player, config.slot)?;
            if profile.style == ControllerStyle::JoyPair && !config.mirror_input {
                cemu.request_data(player, config.alt_slot)?;
            }
            cemu.poll(player, config)?;
            motion[0] = cemu.data(player, config.slot).cloned();
            motion[1] = if config.mirror_input {
                motion[0].clone()
            } else {
                cemu.data(player, config.alt_slot).cloned()
            };
            Ok(())
        })();
        if let Err(e) = result {
            *error = Some(e.to_string());
        }
    }
}
