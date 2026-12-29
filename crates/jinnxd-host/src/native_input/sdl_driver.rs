//! Controllers through SDL: SDL starts on the main thread, the input update
//! thread reads the controllers before each sample, and the window's event
//! thread hands their connection events here.
use super::{InputDelivery, InputError};
use sdl3::joystick::JoystickId;
use sdl3_sys::{joystick::SDL_UpdateJoysticks, power::SDL_PowerState};
use std::sync::{Arc, Mutex};

/// The started SDL library and the subsystems input uses.
pub(super) struct Sdl {
    pub gamepad: sdl3::GamepadSubsystem,
    /// Keeps joystick events enabled while input runs.
    _joystick: sdl3::JoystickSubsystem,
    _sdl: sdl3::Sdl,
}
impl Sdl {
    /// Starts SDL on the calling thread, which must be the main thread.
    pub(super) fn start(database: Option<&std::path::Path>) -> Result<Self, InputError> {
        for (name, value) in [
            ("SDL_JOYSTICK_ENHANCED_REPORTS", "1"),
            ("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", "1"),
            ("SDL_JOYSTICK_HIDAPI_SWITCH_HOME_LED", "0"),
            ("SDL_JOYSTICK_HIDAPI_JOY_CONS", "1"),
            ("SDL_JOYSTICK_HIDAPI_COMBINE_JOY_CONS", "0"),
        ] {
            sdl3::hint::set(name, value);
        }
        let sdl = crate::platform::start().map_err(InputError::sdl)?;
        let gamepad = sdl.gamepad().map_err(InputError::sdl)?;
        let joystick = sdl.joystick().map_err(InputError::sdl)?;
        gamepad.set_events_processing_state(false);
        joystick.set_joystick_events_enabled(true);
        for kind in [
            sdl3::event::EventType::JoyAxisMotion,
            sdl3::event::EventType::JoyHatMotion,
            sdl3::event::EventType::JoyButtonDown,
            sdl3::event::EventType::JoyButtonUp,
            sdl3::event::EventType::GamepadSensorUpdated,
        ] {
            sdl3::EventSubsystem::set_event_enabled(kind, false);
        }
        if let Some(path) = database {
            match super::mapping_database::refresh(path) {
                Ok(true) => log::info!(target: "Application", "Updated gamepad database."),
                Ok(false) => {}
                Err(error) => log::warn!(
                    target: "Application",
                    "Failed to check/download gamepad database, using existing local copy if present: {error}"
                ),
            }
            if path.exists()
                && let Err(error) = gamepad.load_mappings(path)
            {
                log::warn!(target: "Application", "Failed to load gamepad database: {error}");
            }
        }
        Ok(Self {
            gamepad,
            _joystick: joystick,
            _sdl: sdl,
        })
    }
}

/// The joystick events input handles.
pub(crate) enum JoystickEvent {
    Added(JoystickId),
    Removed(JoystickId),
    BatteryUpdated(JoystickId, SDL_PowerState),
    /// Steam's information about a Steam virtual gamepad changed.
    SteamHandleUpdated(JoystickId),
}

/// Owns SDL's controllers on the main thread and dispatches connection
/// events into the delivery under its lock.
pub struct SdlDriver {
    /// Declared first: the delivery, with its gamepads, closes before SDL.
    delivery: Arc<Mutex<InputDelivery>>,
    pub(super) sdl: Sdl,
}
impl SdlDriver {
    pub(super) fn new(sdl: Sdl, delivery: Arc<Mutex<InputDelivery>>) -> Self {
        Self { delivery, sdl }
    }
    /// Opens and closes gamepads and reloads the players for a connection
    /// change.
    pub(crate) fn handle(&mut self, event: JoystickEvent) -> Result<(), InputError> {
        dispatch(&self.sdl, event, || self.delivery.lock().unwrap())
    }
}

/// Reads the controllers into SDL's state. Connection changes go to SDL's
/// event queue and wake the event thread, which hands them to the driver.
pub(crate) fn read_controllers() {
    // SAFETY: SDL allows this call from any thread, serializes it with its
    // joystick lock and returns at once while its joysticks are not started.
    unsafe { SDL_UpdateJoysticks() };
}

/// Handles one SDL event; connection changes reach the delivery under its
/// lock, which `delivery` takes.
pub(super) fn dispatch<D: std::ops::DerefMut<Target = InputDelivery>>(
    sdl: &Sdl,
    event: JoystickEvent,
    delivery: impl FnOnce() -> D,
) -> Result<(), InputError> {
    match event {
        JoystickEvent::Added(instance) => {
            log::debug!(target: "Application", "HandleSDLEvent: Added joystick instance id {instance}");
            delivery().connect_gamepad(&sdl.gamepad, instance)?;
        }
        JoystickEvent::Removed(instance) => {
            log::debug!(target: "Application", "HandleSDLEvent: Removed joystick instance id {instance}");
            delivery().disconnect_gamepad(&sdl.gamepad, instance)?;
        }
        JoystickEvent::SteamHandleUpdated(instance) => {
            delivery().reopen_if_steam_changed(&sdl.gamepad, instance)?;
        }
        JoystickEvent::BatteryUpdated(instance, state) => {
            let name = sdl.gamepad.name_for_id(instance).unwrap_or_default();
            log::info!(target: "Hid", "HandleJoyBatteryUpdated: {name} power level: {state:?}");
        }
    }
    Ok(())
}
