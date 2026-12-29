//! SDL's queued events as the host reads them.
use crate::{
    input::{Keycode, MouseButton, Scancode},
    native_input::JoystickEvent,
};
use sdl3::joystick::JoystickId;
use sdl3_sys::{
    events::*, keyboard::SDL_GetKeyFromScancode, keycode::SDL_KMOD_NONE,
    mouse::SDL_MOUSEWHEEL_FLIPPED, touch::SDL_TOUCH_MOUSEID,
};
use std::ffi::{CStr, c_char};

/// One SDL event the host handles.
pub(crate) enum PlatformEvent {
    /// An event of the window with this SDL window ID.
    Window(u32, WindowEvent),
    Joystick(JoystickEvent),
    /// A display's current mode, and with it its refresh rate, changed.
    DisplayModeChanged,
    /// The system asks the application to end.
    Quit,
    Other,
}

pub(crate) enum WindowEvent {
    Key {
        scancode: Scancode,
        /// The key's identity in the current layout, without modifiers.
        keycode: Keycode,
        down: bool,
        repeat: bool,
    },
    /// Committed text while text input is on.
    Text(String),
    /// IME preedit while text input is on.
    Composition(String),
    /// The pointer position in window coordinates.
    PointerMoved([f32; 2]),
    PointerEntered,
    PointerLeft,
    /// A button press or release, and the pointer position in window
    /// coordinates at that moment.
    Button(MouseButton, bool, [f32; 2]),
    /// A finger on a touch screen went down or up, as the left button.
    Touch(bool, [f32; 2]),
    /// Wheel movement in lines, positive away from the user and to the right.
    Wheel([f32; 2]),
    Focus(bool),
    /// The window size, its pixel size, its display or the display scale
    /// changed.
    Resized,
    /// Another window covers this one, or the compositor stopped showing it.
    Occluded(bool),
    Minimized(bool),
    Hidden(bool),
    /// The window entered full screen, or left it when false.
    Fullscreen(bool),
    CloseRequested,
}

/// Takes the next queued SDL event; call it on the event thread.
pub(crate) fn poll_raw() -> Option<SDL_Event> {
    let mut event = std::mem::MaybeUninit::<SDL_Event>::uninit();
    // SAFETY: SDL_PollEvent writes one whole event into the storage when it
    // returns true; callers run on the event thread, as SDL requires.
    if unsafe { SDL_PollEvent(event.as_mut_ptr()) } {
        // SAFETY: the successful poll initialized the event.
        Some(unsafe { event.assume_init() })
    } else {
        None
    }
}

/// Reads one event. SDL_Event is a union whose variants all start with the
/// type; each arm reads only the variant SDL defines for that type, and text
/// pointers stay valid until the next poll.
pub(crate) fn decode(event: &SDL_Event) -> PlatformEvent {
    // SAFETY: see the function comment.
    unsafe {
        let window = |id: sdl3_sys::video::SDL_WindowID, event| PlatformEvent::Window(id.0, event);
        match SDL_EventType(event.r#type) {
            SDL_EVENT_KEY_DOWN | SDL_EVENT_KEY_UP => {
                let key = &event.key;
                window(
                    key.windowID,
                    WindowEvent::Key {
                        scancode: key.scancode,
                        keycode: SDL_GetKeyFromScancode(key.scancode, SDL_KMOD_NONE, true),
                        down: key.down,
                        repeat: key.repeat,
                    },
                )
            }
            SDL_EVENT_TEXT_INPUT => window(
                event.text.windowID,
                WindowEvent::Text(text(event.text.text)),
            ),
            SDL_EVENT_TEXT_EDITING => window(
                event.edit.windowID,
                WindowEvent::Composition(text(event.edit.text)),
            ),
            SDL_EVENT_MOUSE_MOTION => window(
                event.motion.windowID,
                WindowEvent::PointerMoved([event.motion.x, event.motion.y]),
            ),
            SDL_EVENT_MOUSE_BUTTON_DOWN | SDL_EVENT_MOUSE_BUTTON_UP
                if event.button.which == SDL_TOUCH_MOUSEID =>
            {
                window(
                    event.button.windowID,
                    WindowEvent::Touch(event.button.down, [event.button.x, event.button.y]),
                )
            }
            SDL_EVENT_MOUSE_BUTTON_DOWN | SDL_EVENT_MOUSE_BUTTON_UP => window(
                event.button.windowID,
                WindowEvent::Button(
                    MouseButton::from_ll(event.button.button),
                    event.button.down,
                    [event.button.x, event.button.y],
                ),
            ),
            SDL_EVENT_MOUSE_WHEEL => {
                let wheel = &event.wheel;
                let sign = if wheel.direction == SDL_MOUSEWHEEL_FLIPPED {
                    -1.
                } else {
                    1.
                };
                window(
                    wheel.windowID,
                    WindowEvent::Wheel([wheel.x * sign, wheel.y * sign]),
                )
            }
            SDL_EVENT_JOYSTICK_ADDED => PlatformEvent::Joystick(JoystickEvent::Added(
                JoystickId::new(event.jdevice.which.0),
            )),
            SDL_EVENT_JOYSTICK_REMOVED => PlatformEvent::Joystick(JoystickEvent::Removed(
                JoystickId::new(event.jdevice.which.0),
            )),
            SDL_EVENT_JOYSTICK_BATTERY_UPDATED => {
                PlatformEvent::Joystick(JoystickEvent::BatteryUpdated(
                    JoystickId::new(event.jbattery.which.0),
                    event.jbattery.state,
                ))
            }
            SDL_EVENT_GAMEPAD_STEAM_HANDLE_UPDATED => PlatformEvent::Joystick(
                JoystickEvent::SteamHandleUpdated(JoystickId::new(event.gdevice.which.0)),
            ),
            SDL_EVENT_DISPLAY_CURRENT_MODE_CHANGED => PlatformEvent::DisplayModeChanged,
            SDL_EVENT_QUIT => PlatformEvent::Quit,
            kind => match window_event(kind) {
                Some(change) => window(event.window.windowID, change),
                None => PlatformEvent::Other,
            },
        }
    }
}

fn window_event(kind: SDL_EventType) -> Option<WindowEvent> {
    Some(match kind {
        SDL_EVENT_WINDOW_MOUSE_ENTER => WindowEvent::PointerEntered,
        SDL_EVENT_WINDOW_MOUSE_LEAVE => WindowEvent::PointerLeft,
        SDL_EVENT_WINDOW_FOCUS_GAINED => WindowEvent::Focus(true),
        SDL_EVENT_WINDOW_FOCUS_LOST => WindowEvent::Focus(false),
        SDL_EVENT_WINDOW_RESIZED
        | SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED
        | SDL_EVENT_WINDOW_DISPLAY_SCALE_CHANGED
        | SDL_EVENT_WINDOW_DISPLAY_CHANGED => WindowEvent::Resized,
        SDL_EVENT_WINDOW_OCCLUDED => WindowEvent::Occluded(true),
        // SDL reports the end of an occlusion as an exposure.
        SDL_EVENT_WINDOW_EXPOSED => WindowEvent::Occluded(false),
        SDL_EVENT_WINDOW_MINIMIZED => WindowEvent::Minimized(true),
        SDL_EVENT_WINDOW_RESTORED | SDL_EVENT_WINDOW_MAXIMIZED => WindowEvent::Minimized(false),
        SDL_EVENT_WINDOW_HIDDEN => WindowEvent::Hidden(true),
        SDL_EVENT_WINDOW_SHOWN => WindowEvent::Hidden(false),
        SDL_EVENT_WINDOW_ENTER_FULLSCREEN => WindowEvent::Fullscreen(true),
        SDL_EVENT_WINDOW_LEAVE_FULLSCREEN => WindowEvent::Fullscreen(false),
        SDL_EVENT_WINDOW_CLOSE_REQUESTED => WindowEvent::CloseRequested,
        _ => return None,
    })
}

/// Copies SDL's UTF-8 event text.
///
/// # Safety
/// `text` is null or a NUL-terminated string that SDL keeps until the next poll.
unsafe fn text(text: *const c_char) -> String {
    if text.is_null() {
        return String::new();
    }
    // SAFETY: the caller's contract.
    unsafe { CStr::from_ptr(text) }
        .to_string_lossy()
        .into_owned()
}
