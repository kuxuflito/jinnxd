use crate::input::{Keycode, Scancode};
use jinnxd_common::input::KeyboardSample;
use std::collections::HashSet;

/// Keyboard bindings use keycodes in the current layout. Keypad keys
/// and left/right modifiers retain their dedicated keycode identities.
pub(super) fn semantic_key(physical: Scancode, logical: Keycode) -> Option<Scancode> {
    if matches!(
        physical,
        Scancode::LSHIFT
            | Scancode::RSHIFT
            | Scancode::LCTRL
            | Scancode::RCTRL
            | Scancode::LALT
            | Scancode::RALT
            | Scancode::LGUI
            | Scancode::RGUI
            | Scancode::KP_0
            | Scancode::KP_1
            | Scancode::KP_2
            | Scancode::KP_3
            | Scancode::KP_4
            | Scancode::KP_5
            | Scancode::KP_6
            | Scancode::KP_7
            | Scancode::KP_8
            | Scancode::KP_9
            | Scancode::KP_PLUS
            | Scancode::KP_MINUS
            | Scancode::KP_DIVIDE
            | Scancode::KP_MULTIPLY
            | Scancode::KP_PERIOD
            | Scancode::KP_ENTER
            | Scancode::CLEAR
    ) {
        return Some(physical);
    }
    // Keys without a character carry their scancode in the keycode.
    if logical.0 & Keycode::SCANCODE_MASK.0 != 0 {
        let named = Scancode((logical.0 & !Keycode::SCANCODE_MASK.0) as i32);
        return NAMED_KEYS.contains(&named).then_some(named);
    }
    let ch = char::from_u32(logical.0)?.to_ascii_uppercase();
    if ch.is_ascii_alphabetic() {
        return physical_key(&ch.to_string());
    }
    Some(match ch {
        '0' => Scancode::_0,
        '1' => Scancode::_1,
        '2' => Scancode::_2,
        '3' => Scancode::_3,
        '4' => Scancode::_4,
        '5' => Scancode::_5,
        '6' => Scancode::_6,
        '7' => Scancode::_7,
        '8' => Scancode::_8,
        '9' => Scancode::_9,
        ' ' => Scancode::SPACE,
        '-' => Scancode::MINUS,
        '=' | '+' => Scancode::EQUALS,
        '[' => Scancode::LEFTBRACKET,
        ']' => Scancode::RIGHTBRACKET,
        '\u{5c}' => Scancode::BACKSLASH,
        ';' => Scancode::SEMICOLON,
        '\u{27}' => Scancode::APOSTROPHE,
        '`' => Scancode::GRAVE,
        ',' => Scancode::COMMA,
        '.' => Scancode::PERIOD,
        '/' => Scancode::SLASH,
        '\r' => Scancode::RETURN,
        '\u{1b}' => Scancode::ESCAPE,
        '\u{8}' => Scancode::BACKSPACE,
        '\t' => Scancode::TAB,
        '\u{7f}' => Scancode::DELETE,
        _ => return None,
    })
}

/// The keys without a character that bind by their layout identity.
const NAMED_KEYS: [Scancode; 38] = [
    Scancode::UP,
    Scancode::DOWN,
    Scancode::LEFT,
    Scancode::RIGHT,
    Scancode::INSERT,
    Scancode::PAGEUP,
    Scancode::PAGEDOWN,
    Scancode::HOME,
    Scancode::END,
    Scancode::CAPSLOCK,
    Scancode::SCROLLLOCK,
    Scancode::PRINTSCREEN,
    Scancode::PAUSE,
    Scancode::NUMLOCKCLEAR,
    Scancode::F1,
    Scancode::F2,
    Scancode::F3,
    Scancode::F4,
    Scancode::F5,
    Scancode::F6,
    Scancode::F7,
    Scancode::F8,
    Scancode::F9,
    Scancode::F10,
    Scancode::F11,
    Scancode::F12,
    Scancode::F13,
    Scancode::F14,
    Scancode::F15,
    Scancode::F16,
    Scancode::F17,
    Scancode::F18,
    Scancode::F19,
    Scancode::F20,
    Scancode::F21,
    Scancode::F22,
    Scancode::F23,
    Scancode::F24,
];

/// The scancode of a profile key name.
pub(super) fn physical_key(name: &str) -> Option<Scancode> {
    Some(match name {
        "ShiftLeft" => Scancode::LSHIFT,
        "ShiftRight" => Scancode::RSHIFT,
        "ControlLeft" => Scancode::LCTRL,
        "ControlRight" => Scancode::RCTRL,
        "AltLeft" => Scancode::LALT,
        "AltRight" => Scancode::RALT,
        "WinLeft" => Scancode::LGUI,
        "WinRight" => Scancode::RGUI,
        "Menu" => Scancode::APPLICATION,
        "F1" => Scancode::F1,
        "F2" => Scancode::F2,
        "F3" => Scancode::F3,
        "F4" => Scancode::F4,
        "F5" => Scancode::F5,
        "F6" => Scancode::F6,
        "F7" => Scancode::F7,
        "F8" => Scancode::F8,
        "F9" => Scancode::F9,
        "F10" => Scancode::F10,
        "F11" => Scancode::F11,
        "F12" => Scancode::F12,
        "F13" => Scancode::F13,
        "F14" => Scancode::F14,
        "F15" => Scancode::F15,
        "F16" => Scancode::F16,
        "F17" => Scancode::F17,
        "F18" => Scancode::F18,
        "F19" => Scancode::F19,
        "F20" => Scancode::F20,
        "F21" => Scancode::F21,
        "F22" => Scancode::F22,
        "F23" => Scancode::F23,
        "F24" => Scancode::F24,
        "Up" => Scancode::UP,
        "Down" => Scancode::DOWN,
        "Left" => Scancode::LEFT,
        "Right" => Scancode::RIGHT,
        "Enter" => Scancode::RETURN,
        "Escape" => Scancode::ESCAPE,
        "Space" => Scancode::SPACE,
        "Tab" => Scancode::TAB,
        "BackSpace" => Scancode::BACKSPACE,
        "Insert" => Scancode::INSERT,
        "Delete" => Scancode::DELETE,
        "PageUp" => Scancode::PAGEUP,
        "PageDown" => Scancode::PAGEDOWN,
        "Home" => Scancode::HOME,
        "End" => Scancode::END,
        "CapsLock" => Scancode::CAPSLOCK,
        "ScrollLock" => Scancode::SCROLLLOCK,
        "PrintScreen" => Scancode::PRINTSCREEN,
        "Pause" => Scancode::PAUSE,
        "NumLock" => Scancode::NUMLOCKCLEAR,
        "Clear" => Scancode::CLEAR,
        "Keypad0" => Scancode::KP_0,
        "Keypad1" => Scancode::KP_1,
        "Keypad2" => Scancode::KP_2,
        "Keypad3" => Scancode::KP_3,
        "Keypad4" => Scancode::KP_4,
        "Keypad5" => Scancode::KP_5,
        "Keypad6" => Scancode::KP_6,
        "Keypad7" => Scancode::KP_7,
        "Keypad8" => Scancode::KP_8,
        "Keypad9" => Scancode::KP_9,
        "KeypadDivide" => Scancode::KP_DIVIDE,
        "KeypadMultiply" => Scancode::KP_MULTIPLY,
        "KeypadSubtract" => Scancode::KP_MINUS,
        "KeypadAdd" => Scancode::KP_PLUS,
        "KeypadDecimal" => Scancode::KP_PERIOD,
        "KeypadEnter" => Scancode::KP_ENTER,
        "A" => Scancode::A,
        "B" => Scancode::B,
        "C" => Scancode::C,
        "D" => Scancode::D,
        "E" => Scancode::E,
        "F" => Scancode::F,
        "G" => Scancode::G,
        "H" => Scancode::H,
        "I" => Scancode::I,
        "J" => Scancode::J,
        "K" => Scancode::K,
        "L" => Scancode::L,
        "M" => Scancode::M,
        "N" => Scancode::N,
        "O" => Scancode::O,
        "P" => Scancode::P,
        "Q" => Scancode::Q,
        "R" => Scancode::R,
        "S" => Scancode::S,
        "T" => Scancode::T,
        "U" => Scancode::U,
        "V" => Scancode::V,
        "W" => Scancode::W,
        "X" => Scancode::X,
        "Y" => Scancode::Y,
        "Z" => Scancode::Z,
        "Number0" => Scancode::_0,
        "Number1" => Scancode::_1,
        "Number2" => Scancode::_2,
        "Number3" => Scancode::_3,
        "Number4" => Scancode::_4,
        "Number5" => Scancode::_5,
        "Number6" => Scancode::_6,
        "Number7" => Scancode::_7,
        "Number8" => Scancode::_8,
        "Number9" => Scancode::_9,
        "Tilde" => Scancode::GRAVE,
        "Grave" => Scancode::GRAVE,
        "Minus" => Scancode::MINUS,
        "Plus" => Scancode::EQUALS,
        "BracketLeft" => Scancode::LEFTBRACKET,
        "BracketRight" => Scancode::RIGHTBRACKET,
        "Semicolon" => Scancode::SEMICOLON,
        "Quote" => Scancode::APOSTROPHE,
        "Comma" => Scancode::COMMA,
        "Period" => Scancode::PERIOD,
        "Slash" => Scancode::SLASH,
        "BackSlash" => Scancode::BACKSLASH,
        _ => return None,
    })
}

/// The guest keyboard state. SDL scancodes are the keys' USB HID usages,
/// which the guest keyboard reports.
pub(super) fn sample(keys: &HashSet<Scancode>) -> KeyboardSample {
    let mut result = KeyboardSample::default();
    for &key in keys {
        let Some(usage) = usage(key) else {
            continue;
        };
        result.keys[usage / 64] |= 1u64 << (usage % 64);
        let modifier = match key {
            Scancode::LCTRL => Some(0),
            Scancode::LSHIFT => Some(1),
            Scancode::LALT => Some(2),
            Scancode::LGUI => Some(3),
            Scancode::RCTRL => Some(4),
            Scancode::RSHIFT => Some(5),
            Scancode::RALT => Some(6),
            Scancode::RGUI => Some(7),
            Scancode::CAPSLOCK => Some(8),
            Scancode::SCROLLLOCK => Some(9),
            Scancode::NUMLOCKCLEAR => Some(10),
            _ => None,
        };
        if key == Scancode::GRAVE {
            // The Grave key publishes both the non-US hash and grave HID usages.
            result.keys[0] |= 1 << 0x32;
        }
        if let Some(bit) = modifier {
            result.modifiers |= 1 << bit;
        }
    }
    result
}

/// The HID usage reported for a key: the keys from A to keypad period, F13 to
/// F24 and the modifiers. The key beside left shift reports usage 0x32 and the
/// non-US hash key reports backslash.
fn usage(key: Scancode) -> Option<usize> {
    match key {
        Scancode::NONUSBACKSLASH => Some(0x32),
        Scancode::NONUSHASH => Some(Scancode::BACKSLASH.0 as usize),
        Scancode(code @ (0x04..=0x31 | 0x33..=0x63 | 0x68..=0x73 | 0xE0..=0xE7)) => {
            Some(code as usize)
        }
        _ => None,
    }
}

/// Whether a key name is bindable; sentinels, Menu and F25 and above are excluded.
pub(super) fn supported_key(name: &str) -> bool {
    !high_function_key(name) && !matches!(name, "Unknown" | "Unbound" | "Count" | "Menu")
}

/// A profile key name that binds nothing: no key, or F25 and up, which no
/// keyboard SDL reads produces.
pub(super) fn unbound_key(name: &str) -> bool {
    matches!(name, "Unknown" | "Unbound") || high_function_key(name)
}

fn high_function_key(name: &str) -> bool {
    name.strip_prefix('F')
        .and_then(|number| number.parse::<u32>().ok())
        .is_some_and(|number| number >= 25)
}

// Numeric JSON profile bindings index this configuration key order.
pub(super) const KEY_NAMES: &[&str] = &[
    "Unknown",
    "ShiftLeft",
    "ShiftRight",
    "ControlLeft",
    "ControlRight",
    "AltLeft",
    "AltRight",
    "WinLeft",
    "WinRight",
    "Menu",
    "F1",
    "F2",
    "F3",
    "F4",
    "F5",
    "F6",
    "F7",
    "F8",
    "F9",
    "F10",
    "F11",
    "F12",
    "F13",
    "F14",
    "F15",
    "F16",
    "F17",
    "F18",
    "F19",
    "F20",
    "F21",
    "F22",
    "F23",
    "F24",
    "F25",
    "F26",
    "F27",
    "F28",
    "F29",
    "F30",
    "F31",
    "F32",
    "F33",
    "F34",
    "F35",
    "Up",
    "Down",
    "Left",
    "Right",
    "Enter",
    "Escape",
    "Space",
    "Tab",
    "BackSpace",
    "Insert",
    "Delete",
    "PageUp",
    "PageDown",
    "Home",
    "End",
    "CapsLock",
    "ScrollLock",
    "PrintScreen",
    "Pause",
    "NumLock",
    "Clear",
    "Keypad0",
    "Keypad1",
    "Keypad2",
    "Keypad3",
    "Keypad4",
    "Keypad5",
    "Keypad6",
    "Keypad7",
    "Keypad8",
    "Keypad9",
    "KeypadDivide",
    "KeypadMultiply",
    "KeypadSubtract",
    "KeypadAdd",
    "KeypadDecimal",
    "KeypadEnter",
    "A",
    "B",
    "C",
    "D",
    "E",
    "F",
    "G",
    "H",
    "I",
    "J",
    "K",
    "L",
    "M",
    "N",
    "O",
    "P",
    "Q",
    "R",
    "S",
    "T",
    "U",
    "V",
    "W",
    "X",
    "Y",
    "Z",
    "Number0",
    "Number1",
    "Number2",
    "Number3",
    "Number4",
    "Number5",
    "Number6",
    "Number7",
    "Number8",
    "Number9",
    "Tilde",
    "Grave",
    "Minus",
    "Plus",
    "BracketLeft",
    "BracketRight",
    "Semicolon",
    "Quote",
    "Comma",
    "Period",
    "Slash",
    "BackSlash",
    "Unbound",
    "Count",
];
