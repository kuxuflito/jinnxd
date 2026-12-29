//! Editable controller bindings and keyboard shortcuts. Each entry identifies
//! a setup or `window.hotkeys` field, its group, label, capture kind and choices.
use crate::native_input::{CaptureKind, binding_keys, pad_buttons};
use crate::ui::markup::spaced;
use serde_json::{Map, Value};

/// How a binding is captured and what it holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Key,
    Button,
    Stick,
    /// Off or On; chosen from the list, never captured.
    Toggle,
}
impl Kind {
    /// What a capture of this binding listens for; a toggle has none.
    pub(super) fn capture(self) -> Option<CaptureKind> {
        match self {
            Self::Key => Some(CaptureKind::Key),
            Self::Button => Some(CaptureKind::Button),
            Self::Stick => Some(CaptureKind::Stick),
            Self::Toggle => None,
        }
    }
    /// The value Clear sets.
    pub(super) fn cleared(self) -> &'static str {
        if self == Self::Toggle { FALSE } else { UNBOUND }
    }
}

pub(super) const UNBOUND: &str = "Unbound";
const UNKNOWN: &str = "Unknown";
const FALSE: &str = "false";
const TRUE: &str = "true";
/// Never a shortcut: Esc leaves the game for the menu.
const ESCAPE: &str = "Escape";

/// One leaf the sheet edits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Entry {
    /// The leaf's dotted path in the setup body or the shortcuts.
    pub(super) key: &'static str,
    pub(super) group: &'static str,
    pub(super) label: &'static str,
    pub(super) kind: Kind,
}
/// A leaf with its value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Binding {
    pub(super) entry: Entry,
    pub(super) value: String,
}

const FACE: &str = "Face and menu";
const SHOULDERS: &str = "Shoulders";
/// The face buttons, in the order guided setup walks them.
pub(super) const FACE_BUTTONS: [&str; 4] = [
    "right_joycon.button_a",
    "right_joycon.button_b",
    "right_joycon.button_x",
    "right_joycon.button_y",
];

/// Controller binding order: face and menu, D-pad, then each
/// side's shoulders and stick. Its buttons are keys on the keyboard.
fn player(keyboard: bool) -> Vec<Entry> {
    let button = if keyboard { Kind::Key } else { Kind::Button };
    let entry = |key, group, label, kind| Entry {
        key,
        group,
        label,
        kind,
    };
    let mut entries: Vec<Entry> = FACE_BUTTONS
        .into_iter()
        .zip(["A", "B", "X", "Y"])
        .map(|(key, label)| entry(key, FACE, label, button))
        .collect();
    entries.extend([
        entry("right_joycon.button_plus", FACE, "+", button),
        entry("left_joycon.button_minus", FACE, "−", button),
        entry("left_joycon.dpad_up", "D-pad", "Dpad Up", button),
        entry("left_joycon.dpad_down", "D-pad", "Dpad Down", button),
        entry("left_joycon.dpad_left", "D-pad", "Dpad Left", button),
        entry("left_joycon.dpad_right", "D-pad", "Dpad Right", button),
    ]);
    for (shoulders, stick) in [
        (
            [
                ("left_joycon.button_l", "L"),
                ("left_joycon.button_zl", "ZL"),
                ("left_joycon.button_sl", "left SL"),
                ("left_joycon.button_sr", "left SR"),
            ],
            LEFT_STICK,
        ),
        (
            [
                ("right_joycon.button_r", "R"),
                ("right_joycon.button_zr", "ZR"),
                ("right_joycon.button_sl", "right SL"),
                ("right_joycon.button_sr", "right SR"),
            ],
            RIGHT_STICK,
        ),
    ] {
        entries.extend(shoulders.map(|(key, label)| entry(key, SHOULDERS, label, button)));
        let leaves = if keyboard {
            &stick.keys[..]
        } else {
            &stick.pad[..]
        };
        entries.extend(
            leaves
                .iter()
                .map(|&(key, label, kind)| entry(key, stick.group, label, kind)),
        );
        entries.push(entry(stick.click, stick.group, "Stick click", button));
    }
    entries
}
/// A stick's leaves: moved by four keys on the keyboard, read from a pad's
/// stick elsewhere.
struct Stick {
    group: &'static str,
    keys: [(&'static str, &'static str, Kind); 4],
    pad: [(&'static str, &'static str, Kind); 4],
    click: &'static str,
}
const LEFT_STICK: Stick = Stick {
    group: "Left stick",
    keys: [
        ("left_joycon_stick.stick_up", "Move Up", Kind::Key),
        ("left_joycon_stick.stick_down", "Move Down", Kind::Key),
        ("left_joycon_stick.stick_left", "Move Left", Kind::Key),
        ("left_joycon_stick.stick_right", "Move Right", Kind::Key),
    ],
    pad: [
        ("left_joycon_stick.joystick", "Stick source", Kind::Stick),
        (
            "left_joycon_stick.invert_stick_x",
            "Invert horizontal",
            Kind::Toggle,
        ),
        (
            "left_joycon_stick.invert_stick_y",
            "Invert vertical",
            Kind::Toggle,
        ),
        (
            "left_joycon_stick.rotate90_cw",
            "Rotate clockwise",
            Kind::Toggle,
        ),
    ],
    click: "left_joycon_stick.stick_button",
};
const RIGHT_STICK: Stick = Stick {
    group: "Right stick",
    keys: [
        ("right_joycon_stick.stick_up", "Move Up", Kind::Key),
        ("right_joycon_stick.stick_down", "Move Down", Kind::Key),
        ("right_joycon_stick.stick_left", "Move Left", Kind::Key),
        ("right_joycon_stick.stick_right", "Move Right", Kind::Key),
    ],
    pad: [
        ("right_joycon_stick.joystick", "Stick source", Kind::Stick),
        (
            "right_joycon_stick.invert_stick_x",
            "Invert horizontal",
            Kind::Toggle,
        ),
        (
            "right_joycon_stick.invert_stick_y",
            "Invert vertical",
            Kind::Toggle,
        ),
        (
            "right_joycon_stick.rotate90_cw",
            "Rotate clockwise",
            Kind::Toggle,
        ),
    ],
    click: "right_joycon_stick.stick_button",
};

pub(super) const SHORTCUTS_GROUP: &str = "Keyboard shortcuts";
/// Shortcuts in display order, followed by Hold for turbo.
const SHORTCUTS: [(&str, &str); 14] = [
    ("show_ui", "Open menu"),
    ("pause", "Pause / resume"),
    ("screenshot", "Screenshot"),
    ("toggle_mute", "Mute / unmute"),
    ("volume_up", "Volume up"),
    ("volume_down", "Volume down"),
    ("turbo_mode", "Turbo"),
    ("toggle_vsync_mode", "Cycle VSync"),
    ("res_scale_up", "Resolution scale up"),
    ("res_scale_down", "Resolution scale down"),
    ("custom_vsync_interval_increment", "Frame limit up"),
    ("custom_vsync_interval_decrement", "Frame limit down"),
    ("toggle_docked_mode", "Console mode"),
    ("toggle_fullscreen", "Full screen"),
];
fn shortcuts() -> Vec<Entry> {
    let mut entries: Vec<Entry> = SHORTCUTS
        .into_iter()
        .map(|(key, label)| Entry {
            key,
            group: SHORTCUTS_GROUP,
            label,
            kind: Kind::Key,
        })
        .collect();
    entries.push(Entry {
        key: "turbo_mode_while_held",
        group: SHORTCUTS_GROUP,
        label: "Hold for turbo",
        kind: Kind::Toggle,
    });
    entries
}

/// What the sheet edits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Table {
    /// A controller's setup; `keyboard` for the keyboard's.
    Player {
        keyboard: bool,
    },
    Shortcuts,
}
impl Table {
    /// The bindings of `document`, a setup body or the shortcuts.
    pub(super) fn read(self, document: &Value) -> Vec<Binding> {
        let entries = match self {
            Self::Player { keyboard } => player(keyboard),
            Self::Shortcuts => shortcuts(),
        };
        entries
            .into_iter()
            .map(|entry| Binding {
                value: read(document, entry),
                entry,
            })
            .collect()
    }
    /// The values `entry` may take, Unbound first.
    pub(super) fn options(self, entry: &Entry) -> Vec<&'static str> {
        match entry.kind {
            Kind::Key => std::iter::once(UNBOUND)
                .chain(binding_keys().filter(|&key| self != Self::Shortcuts || key != ESCAPE))
                .collect(),
            Kind::Button => std::iter::once(UNBOUND)
                .chain(pad_buttons().iter().copied())
                .collect(),
            Kind::Stick => vec![UNBOUND, "Left", "Right"],
            Kind::Toggle => vec![FALSE, TRUE],
        }
    }
}

/// A leaf's value as text: a flag reads "true" or "false", a missing leaf
/// as Unbound or Off.
fn read(document: &Value, entry: Entry) -> String {
    let leaf = entry
        .key
        .split('.')
        .try_fold(document, |node, part| node.get(part));
    match leaf {
        Some(Value::Bool(on)) => if *on { TRUE } else { FALSE }.to_owned(),
        Some(Value::String(value)) => value.clone(),
        _ => entry.kind.cleared().to_owned(),
    }
}
/// Sets `entry`'s leaf of `document` to `value`, creating the sections on
/// its path.
pub(super) fn write(document: &mut Value, entry: &Entry, value: &str) {
    let mut node = document;
    let (path, leaf) = entry
        .key
        .rsplit_once('.')
        .map_or(("", entry.key), |(path, leaf)| (path, leaf));
    for part in path.split('.').filter(|part| !part.is_empty()) {
        if !node.get(part).is_some_and(Value::is_object) {
            node[part] = Value::Object(Map::new());
        }
        node = &mut node[part];
    }
    node[leaf] = if entry.kind == Kind::Toggle {
        Value::Bool(value == TRUE)
    } else {
        Value::String(value.to_owned())
    };
}

/// Tilde and Grave are one key.
pub(super) fn normalize_key(key: &str) -> &str {
    if key == "Tilde" { "Grave" } else { key }
}
/// `value` names the same input as `other` for a binding of `kind`.
pub(super) fn same_input(kind: Kind, value: &str, other: &str) -> bool {
    if kind == Kind::Key {
        normalize_key(value) == normalize_key(other)
    } else {
        value == other
    }
}
/// Finds other bindings using `value` for the same input kind. Unbound,
/// Unknown and toggles are never considered duplicates.
pub(super) fn duplicates<'a>(
    bindings: &'a [Binding],
    binding: &Entry,
    value: &str,
) -> Vec<&'a Binding> {
    if binding.kind == Kind::Toggle || value == UNBOUND || value == UNKNOWN {
        return Vec::new();
    }
    bindings
        .iter()
        .filter(|other| {
            other.entry.key != binding.key
                && other.entry.kind == binding.kind
                && same_input(binding.kind, &other.value, value)
        })
        .collect()
}

/// How a value is shown: Not assigned, Off and On, else its name spaced.
pub(super) fn value_label(kind: Kind, value: &str) -> String {
    match (kind, value) {
        (_, UNBOUND) => "Not assigned".into(),
        (Kind::Toggle, FALSE) => "Off".into(),
        (Kind::Toggle, TRUE) => "On".into(),
        _ => spaced(value),
    }
}

/// The face button positions of a controller's layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Layout {
    /// A on the right, B at the bottom, as the guest's.
    Nintendo,
    /// A at the bottom, B on the right.
    Xbox,
}
/// The physical input a button value names: its face position on a
/// connected controller.
pub(super) fn physical_input(kind: Kind, value: &str, layout: Option<Layout>) -> String {
    let position =
        match (kind, layout, value) {
            (Kind::Button, Some(Layout::Nintendo), "A")
            | (Kind::Button, Some(Layout::Xbox), "B") => "Right",
            (Kind::Button, Some(Layout::Nintendo), "B")
            | (Kind::Button, Some(Layout::Xbox), "A") => "Bottom",
            (Kind::Button, Some(Layout::Nintendo), "X")
            | (Kind::Button, Some(Layout::Xbox), "Y") => "Top",
            (Kind::Button, Some(Layout::Nintendo), "Y")
            | (Kind::Button, Some(Layout::Xbox), "X") => "Left",
            _ => return value_label(kind, value),
        };
    format!("{position} face · {value}")
}

/// The part of the controller diagram highlighted by a binding.
pub(super) fn diagram_part(key: &str) -> Option<&'static str> {
    Some(match key {
        "right_joycon.button_a" => "A",
        "right_joycon.button_b" => "B",
        "right_joycon.button_x" => "X",
        "right_joycon.button_y" => "Y",
        "right_joycon.button_plus" => "Plus",
        "left_joycon.button_minus" => "Minus",
        "left_joycon.button_l" | "left_joycon.button_zl" => "L",
        "right_joycon.button_r" | "right_joycon.button_zr" => "R",
        _ if key.starts_with("left_joycon.dpad_") => "Dpad",
        _ if key.starts_with("left_joycon_stick.") => "LS",
        _ if key.starts_with("right_joycon_stick.") => "RS",
        _ => return None,
    })
}
