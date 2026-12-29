//! The library's hints: the button or key of an action on the device in use.
use super::input::Action;
use std::fmt::Write;

/// What the player used last.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Device {
    Keyboard,
    Controller,
    /// A finger: hints name no button, and what they stand for is a button.
    Touch,
}
impl Device {
    fn button(self, action: Action) -> Option<&'static str> {
        let (key, button) = match action {
            Action::Accept => ("Enter", "A"),
            Action::Back => ("Esc", "B"),
            Action::Favorite => ("X", "X"),
            Action::Details => ("Space", "+"),
            Action::Menu => ("Tab", "\u{2212}"),
            Action::PreviousPage => ("PgUp", "ZL"),
            Action::NextPage => ("PgDn", "ZR"),
            Action::PreviousLetter => ("Q", "L"),
            Action::NextLetter => ("E", "R"),
            _ => return None,
        };
        match self {
            Self::Keyboard => Some(key),
            Self::Controller => Some(button),
            Self::Touch => None,
        }
    }
    /// Writes the button of `action`, or nothing for a finger.
    pub(super) fn write_button(self, out: &mut String, action: Action) {
        let Some(name) = self.button(action) else {
            return;
        };
        let class = match self {
            Self::Keyboard => "prompt-key",
            _ if name.chars().count() == 1 => "prompt-pad",
            _ => "prompt-pad prompt-wide",
        };
        write!(out, "<span class=\"{class}\">{name}</span>").expect("String formatting");
    }
}
