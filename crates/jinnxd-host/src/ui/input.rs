//! Frontend actions from keyboard keys and controller buttons, with repeat.
//!
//! Physical press edges start actions for the focused screen's context.
//! Held directions and text edits repeat after `REPEAT_DELAY`, then every
//! `REPEAT_INTERVAL`.
use crate::input::Scancode;
use crate::{
    input::Input,
    native_input::{NavigationEvent, PadButton},
};
use std::time::{Duration, Instant};

pub(crate) const REPEAT_DELAY: Duration = Duration::from_millis(400);
pub(crate) const REPEAT_INTERVAL: Duration = Duration::from_millis(100);
/// Between repeated pages and letters, so each can be seen.
const JUMP_INTERVAL: Duration = Duration::from_millis(250);

listed_enum! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Action {
    Back,
    Up,
    Down,
    Left,
    Right,
    Accept,
    /// West / F5: a screen-specific action.
    X,
    /// North / Tab: a screen-specific action.
    Y,
    /// The library's own actions, with or without a panel over it.
    Menu,
    Details,
    Favorite,
    /// The actions along the library's row.
    PreviousPage,
    NextPage,
    PreviousLetter,
    NextLetter,
    First,
    Last,
    /// F5 on the library.
    Refresh,
    PreviousGroup,
    NextGroup,
    Submit,
    Newline,
    Backspace,
    Delete,
    CaretLeft,
    CaretRight,
    CaretHome,
    CaretEnd,
    SelectLeft,
    SelectRight,
    SelectHome,
    SelectEnd,
    SelectAll,
    /// The pause chord over the inline keyboard or a game's controller
    /// screen: opens the menu and keeps the screen.
    PauseMenu,
}
}
const ACTIONS: usize = Action::ALL.len();
impl Action {
    const fn bit(self) -> u64 {
        1 << self as u64
    }
    /// The time between repeats of the held action, for an action that repeats.
    fn repeat_interval(self, context: InputContext) -> Option<Duration> {
        match self {
            // The library's lists change one at a time.
            Self::Up | Self::Down if context.library == LibraryInput::Row => None,
            Self::PreviousPage | Self::NextPage | Self::PreviousLetter | Self::NextLetter => {
                Some(JUMP_INTERVAL)
            }
            _ => self.repeats().then_some(REPEAT_INTERVAL),
        }
    }
    fn repeats(self) -> bool {
        matches!(
            self,
            Self::Up
                | Self::Down
                | Self::Left
                | Self::Right
                | Self::Backspace
                | Self::CaretLeft
                | Self::CaretRight
                | Self::SelectLeft
                | Self::SelectRight
        )
    }
}

/// Which of the library's own controls act.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum LibraryInput {
    /// Another screen has the input.
    #[default]
    None,
    /// The menu or a game's details show over the library.
    Panel,
    /// The row of tiles.
    Row,
}

/// What the focused screen accepts; it decides how held input maps to actions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct InputContext {
    pub text_entry: bool,
    /// An IME composition is open in the text field.
    pub composing: bool,
    /// L / R (and PageUp / PageDown) switch groups or pages.
    pub group_keys: bool,
    /// The inline keyboard is up over the running game.
    pub inline_keyboard: bool,
    /// The pause chord opens the pause menu over a screen the running game
    /// opened, which waits under the menu.
    pub chord_opens_menu: bool,
    pub library: LibraryInput,
}
impl InputContext {
    /// What Plus does when it is released.
    fn plus_action(&self) -> Option<Action> {
        if self.inline_keyboard {
            Some(Action::Submit)
        } else {
            (self.library != LibraryInput::None).then_some(Action::Details)
        }
    }
}

/// Keyboard keys the frontend reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Key {
    Escape,
    Up,
    Down,
    Left,
    Right,
    Enter,
    Tab,
    Space,
    F5,
    Backspace,
    Home,
    End,
    Delete,
    A,
    E,
    Q,
    X,
    PageUp,
    PageDown,
    Shift,
    Control,
}
impl Key {
    fn from_code(code: Scancode) -> Option<Self> {
        Some(match code {
            Scancode::ESCAPE => Self::Escape,
            Scancode::UP => Self::Up,
            Scancode::DOWN => Self::Down,
            Scancode::LEFT => Self::Left,
            Scancode::RIGHT => Self::Right,
            Scancode::RETURN | Scancode::KP_ENTER => Self::Enter,
            Scancode::TAB => Self::Tab,
            Scancode::SPACE => Self::Space,
            Scancode::F5 => Self::F5,
            Scancode::BACKSPACE => Self::Backspace,
            Scancode::HOME => Self::Home,
            Scancode::END => Self::End,
            Scancode::DELETE => Self::Delete,
            Scancode::A => Self::A,
            Scancode::E => Self::E,
            Scancode::Q => Self::Q,
            Scancode::X => Self::X,
            Scancode::PAGEUP => Self::PageUp,
            Scancode::PAGEDOWN => Self::PageDown,
            Scancode::LSHIFT | Scancode::RSHIFT => Self::Shift,
            Scancode::LCTRL | Scancode::RCTRL => Self::Control,
            _ => return None,
        })
    }
    const fn bit(self) -> u32 {
        1 << self as u32
    }
}
/// Keys that end an IME composition; they operate the frontend only after release.
const COMPOSITION_KEYS: u32 = Key::Escape.bit()
    | Key::Up.bit()
    | Key::Down.bit()
    | Key::Left.bit()
    | Key::Right.bit()
    | Key::Enter.bit()
    | Key::Tab.bit()
    | Key::Space.bit()
    | Key::Backspace.bit()
    | Key::Home.bit()
    | Key::End.bit()
    | Key::Delete.bit()
    | Key::A.bit()
    | Key::F5.bit();
const TRIGGERS: u16 = PadButton::LeftTrigger.bit() | PadButton::RightTrigger.bit();
const MODIFIER_KEYS: u32 = Key::Shift.bit() | Key::Control.bit();

pub(crate) struct UiInput {
    keys: u32,
    /// Pressed since the last poll, so a press and release between two polls still acts.
    tapped_keys: u32,
    /// Controls held at a screen reset wait for release before acting.
    blocked_keys: u32,
    pad: u16,
    tapped_pad: u16,
    blocked_pad: u16,
    chord: bool,
    held: u64,
    due: [Option<Instant>; ACTIONS],
    composition_release: bool,
    plus: PlusRelease,
    /// The pages of held triggers that have not turned yet: they turn when
    /// the trigger is released or has been held for `REPEAT_DELAY`.
    waiting_pages: u64,
}
impl Default for UiInput {
    fn default() -> Self {
        Self {
            keys: 0,
            tapped_keys: 0,
            blocked_keys: 0,
            pad: 0,
            tapped_pad: 0,
            blocked_pad: 0,
            chord: false,
            held: 0,
            due: [None; ACTIONS],
            composition_release: false,
            plus: PlusRelease::default(),
            waiting_pages: 0,
        }
    }
}
impl UiInput {
    pub fn key(&mut self, input: &Input) {
        match input {
            Input::Key(code, down) => {
                if let Some(key) = Key::from_code(*code) {
                    if *down {
                        self.tapped_keys |= key.bit() & !self.keys;
                        self.keys |= key.bit();
                    } else {
                        self.keys &= !key.bit();
                        self.blocked_keys &= !key.bit();
                    }
                }
            }
            Input::Focus(false) | Input::Capture(false) => self.release_keys(),
            _ => {}
        }
    }
    pub fn navigation(&mut self, event: NavigationEvent) {
        match event {
            NavigationEvent::Press(button) => {
                self.tapped_pad |= button.bit() & !self.pad;
                self.pad |= button.bit();
                // Both together start the pause chord and page nothing.
                if self.pad & TRIGGERS == TRIGGERS {
                    self.blocked_pad |= TRIGGERS;
                    self.waiting_pages = 0;
                }
            }
            NavigationEvent::Release(button) => {
                self.pad &= !button.bit();
                self.blocked_pad &= !button.bit();
            }
            NavigationEvent::PauseChord => self.chord = true,
            NavigationEvent::Reset => {
                self.pad = 0;
                self.tapped_pad = 0;
                self.blocked_pad = 0;
                self.plus = PlusRelease::default();
                self.waiting_pages = 0;
            }
        }
    }
    /// Typed text is not committed while Control is held (Control+A selects all).
    pub fn control_held(&self) -> bool {
        self.keys & Key::Control.bit() != 0
    }
    fn release_keys(&mut self) {
        self.keys = 0;
        self.tapped_keys = 0;
        self.blocked_keys = 0;
    }
    /// A screen that opens or closes waits for held controls to be released.
    pub fn clear(&mut self) {
        self.blocked_keys = self.keys & !MODIFIER_KEYS;
        self.blocked_pad = self.pad;
        self.tapped_keys = 0;
        self.tapped_pad = 0;
        self.chord = false;
        self.held = 0;
        self.composition_release = false;
        self.plus = PlusRelease::default();
        self.waiting_pages = 0;
    }
    /// Nothing is held, pressed or pending: a poll would emit nothing.
    pub fn idle(&self) -> bool {
        self.keys | self.tapped_keys == 0
            && self.held == 0
            && self.pad | self.tapped_pad == 0
            && !self.chord
            && !self.plus.held
            && !self.composition_release
    }
    /// Emits the actions that start now or repeat now.
    pub fn poll(&mut self, now: Instant, context: InputContext, mut emit: impl FnMut(Action)) {
        let tapped_keys = std::mem::take(&mut self.tapped_keys) & !self.blocked_keys;
        let tapped_pad = std::mem::take(&mut self.tapped_pad) & !self.blocked_pad;
        let keys = (self.keys | tapped_keys) & !self.blocked_keys;
        let pad = (self.pad | tapped_pad) & !self.blocked_pad;
        let mut pressed = 0;
        let mut started = 0;
        let composing = context.composing || self.composition_release;
        self.composition_release = composing && (context.composing || keys & COMPOSITION_KEYS != 0);
        if !composing {
            pressed |= keyboard_actions(keys, context);
            started |= keyboard_actions(tapped_keys | keys & MODIFIER_KEYS, context);
        }
        if std::mem::take(&mut self.chord) {
            let action = if context.chord_opens_menu {
                Action::PauseMenu.bit()
            } else {
                Action::Back.bit()
            };
            pressed |= action;
            started |= action;
        }
        pressed |= pad_actions(pad, context);
        started |= pad_actions(tapped_pad, context);
        self.waiting_pages |= pad_actions(tapped_pad & TRIGGERS, context);
        for (index, &action) in Action::ALL.iter().enumerate() {
            let waits = self.waiting_pages & action.bit() != 0;
            if pressed & action.bit() == 0 {
                if waits {
                    self.waiting_pages &= !action.bit();
                    emit(action);
                }
                continue;
            }
            let was_held = self.held & action.bit() != 0;
            let started = started & action.bit() != 0;
            let interval = action.repeat_interval(context);
            let repeat = self.due[index].is_some_and(|due| now >= due);
            if waits && (started || !repeat) {
                if started {
                    self.due[index] = Some(now + REPEAT_DELAY);
                }
                continue;
            }
            self.waiting_pages &= !action.bit();
            if started || interval.is_some() && (!was_held || repeat) {
                emit(action);
                self.due[index] = Some(
                    now + interval
                        .filter(|_| was_held && !started)
                        .unwrap_or(REPEAT_DELAY),
                );
            }
        }
        self.held = pressed;
        if let Some(action) = self.plus.update(
            pad & PadButton::Plus.bit() != 0,
            (self.pad | tapped_pad) & TRIGGERS != 0,
            context.plus_action(),
        ) {
            emit(action);
        }
    }
}

fn keyboard_actions(keys: u32, context: InputContext) -> u64 {
    let down = |key: Key| keys & key.bit() != 0;
    let text = context.text_entry;
    let control = down(Key::Control);
    let shift = down(Key::Shift);
    let row = context.library == LibraryInput::Row;
    let library = context.library != LibraryInput::None;
    let mut actions = 0;
    let mut add = |condition: bool, action: Action| {
        if condition {
            actions |= action.bit();
        }
    };
    add(down(Key::Escape), Action::Back);
    add(down(Key::Up), Action::Up);
    add(down(Key::Down), Action::Down);
    let caret = text && control;
    add(
        down(Key::Left),
        match (caret, shift) {
            (false, _) => Action::Left,
            (true, false) => Action::CaretLeft,
            (true, true) => Action::SelectLeft,
        },
    );
    add(
        down(Key::Right),
        match (caret, shift) {
            (false, _) => Action::Right,
            (true, false) => Action::CaretRight,
            (true, true) => Action::SelectRight,
        },
    );
    add(
        down(Key::Enter),
        match (text, shift) {
            (false, _) => Action::Accept,
            (true, false) => Action::Submit,
            (true, true) => Action::Newline,
        },
    );
    add(
        down(Key::Tab),
        if library { Action::Menu } else { Action::Y },
    );
    add(library && down(Key::Space), Action::Details);
    add(library && down(Key::X), Action::Favorite);
    for (key, action) in [
        (Key::PageUp, Action::PreviousPage),
        (Key::PageDown, Action::NextPage),
        (Key::Q, Action::PreviousLetter),
        (Key::E, Action::NextLetter),
        (Key::Home, Action::First),
        (Key::End, Action::Last),
    ] {
        add(row && down(key), action);
    }
    add(text && down(Key::Backspace), Action::Backspace);
    add(
        text && down(Key::Home),
        if shift {
            Action::SelectHome
        } else {
            Action::CaretHome
        },
    );
    add(
        text && down(Key::End),
        if shift {
            Action::SelectEnd
        } else {
            Action::CaretEnd
        },
    );
    add(text && down(Key::Delete), Action::Delete);
    add(text && control && down(Key::A), Action::SelectAll);
    // F5 maps to X; text entry ignores X, so only West deletes there.
    add(down(Key::F5), if row { Action::Refresh } else { Action::X });
    add(
        context.group_keys && down(Key::PageUp),
        Action::PreviousGroup,
    );
    add(context.group_keys && down(Key::PageDown), Action::NextGroup);
    actions
}

fn pad_actions(pad: u16, context: InputContext) -> u64 {
    let down = |button: PadButton| pad & button.bit() != 0;
    let text = context.text_entry;
    let row = context.library == LibraryInput::Row;
    let library = context.library != LibraryInput::None;
    let shoulder = |group, letter, caret| {
        if context.group_keys {
            Some(group)
        } else if row {
            Some(letter)
        } else {
            text.then_some(caret)
        }
    };
    let mut actions = 0;
    for (button, action) in [
        (PadButton::Up, Some(Action::Up)),
        (PadButton::Down, Some(Action::Down)),
        (PadButton::Left, Some(Action::Left)),
        (PadButton::Right, Some(Action::Right)),
        (PadButton::South, Some(Action::Accept)),
        (PadButton::East, Some(Action::Back)),
        (
            PadButton::West,
            Some(if text {
                Action::Backspace
            } else if library {
                Action::Favorite
            } else {
                Action::X
            }),
        ),
        (PadButton::North, (!library).then_some(Action::Y)),
        (
            PadButton::LeftShoulder,
            shoulder(
                Action::PreviousGroup,
                Action::PreviousLetter,
                Action::CaretLeft,
            ),
        ),
        (
            PadButton::RightShoulder,
            shoulder(Action::NextGroup, Action::NextLetter, Action::CaretRight),
        ),
        (PadButton::LeftTrigger, row.then_some(Action::PreviousPage)),
        (PadButton::RightTrigger, row.then_some(Action::NextPage)),
        (PadButton::Minus, library.then_some(Action::Menu)),
    ] {
        if let Some(action) = action.filter(|_| down(button)) {
            actions |= action.bit();
        }
    }
    actions
}

/// Plus acts on release, unless a trigger was held at any time during the press (Plus and both
/// triggers are the pause chord). A press that began on a screen where Plus does something else
/// does nothing.
#[derive(Default)]
struct PlusRelease {
    held: bool,
    /// What the release does.
    armed: Option<Action>,
}
impl PlusRelease {
    /// The action of a release now; `action` is what Plus does on the focused screen.
    fn update(&mut self, plus: bool, trigger: bool, action: Option<Action>) -> Option<Action> {
        if plus {
            if !self.held {
                self.held = true;
                self.armed = action;
            }
            if trigger || self.armed != action {
                self.armed = None;
            }
            return None;
        }
        let released = std::mem::take(self);
        released
            .armed
            .filter(|_| !trigger && released.armed == action)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn poll(input: &mut UiInput, at: Instant, context: InputContext) -> Vec<Action> {
        let mut actions = Vec::new();
        input.poll(at, context, |action| actions.push(action));
        actions
    }
    fn key(input: &mut UiInput, code: Scancode, down: bool) {
        input.key(&Input::Key(code, down));
    }
    #[test]
    fn held_directions_repeat_after_delay_at_the_same_interval() {
        let text = InputContext {
            text_entry: true,
            ..Default::default()
        };
        let start = Instant::now();
        let mut input = UiInput::default();
        key(&mut input, Scancode::DOWN, true);
        assert_eq!(
            poll(&mut input, start, InputContext::default()),
            [Action::Down]
        );
        assert!(
            poll(
                &mut input,
                start + REPEAT_DELAY - Duration::from_millis(1),
                InputContext::default()
            )
            .is_empty()
        );
        let first = start + REPEAT_DELAY;
        assert_eq!(
            poll(&mut input, first, InputContext::default()),
            [Action::Down]
        );
        assert!(
            poll(
                &mut input,
                first + REPEAT_INTERVAL - Duration::from_millis(1),
                InputContext::default()
            )
            .is_empty()
        );
        assert_eq!(
            poll(&mut input, first + REPEAT_INTERVAL, InputContext::default()),
            [Action::Down]
        );
        key(&mut input, Scancode::DOWN, false);
        assert!(
            poll(
                &mut input,
                first + 10 * REPEAT_INTERVAL,
                InputContext::default()
            )
            .is_empty()
        );
        // Backspace from West repeats in text entry; Accept never repeats.
        input.navigation(NavigationEvent::Press(PadButton::West));
        input.navigation(NavigationEvent::Press(PadButton::South));
        assert_eq!(
            poll(&mut input, start, text),
            [Action::Accept, Action::Backspace]
        );
        assert_eq!(
            poll(&mut input, start + REPEAT_DELAY, text),
            [Action::Backspace]
        );
    }
    #[test]
    fn a_tap_between_polls_acts_once_and_the_chord_maps_by_context() {
        let now = Instant::now();
        let mut input = UiInput::default();
        key(&mut input, Scancode::ESCAPE, true);
        key(&mut input, Scancode::ESCAPE, false);
        assert_eq!(
            poll(&mut input, now, InputContext::default()),
            [Action::Back]
        );
        assert!(poll(&mut input, now, InputContext::default()).is_empty());
        input.navigation(NavigationEvent::PauseChord);
        let game_screen = InputContext {
            chord_opens_menu: true,
            ..Default::default()
        };
        assert_eq!(poll(&mut input, now, game_screen), [Action::PauseMenu]);
        input.navigation(NavigationEvent::PauseChord);
        assert_eq!(
            poll(&mut input, now, InputContext::default()),
            [Action::Back]
        );
    }
    #[test]
    fn held_enter_acts_once_across_text_entry_transitions() {
        let now = Instant::now();
        let plain = InputContext::default();
        let text = InputContext {
            text_entry: true,
            ..plain
        };
        let mut input = UiInput::default();
        key(&mut input, Scancode::RETURN, true);
        assert_eq!(poll(&mut input, now, plain), [Action::Accept]);
        for context in [text, plain, text, plain] {
            key(&mut input, Scancode::RETURN, true);
            assert!(poll(&mut input, now + REPEAT_DELAY, context).is_empty());
        }
        key(&mut input, Scancode::RETURN, false);
        key(&mut input, Scancode::RETURN, true);
        assert_eq!(poll(&mut input, now, text), [Action::Submit]);
        assert!(poll(&mut input, now, plain).is_empty());
        key(&mut input, Scancode::RETURN, false);
        key(&mut input, Scancode::RETURN, true);
        assert_eq!(poll(&mut input, now, plain), [Action::Accept]);
    }
    #[test]
    fn screen_clear_blocks_held_controls_until_release() {
        let now = Instant::now();
        let context = InputContext::default();
        let mut input = UiInput::default();
        key(&mut input, Scancode::RETURN, true);
        key(&mut input, Scancode::DOWN, true);
        input.navigation(NavigationEvent::Press(PadButton::South));
        assert_eq!(
            poll(&mut input, now, context),
            [Action::Down, Action::Accept]
        );
        input.clear();
        key(&mut input, Scancode::RETURN, true);
        input.navigation(NavigationEvent::Press(PadButton::South));
        assert!(poll(&mut input, now + REPEAT_DELAY, context).is_empty());
        key(&mut input, Scancode::RETURN, false);
        key(&mut input, Scancode::DOWN, false);
        input.navigation(NavigationEvent::Release(PadButton::South));
        key(&mut input, Scancode::RETURN, true);
        assert_eq!(poll(&mut input, now, context), [Action::Accept]);
        key(&mut input, Scancode::RETURN, false);
        poll(&mut input, now, context);
        input.navigation(NavigationEvent::Press(PadButton::South));
        assert_eq!(poll(&mut input, now, context), [Action::Accept]);
    }
    #[test]
    fn composition_keys_act_only_after_release() {
        let now = Instant::now();
        let mut input = UiInput::default();
        let composing = InputContext {
            text_entry: true,
            composing: true,
            ..Default::default()
        };
        let committed = InputContext {
            composing: false,
            ..composing
        };
        key(&mut input, Scancode::RETURN, true);
        assert!(poll(&mut input, now, composing).is_empty());
        // The Enter that committed the composition is still held.
        assert!(poll(&mut input, now, committed).is_empty());
        key(&mut input, Scancode::RETURN, false);
        assert!(poll(&mut input, now, committed).is_empty());
        key(&mut input, Scancode::RETURN, true);
        assert_eq!(poll(&mut input, now, committed), [Action::Submit]);
    }
    #[test]
    fn plus_release_submits_inline_unless_a_trigger_joined() {
        let now = Instant::now();
        let inline = InputContext {
            inline_keyboard: true,
            text_entry: true,
            ..Default::default()
        };
        let mut input = UiInput::default();
        input.navigation(NavigationEvent::Press(PadButton::Plus));
        assert!(poll(&mut input, now, inline).is_empty());
        input.navigation(NavigationEvent::Release(PadButton::Plus));
        assert_eq!(poll(&mut input, now, inline), [Action::Submit]);
        input.navigation(NavigationEvent::Press(PadButton::Plus));
        poll(&mut input, now, inline);
        input.navigation(NavigationEvent::Press(PadButton::LeftTrigger));
        poll(&mut input, now, inline);
        input.navigation(NavigationEvent::Release(PadButton::LeftTrigger));
        input.navigation(NavigationEvent::Release(PadButton::Plus));
        assert!(poll(&mut input, now, inline).is_empty());
    }
    #[test]
    fn the_library_takes_plus_on_release_and_lists_do_not_repeat() {
        let now = Instant::now();
        let row = InputContext {
            library: LibraryInput::Row,
            ..Default::default()
        };
        let mut input = UiInput::default();
        input.navigation(NavigationEvent::Press(PadButton::Plus));
        assert!(poll(&mut input, now, row).is_empty());
        input.navigation(NavigationEvent::Release(PadButton::Plus));
        assert_eq!(poll(&mut input, now, row), [Action::Details]);
        input.navigation(NavigationEvent::Press(PadButton::Down));
        assert_eq!(poll(&mut input, now, row), [Action::Down]);
        assert!(poll(&mut input, now + REPEAT_DELAY, row).is_empty());
    }
    #[test]
    fn a_trigger_pages_alone_but_not_as_part_of_the_pause_chord() {
        let now = Instant::now();
        let row = InputContext {
            library: LibraryInput::Row,
            ..Default::default()
        };
        let (left, right) = (PadButton::LeftTrigger, PadButton::RightTrigger);
        let mut input = UiInput::default();
        input.navigation(NavigationEvent::Press(right));
        assert!(poll(&mut input, now, row).is_empty());
        input.navigation(NavigationEvent::Release(right));
        assert_eq!(poll(&mut input, now, row), [Action::NextPage]);

        input.navigation(NavigationEvent::Press(right));
        assert!(poll(&mut input, now, row).is_empty());
        for held in [REPEAT_DELAY, REPEAT_DELAY + JUMP_INTERVAL] {
            assert_eq!(poll(&mut input, now + held, row), [Action::NextPage]);
        }
        input.navigation(NavigationEvent::Release(right));
        assert!(poll(&mut input, now + REPEAT_DELAY * 3, row).is_empty());

        for event in [
            NavigationEvent::Press(right),
            NavigationEvent::Press(left),
            NavigationEvent::Release(right),
            NavigationEvent::Release(left),
        ] {
            input.navigation(event);
            assert!(poll(&mut input, now + REPEAT_DELAY * 4, row).is_empty());
        }
    }
}
