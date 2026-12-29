use crate::input::Scancode;
use crate::native_input::{ShortcutKeys, WindowInput};
use serde::{Deserialize, Serialize};
use std::{sync::Arc, time::Duration};

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum CursorMode {
    Never,
    #[default]
    OnIdle,
    Always,
}
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum FocusLostAction {
    #[default]
    DoNothing,
    BlockInput,
    MuteAudio,
    BlockInputAndMuteAudio,
    PauseEmulation,
}
/// Whether the window opens in full screen. Settings store On and Off as
/// `true` and `false`, Automatic as none.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(from = "Option<bool>", into = "Option<bool>")]
pub enum StartFullscreen {
    /// Full screen inside gamescope, such as Steam's game mode, which shows
    /// the focused window over the whole display anyway; a window elsewhere.
    #[default]
    Automatic,
    On,
    Off,
}
impl StartFullscreen {
    /// Whether the window opens in full screen here.
    pub(crate) fn opens_fullscreen(self) -> bool {
        match self {
            Self::Automatic => crate::platform::inside_gamescope(),
            Self::On => true,
            Self::Off => false,
        }
    }
}
impl From<Option<bool>> for StartFullscreen {
    fn from(stored: Option<bool>) -> Self {
        match stored {
            None => Self::Automatic,
            Some(true) => Self::On,
            Some(false) => Self::Off,
        }
    }
}
impl From<StartFullscreen> for Option<bool> {
    fn from(start: StartFullscreen) -> Self {
        match start {
            StartFullscreen::Automatic => None,
            StartFullscreen::On => Some(true),
            StartFullscreen::Off => Some(false),
        }
    }
}
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct WindowPolicy {
    pub display: Option<u32>,
    pub exclusive_fullscreen: bool,
    pub exclusive_width: u32,
    pub exclusive_height: u32,
    pub(crate) cursor: CursorMode,
    pub focus_lost: FocusLostAction,
    #[serde(skip)]
    pub mouse_enabled: bool,
}
impl Default for WindowPolicy {
    fn default() -> Self {
        Self {
            display: None,
            exclusive_fullscreen: false,
            exclusive_width: 1920,
            exclusive_height: 1080,
            cursor: CursorMode::OnIdle,
            focus_lost: FocusLostAction::DoNothing,
            mouse_enabled: false,
        }
    }
}
impl WindowPolicy {
    pub fn cursor_visible(&self, inside: bool, idle: Duration) -> bool {
        !inside
            || match self.cursor {
                CursorMode::Never => true,
                CursorMode::OnIdle => !self.mouse_enabled && idle < Duration::from_secs(5),
                CursorMode::Always => false,
            }
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Hotkey(pub Option<Scancode>);
impl Serialize for Hotkey {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self.0 {
            None => serializer.serialize_str("Unbound"),
            Some(key) => {
                serializer.serialize_str(crate::native_input::hotkey_name(key).unwrap_or("Unbound"))
            }
        }
    }
}
impl<'de> Deserialize<'de> for Hotkey {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = serde_json::Value::deserialize(deserializer)?;
        crate::native_input::parse_hotkey(&value)
            .map(Self)
            .map_err(serde::de::Error::custom)
    }
}
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct HotkeyBindings {
    pub toggle_vsync_mode: Hotkey,
    pub screenshot: Hotkey,
    /// Opens the frontend's menu over the game.
    pub show_ui: Hotkey,
    pub pause: Hotkey,
    pub toggle_mute: Hotkey,
    pub res_scale_up: Hotkey,
    pub res_scale_down: Hotkey,
    pub volume_up: Hotkey,
    pub volume_down: Hotkey,
    pub custom_vsync_interval_increment: Hotkey,
    pub custom_vsync_interval_decrement: Hotkey,
    pub turbo_mode: Hotkey,
    /// Docks or undocks the console.
    pub toggle_docked_mode: Hotkey,
    /// Enters or leaves full screen. The window's event thread takes it, in
    /// the library and the menus as well as in a game, so it is not among
    /// the game's shortcuts.
    pub toggle_fullscreen: Hotkey,
    pub turbo_mode_while_held: bool,
}
impl Default for HotkeyBindings {
    fn default() -> Self {
        Self {
            toggle_vsync_mode: Hotkey(Some(Scancode::F1)),
            screenshot: Hotkey(Some(Scancode::F8)),
            show_ui: Hotkey(Some(Scancode::F4)),
            pause: Hotkey(Some(Scancode::F5)),
            toggle_mute: Hotkey(Some(Scancode::F2)),
            res_scale_up: Hotkey(None),
            res_scale_down: Hotkey(None),
            volume_up: Hotkey(None),
            volume_down: Hotkey(None),
            custom_vsync_interval_increment: Hotkey(None),
            custom_vsync_interval_decrement: Hotkey(None),
            turbo_mode: Hotkey(None),
            toggle_docked_mode: Hotkey(Some(Scancode::F10)),
            toggle_fullscreen: Hotkey(Some(Scancode::F11)),
            turbo_mode_while_held: false,
        }
    }
}
impl HotkeyBindings {
    /// Each shortcut with its key: of two shortcuts on one key,
    /// the first fires.
    fn shortcuts(&self) -> [(Shortcut, Hotkey); SHORTCUTS] {
        [
            (Shortcut::ShowUi, self.show_ui),
            (Shortcut::Pause, self.pause),
            (Shortcut::Screenshot, self.screenshot),
            (Shortcut::ToggleMute, self.toggle_mute),
            (Shortcut::VolumeUp, self.volume_up),
            (Shortcut::VolumeDown, self.volume_down),
            (Shortcut::Turbo, self.turbo_mode),
            (Shortcut::ToggleVsync, self.toggle_vsync_mode),
            (Shortcut::ResolutionUp, self.res_scale_up),
            (Shortcut::ResolutionDown, self.res_scale_down),
            (Shortcut::RefreshUp, self.custom_vsync_interval_increment),
            (Shortcut::RefreshDown, self.custom_vsync_interval_decrement),
            (Shortcut::ToggleDockedMode, self.toggle_docked_mode),
        ]
    }
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HostAction {
    Pause(bool),
    Mute(bool),
    ToggleMute,
    VolumeDelta(f32),
    ResolutionScaleDelta(i32),
    ToggleVsync,
    RefreshRateDelta(i32),
    Turbo(bool),
    Capture,
    /// Docked when true, handheld otherwise.
    DockedMode(bool),
}
pub type ActionSink = Arc<dyn Fn(HostAction) -> Result<(), String> + Send + Sync>;
/// The window's shortcuts: each fires on its
/// key's press, several in one update, and none while the window is unfocused
/// or the frontend captures input. After that, after a guest attaches and
/// after the shortcuts change, nothing fires until every key is released.
#[derive(Default)]
pub(crate) struct Controls {
    paused: bool,
    muted: bool,
    turbo: bool,
    focus_paused: bool,
    focus_muted: bool,
    previous_focus: Option<bool>,
    /// Every key was released since the shortcuts last started over.
    ready: bool,
    /// The shortcuts held at the last update, as `Shortcut` bits.
    held: u16,
    /// The turbo found when the held turbo key took over, restored when it
    /// lets go.
    turbo_before_hold: Option<bool>,
    /// The shortcuts changed; the next update starts them over.
    restart: bool,
}
impl Controls {
    fn sync_pause(&mut self, paused: bool) {
        self.paused = paused;
    }
    fn sync_mute(&mut self, muted: bool) {
        self.muted = muted;
    }
    fn focus(&mut self, focused: bool, action: FocusLostAction) -> Option<HostAction> {
        match action {
            FocusLostAction::PauseEmulation => {
                if !focused && !self.paused {
                    self.focus_paused = true;
                    self.paused = true;
                    Some(HostAction::Pause(true))
                } else if focused && self.focus_paused {
                    self.focus_paused = false;
                    self.paused = false;
                    Some(HostAction::Pause(false))
                } else {
                    None
                }
            }
            FocusLostAction::MuteAudio | FocusLostAction::BlockInputAndMuteAudio => {
                if !focused && !self.muted {
                    self.focus_muted = true;
                    self.muted = true;
                    Some(HostAction::Mute(true))
                } else if focused && self.focus_muted {
                    self.focus_muted = false;
                    self.muted = false;
                    Some(HostAction::Mute(false))
                } else {
                    None
                }
            }
            _ => None,
        }
    }
    /// The shortcuts changed: nothing fires until every key is released, and
    /// a held turbo is restored.
    pub(crate) fn shortcuts_changed(&mut self) {
        self.restart = true;
    }
    pub(crate) fn update(
        &mut self,
        sample: HotkeySample,
        focus: FocusLostAction,
        paused: impl Fn() -> Option<bool>,
        muted: impl Fn() -> Option<bool>,
        turbo: impl Fn() -> Option<bool>,
    ) -> Option<ControlUpdate> {
        let mut update = ControlUpdate::default();
        // A held turbo is restored before a focus action applies.
        if !sample.active || std::mem::take(&mut self.restart) {
            self.start_over(&turbo, &mut update);
        }
        if self.previous_focus != Some(sample.focused) {
            self.previous_focus = Some(sample.focused);
            match focus {
                FocusLostAction::PauseEmulation => {
                    if let Some(paused) = paused() {
                        self.sync_pause(paused);
                    }
                }
                FocusLostAction::MuteAudio | FocusLostAction::BlockInputAndMuteAudio => {
                    if let Some(muted) = muted() {
                        self.sync_mute(muted);
                    }
                }
                _ => {}
            }
            update.actions.extend(self.focus(sample.focused, focus));
        }
        if sample.active {
            if self.ready {
                self.shortcuts(&sample, &paused, &turbo, &mut update);
            } else {
                self.ready = !sample.any_key;
            }
        }
        (!update.actions.is_empty()
            || update.show_ui
            || update.toggle_docked_mode
            || update.clear_keyboard)
            .then_some(update)
    }
    /// Restores a held turbo and waits for every key to be released.
    fn start_over(&mut self, turbo: &impl Fn() -> Option<bool>, update: &mut ControlUpdate) {
        if let Some(before) = self.turbo_before_hold.take()
            && turbo() != Some(before)
        {
            self.turbo = before;
            update.actions.push(HostAction::Turbo(before));
        }
        self.ready = false;
        self.held = 0;
    }
    fn shortcuts(
        &mut self,
        sample: &HotkeySample,
        paused: &impl Fn() -> Option<bool>,
        turbo: &impl Fn() -> Option<bool>,
        update: &mut ControlUpdate,
    ) {
        let pressed = sample.pressed;
        for shortcut in Shortcut::ALL {
            let bit = shortcut.bit();
            if pressed & bit == 0 || self.held & bit != 0 {
                continue;
            }
            match shortcut {
                Shortcut::Turbo if sample.turbo_while_held => {}
                Shortcut::ShowUi => update.show_ui = true,
                Shortcut::Pause => {
                    if let Some(paused) = paused() {
                        self.sync_pause(paused);
                    }
                    self.paused = !self.paused;
                    self.focus_paused = false;
                    update.actions.push(HostAction::Pause(self.paused));
                }
                Shortcut::ToggleMute => {
                    self.focus_muted = false;
                    update.actions.push(HostAction::ToggleMute);
                }
                Shortcut::Turbo => {
                    if let Some(turbo) = turbo() {
                        self.turbo = turbo;
                    }
                    self.turbo = !self.turbo;
                    update.actions.push(HostAction::Turbo(self.turbo));
                }
                Shortcut::Screenshot => update.actions.push(HostAction::Capture),
                Shortcut::VolumeUp => update.actions.push(HostAction::VolumeDelta(VOLUME_STEP)),
                Shortcut::VolumeDown => update.actions.push(HostAction::VolumeDelta(-VOLUME_STEP)),
                Shortcut::ToggleVsync => update.actions.push(HostAction::ToggleVsync),
                Shortcut::ResolutionUp => update.actions.push(HostAction::ResolutionScaleDelta(1)),
                Shortcut::ResolutionDown => {
                    update.actions.push(HostAction::ResolutionScaleDelta(-1))
                }
                Shortcut::RefreshUp => update.actions.push(HostAction::RefreshRateDelta(1)),
                Shortcut::RefreshDown => update.actions.push(HostAction::RefreshRateDelta(-1)),
                Shortcut::ToggleDockedMode => update.toggle_docked_mode = true,
            }
        }
        if sample.turbo_while_held {
            self.hold_turbo(pressed & Shortcut::Turbo.bit() != 0, turbo, update);
        }
        update.clear_keyboard = self.held != 0 && pressed == 0;
        self.held = pressed;
    }
    /// Held turbo: on while its key is held, then back to what it was.
    fn hold_turbo(
        &mut self,
        down: bool,
        turbo: &impl Fn() -> Option<bool>,
        update: &mut ControlUpdate,
    ) {
        let current = turbo().unwrap_or(self.turbo);
        match (down, self.turbo_before_hold) {
            (true, None) => {
                self.turbo_before_hold = Some(current);
                if !current {
                    self.turbo = true;
                    update.actions.push(HostAction::Turbo(true));
                }
            }
            (false, Some(before)) => {
                self.turbo_before_hold = None;
                if current != before {
                    self.turbo = before;
                    update.actions.push(HostAction::Turbo(before));
                }
            }
            _ => {}
        }
    }
}

/// The volume a volume shortcut adds or removes.
const VOLUME_STEP: f32 = 0.05;
const SHORTCUTS: usize = 13;

/// Shortcut actions in dispatch order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shortcut {
    ShowUi,
    Pause,
    Screenshot,
    ToggleMute,
    VolumeUp,
    VolumeDown,
    Turbo,
    ToggleVsync,
    ResolutionUp,
    ResolutionDown,
    RefreshUp,
    RefreshDown,
    ToggleDockedMode,
}
impl Shortcut {
    const ALL: [Self; SHORTCUTS] = [
        Self::ShowUi,
        Self::Pause,
        Self::Screenshot,
        Self::ToggleMute,
        Self::VolumeUp,
        Self::VolumeDown,
        Self::Turbo,
        Self::ToggleVsync,
        Self::ResolutionUp,
        Self::ResolutionDown,
        Self::RefreshUp,
        Self::RefreshDown,
        Self::ToggleDockedMode,
    ];
    const fn bit(self) -> u16 {
        1 << self as u16
    }
}

/// The window's keys as one update of the shortcuts sees them.
pub(crate) struct HotkeySample {
    /// The shortcuts whose key the update's sample reports held, one per key,
    /// as `Shortcut` bits. A tap since the previous update counts as held.
    pressed: u16,
    /// The update's sample reports some key held in the game's window.
    any_key: bool,
    focused: bool,
    /// Focused, with the game's window taking input.
    active: bool,
    turbo_while_held: bool,
}
impl HotkeySample {
    pub(crate) fn new(
        bindings: &HotkeyBindings,
        keys: &ShortcutKeys,
        window: &WindowInput,
        focused: bool,
    ) -> Self {
        let active = focused && !window.captured();
        let mut pressed = 0;
        let mut used: [Option<Scancode>; SHORTCUTS] = [None; SHORTCUTS];
        if active {
            for (index, (shortcut, hotkey)) in bindings.shortcuts().into_iter().enumerate() {
                let Some(key) = hotkey.0.filter(|&key| key != Scancode::ESCAPE) else {
                    continue;
                };
                if used.contains(&Some(key)) {
                    continue;
                }
                used[index] = Some(key);
                if keys.contains(key) {
                    pressed |= shortcut.bit();
                }
            }
        }
        Self {
            pressed,
            any_key: active && keys.any(),
            focused,
            active,
            turbo_while_held: bindings.turbo_mode_while_held,
        }
    }
}

#[derive(Default)]
pub(crate) struct ControlUpdate {
    pub(crate) actions: Vec<HostAction>,
    /// The Open menu shortcut fired.
    pub(crate) show_ui: bool,
    /// The docked mode shortcut fired; the input loop, which owns the
    /// input's seats, picks the new mode.
    pub(crate) toggle_docked_mode: bool,
    pub(crate) clear_keyboard: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::{Input, Recipient};

    /// The window's keys and the shortcuts as the input loop samples them.
    struct Keys {
        window: WindowInput,
        held: std::cell::RefCell<std::collections::HashSet<Scancode>>,
        bindings: HotkeyBindings,
    }
    impl Keys {
        fn new(bindings: &str) -> Self {
            Self {
                window: WindowInput::new(),
                held: Default::default(),
                bindings: serde_json::from_str(bindings).unwrap(),
            }
        }
        fn key(&self, key: Scancode, down: bool) {
            let mut held = self.held.borrow_mut();
            if down {
                held.insert(key);
            } else {
                held.remove(&key);
            }
        }
        fn captured(&self, captured: bool) {
            self.window
                .on_input(Recipient::Guest, &Input::Capture(captured));
        }
        /// One update with the guest's turbo at `turbo`.
        fn update(&self, controls: &mut Controls, turbo: bool) -> ControlUpdate {
            let keys = self.held.borrow().iter().copied().collect();
            let sample = HotkeySample::new(&self.bindings, &keys, &self.window, true);
            controls
                .update(
                    sample,
                    FocusLostAction::DoNothing,
                    || None,
                    || None,
                    || Some(turbo),
                )
                .unwrap_or_default()
        }
    }
    #[test]
    fn shortcuts_fire_on_press_and_menu_held_keys_wait_for_release() {
        let keys = Keys::new(r#"{"pause":"F5","screenshot":"F8"}"#);
        let mut controls = Controls::default();
        keys.update(&mut controls, false);
        keys.key(Scancode::F5, true);
        assert_eq!(
            keys.update(&mut controls, false).actions,
            [HostAction::Pause(true)]
        );
        assert!(keys.update(&mut controls, false).actions.is_empty());
        keys.key(Scancode::F5, false);
        keys.captured(true);
        keys.key(Scancode::F8, true);
        keys.update(&mut controls, false);
        keys.captured(false);
        keys.key(Scancode::F8, true);
        assert!(keys.update(&mut controls, false).actions.is_empty());
        keys.key(Scancode::F8, false);
        keys.update(&mut controls, false);
        keys.key(Scancode::F8, true);
        assert_eq!(
            keys.update(&mut controls, false).actions,
            [HostAction::Capture]
        );
    }
    /// The docked mode shortcut carries no host action, so an update that
    /// holds only it must still reach the input loop.
    #[test]
    fn docked_mode_shortcut_alone_reaches_the_input_loop() {
        let keys = Keys::new(r#"{"toggle_docked_mode":"F10"}"#);
        let mut controls = Controls::default();
        keys.update(&mut controls, false);
        keys.key(Scancode::F10, true);
        assert!(keys.update(&mut controls, false).toggle_docked_mode);
    }
    #[test]
    fn held_turbo_restores_prior_value_only_for_the_same_guest() {
        let keys = Keys::new(r#"{"turbo_mode":"F9","turbo_mode_while_held":true}"#);
        let mut controls = Controls::default();
        keys.update(&mut controls, false);
        keys.key(Scancode::F9, true);
        assert_eq!(
            keys.update(&mut controls, false).actions,
            [HostAction::Turbo(true)]
        );
        keys.key(Scancode::F9, false);
        assert_eq!(
            keys.update(&mut controls, true).actions,
            [HostAction::Turbo(false)]
        );
        // The menu opening while it is held restores it too.
        keys.key(Scancode::F9, true);
        keys.update(&mut controls, false);
        keys.captured(true);
        assert_eq!(
            keys.update(&mut controls, true).actions,
            [HostAction::Turbo(false)]
        );
        keys.captured(false);
        keys.key(Scancode::F9, false);
        keys.update(&mut controls, false);
        keys.key(Scancode::F9, true);
        keys.update(&mut controls, false);
        // Another guest starts from fresh controls: nothing is restored into it.
        let mut controls = Controls::default();
        assert!(keys.update(&mut controls, true).actions.is_empty());
    }
    #[test]
    fn shortcut_changes_wait_for_release_and_first_match_wins() {
        let keys = Keys::new(r#"{"show_ui":"F5","pause":"F5","screenshot":"F5"}"#);
        let mut controls = Controls::default();
        keys.key(Scancode::F5, true);
        assert!(
            !keys.update(&mut controls, false).show_ui,
            "held at the start"
        );
        keys.key(Scancode::F5, false);
        keys.update(&mut controls, false);
        controls.shortcuts_changed();
        keys.key(Scancode::F5, true);
        assert!(
            !keys.update(&mut controls, false).show_ui,
            "held when they changed"
        );
        keys.key(Scancode::F5, false);
        keys.update(&mut controls, false);
        keys.key(Scancode::F5, true);
        let update = keys.update(&mut controls, false);
        assert!(update.show_ui);
        assert!(update.actions.is_empty());
    }
    #[test]
    fn cursor_policy_uses_mouse_mode_and_idle_time() {
        let mut policy = WindowPolicy::default();
        assert!(policy.cursor_visible(true, Duration::from_secs(4)));
        assert!(!policy.cursor_visible(true, Duration::from_secs(5)));
        policy.mouse_enabled = true;
        assert!(!policy.cursor_visible(true, Duration::ZERO));
        assert!(policy.cursor_visible(false, Duration::from_secs(8)));
    }
}
