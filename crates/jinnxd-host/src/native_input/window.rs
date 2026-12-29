//! Keyboard, mouse and focus state recorded by the window event thread and
//! sampled by each input update.
use super::keyboard;
use crate::input::{Input, Recipient};
use crate::input::{MouseButton, Scancode};
use std::{
    collections::{HashMap, HashSet},
    sync::{
        Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

struct WindowState {
    keys: HashSet<Scancode>,
    key_layout: HashMap<Scancode, Option<Scancode>>,
    buttons: u32,
    /// Buttons pressed since the previous update, so a click that ends before
    /// the next update still reaches one sample.
    latched_buttons: u32,
    pointer: [f32; 2],
    scroll: [f32; 2],
    scroll_reset: Option<Instant>,
    /// The next update publishes the keyboard even while input is blocked.
    keyboard_release: bool,
}

/// The window state one update reads.
pub(super) struct WindowSample {
    pub buttons: u32,
    pub pointer: [f32; 2],
    pub scroll: [f32; 2],
    pub focused: bool,
    pub captured: bool,
    pub keyboard_release: bool,
}

/// The semantic keys one update's shortcuts see: those the update's sample
/// reports held, including a tap since the previous update.
pub(crate) struct ShortcutKeys([u64; KEY_STATE_WORDS]);
impl ShortcutKeys {
    pub(crate) fn contains(&self, key: Scancode) -> bool {
        let (word, mask) = key_bit(key);
        self.0.get(word).is_some_and(|word| word & mask != 0)
    }

    pub(crate) fn any(&self) -> bool {
        self.0.iter().any(|word| *word != 0)
    }
}
impl FromIterator<Scancode> for ShortcutKeys {
    fn from_iter<I: IntoIterator<Item = Scancode>>(keys: I) -> Self {
        let mut words = [0; KEY_STATE_WORDS];
        for key in keys {
            let (word, mask) = key_bit(key);
            if let Some(word) = words.get_mut(word) {
                *word |= mask;
            }
        }
        Self(words)
    }
}

/// The word and bit of `key` in a semantic key bitset.
fn key_bit(key: Scancode) -> (usize, u64) {
    let index = key.0 as usize;
    (
        index / u64::BITS as usize,
        1 << (index % u64::BITS as usize),
    )
}

const SCROLL_STOP_INTERVAL: Duration = Duration::from_millis(50);
const KEY_STATE_WORDS: usize = (Scancode::COUNT.0 as usize).div_ceil(u64::BITS as usize);

pub(crate) struct WindowInput {
    state: Mutex<WindowState>,
    semantic: [AtomicU64; KEY_STATE_WORDS],
    /// Semantic keys pressed since the previous update, so a tap that ends
    /// before the next update still reaches one sample. Atomic like
    /// `semantic`: clearing the semantic keyboard runs without the state lock.
    latched_keys: [AtomicU64; KEY_STATE_WORDS],
    focused: AtomicBool,
    captured: AtomicBool,
}

impl WindowInput {
    pub(crate) fn new() -> Self {
        Self {
            state: Mutex::new(WindowState {
                keys: HashSet::new(),
                key_layout: HashMap::new(),
                buttons: 0,
                latched_buttons: 0,
                pointer: [0.; 2],
                scroll: [0.; 2],
                scroll_reset: None,
                keyboard_release: false,
            }),
            semantic: [const { AtomicU64::new(0) }; KEY_STATE_WORDS],
            latched_keys: [const { AtomicU64::new(0) }; KEY_STATE_WORDS],
            focused: AtomicBool::new(true),
            captured: AtomicBool::new(false),
        }
    }

    /// Records a guest-routed event from InputAdapter.
    pub fn on_input(&self, recipient: Recipient, input: &Input) {
        if recipient != Recipient::Guest {
            return;
        }
        let mut state = self.state.lock().unwrap();
        match input {
            Input::Key(key, true) => {
                if let Some(semantic) = state.key_layout.get(key).copied().unwrap_or(Some(*key)) {
                    self.set_semantic(semantic, true);
                }
                state.keys.insert(*key);
            }
            Input::Key(key, false) => {
                if let Some(semantic) = state.key_layout.remove(key).unwrap_or(Some(*key)) {
                    self.set_semantic(semantic, false);
                }
                state.keys.remove(key);
            }
            Input::KeyLayout { physical, logical } => {
                state
                    .key_layout
                    .insert(*physical, keyboard::semantic_key(*physical, *logical));
            }
            Input::Button(button, down) => {
                let bit = match button {
                    MouseButton::Left => 0,
                    MouseButton::Middle => 1,
                    MouseButton::Right => 2,
                    MouseButton::X1 => 3,
                    MouseButton::X2 => 4,
                    MouseButton::Unknown => return,
                };
                if *down {
                    state.buttons |= 1 << bit;
                    state.latched_buttons |= 1 << bit;
                } else {
                    state.buttons &= !(1 << bit);
                }
            }
            Input::Pointer(x, y) => state.pointer = [*x as f32, *y as f32],
            Input::Wheel(delta) => {
                state.scroll = [delta[0] as f32, delta[1] as f32];
                state.scroll_reset = Some(Instant::now() + SCROLL_STOP_INTERVAL);
            }
            Input::Focus(focus) => {
                if self.focused.load(Ordering::Relaxed) && !focus {
                    state.keyboard_release = true;
                    self.drop_latched(&mut state);
                }
                self.focused.store(*focus, Ordering::Release);
            }
            Input::Capture(capture) => {
                if !self.captured.load(Ordering::Relaxed) && *capture {
                    state.keyboard_release = true;
                    self.drop_latched(&mut state);
                }
                self.captured.store(*capture, Ordering::Release);
            }
            Input::Touch | Input::Text(_) | Input::Composition(_) => {}
        }
    }

    /// Drops presses not yet sampled when focus loss or capture releases the
    /// controls, so the update that publishes the release does not report
    /// them held.
    fn drop_latched(&self, state: &mut WindowState) {
        for word in &self.latched_keys {
            word.store(0, Ordering::Release);
        }
        state.latched_buttons = 0;
    }

    /// Releases every key, button and scroll delta while keeping focus, so a
    /// newly attached guest starts from released controls.
    pub(super) fn release_held(&self) {
        let mut state = self.state.lock().unwrap();
        state.keys.clear();
        state.key_layout.clear();
        state.buttons = 0;
        state.latched_buttons = 0;
        state.scroll = [0.; 2];
        state.scroll_reset = None;
        self.clear_semantic_keyboard();
        state.keyboard_release = true;
    }

    fn set_semantic(&self, key: Scancode, pressed: bool) {
        let (word, mask) = key_bit(key);
        if let (Some(semantic), Some(latched)) =
            (self.semantic.get(word), self.latched_keys.get(word))
        {
            if pressed {
                semantic.fetch_or(mask, Ordering::Release);
                latched.fetch_or(mask, Ordering::Release);
            } else {
                semantic.fetch_and(!mask, Ordering::Release);
            }
        }
    }

    fn is_pressed(&self, key: Scancode) -> bool {
        let (word, mask) = key_bit(key);
        self.semantic
            .get(word)
            .is_some_and(|word| word.load(Ordering::Acquire) & mask != 0)
    }

    pub(crate) fn focused(&self) -> bool {
        self.focused.load(Ordering::Acquire)
    }
    pub(crate) fn captured(&self) -> bool {
        self.captured.load(Ordering::Acquire)
    }

    /// Clears semantic keys, including presses not yet sampled, while
    /// retaining held physical identities.
    pub(crate) fn clear_semantic_keyboard(&self) {
        for state in self.semantic.iter().chain(&self.latched_keys) {
            state.store(0, Ordering::Release);
        }
    }

    /// Dispatches the wheel-stop timer on the window event thread and returns
    /// its next deadline.
    pub(crate) fn update_scroll(&self) -> Option<Instant> {
        let mut state = self.state.lock().unwrap();
        if state
            .scroll_reset
            .is_some_and(|deadline| deadline <= Instant::now())
        {
            state.scroll = [0.; 2];
            state.scroll_reset = None;
        }
        state.scroll_reset
    }

    /// Releases every key and button and drops focus, so the next update
    /// publishes released controls.
    pub fn release(&self) {
        let mut state = self.state.lock().unwrap();
        state.keys.clear();
        state.key_layout.clear();
        state.buttons = 0;
        state.latched_buttons = 0;
        self.clear_semantic_keyboard();
        self.focused.store(false, Ordering::Release);
        state.keyboard_release = true;
    }

    /// Reads the state for one update into `semantic_keys` and the returned
    /// sample, consuming a pending keyboard release. Keys and buttons pressed
    /// since the previous update count as held for this one, so a press that
    /// ends between two updates still reaches the guest; the next update
    /// reports its release.
    pub(super) fn sample(&self, semantic_keys: &mut HashSet<Scancode>) -> WindowSample {
        let mut state = self.state.lock().unwrap();
        if !self.focused() {
            state.keys.clear();
            state.key_layout.clear();
            self.clear_semantic_keyboard();
        }
        semantic_keys.clear();
        semantic_keys.extend(
            state
                .keys
                .iter()
                .filter_map(|key| state.key_layout.get(key).copied().unwrap_or(Some(*key)))
                .filter(|key| self.is_pressed(*key)),
        );
        for (word, latched) in self.latched_keys.iter().enumerate() {
            let mut bits = latched.swap(0, Ordering::AcqRel);
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                semantic_keys.insert(Scancode((word * u64::BITS as usize + bit) as i32));
            }
        }
        WindowSample {
            buttons: state.buttons | std::mem::take(&mut state.latched_buttons),
            pointer: state.pointer,
            scroll: state.scroll,
            focused: self.focused(),
            captured: self.captured(),
            keyboard_release: std::mem::take(&mut state.keyboard_release),
        }
    }
}
