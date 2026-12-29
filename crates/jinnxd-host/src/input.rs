use std::collections::HashSet;

pub use sdl3::mouse::MouseButton;
/// What a key produces in the current layout without modifiers.
pub use sdl3_sys::keycode::SDL_Keycode as Keycode;
/// A key's place in the layout-independent keyboard, the USB HID usage.
pub use sdl3_sys::scancode::SDL_Scancode as Scancode;

#[derive(Clone, Debug, PartialEq)]
pub enum Input {
    Focus(bool),
    Capture(bool),
    Key(Scancode, bool),
    /// Layout identity for the following accepted physical press. Releases retain
    /// their physical identity so focus/capture ownership cannot strand keys.
    KeyLayout {
        physical: Scancode,
        logical: Keycode,
    },
    Button(MouseButton, bool),
    /// The left button press that follows is a finger's on a touch screen.
    Touch,
    /// The pointer position in window coordinates.
    Pointer(f64, f64),
    /// Wheel movement in lines, positive away from the user and to the right.
    Wheel([f64; 2]),
    Text(String),
    /// IME preedit; never delivered as committed guest text.
    Composition(String),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Recipient {
    Overlay,
    Guest,
}
#[derive(Default)]
pub struct InputRouter {
    captured: bool,
    keys: HashSet<Scancode>,
    buttons: HashSet<MouseButton>,
    suppressed_keys: HashSet<Scancode>,
    suppressed_buttons: HashSet<MouseButton>,
}
impl InputRouter {
    fn recipient(&self) -> Recipient {
        if self.captured {
            Recipient::Overlay
        } else {
            Recipient::Guest
        }
    }
    pub fn route(&mut self, input: Input, mut send: impl FnMut(Recipient, Input)) {
        let forward = match &input {
            Input::Key(key, down) => {
                if self.suppressed_keys.contains(key) {
                    if !down {
                        self.suppressed_keys.remove(key);
                    }
                    false
                } else if *down {
                    self.keys.insert(*key)
                } else {
                    self.keys.remove(key)
                }
            }
            Input::Button(button, down) => {
                if self.suppressed_buttons.contains(button) {
                    if !down {
                        self.suppressed_buttons.remove(button);
                    }
                    false
                } else if *down {
                    self.buttons.insert(*button)
                } else {
                    self.buttons.remove(button)
                }
            }
            _ => true,
        };
        if forward {
            send(self.recipient(), input);
        }
    }
    /// Repeats refresh semantic state only while the physical press retains
    /// its recipient; focus loss and capture release that ownership.
    pub(super) fn repeat_key(&self, key: Scancode, mut send: impl FnMut(Recipient, Input)) {
        if self.keys.contains(&key) {
            send(self.recipient(), Input::Key(key, true));
        }
    }
    pub fn capture(&mut self, capture: bool, send: impl FnMut(Recipient, Input)) {
        if capture != self.captured {
            self.release(send);
            self.captured = capture;
        }
    }
    pub fn focus_lost(&mut self, send: impl FnMut(Recipient, Input)) {
        self.release(send);
        // Releases outside the window may never arrive. Native synthetic focus
        // presses are filtered by the event adapter; the next real press is new.
        self.suppressed_keys.clear();
        self.suppressed_buttons.clear();
    }
    /// Releases held input. Only the game gets the button releases: the
    /// overlay ends a press at the focus or capture change that follows, and
    /// a release there would complete a click nobody made.
    fn release(&mut self, mut send: impl FnMut(Recipient, Input)) {
        let recipient = self.recipient();
        for key in self.keys.drain() {
            send(recipient, Input::Key(key, false));
            self.suppressed_keys.insert(key);
        }
        for button in self.buttons.drain() {
            if recipient == Recipient::Guest {
                send(recipient, Input::Button(button, false));
            }
            self.suppressed_buttons.insert(button);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn key(down: bool) -> Input {
        Input::Key(Scancode::A, down)
    }
    #[test]
    fn capture_releases_guest_and_held_input_waits_for_new_press() {
        let mut router = InputRouter::default();
        let mut events = vec![];
        router.route(key(true), |r, e| events.push((r, e)));
        router.capture(true, |r, e| events.push((r, e)));
        router.route(key(true), |r, e| events.push((r, e)));
        router.route(key(false), |r, e| events.push((r, e)));
        router.route(key(true), |r, e| events.push((r, e)));
        assert_eq!(
            events,
            vec![
                (Recipient::Guest, key(true)),
                (Recipient::Guest, key(false)),
                (Recipient::Overlay, key(true))
            ]
        );
    }
    #[test]
    fn focus_loss_releases_buttons_and_keys_once() {
        let mut router = InputRouter::default();
        let mut events = vec![];
        router.route(Input::Button(MouseButton::Left, true), |r, e| {
            events.push((r, e))
        });
        router.focus_lost(|r, e| events.push((r, e)));
        router.focus_lost(|r, e| events.push((r, e)));
        router.route(Input::Button(MouseButton::Left, false), |r, e| {
            events.push((r, e))
        });
        assert_eq!(
            events,
            vec![
                (Recipient::Guest, Input::Button(MouseButton::Left, true)),
                (Recipient::Guest, Input::Button(MouseButton::Left, false))
            ]
        );
    }
    #[test]
    fn focus_loss_sends_the_overlay_no_button_release() {
        let mut router = InputRouter::default();
        router.capture(true, |_, _| {});
        let mut events = vec![];
        router.route(Input::Button(MouseButton::Left, true), |r, e| {
            events.push((r, e))
        });
        router.focus_lost(|r, e| events.push((r, e)));
        router.route(Input::Button(MouseButton::Left, false), |r, e| {
            events.push((r, e))
        });
        assert_eq!(
            events,
            vec![(Recipient::Overlay, Input::Button(MouseButton::Left, true))]
        );
    }
    #[test]
    fn event_bursts_cannot_displace_releases() {
        let mut router = InputRouter::default();
        let mut held = false;
        let mut pointer_count = 0;
        let mut sink = |recipient, input| {
            if recipient == Recipient::Guest {
                match input {
                    Input::Key(_, down) => held = down,
                    Input::Pointer(..) => pointer_count += 1,
                    _ => {}
                }
            }
        };
        router.route(key(true), &mut sink);
        for n in 0..10000 {
            router.route(Input::Pointer(n as f64, 0.), &mut sink);
        }
        router.capture(true, &mut sink);
        router.route(key(false), &mut sink);
        router.capture(false, &mut sink);
        router.route(key(true), &mut sink);
        router.focus_lost(&mut sink);
        assert!(!held);
        assert_eq!(pointer_count, 10000);
    }
    #[test]
    fn fresh_press_after_focus_loss_needs_no_prior_release() {
        let mut router = InputRouter::default();
        let mut presses = 0;
        let mut sink = |_, input| {
            if input == key(true) {
                presses += 1
            }
        };
        router.route(key(true), &mut sink);
        router.focus_lost(&mut sink);
        router.route(key(true), &mut sink);
        assert_eq!(presses, 2);
    }
    #[test]
    fn pointer_and_text_follow_capture_without_key_synthesis() {
        let mut router = InputRouter::default();
        router.capture(true, |_, _| panic!("no held input"));
        let mut events = vec![];
        router.route(Input::Pointer(12., 24.), |r, e| events.push((r, e)));
        router.route(Input::Text("á".into()), |r, e| events.push((r, e)));
        assert_eq!(
            events,
            vec![
                (Recipient::Overlay, Input::Pointer(12., 24.)),
                (Recipient::Overlay, Input::Text("á".into()))
            ]
        );
    }
}
