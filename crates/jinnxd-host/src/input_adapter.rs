//! Native event conversion and synchronous delivery to the session's input sink.
use crate::{
    input::{Input, InputRouter, Keycode, MouseButton, Recipient, Scancode},
    platform::WindowEvent,
};

/// The sink runs on the event thread. It must return promptly; it must not wait
/// for GPU work, a guest thread, or a shader compiler. Delivery has no queue
/// that can overflow and lose releases during a pointer-event burst.
pub struct InputAdapter {
    router: InputRouter,
    sink: Box<dyn FnMut(Recipient, Input)>,
    captured: bool,
    diagnostic_overlay: bool,
}
impl InputAdapter {
    pub fn new(sink: impl FnMut(Recipient, Input) + 'static) -> Self {
        Self::with_diagnostic_overlay(true, sink)
    }
    pub fn with_diagnostic_overlay(
        diagnostic_overlay: bool,
        sink: impl FnMut(Recipient, Input) + 'static,
    ) -> Self {
        Self {
            router: InputRouter::default(),
            sink: Box::new(sink),
            captured: false,
            diagnostic_overlay,
        }
    }
    pub fn is_captured(&self) -> bool {
        self.captured
    }
    pub fn capture(&mut self, captured: bool) {
        if self.captured != captured {
            self.router.capture(captured, &mut self.sink);
            self.captured = captured;
            self.notify(Input::Capture(captured));
        }
    }
    pub fn focus(&mut self, focused: bool) {
        if !focused {
            self.router.focus_lost(&mut self.sink);
        }
        self.notify(Input::Focus(focused));
    }
    fn notify(&mut self, event: Input) {
        (self.sink)(Recipient::Guest, event.clone());
        (self.sink)(Recipient::Overlay, event);
    }
    /// Returns the new capture state when the diagnostic F1 shortcut changes it.
    pub fn keyboard(&mut self, key: Scancode, down: bool, repeat: bool) -> Option<bool> {
        self.keyboard_with_layout((key, None), down, repeat)
    }
    /// The layout identity ignores modifiers; typed text arrives separately
    /// as text input.
    pub fn keyboard_with_layout(
        &mut self,
        (key, logical): (Scancode, Option<Keycode>),
        down: bool,
        repeat: bool,
    ) -> Option<bool> {
        let toggle = self.diagnostic_overlay && down && !repeat && key == Scancode::F1;
        if toggle {
            self.capture(!self.captured);
        }
        if repeat && down {
            self.router.repeat_key(key, &mut self.sink);
        } else if !repeat {
            let sink = &mut self.sink;
            self.router
                .route(Input::Key(key, down), |recipient, input| {
                    if down && let Some(logical) = logical {
                        sink(
                            recipient,
                            Input::KeyLayout {
                                physical: key,
                                logical,
                            },
                        );
                    }
                    sink(recipient, input);
                });
        }
        toggle.then_some(self.captured)
    }
    /// The press acts where it happened, even when no motion reported the
    /// position to its recipient.
    fn button(&mut self, button: MouseButton, down: bool, [x, y]: [f32; 2]) {
        self.router
            .route(Input::Pointer(f64::from(x), f64::from(y)), &mut self.sink);
        self.router
            .route(Input::Button(button, down), &mut self.sink);
    }
    /// Routes one window event; returns the new capture state when the
    /// diagnostic F1 shortcut changes it.
    pub(crate) fn window_event(&mut self, event: &WindowEvent) -> Option<bool> {
        match event {
            WindowEvent::Focus(focused) => self.focus(*focused),
            WindowEvent::Key {
                scancode,
                keycode,
                down,
                repeat,
            } => return self.keyboard_with_layout((*scancode, Some(*keycode)), *down, *repeat),
            WindowEvent::Text(text) => self.router.route(Input::Text(text.clone()), &mut self.sink),
            WindowEvent::Composition(text) => self
                .router
                .route(Input::Composition(text.clone()), &mut self.sink),
            WindowEvent::PointerMoved([x, y]) => self
                .router
                .route(Input::Pointer(f64::from(*x), f64::from(*y)), &mut self.sink),
            WindowEvent::Button(button, down, at) => self.button(*button, *down, *at),
            WindowEvent::Touch(down, at) => {
                if *down {
                    self.router.route(Input::Touch, &mut self.sink);
                }
                self.button(MouseButton::Left, *down, *at);
            }
            WindowEvent::Wheel([x, y]) => self
                .router
                .route(Input::Wheel([f64::from(*x), f64::from(*y)]), &mut self.sink),
            _ => {}
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{cell::RefCell, rc::Rc, sync::mpsc};
    #[test]
    fn pending_producer_preserves_focus_capture_repeat_and_text() {
        let (finish, pending) = mpsc::channel();
        let producer = std::thread::spawn(move || pending.recv().unwrap());
        let events = Rc::new(RefCell::new(vec![]));
        let observed = events.clone();
        let mut adapter = InputAdapter::new(move |r, e| observed.borrow_mut().push((r, e)));
        let key = Scancode::A;
        adapter.keyboard(key, true, false);
        adapter.window_event(&WindowEvent::Focus(false));
        adapter.capture(true);
        adapter.window_event(&WindowEvent::Focus(true));
        adapter.keyboard(key, true, true);
        assert_eq!(
            events
                .borrow()
                .iter()
                .filter(|(_, e)| *e == Input::Key(key, true))
                .count(),
            1
        );
        // A fresh press recovers even if key-up occurred outside the window.
        adapter.keyboard(key, true, false);
        adapter.window_event(&WindowEvent::Button(MouseButton::Left, true, [0., 0.]));
        for _ in 0..10000 {
            adapter.window_event(&WindowEvent::PointerMoved([12., 24.]));
        }
        adapter.window_event(&WindowEvent::Wheel([1., -2.]));
        adapter.window_event(&WindowEvent::Text("á".into()));
        adapter.window_event(&WindowEvent::Focus(false));
        assert!(!producer.is_finished());
        let events = events.borrow();
        assert_eq!(
            events
                .iter()
                .filter(|(_, e)| *e == Input::Pointer(12., 24.))
                .count(),
            10000
        );
        for input in [
            Input::Key(key, false),
            Input::Text("á".into()),
            Input::Wheel([1., -2.]),
        ] {
            assert!(events.contains(&(Recipient::Overlay, input)));
        }
        assert_eq!(
            events
                .iter()
                .filter(|(r, e)| *r == Recipient::Overlay && *e == Input::Key(key, false))
                .count(),
            1
        );
        finish.send(()).unwrap();
        producer.join().unwrap();
    }
}

#[cfg(test)]
mod navigation_tests {
    use super::*;

    #[test]
    fn capture_transfer_holds_dismissal_key_until_release() {
        let enter = Scancode::RETURN;
        let presses = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let target = presses.clone();
        let mut adapter = InputAdapter::with_diagnostic_overlay(false, move |recipient, input| {
            if input == Input::Key(enter, true) {
                target.borrow_mut().push(recipient);
            }
        });
        adapter.capture(true);
        adapter.keyboard(enter, true, false);
        adapter.capture(false);
        adapter.keyboard(enter, true, true);
        adapter.keyboard(enter, false, false);
        assert!(!presses.borrow().contains(&Recipient::Guest));
        adapter.keyboard(enter, true, false);
        assert_eq!(
            presses
                .borrow()
                .iter()
                .filter(|recipient| **recipient == Recipient::Guest)
                .count(),
            1
        );
    }
}
