//! Mouse and touch over the frontend: what the pointer's input asks of the
//! focused screen. Touches arrive as the mouse events SDL makes of them.
use crate::input::{Input, MouseButton};

/// Movement, in dp, after which a press is a drag rather than a click.
const DRAG_START: f32 = 12.;
/// Wheel distance per line, in dp.
const WHEEL_LINE: f32 = 48.;

/// What a press or the wheel asks of the frontend, in pixels. A press ends
/// with a click or a release.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Gesture {
    Press,
    /// The press ended without a drag.
    Click([f32; 2]),
    /// The pointer moved by `delta` in a drag that began at `point`.
    Drag {
        point: [f32; 2],
        delta: [f32; 2],
    },
    /// The drag ended.
    Release,
    /// The press or its drag ended without the player's release.
    Cancel,
    /// The wheel moves what is at `point` by `delta`, as a drag does.
    Wheel {
        point: [f32; 2],
        delta: [f32; 2],
    },
}

#[derive(Default)]
pub(super) struct Pointer {
    /// Where the pointer is, while the frontend has seen it move since it
    /// took the input.
    position: Option<[f32; 2]>,
    /// The latest position the focus has not followed yet.
    hover: Option<[f32; 2]>,
    press: Option<Press>,
}
struct Press {
    start: [f32; 2],
    previous: [f32; 2],
    dragging: bool,
}
impl Pointer {
    /// The gesture `input` completes; `dp` is pixels per dp. Motion without
    /// a press only records the position for `take_hover`.
    pub(super) fn input(&mut self, input: &Input, dp: f32) -> Option<Gesture> {
        match *input {
            Input::Pointer(x, y) => {
                let point = [x as f32, y as f32];
                self.position = Some(point);
                let Some(press) = &mut self.press else {
                    self.hover = Some(point);
                    return None;
                };
                let moved = (point[0] - press.start[0]).hypot(point[1] - press.start[1]);
                if !press.dragging && moved < DRAG_START * dp {
                    return None;
                }
                press.dragging = true;
                self.hover = None;
                let delta = [point[0] - press.previous[0], point[1] - press.previous[1]];
                press.previous = point;
                Some(Gesture::Drag {
                    point: press.start,
                    delta,
                })
            }
            Input::Button(MouseButton::Left, true) => {
                let start = self.position?;
                self.press = Some(Press {
                    start,
                    previous: start,
                    dragging: false,
                });
                Some(Gesture::Press)
            }
            Input::Button(MouseButton::Left, false) => {
                let press = self.press.take()?;
                // A click acts where it happened: no earlier hover follows it.
                self.hover = None;
                Some(if press.dragging {
                    Gesture::Release
                } else {
                    Gesture::Click(self.position?)
                })
            }
            Input::Wheel([x, y]) => {
                self.hover = None;
                Some(Gesture::Wheel {
                    point: self.position?,
                    delta: [-x as f32 * WHEEL_LINE * dp, y as f32 * WHEEL_LINE * dp],
                })
            }
            // Motion while the frontend did not have the input went to the
            // game: the position is unknown until the pointer moves again.
            Input::Capture(_) | Input::Focus(false) => {
                let pressed = self.press.is_some();
                *self = Self::default();
                pressed.then_some(Gesture::Cancel)
            }
            _ => None,
        }
    }
    /// Forgets a press whose release came while the menu took no input; the
    /// release does not click. Whether there was one.
    pub(super) fn cancel_press(&mut self) -> bool {
        self.press.take().is_some()
    }
    /// The position the focus should follow, once per frame.
    pub(super) fn take_hover(&mut self) -> Option<[f32; 2]> {
        self.hover.take()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_short_press_clicks_and_a_long_drag_does_not() {
        let mut pointer = Pointer::default();
        let mut feed = |input| pointer.input(&input, 1.);
        assert_eq!(feed(Input::Pointer(10., 300.)), None);
        assert_eq!(
            feed(Input::Button(MouseButton::Left, true)),
            Some(Gesture::Press)
        );
        assert_eq!(feed(Input::Pointer(14., 303.)), None);
        assert_eq!(
            feed(Input::Button(MouseButton::Left, false)),
            Some(Gesture::Click([14., 303.]))
        );
        feed(Input::Button(MouseButton::Left, true));
        assert_eq!(
            feed(Input::Pointer(14., 143.)),
            Some(Gesture::Drag {
                point: [14., 303.],
                delta: [0., -160.],
            })
        );
        assert!(matches!(
            feed(Input::Pointer(14., 140.)),
            Some(Gesture::Drag {
                delta: [0., -3.],
                ..
            })
        ));
        assert_eq!(
            feed(Input::Button(MouseButton::Left, false)),
            Some(Gesture::Release)
        );
    }

    #[test]
    fn a_press_after_the_input_returns_waits_for_a_new_position() {
        let mut pointer = Pointer::default();
        let mut feed = |input| pointer.input(&input, 1.);
        feed(Input::Pointer(10., 300.));
        // The game had the pointer in between.
        feed(Input::Capture(false));
        feed(Input::Capture(true));
        feed(Input::Button(MouseButton::Left, true));
        assert_eq!(feed(Input::Button(MouseButton::Left, false)), None);
        // A press held when the window loses focus never clicks.
        feed(Input::Pointer(10., 300.));
        feed(Input::Button(MouseButton::Left, true));
        assert_eq!(feed(Input::Focus(false)), Some(Gesture::Cancel));
        assert_eq!(feed(Input::Button(MouseButton::Left, false)), None);
    }
}
