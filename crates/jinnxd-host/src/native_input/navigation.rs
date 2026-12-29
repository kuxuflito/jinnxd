use super::gamepads::{AXIS_RANGE, NavigationSample};
use std::{
    collections::HashMap,
    time::{Duration, Instant},
};

/// A controller button that operates the frontend, read by its SDL physical
/// position before guest labels and profiles apply. `Plus` is the SDL Start
/// position and `Minus` the Back position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PadButton {
    Up,
    Down,
    Left,
    Right,
    South,
    East,
    West,
    North,
    LeftShoulder,
    RightShoulder,
    Plus,
    Minus,
    LeftTrigger,
    RightTrigger,
}
impl PadButton {
    pub const ALL: [Self; 14] = [
        Self::Up,
        Self::Down,
        Self::Left,
        Self::Right,
        Self::South,
        Self::East,
        Self::West,
        Self::North,
        Self::LeftShoulder,
        Self::RightShoulder,
        Self::Plus,
        Self::Minus,
        Self::LeftTrigger,
        Self::RightTrigger,
    ];
    pub const fn bit(self) -> u16 {
        1 << self as u16
    }
}

/// Edges of the buttons held across all controllers. The frontend owns
/// repeat and the meaning of each button.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NavigationEvent {
    Press(PadButton),
    Release(PadButton),
    /// The buttons of `PAUSE_CHORD` held together on one controller for
    /// `PAUSE_CHORD_HOLD`.
    PauseChord,
    Reset,
}

/// The left stick tilted beyond this, of full scale, is a direction.
pub(super) const DIRECTION_TILT: f32 = 16000. / AXIS_RANGE;
/// The pause chord: it opens the menu, and cancels a binding capture or ends an
/// input test. Back and Start held together are left alone, because some
/// handhelds start a stick calibration with them.
pub(super) const PAUSE_CHORD: u16 =
    PadButton::Plus.bit() | PadButton::LeftTrigger.bit() | PadButton::RightTrigger.bit();
/// How the interface asks for the pause chord.
#[cfg(feature = "rmlui")]
pub const PAUSE_CHORD_HINT: &str = "Hold Plus + ZL + ZR";
/// How long the pause chord is held before it acts.
pub const PAUSE_CHORD_HOLD: Duration = Duration::from_millis(1500);
const DIRECTIONS: u16 =
    PadButton::Up.bit() | PadButton::Down.bit() | PadButton::Left.bit() | PadButton::Right.bit();

/// Opposite directions held together cancel each other.
fn cancel_opposites(mut buttons: u16) -> u16 {
    for (a, b) in [
        (PadButton::Up, PadButton::Down),
        (PadButton::Left, PadButton::Right),
    ] {
        if buttons & a.bit() != 0 && buttons & b.bit() != 0 {
            buttons &= !(a.bit() | b.bit());
        }
    }
    buttons
}

#[derive(Default)]
pub(super) struct Navigation {
    held: u16,
    /// When each controller's chord started, and whether it already fired.
    chords: HashMap<sdl3::joystick::JoystickId, (Instant, bool)>,
}
impl Navigation {
    pub fn reset(&mut self, events: &mut Vec<NavigationEvent>) {
        self.held = 0;
        self.chords.clear();
        events.push(NavigationEvent::Reset);
    }
    pub fn update(
        &mut self,
        samples: &[NavigationSample],
        focused: bool,
        now: Instant,
        events: &mut Vec<NavigationEvent>,
    ) {
        self.chords
            .retain(|id, _| samples.iter().any(|sample| sample.id == *id));
        if !focused {
            return;
        }
        let mut held = 0;
        let mut chord = false;
        for sample in samples {
            let pressed = cancel_opposites(sample.buttons);
            held |= pressed;
            if pressed & PAUSE_CHORD == PAUSE_CHORD {
                let (started, fired) = self.chords.entry(sample.id).or_insert((now, false));
                if !*fired && now.duration_since(*started) >= PAUSE_CHORD_HOLD {
                    *fired = true;
                    chord = true;
                }
            } else {
                self.chords.remove(&sample.id);
            }
        }
        let held = held & !DIRECTIONS | cancel_opposites(held & DIRECTIONS);
        for button in PadButton::ALL {
            if self.held & button.bit() != 0 && held & button.bit() == 0 {
                events.push(NavigationEvent::Release(button));
            }
        }
        for button in PadButton::ALL {
            if self.held & button.bit() == 0 && held & button.bit() != 0 {
                events.push(NavigationEvent::Press(button));
            }
        }
        if chord {
            events.push(NavigationEvent::PauseChord);
        }
        self.held = held;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sdl3::joystick::JoystickId;
    fn sample(id: u32, buttons: &[PadButton]) -> NavigationSample {
        NavigationSample {
            id: JoystickId::new(id),
            buttons: buttons.iter().fold(0, |bits, button| bits | button.bit()),
        }
    }
    fn update(
        navigation: &mut Navigation,
        samples: &[NavigationSample],
        at: Instant,
    ) -> Vec<NavigationEvent> {
        let mut events = Vec::new();
        navigation.update(samples, true, at, &mut events);
        events
    }
    #[test]
    fn pause_chord_requires_full_hold_on_one_pad_and_fires_once() {
        let start = Instant::now();
        let mut navigation = Navigation::default();
        let chord = [
            PadButton::LeftTrigger,
            PadButton::RightTrigger,
            PadButton::Plus,
        ];
        // The triggers on one controller and Plus on another are no chord.
        let split = [sample(1, &chord[..2]), sample(2, &chord[2..])];
        update(&mut navigation, &split, start);
        assert!(
            !update(&mut navigation, &split, start + PAUSE_CHORD_HOLD)
                .contains(&NavigationEvent::PauseChord)
        );
        update(&mut navigation, &[sample(1, &[]), sample(2, &[])], start);
        let held = [sample(1, &chord), sample(2, &[])];
        update(&mut navigation, &held, start);
        let early = start + PAUSE_CHORD_HOLD - Duration::from_millis(1);
        assert!(!update(&mut navigation, &held, early).contains(&NavigationEvent::PauseChord));
        assert_eq!(
            update(&mut navigation, &held, start + PAUSE_CHORD_HOLD),
            [NavigationEvent::PauseChord]
        );
        assert!(update(&mut navigation, &held, start + 2 * PAUSE_CHORD_HOLD).is_empty());
    }
    #[test]
    fn opposite_directions_cancel_within_and_across_pads() {
        let now = Instant::now();
        let mut navigation = Navigation::default();
        assert!(
            update(
                &mut navigation,
                &[sample(1, &[PadButton::Left, PadButton::Right])],
                now
            )
            .is_empty()
        );
        update(&mut navigation, &[sample(1, &[])], now);
        // Two controllers holding opposite directions cancel too.
        assert!(
            update(
                &mut navigation,
                &[sample(1, &[PadButton::Up]), sample(2, &[])],
                now
            )
            .contains(&NavigationEvent::Press(PadButton::Up))
        );
        let opposite = [sample(1, &[PadButton::Up]), sample(3, &[])];
        update(&mut navigation, &opposite, now);
        let both = [sample(1, &[PadButton::Up]), sample(3, &[PadButton::Down])];
        assert_eq!(
            update(&mut navigation, &both, now),
            [NavigationEvent::Release(PadButton::Up)]
        );
    }
}
