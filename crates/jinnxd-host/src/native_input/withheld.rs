//! Controls held through a menu, a focus change or a connection, which act
//! only once they are let go.
use super::gamepads::Controls;

/// A stick or trigger this close to rest is let go.
const RELEASE_DEADZONE: f32 = 0.15;
/// A withheld stick or trigger moved this far off its way back to rest is in
/// use again. A thumb or finger that only holds it moves less.
const USED_DISTANCE: f32 = 0.25;

/// The controls of one gamepad that read as at rest for the game and the
/// frontend, because they were held when withholding began. Each one acts
/// again once it is let go, whatever the others do.
pub(super) struct WithheldControls {
    /// The next update withholds every control held then.
    begins: bool,
    buttons: u32,
    /// Where each withheld stick and trigger is held, in the order of
    /// `Controls::positions`.
    positions: [Option<[f32; 2]>; 4],
}
impl WithheldControls {
    /// For a gamepad that connects, whose controls can already be held.
    pub(super) fn connected() -> Self {
        Self {
            begins: true,
            buttons: 0,
            positions: [None; 4],
        }
    }
    /// Withholds every control held at the next update.
    pub(super) fn begin(&mut self) {
        self.begins = true;
    }
    /// Whether an update has anything to begin or to watch.
    pub(super) fn needs_update(&self) -> bool {
        self.begins || self.buttons != 0 || self.positions.iter().any(Option::is_some)
    }
    /// Begins withholding if asked to, and drops the controls that were let go.
    pub(super) fn update(&mut self, controls: &Controls) {
        if std::mem::take(&mut self.begins) {
            self.buttons = controls.buttons;
            self.positions = controls.positions.map(Some);
        }
        self.buttons &= controls.buttons;
        for (held, position) in self.positions.iter_mut().zip(controls.positions) {
            *held = held.and_then(|held| still_held(held, position));
        }
    }
    /// `controls` with the withheld ones at rest.
    pub(super) fn hide(&self, mut controls: Controls) -> Controls {
        controls.buttons &= !self.buttons;
        for (position, held) in controls.positions.iter_mut().zip(&self.positions) {
            if held.is_some() {
                *position = [0.; 2];
            }
        }
        controls
    }
}

/// How far a stick or trigger is from its center, of full scale.
fn distance_from_rest([x, y]: [f32; 2]) -> f32 {
    x.hypot(y)
}
/// Where a stick or trigger withheld at `held` is held once it reads
/// `position`, or None once it is let go. It is let go near rest and also when
/// it moves off its way back to rest, so a stick that rests off center or
/// reads a stuck value acts as soon as the player uses it. Distance from `held`
/// alone would not do: a stick springing back passes far from it before it
/// reaches rest. The way back shortens as the stick returns, so pushing it out
/// again is use.
fn still_held(held: [f32; 2], position: [f32; 2]) -> Option<[f32; 2]> {
    if distance_from_rest(position) < RELEASE_DEADZONE {
        return None;
    }
    let length_squared = (held[0] * held[0] + held[1] * held[1]).max(f32::EPSILON);
    let along = (position[0] * held[0] + position[1] * held[1]) / length_squared;
    let nearest = held.map(|axis| axis * along.clamp(0., 1.));
    let off_the_way = [position[0] - nearest[0], position[1] - nearest[1]];
    (distance_from_rest(off_the_way) <= USED_DISTANCE).then_some(nearest)
}
