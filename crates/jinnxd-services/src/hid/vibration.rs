use super::*;

/// The current left and right values of each input player, `None` for a player
/// without a controller.
#[derive(Default)]
pub(super) struct VibrationState([Option<[Vibration; 2]>; 9]);

impl HidState {
    /// The current left and right values of `player`.
    pub fn vibration(&self, player: u32) -> [Vibration; 2] {
        let state = self.vibration.lock().unwrap();
        state
            .0
            .get(player as usize)
            .copied()
            .flatten()
            .unwrap_or([Vibration::NEUTRAL; 2])
    }
    /// Whether `player` has a controller, and with it the device at `position`.
    pub(super) fn has_vibration_device(&self, player: u32, position: u8) -> bool {
        let state = self.vibration.lock().unwrap();
        state
            .0
            .get(player as usize)
            .copied()
            .flatten()
            .is_some_and(|pair| usize::from(position) < pair.len())
    }
    /// Sets one vibration device of `player`; the player's other device keeps
    /// its value. Without a controller there is no device to set.
    pub(super) fn set_vibration(&self, player: u32, position: u8, value: Vibration) {
        let mut state = self.vibration.lock().unwrap();
        if let Some(Some(pair)) = state.0.get_mut(player as usize)
            && let Some(device) = pair.get_mut(usize::from(position))
        {
            *device = value;
        }
    }
    /// A player who keeps a controller keeps its vibration; a player who gets
    /// one starts at rest.
    pub(super) fn assign_vibration(&self, has_controller: [bool; 9]) {
        let mut state = self.vibration.lock().unwrap();
        for (pair, has_controller) in state.0.iter_mut().zip(has_controller) {
            *pair = has_controller.then(|| pair.unwrap_or([Vibration::NEUTRAL; 2]));
        }
    }
}
