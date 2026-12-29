//! What the frontend's controller screens learn from the input owner: the
//! connected controllers and where they play, L + R joins, players whose
//! controller left a running game, what to save, and the mapping sheet's
//! capture.
use super::{
    seats::{ControllerList, ControllerSave},
    *,
};
use sdl3::joystick::JoystickId;

/// The keyboard's device id, as profiles and assignments name it.
pub(crate) const KEYBOARD_ID: &str = "0";

/// Nintendo's USB vendor id: its controllers label the face buttons as the guest does.
const NINTENDO_VENDOR: u16 = 0x057e;
impl ControllerInfo {
    /// The profile this controller plays with before it has one of its own.
    pub fn default_profile(&self, player: u32, style: ControllerStyle) -> InputProfile {
        if self.keyboard() {
            InputProfile::default_keyboard(player, style)
        } else {
            InputProfile::default_controller(
                &self.id,
                &self.name,
                player,
                style,
                self.nintendo_layout(),
            )
        }
    }
    /// Its face buttons are labelled as the guest's: A on the right, B at
    /// the bottom.
    pub fn nintendo_layout(&self) -> bool {
        self.vendor_id == Some(NINTENDO_VENDOR)
    }
}
#[derive(Clone, Debug)]
pub struct ConnectedController {
    pub info: ControllerInfo,
    /// Where this controller plays now, if at a seat.
    pub playing: Option<Playing>,
}
#[derive(Clone, Debug)]
pub enum ControllerEvent {
    /// The keyboard first, then every connected controller, after each change
    /// of the players or the connected set.
    Roster(Vec<ConnectedController>),
    /// Settings > Controllers, after each change of the players, the
    /// connected set or a setup.
    Controllers(ControllerList),
    /// L and R became held together on this controller while a controller
    /// screen watches for joins.
    Joined(String),
    /// The controller of this player (1 to 8) disconnected during a game; the
    /// spot is held.
    Disconnected(u32),
    /// Settings to write: a grown order, or the converted setups.
    Save(ControllerSave),
    /// The game's input was updated after a game's L + R screen applied its
    /// players.
    InputUpdated,
    /// The mapping sheet's capture `sequence` changed state.
    Capture {
        sequence: u64,
        state: super::CaptureState,
    },
    /// A reading for the Motion page's request `sequence`, taken at `at`.
    Motion {
        sequence: u64,
        reading: super::MotionReading,
        at: std::time::Instant,
    },
}

/// Edges of each controller's L + R chord while a controller screen watches.
/// A chord already held when watching starts joins at once; a controller that
/// is gone is forgotten, so it joins again when next seen held.
#[derive(Default)]
pub(super) struct JoinChords {
    chords: Vec<(JoystickId, bool)>,
    held: Vec<JoystickId>,
}
impl JoinChords {
    fn update(&mut self, gamepads: &gamepads::Gamepads, events: &mut Vec<ControllerEvent>) {
        gamepads.join_chords(&mut self.chords);
        let chords = &self.chords;
        self.held
            .retain(|id| chords.iter().any(|&(chord, held)| chord == *id && held));
        for &(id, held) in chords {
            if held && !self.held.contains(&id) {
                self.held.push(id);
                events.extend(gamepads.chord_controller(id).map(ControllerEvent::Joined));
            }
        }
    }
}

impl InputDelivery {
    /// Takes the controller events since the last call. Only the frontend
    /// delivery records them.
    pub fn drain_controller_events(&mut self) -> impl Iterator<Item = ControllerEvent> + '_ {
        self.controller_events.drain(..)
    }
    /// A controller screen opened or closed: L + R joins are reported only
    /// while one is open. A closed screen no longer waits for the game's
    /// input to update.
    pub fn watch_joins(&mut self, watch: bool) {
        self.joins = watch.then(JoinChords::default);
        if !watch {
            self.await_update = false;
        }
    }
    pub(super) fn update_joins(&mut self) {
        if let Some(joins) = &mut self.joins {
            joins.update(&self.gamepads, &mut self.controller_events);
        }
    }
    /// The controllers a player can play with, the keyboard first.
    pub(super) fn connected(&self) -> Vec<ControllerInfo> {
        std::iter::once(ControllerInfo::keyboard_device())
            .chain(self.gamepads.controllers())
            .collect()
    }
    /// Only the frontend delivery reports the roster.
    pub(super) fn publish_roster(&mut self) {
        let Some(seats) = self.seats.as_ref().filter(|_| self.navigation_enabled) else {
            return;
        };
        let roster = self
            .connected()
            .into_iter()
            .map(|info| ConnectedController {
                playing: seats.playing(&info.id),
                info,
            })
            .collect();
        let list = seats.list();
        self.controller_events.push(ControllerEvent::Roster(roster));
        self.controller_events
            .push(ControllerEvent::Controllers(list));
    }
    /// Reports a seating change: held players and what to save. The command
    /// line has nobody to report to.
    pub(super) fn seated(&mut self, seated: seats::Seated) {
        if !self.navigation_enabled {
            return;
        }
        self.controller_events.extend(
            seated
                .disconnected
                .into_iter()
                .map(ControllerEvent::Disconnected),
        );
        self.controller_events
            .extend(seated.save.map(ControllerEvent::Save));
    }
}
