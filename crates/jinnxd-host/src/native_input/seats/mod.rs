//! The frontend's players: saved setups per controller identity and a saved
//! player order, seated over connected controllers. The input owner keeps
//! one for the session; the
//! frontend's controller worker writes what it asks to save.
mod allocator;
mod conversion;
pub(super) mod identity;
mod setups;
#[cfg(test)]
mod tests;

use self::{
    allocator::{Listed, SeatPlan},
    setups::{Setup, Setups},
};
use super::{ControllerInfo, InputError, InputProfile};
use jinnxd_common::input::{ControllerStyle, HANDHELD_PLAYER};
use serde_json::Value;
use std::collections::HashMap;

/// The saved controller settings the frontend passes in.
#[derive(Clone, Debug, PartialEq)]
pub enum ControllerSettings {
    /// `input.controller_setups` and `input.controller_order` as saved.
    Saved {
        setups: Vec<Value>,
        order: Vec<String>,
    },
    /// No setups saved yet: the per-player profiles are converted once. An
    /// order saved before any setup stays as it is.
    Convert { order: Option<Vec<String>> },
}
impl Default for ControllerSettings {
    fn default() -> Self {
        Self::Convert { order: None }
    }
}

/// What the seats ask the frontend to save.
#[derive(Clone, Debug, PartialEq)]
pub struct ControllerSave {
    /// The converted setups, saved only while none are.
    pub setups: Option<Vec<Value>>,
    pub order: Vec<String>,
}

/// A controller row in Settings > Controllers.
#[derive(Clone, Debug, PartialEq)]
pub struct ControllerRow {
    /// Where its setup is saved; empty for a controller that reports no
    /// identity, which can't be changed.
    pub identity: String,
    /// The driver ID while it is connected.
    pub driver_id: Option<String>,
    /// 1 to 8, or 0 when it doesn't play now.
    pub player: u32,
    /// Disconnected during the game; its spot is kept.
    pub held: bool,
    /// Connected, but it didn't join the game's own L + R screen.
    pub sitting_out: bool,
    pub keyboard: bool,
    /// Its setup applies to every controller of its model.
    pub model: bool,
    /// The saved setup's name, else the name the controller reports.
    pub name: String,
    /// The name the controller reports (the last one seen while it is away).
    pub device_name: String,
    /// The type it plays as: the running game's, else its setup's.
    pub style: ControllerStyle,
}
impl ControllerRow {
    pub fn connected(&self) -> bool {
        self.driver_id.is_some()
    }
}

/// Settings > Controllers: the controllers in player order, the keyboard
/// last.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ControllerList {
    pub rows: Vec<ControllerRow>,
    /// The saved settings can't be read: changes play for the session and
    /// only a reset writes them.
    pub damaged: bool,
}

/// A change to a controller's setup.
#[derive(Clone, Debug, PartialEq)]
pub enum SetupEdit {
    /// The name shown in Controllers and on the L + R screen.
    Name(String),
    Style(ControllerStyle),
    /// A whole setup body, as saved.
    Body(Value),
    /// Forgets the setup saved under the identity: the controller plays its
    /// model's setup, or the defaults.
    Remove,
}
/// What to write for an edited setup.
#[derive(Clone, Debug, PartialEq)]
pub enum SetupChange {
    /// The body saved under the identity.
    Saved(Value),
    /// Nothing is saved under the identity any more.
    Removed,
}

/// The longest controller name, in characters.
const NAME_LENGTH: usize = 40;
/// The types a setup can be given; Handheld is a place.
const SETUP_STYLES: [ControllerStyle; 4] = [
    ControllerStyle::JoyPair,
    ControllerStyle::Pro,
    ControllerStyle::JoyLeft,
    ControllerStyle::JoyRight,
];

/// A seating change for the input owner to report.
#[derive(Debug, Default)]
pub(super) struct Seated {
    /// Players whose controller disconnected during the game (1 to 8).
    pub disconnected: Vec<u32>,
    pub save: Option<ControllerSave>,
}

/// Where a connected controller plays now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Playing {
    /// The player number, 1 to 8.
    pub player: u32,
    /// The type it plays as: Handheld at the handheld place, the running
    /// game's type, else its setup's.
    pub style: ControllerStyle,
}

pub(super) struct Seats {
    setups: Setups,
    /// The settings read; damaged ones are played as empty and never written.
    writable: bool,
    /// Setups converted from the per-player profiles, not saved yet.
    converted: Option<Vec<Value>>,
    plan: SeatPlan,
    /// Types the running game's L + R screen asked for, by identity: for that
    /// game only, never saved.
    game_types: HashMap<String, ControllerStyle>,
    docked: bool,
    /// Whether the running game accepts Handheld; true without a game.
    handheld_accepted: bool,
    connected: Vec<ControllerInfo>,
    /// The name each identity last reported, for controllers that are away.
    names: HashMap<String, String>,
}
impl Seats {
    /// Reads the settings and seats `connected`.
    pub(super) fn start(
        settings: &ControllerSettings,
        profiles: &[InputProfile],
        connected: Vec<ControllerInfo>,
        docked: bool,
    ) -> (Self, Seated) {
        let mut seats = Self {
            setups: Setups::default(),
            writable: false,
            converted: None,
            plan: SeatPlan::default(),
            game_types: HashMap::new(),
            docked,
            handheld_accepted: true,
            connected: Vec::new(),
            names: HashMap::new(),
        };
        seats.remember(connected);
        seats.load(settings, profiles, None);
        let seated = seats.seat(false);
        (seats, seated)
    }
    /// The settings changed: their setups apply at once. The order in use
    /// stays; this session writes it.
    pub(super) fn read(
        &mut self,
        settings: &ControllerSettings,
        profiles: &[InputProfile],
        docked: bool,
    ) {
        self.docked = docked;
        let order_in_use = std::mem::take(&mut self.setups.order);
        self.load(settings, profiles, Some(order_in_use));
    }
    /// Reads settings, converting `profiles` while no setups are saved. The
    /// next seating requests a save of converted setups. `order_in_use`
    /// replaces the saved order.
    fn load(
        &mut self,
        settings: &ControllerSettings,
        profiles: &[InputProfile],
        order_in_use: Option<Vec<String>>,
    ) {
        let (read, converted) = match settings {
            ControllerSettings::Saved { setups, order } => (Setups::parse(setups, order), None),
            ControllerSettings::Convert { order: saved } => {
                let (setups, converted_order) = conversion::convert(profiles, &self.connected);
                let order = saved.clone().unwrap_or(converted_order);
                (Setups::parse(&setups, &order), Some(setups))
            }
        };
        self.writable = read.is_ok();
        let setups = read.unwrap_or_else(|_| {
            log::error!(target: "Configuration", "Controller settings are damaged; controllers play with their defaults and nothing is saved.");
            Setups::default()
        });
        self.setups = match order_in_use {
            Some(order) => setups.with_order(order),
            None => setups,
        };
        self.converted = converted.filter(|_| self.writable);
    }
    /// The connected controllers changed (connection order, keyboard first).
    pub(super) fn update(&mut self, connected: Vec<ControllerInfo>) -> Seated {
        self.remember(connected);
        self.seat(self.plan.in_game)
    }
    fn remember(&mut self, connected: Vec<ControllerInfo>) {
        for controller in &connected {
            if !controller.keyboard() && identity::is_valid(&controller.identity) {
                self.names
                    .insert(controller.identity.clone(), controller.name.clone());
            }
        }
        self.connected = connected;
    }
    /// A game starts: players are numbered in order and kept until it stops.
    pub(super) fn game_started(&mut self) -> Seated {
        self.game_types.clear();
        self.seat(true)
    }
    /// The game stopped: held spots are dropped and gaps close.
    pub(super) fn game_stopped(&mut self) -> Seated {
        self.game_types.clear();
        self.handheld_accepted = true;
        self.seat(false)
    }
    /// Takes whether the running game accepts Handheld. True when that moves
    /// Player 1 to or from the handheld place.
    pub(super) fn set_handheld_accepted(&mut self, accepted: bool) -> bool {
        let before = self.input_player(1);
        self.handheld_accepted = accepted;
        self.input_player(1) != before
    }
    /// The input player for `player` (1 to 8). Undocked, Player 1 is the
    /// handheld place, unless the game doesn't accept Handheld: it then plays
    /// as Player 1, as a controller detached from the console does.
    fn input_player(&self, player: u32) -> u32 {
        if player == 1 && !self.docked && self.handheld_accepted {
            HANDHELD_PLAYER
        } else {
            player - 1
        }
    }
    /// An L + R screen's result: `joined` (driver IDs with the type the slot
    /// asked for, in player order) become the first players. A game's screen
    /// (`game`) has its types apply for that game only and the controllers
    /// that didn't join sit out the game. Returns the order to save, `None`
    /// when the settings can't be written.
    pub(super) fn reorder(
        &mut self,
        joined: &[(String, ControllerStyle)],
        game: bool,
    ) -> Option<Vec<String>> {
        let controllers: Vec<ControllerInfo> = joined
            .iter()
            .filter_map(|(id, _)| self.connected.iter().find(|c| c.id == *id).cloned())
            // The keyboard has no place in the order; on a game's screen it
            // plays where it joined, for that game.
            .filter(|c| game || !c.keyboard())
            .collect();
        if game {
            for (id, style) in joined {
                if let Some(controller) =
                    self.connected.iter().find(|c| c.id == *id && !c.keyboard())
                {
                    let controller = controller.clone();
                    self.game_type(&controller, *style);
                }
            }
        }
        self.plan = self.plan.reorder(
            &self.setups.order,
            &controllers,
            &self.connected,
            self.plan.in_game,
            game,
        );
        self.setups.order = self.plan.order.clone();
        self.writable.then(|| self.plan.order.clone())
    }
    /// A game's screen asked `controller` to play as `style`: it does for that
    /// game. A Pro Controller and a Joy-Con pair stay as they are, since HID
    /// plays each as the other, and Handheld is a place, never a type.
    fn game_type(&mut self, controller: &ControllerInfo, style: ControllerStyle) {
        let equivalent = |style| matches!(style, ControllerStyle::Pro | ControllerStyle::JoyPair);
        let playing = self.type_of(controller);
        if style == ControllerStyle::Handheld
            || playing == style
            || equivalent(playing) && equivalent(style)
            || controller.identity.is_empty()
        {
            return;
        }
        if self.setups.lookup(controller).style() == style {
            self.game_types.remove(&controller.identity);
        } else {
            self.game_types.insert(controller.identity.clone(), style);
        }
    }
    fn type_of(&self, controller: &ControllerInfo) -> ControllerStyle {
        self.game_types
            .get(&controller.identity)
            .copied()
            .unwrap_or_else(|| self.setups.lookup(controller).style())
    }
    /// Plans against the order in use, saves a grown order and reports the
    /// players whose controller left the game.
    fn seat(&mut self, in_game: bool) -> Seated {
        self.plan = self.plan.plan(&self.setups.order, &self.connected, in_game);
        let converted = self.converted.take();
        let save = (converted.is_some() || self.plan.order_changed && self.writable).then(|| {
            ControllerSave {
                setups: converted,
                order: self.plan.order.clone(),
            }
        });
        self.setups.order = self.plan.order.clone();
        Seated {
            disconnected: self.plan.disconnected.clone(),
            save,
        }
    }
    /// Forgets every setup and the order, the way out of damaged settings, and
    /// seats the connected controllers afresh; during a game players keep
    /// their numbers.
    pub(super) fn reset(&mut self) -> Seated {
        self.setups = Setups::default();
        self.writable = true;
        self.converted = None;
        self.seat(self.plan.in_game)
    }
    /// Settings > Controllers now.
    pub(super) fn list(&self) -> ControllerList {
        ControllerList {
            rows: self.rows(),
            damaged: !self.writable,
        }
    }
    /// The listing, then the keyboard unless it
    /// plays at a seat.
    fn rows(&self) -> Vec<ControllerRow> {
        let mut rows: Vec<ControllerRow> = self
            .plan
            .listing(&self.connected)
            .into_iter()
            .map(|listed| match listed {
                Listed::Seat(seat) => match &seat.controller {
                    Some(controller) => self.connected_row(controller, seat.player),
                    None => self.away_row(&seat.identity, seat.player, true),
                },
                Listed::Away(identity) => self.away_row(identity, 0, false),
                Listed::Idle {
                    controller,
                    sitting_out,
                } => ControllerRow {
                    sitting_out,
                    ..self.connected_row(controller, 0)
                },
            })
            .collect();
        let seated = |controller: &ControllerInfo| {
            self.plan.seats.iter().any(|seat| {
                seat.controller
                    .as_ref()
                    .is_some_and(|c| c.id == controller.id)
            })
        };
        let keyboard = self
            .plan
            .keyboard
            .as_ref()
            .or_else(|| self.connected.iter().find(|c| c.keyboard()))
            .filter(|keyboard| !seated(keyboard));
        if let Some(keyboard) = keyboard {
            let player = u32::from(self.plan.keyboard.is_some());
            rows.push(self.connected_row(keyboard, player));
        }
        rows
    }
    fn connected_row(&self, controller: &ControllerInfo, player: u32) -> ControllerRow {
        let identity = if identity::is_valid(&controller.identity) {
            controller.identity.clone()
        } else {
            String::new()
        };
        ControllerRow {
            model: !controller.keyboard() && identity::is_model(&identity),
            identity,
            driver_id: Some(controller.id.clone()),
            player,
            held: false,
            sitting_out: false,
            keyboard: controller.keyboard(),
            name: name_of(self.setups.saved_for(controller), &controller.name),
            device_name: controller.name.clone(),
            style: self.type_of(controller),
        }
    }
    fn away_row(&self, identity: &str, player: u32, held: bool) -> ControllerRow {
        let controller = self.away(identity);
        ControllerRow {
            identity: identity.to_owned(),
            driver_id: None,
            player,
            held,
            sitting_out: false,
            keyboard: false,
            model: identity::is_model(identity),
            name: name_of(self.setups.saved_for(&controller), &controller.name),
            device_name: controller.name.clone(),
            style: self.type_of(&controller),
        }
    }
    /// A controller known only by its identity, with the name it last
    /// reported.
    fn away(&self, identity: &str) -> ControllerInfo {
        ControllerInfo {
            id: String::new(),
            name: self.names.get(identity).cloned().unwrap_or_default(),
            vendor_id: identity::vendor_of(identity),
            identity: identity.to_owned(),
            model_identity: identity::model_of(identity),
        }
    }
    /// The controller a setup edit is for: a connected one with this
    /// identity, else the one that is away.
    fn controller_for(&self, identity: &str) -> ControllerInfo {
        self.connected
            .iter()
            .find(|controller| controller.identity == identity)
            .cloned()
            .unwrap_or_else(|| self.away(identity))
    }
    /// The setup the controller with `identity` plays, as saved.
    pub(super) fn setup_body(&self, identity: &str) -> Result<Value, InputError> {
        self.listed(identity)?;
        Ok(self
            .setups
            .lookup(&self.controller_for(identity))
            .saved_body())
    }
    fn listed(&self, identity: &str) -> Result<(), InputError> {
        if identity::is_valid(identity) && self.rows().iter().any(|row| row.identity == identity) {
            Ok(())
        } else {
            Err(InputError::Invalid(
                "Couldn't save. Connect this controller first.",
            ))
        }
    }
    /// Changes the setup saved under `identity`;
    /// it plays from the next rebuild, and every player keeps their number.
    /// Returns the body to write, `None` when the settings can't be written.
    pub(super) fn edit(
        &mut self,
        identity: &str,
        edit: SetupEdit,
    ) -> Result<Option<SetupChange>, InputError> {
        self.listed(identity)?;
        let current = self.setups.lookup(&self.controller_for(identity));
        let setup = match edit {
            SetupEdit::Name(name) => {
                let name = name.trim();
                let length = name.chars().count();
                if !(1..=NAME_LENGTH).contains(&length) || name.chars().any(char::is_control) {
                    return Err(InputError::Invalid("Use 1 to 40 characters."));
                }
                current.renamed(name.to_owned())
            }
            SetupEdit::Style(style) if !SETUP_STYLES.contains(&style) => {
                return Err(InputError::Invalid(
                    "Choose a controller type compatible with this player.",
                ));
            }
            // The running game's type is kept as the game's; another type
            // is the player's choice and ends it.
            SetupEdit::Style(style) if self.game_types.get(identity) == Some(&style) => current,
            SetupEdit::Style(style) => {
                self.game_types.remove(identity);
                current.retyped(style)
            }
            SetupEdit::Body(body) => Setup::parse(identity, &body)
                .map_err(|_| InputError::Invalid("Couldn't save these controller settings."))?,
            SetupEdit::Remove => {
                self.setups.remove(identity);
                return Ok(self.writable.then_some(SetupChange::Removed));
            }
        };
        let body = setup.saved_body();
        self.setups.save(identity, setup);
        Ok(self.writable.then_some(SetupChange::Saved(body)))
    }
    /// The input players now: one profile per playing controller, at its
    /// player and through its driver ID. Held spots have none.
    pub(super) fn profiles(&self) -> Vec<InputProfile> {
        self.playing_controllers()
            .map(|(controller, playing)| {
                self.setups.lookup(controller).config(
                    &controller.id,
                    self.input_player(playing.player),
                    Some(playing.style),
                )
            })
            .collect()
    }
    /// Where the controller with `driver_id` plays, if it plays at a seat. The
    /// keyboard playing only because no controller is connected has none.
    pub(super) fn playing(&self, driver_id: &str) -> Option<Playing> {
        self.plan
            .seats
            .iter()
            .filter_map(|seat| seat.controller.as_ref().map(|c| (c, seat.player)))
            .find(|(controller, _)| controller.id == driver_id)
            .map(|(controller, player)| self.playing_as(controller, player))
    }
    fn playing_as(&self, controller: &ControllerInfo, player: u32) -> Playing {
        let style = if self.input_player(player) == HANDHELD_PLAYER {
            ControllerStyle::Handheld
        } else {
            self.type_of(controller)
        };
        Playing { player, style }
    }
    fn playing_controllers(&self) -> impl Iterator<Item = (&ControllerInfo, Playing)> {
        self.plan
            .seats
            .iter()
            .filter_map(|seat| seat.controller.as_ref().map(|c| (c, seat.player)))
            .chain(self.plan.keyboard.iter().map(|keyboard| (keyboard, 1)))
            .map(|(controller, player)| (controller, self.playing_as(controller, player)))
    }
}

/// A row's name: the saved setup's when it has one, else the controller's
/// own.
fn name_of(saved: Option<&Setup>, reported: &str) -> String {
    saved
        .map(Setup::name)
        .filter(|name| !name.trim().is_empty())
        .unwrap_or(reported)
        .to_owned()
}
