//! The L + R screen: a game's controller request, and Reorder controllers,
//! the same screen with no game asking.
mod assignment;
mod markup;
mod notice;
pub(super) use markup::style_label;
pub(super) use notice::DisconnectNotice;

use self::assignment::Assignment;
use super::{input::Action, prompts::Prompts};
use crate::{
    frontend::{applets::UiRequestId, services::OrderedController},
    native_input::ConnectedController,
};
use jinnxd_common::input::{ControllerStyle, HANDHELD_PLAYER};
use jinnxd_services::applet::provider::ControllerSupportRequest;

/// The most players a request names.
const MAX_PLAYERS: usize = 8;
/// The styles a game may accept, in the order a join tries them: Handheld
/// last, so the first player's style still fits when others join.
const GAME_STYLES: [ControllerStyle; 5] = [
    ControllerStyle::Pro,
    ControllerStyle::JoyPair,
    ControllerStyle::JoyLeft,
    ControllerStyle::JoyRight,
    ControllerStyle::Handheld,
];
/// Reorder keeps each controller's style; Handheld is a place, not a style.
const REORDER_STYLES: [ControllerStyle; 4] = [
    ControllerStyle::Pro,
    ControllerStyle::JoyPair,
    ControllerStyle::JoyLeft,
    ControllerStyle::JoyRight,
];

enum Request {
    Game {
        id: UiRequestId,
        game: String,
        minimum: usize,
        /// RGBA, R in the low byte, per slot.
        colors: Vec<u32>,
        texts: Vec<String>,
    },
    Reorder,
}

/// The actions under the cards, left to right.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Button {
    /// Continue, or Done on Reorder controllers.
    Continue,
    UseKeyboard,
    Reset,
    Cancel,
    /// Opens the pause menu over a game's request.
    Menu,
}
const GAME_BUTTONS: &[Button] = &[
    Button::Continue,
    Button::UseKeyboard,
    Button::Reset,
    Button::Cancel,
    Button::Menu,
];
const REORDER_BUTTONS: &[Button] = &[Button::Continue, Button::Reset, Button::Cancel];

/// What the screen asks of its owner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Outcome {
    /// Save and play the order: [`ControllerApplet::players`].
    Apply,
    Cancel,
    /// Open the pause menu; the game's request waits under it.
    Menu,
}

pub(super) struct ControllerApplet {
    request: Request,
    assignment: Assignment,
    /// The focused control: the cards, then the buttons.
    focus: usize,
    /// The button column Down returns to from the cards.
    column: usize,
    /// The last step's slots (left, reached), kept until the next change so
    /// the two tiles slide once.
    swap: Option<(usize, usize)>,
    /// The last order could not be saved; the screen stays open.
    failed: bool,
    /// The order sent and not answered yet; commands wait for it.
    applying: Option<u64>,
    /// The order applied, and the game's input was updated since: a game's
    /// screen answers after both, as HID sees its players only then.
    applied: bool,
    updated: bool,
}
impl ControllerApplet {
    pub(super) fn game(
        id: UiRequestId,
        request: &ControllerSupportRequest,
        game: &str,
        roster: &[ConnectedController],
    ) -> Self {
        let maximum =
            usize::try_from(request.max_players).map_or(1, |max| max.clamp(1, MAX_PLAYERS));
        let minimum = usize::try_from(request.min_players).map_or(0, |min| min.min(maximum));
        let handheld = !request.docked && request.supported_players.contains(&HANDHELD_PLAYER);
        let allowed = GAME_STYLES
            .into_iter()
            .filter(|style| {
                request.supported_styles & style.bits() != 0
                    && (*style != ControllerStyle::Handheld || handheld)
            })
            .collect();
        let mut players: Vec<_> = roster.iter().filter(|c| c.playing.is_some()).collect();
        players.sort_by_key(|c| c.playing.map(|p| p.player));
        let assignment = Assignment::new(minimum, maximum, allowed, &players);
        Self::open(
            Request::Game {
                id,
                game: game.into(),
                minimum,
                colors: request.identification_colors.clone(),
                texts: request.explain_texts.clone(),
            },
            assignment,
        )
    }
    /// One slot per connected controller; everyone presses L + R again.
    pub(super) fn reorder(roster: &[ConnectedController]) -> Self {
        let assignment = Assignment::new(0, reorder_slots(roster), REORDER_STYLES.into(), &[]);
        Self::open(Request::Reorder, assignment)
    }
    fn open(request: Request, assignment: Assignment) -> Self {
        let column = if assignment.can_continue() { 0 } else { 1 };
        Self {
            focus: assignment.slots().len() + column,
            request,
            assignment,
            column,
            swap: None,
            failed: false,
            applying: None,
            applied: false,
            updated: false,
        }
    }
    /// The guest request this screen answers; `None` on Reorder controllers.
    pub(super) fn guest_request(&self) -> Option<UiRequestId> {
        match self.request {
            Request::Game { id, .. } => Some(id),
            Request::Reorder => None,
        }
    }
    pub(super) fn reorders(&self) -> bool {
        matches!(self.request, Request::Reorder)
    }
    pub(super) fn focus(&self) -> usize {
        self.focus
    }
    /// The buttons the screen takes; its hint is its own (see `markup`).
    pub(super) fn prompts(&self) -> Prompts {
        Prompts {
            moves: true,
            accept: Some("Select"),
            x: Some("Remove"),
            back: Some("Cancel"),
            ..Default::default()
        }
    }
    fn buttons(&self) -> &'static [Button] {
        match self.request {
            Request::Game { .. } => GAME_BUTTONS,
            Request::Reorder => REORDER_BUTTONS,
        }
    }
    fn can_continue(&self) -> bool {
        self.reorders() || self.assignment.can_continue()
    }
    /// Starts a command: none while an order is on its way, and each one
    /// clears the save error and the last slide.
    fn command(&mut self) -> bool {
        if self.applying.is_some() {
            return false;
        }
        self.failed = false;
        self.swap = None;
        true
    }
    /// Focus moves along the cards and the buttons; a picked-up controller
    /// moves with Left and Right until A or B places it.
    pub(super) fn act(
        &mut self,
        action: Action,
        roster: &[ConnectedController],
    ) -> Option<Outcome> {
        let slots = self.assignment.slots().len();
        if let Some(moving) = self.assignment.moving() {
            self.focus = moving;
            let direction = match action {
                Action::Left => -1,
                Action::Right => 1,
                Action::Accept | Action::Back => {
                    if self.command() {
                        self.assignment.place();
                    }
                    return None;
                }
                _ => return None,
            };
            if self.command() && self.assignment.step(direction) {
                let reached = self
                    .assignment
                    .moving()
                    .expect("a step keeps the controller moving");
                self.swap = Some((moving, reached));
                self.focus = reached;
            }
            return None;
        }
        if action == Action::Back {
            return self.command().then_some(Outcome::Cancel);
        }
        if self.focus < slots {
            self.act_on_card(action, slots);
            return None;
        }
        let column = self.focus - slots;
        let buttons = self.buttons();
        match action {
            Action::Left => self.focus = slots + column.saturating_sub(1),
            Action::Right => self.focus = slots + (column + 1).min(buttons.len() - 1),
            Action::Up => {
                self.column = column;
                self.focus = column.min(slots - 1);
            }
            Action::Accept => return self.press(buttons[column], roster),
            _ => {}
        }
        None
    }
    fn act_on_card(&mut self, action: Action, slots: usize) {
        let card = self.focus;
        let filled = self.assignment.slots()[card].is_some();
        match action {
            Action::Left => self.focus = card.saturating_sub(1),
            Action::Right => self.focus = (card + 1).min(slots - 1),
            Action::Down => self.focus = slots + self.column,
            Action::Accept if filled => {
                if self.command() {
                    self.assignment.pick_up(card);
                }
            }
            Action::X if filled => {
                if self.command() {
                    self.assignment.remove(card);
                }
            }
            _ => {}
        }
    }
    fn press(&mut self, button: Button, roster: &[ConnectedController]) -> Option<Outcome> {
        // Continue does nothing until the game's minimum is met.
        if button == Button::Continue && !self.can_continue() {
            return None;
        }
        if !self.command() {
            return None;
        }
        match button {
            Button::Continue => return Some(Outcome::Apply),
            Button::UseKeyboard => {
                if let Some(keyboard) = roster.iter().find(|c| c.info.keyboard()) {
                    self.assignment.join(keyboard, roster);
                }
            }
            Button::Reset => self.assignment.reset(),
            Button::Cancel => return Some(Outcome::Cancel),
            Button::Menu => return Some(Outcome::Menu),
        }
        None
    }
    /// L + R on `id`: it takes the next free slot.
    pub(super) fn joined(&mut self, id: &str, roster: &[ConnectedController]) {
        let Some(controller) = roster.iter().find(|c| c.info.id == id) else {
            return;
        };
        if self.command() {
            self.assignment.join(controller, roster);
        }
    }
    /// The connected controllers changed. Reorder's slots follow them; the
    /// focus goes to the remembered button column, or stays on a card still
    /// there.
    pub(super) fn roster_changed(&mut self, roster: &[ConnectedController]) {
        let before = self.assignment.slots().to_vec();
        self.assignment.connected(roster);
        if self.reorders() {
            self.assignment.resize(reorder_slots(roster));
        }
        // A running slide keeps going unless the cards changed.
        if self.assignment.slots() != before {
            self.swap = None;
        }
        let slots = self.assignment.slots().len();
        if let Some(moving) = self.assignment.moving() {
            self.focus = moving;
        } else if slots != before.len() {
            self.focus = if self.focus >= before.len() {
                slots + self.column
            } else {
                self.focus.min(slots - 1)
            };
        }
    }
    /// The filled slots' connected controllers, in player order.
    pub(super) fn players(&self, roster: &[ConnectedController]) -> Vec<OrderedController> {
        self.assignment
            .slots()
            .iter()
            .flatten()
            .filter_map(|holder| {
                let controller = roster.iter().find(|c| c.info.id == holder.device)?;
                Some(OrderedController {
                    info: controller.info.clone(),
                    style: holder.style,
                })
            })
            .collect()
    }
    /// The order `request` was sent; commands wait for its answer.
    pub(super) fn applying(&mut self, request: u64) {
        self.applying = Some(request);
        self.applied = false;
        self.updated = false;
    }
    /// The order applied. True when the screen is done: Reorder controllers
    /// at once, a game's screen once the game's input was updated too.
    pub(super) fn order_applied(&mut self) -> bool {
        self.applied = true;
        self.reorders() || self.updated
    }
    /// The game's input was updated. True when the screen is done.
    pub(super) fn input_updated(&mut self) -> bool {
        if self.applying.is_none() {
            return false;
        }
        self.updated = true;
        self.applied
    }
    /// The order could not be sent or saved.
    pub(super) fn failed(&mut self) {
        self.applying = None;
        self.failed = true;
    }
    /// Whether `request` is this screen's order on its way.
    pub(super) fn awaits(&self, request: u64) -> bool {
        self.applying == Some(request)
    }
}

/// One slot per connected controller; the keyboard has no place in the order.
fn reorder_slots(roster: &[ConnectedController]) -> usize {
    roster
        .iter()
        .filter(|c| !c.info.keyboard())
        .count()
        .clamp(1, MAX_PLAYERS)
}

#[cfg(test)]
mod tests;
