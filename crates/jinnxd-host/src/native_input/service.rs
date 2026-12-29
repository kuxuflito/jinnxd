//! Owned controller editor messages executed only by the existing SDL owner.
use super::*;

#[derive(Clone, Debug)]
pub enum InputOperation {
    /// An L + R screen's players, in player order: driver IDs with the type
    /// each slot asked for. `game` is a game's own screen.
    Reorder {
        players: Vec<(String, ControllerStyle)>,
        game: bool,
    },
    /// The setup of the controller with this identity, as saved.
    Setup(String),
    /// Changes the setup of the controller with this identity; it plays at
    /// once.
    EditSetup { identity: String, edit: SetupEdit },
    /// Forgets every setup and the order; the connected controllers are
    /// seated afresh.
    ResetControllers,
}
#[derive(Clone, Debug)]
pub enum InputOperationResult {
    /// The order to save, or `None` when the settings can't be written.
    Reordered(Option<Vec<String>>),
    Setup(serde_json::Value),
    /// What to write for the edited setup, or `None` when the settings
    /// can't be written.
    SetupSaved(Option<SetupChange>),
    ControllersReset,
}
impl InputDelivery {
    /// Runs a controller editor operation under the delivery lock. The SDL
    /// driver keeps the device list current; no native handle is returned.
    pub fn service_operation(
        &mut self,
        operation: InputOperation,
    ) -> Result<InputOperationResult, InputError> {
        match operation {
            InputOperation::Reorder { players, game } => {
                let order = self.frontend_seats()?.reorder(&players, game);
                self.rebuild()?;
                // A game's screen answers once the game's input was updated;
                // with no game attached there is nothing to wait for.
                if game {
                    if self.sink.is_some() {
                        self.await_update = true;
                    } else {
                        self.controller_events.push(ControllerEvent::InputUpdated);
                    }
                }
                Ok(InputOperationResult::Reordered(order))
            }
            InputOperation::Setup(identity) => self
                .frontend_seats()?
                .setup_body(&identity)
                .map(InputOperationResult::Setup),
            InputOperation::EditSetup { identity, edit } => {
                let change = self.frontend_seats()?.edit(&identity, edit)?;
                // Every player keeps their number; only the setups changed.
                self.rebuild_keeping_history()?;
                Ok(InputOperationResult::SetupSaved(change))
            }
            InputOperation::ResetControllers => {
                let seated = self.frontend_seats()?.reset();
                self.seated(seated);
                self.rebuild()?;
                Ok(InputOperationResult::ControllersReset)
            }
        }
    }
    fn frontend_seats(&mut self) -> Result<&mut seats::Seats, InputError> {
        self.seats
            .as_mut()
            .ok_or(InputError::Invalid("Controller settings are unavailable."))
    }
}
