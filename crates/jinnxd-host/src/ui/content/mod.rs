//! Updates, DLC, mods and live cheats. Services own the selections; this
//! screen keeps focus and the local delete confirmation.
mod cells;
mod markup;
#[cfg(test)]
mod tests;

use super::{
    input::Action,
    prompts::Prompts,
    services::queue_failed,
    view::{Group, Slot, View},
};
use crate::{
    frontend::services::{
        Command, GameContentDocument, GameContentEvent, GameContentOperation, GameContentPage,
        Services,
    },
    ui::Entry,
};
use cells::{Cell, Kind};
use jinnxd_vulkan::Result;

/// A question over the page: deleting a mod added by hand, removing a repository mod, or
/// applying the settings an enabled mod suggests.
struct Confirmation {
    question: Question,
    /// The selected answer: 0 for yes, 1 for no.
    selected: usize,
}
enum Question {
    /// Delete the mod at `key`, named `name`.
    Delete { key: String, name: String },
    /// Remove the repository mod `id`, named `name`.
    Remove { id: String, name: String },
    /// Apply the settings the document's offer lists.
    Settings,
}

pub(super) struct Content {
    port: Services,
    entry: Entry,
    page: GameContentPage,
    document: Option<GameContentDocument>,
    cells: Vec<Cell>,
    selected: usize,
    confirmation: Option<Confirmation>,
    pending: Option<u64>,
    error: Option<String>,
}

impl Content {
    pub(super) fn shown(&self) -> bool {
        self.document.is_some()
    }
    pub(super) fn opening(&self) -> bool {
        self.document.is_none() && self.pending.is_some()
    }
    pub(super) fn matches_game(&self, entry: &Entry) -> bool {
        super::sheets::same_game(&self.entry, entry)
    }
    pub(super) fn matches_open(&self, entry: &Entry, page: GameContentPage) -> bool {
        self.page == page && self.matches_game(entry)
    }

    pub(super) fn live(&self) -> bool {
        self.page == GameContentPage::LiveCheats
    }
    pub(super) fn open(
        port: Services,
        entry: Entry,
        page: GameContentPage,
        requests: &mut u64,
    ) -> Self {
        let mut content = Self {
            port,
            entry: entry.clone(),
            page,
            document: None,
            cells: Vec::new(),
            selected: 0,
            confirmation: None,
            pending: None,
            error: None,
        };
        content.send(GameContentOperation::Open { entry, page }, requests);
        content
    }

    fn send(&mut self, operation: GameContentOperation, requests: &mut u64) {
        *requests += 1;
        let request = *requests;
        match self
            .port
            .try_send(Command::GameContent { request, operation })
        {
            Ok(()) => {
                self.pending = Some(request);
                self.error = None;
            }
            Err(error) => self.error = Some(queue_failed(error)),
        }
    }

    pub(super) fn done(&mut self, event: GameContentEvent) {
        if self.pending != Some(event.request) {
            return;
        }
        self.pending = None;
        let document = match event.result {
            Ok(document) => document,
            Err(error) => {
                self.error = Some(error);
                return;
            }
        };
        if matches!(document, GameContentDocument::Closed) {
            return;
        }
        let identity = self.cells.get(self.selected).map(Cell::identity);
        let first = self.document.is_none();
        self.cells = cells::for_document(&document);
        self.selected = identity
            .and_then(|identity| {
                self.cells
                    .iter()
                    .position(|cell| cell.identity() == identity)
            })
            .unwrap_or_else(|| self.selected.min(self.cells.len().saturating_sub(1)));
        if first && let GameContentDocument::Updates(updates) = &document {
            self.selected = self
                .cells
                .iter()
                .position(|cell| match &updates.active {
                    None => cell.kind == Kind::NoUpdate,
                    Some(key) => cell.kind == Kind::Update && cell.key == *key,
                })
                .unwrap_or(0);
        }
        if let Some(confirmation) = &self.confirmation {
            let valid = match (&document, &confirmation.question) {
                (GameContentDocument::Mods(mods), Question::Delete { key, .. }) => mods
                    .mods
                    .iter()
                    .any(|item| item.key == *key && item.deletable),
                (GameContentDocument::Mods(mods), Question::Remove { id, .. }) => mods
                    .repository
                    .categories
                    .iter()
                    .flat_map(|category| &category.mods)
                    .any(|item| item.id == *id && item.installed.is_some()),
                (GameContentDocument::Mods(mods), Question::Settings) => {
                    mods.repository.settings_offer.is_some()
                }
                _ => false,
            };
            if !valid {
                self.confirmation = None;
            }
        }
        if self.confirmation.is_none()
            && matches!(&document, GameContentDocument::Mods(mods) if mods.repository.settings_offer.is_some())
        {
            self.confirmation = Some(Confirmation {
                question: Question::Settings,
                selected: 0,
            });
        }
        self.document = Some(document);
        self.error = event.error;
    }

    /// Closing is local; the worker finishes an accepted mutation before Close.
    pub(super) fn act(&mut self, action: Action, requests: &mut u64) -> bool {
        if self.confirmation.is_some() {
            self.confirm(action, requests);
            return false;
        }
        if action == Action::Back {
            self.send(GameContentOperation::Close, requests);
            return true;
        }
        if self.cells.is_empty() {
            return false;
        }
        if matches!(
            action,
            Action::Up | Action::Down | Action::Left | Action::Right
        ) {
            self.selected = cells::move_in_columns(&self.cells, self.selected, action);
        } else if action == Action::X
            && let Some(item) = self.deletable()
        {
            self.confirmation = Some(Confirmation {
                question: Question::Delete {
                    key: item.key.clone(),
                    name: item.name.clone(),
                },
                selected: 1,
            });
        } else if action == Action::Accept
            && self.cells[self.selected].kind == Kind::ModRemove
            && let Some(name) = self.repository_mod_name(&self.cells[self.selected].key)
        {
            self.confirmation = Some(Confirmation {
                question: Question::Remove {
                    id: self.cells[self.selected].key.clone(),
                    name,
                },
                selected: 1,
            });
        } else if action == Action::Accept
            && self.pending.is_none()
            && let Some(operation) = self.cells[self.selected].operation.clone()
        {
            self.send(operation, requests);
        }
        false
    }

    fn confirm(&mut self, action: Action, requests: &mut u64) {
        let confirmation = self.confirmation.as_mut().expect("confirmation");
        match action {
            Action::Left | Action::Up => confirmation.selected = 0,
            Action::Right | Action::Down => confirmation.selected = 1,
            Action::Accept | Action::Back => {
                let yes = action == Action::Accept && confirmation.selected == 0;
                let question = self.confirmation.take().expect("confirmation").question;
                let operation = match question {
                    Question::Delete { key, .. } => {
                        yes.then_some(GameContentOperation::DeleteMod(key))
                    }
                    Question::Remove { id, .. } => {
                        yes.then_some(GameContentOperation::RemoveMod(id))
                    }
                    Question::Settings => Some(GameContentOperation::AnswerModSettings(yes)),
                };
                if let Some(operation) = operation
                    && self.pending.is_none()
                {
                    self.send(operation, requests);
                }
            }
            _ => {}
        }
    }

    fn repository_mod_name(&self, id: &str) -> Option<String> {
        let GameContentDocument::Mods(mods) = self.document.as_ref()? else {
            return None;
        };
        mods.repository
            .categories
            .iter()
            .flat_map(|category| &category.mods)
            .find(|item| item.id == id)
            .map(|item| item.name.clone())
    }

    fn deletable(&self) -> Option<&crate::frontend::services::GameMod> {
        let cell = self.cells.get(self.selected)?;
        if cell.kind != Kind::Mod || self.page == GameContentPage::LiveCheats {
            return None;
        }
        let GameContentDocument::Mods(mods) = self.document.as_ref()? else {
            return None;
        };
        mods.mods
            .iter()
            .find(|item| item.key == cell.key && item.deletable)
    }

    pub(super) fn prompts(&self) -> Prompts {
        Prompts {
            moves: !self.cells.is_empty() || self.confirmation.is_some(),
            accept: self.document.is_some().then_some("Select"),
            x: (self.confirmation.is_none() && self.deletable().is_some()).then_some("Delete"),
            back: Some(if self.confirmation.is_some() {
                "Cancel"
            } else {
                "Back"
            }),
            ..Default::default()
        }
    }

    pub(super) fn render(&self, view: &mut View, running: Option<u64>) -> Result<()> {
        view.slot(Slot::ContentSheet, |out| markup::render(self, out, running))?;
        view.focus(
            Group::ContentControls,
            Some(
                self.confirmation
                    .as_ref()
                    .map_or(self.selected, |confirm| confirm.selected),
            ),
        )
    }
}
