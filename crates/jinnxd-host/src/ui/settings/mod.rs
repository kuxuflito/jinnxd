//! Settings for all games or one game: categories, fields, choices and editors.
//! Services own the draft and answer requests with the whole document;
//! the screen keeps the view and focus.
use super::{
    focus::{Ends, step},
    input::Action,
    keyboard::{Keyboard, Labels, Typed},
    prompts::Prompts,
    services::queue_failed,
    storage,
    view::{Doc, Layers, Mode, View as Document},
};
use crate::{
    frontend::{
        editor::{EditorOptions, TextEditor},
        services::{
            Choice, Command, Services, SettingEditor, SettingField, SettingValue, SettingsDocument,
            SettingsOperation, SettingsScope, SystemFilesStatus, SystemFilesView, TextField,
        },
    },
    ui::Entry,
};
use clock::{ClockEditor, PART_NAMES};
use jinnxd_content::GuestTarget;
use system_files::SystemFilesPage;

mod clock;
mod sheet;
mod system_files;
#[cfg(test)]
mod tests;

/// What the screen asks of the frontend.
pub(super) enum Outcome {
    Close,
    /// Opens Settings > Controllers over Settings; Settings shows again when
    /// it closes.
    Controllers,
    /// Closes Settings and asks to restart the running game.
    RestartGame,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum View {
    Categories,
    Fields,
    /// The field's options, or its multiple choice.
    Choices,
    TextActions,
    Clock,
    /// Save, Discard or Cancel before leaving with changes.
    Exit,
    Reset,
}

/// What a request asked, for its answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Asked {
    Open,
    Set,
    Generate,
    SetClock,
    Save,
    Discard,
    Reset,
}
impl Asked {
    fn of(operation: &SettingsOperation) -> Self {
        match operation {
            SettingsOperation::Open(_) => Self::Open,
            SettingsOperation::Set { .. } => Self::Set,
            SettingsOperation::Generate(_) => Self::Generate,
            SettingsOperation::SetClock(_) => Self::SetClock,
            SettingsOperation::Save => Self::Save,
            SettingsOperation::Discard => Self::Discard,
            SettingsOperation::ResetDefaults => Self::Reset,
        }
    }
}

/// What follows once Save or Discard on the exit question is answered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AfterExit {
    Close,
    /// Opens the settings of this scope.
    Open(SettingsScope),
}

/// What the keyboard over the sheet types.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Typing {
    /// The field's text.
    Value,
    ClockPart(usize),
    Search,
}

/// The rows of the views with fixed rows.
const CLOCK_SET: usize = 6;
const CLOCK_BACK: usize = 7;
const CLOCK_ROWS: usize = 8;
const EXIT_CANCEL: usize = 2;
const RESET_CANCEL: usize = 1;
/// Text actions, in row order.
const EDIT_CODE: usize = 0;
const GENERATE_CODE: usize = 1;
const PUBLIC_NETWORK: usize = 2;
const SHOW_CODE: usize = 3;
const TEXT_ACTION_ROWS: usize = 5;
/// A multiple choice's rows before its options: Search and All classes.
const SEARCH: usize = 0;
const ALL_OPTIONS: usize = 1;
/// Maximum search length in UTF-16 units.
const SEARCH_LENGTH: usize = 80;

pub(super) struct Settings {
    port: Services,
    /// Whose settings these are.
    scope: SettingsScope,
    /// The name of the game whose settings these are; empty for All games
    /// and console defaults.
    game_name: String,
    /// `None` until the first answer, and after a failed open.
    document: Option<SettingsDocument>,
    /// The outstanding request and what it asked.
    pub(super) pending: Option<(u64, Asked)>,
    sequence: u64,
    /// Why the last request failed, or the typed clock part is out of range.
    error: Option<String>,
    view: View,
    /// The category the fields view shows, by its row.
    category: usize,
    /// The field an editor edits.
    key: Option<&'static str>,
    field_focus: usize,
    /// The row focused once the outstanding request is answered.
    resume: usize,
    focus: usize,
    /// What follows once Save or Discard on the exit question is answered.
    after_exit: Option<AfterExit>,
    /// The private network code shows in the help line.
    reveal: bool,
    /// Filters a searchable field's options.
    query: String,
    keyboard: Option<(Typing, Keyboard)>,
    clock: Option<ClockEditor>,
    /// The Keys and firmware page, opened from its row of the fields.
    system_files: Option<SystemFilesPage>,
}
impl Settings {
    /// Opens on the categories and reads the settings of `game`, or of all games.
    pub(super) fn open(port: Services, game: Option<Entry>) -> Self {
        let scope = game
            .as_ref()
            .map_or(SettingsScope::AllGames, SettingsScope::of_game);
        let mut settings = Self {
            port,
            scope,
            game_name: game.map_or_else(String::new, |entry| entry.name),
            document: None,
            pending: None,
            sequence: 0,
            error: None,
            view: View::Categories,
            category: 0,
            key: None,
            field_focus: 0,
            resume: 0,
            focus: 0,
            after_exit: None,
            reveal: false,
            query: String::new(),
            keyboard: None,
            clock: None,
            system_files: None,
        };
        settings.request(SettingsOperation::Open(scope), None);
        settings
    }
    /// Opens the settings of `scope` on their categories.
    fn open_scope(&mut self, scope: SettingsScope) {
        self.scope = scope;
        self.document = None;
        self.view = View::Categories;
        self.category = 0;
        self.field_focus = 0;
        self.key = None;
        self.after_exit = None;
        self.request(SettingsOperation::Open(scope), Some(0));
    }
    /// Sends `operation`; the focus returns to `focus`, or the focused row,
    /// once it is answered. A request waits for the one outstanding.
    fn request(&mut self, operation: SettingsOperation, focus: Option<usize>) {
        if self.pending.is_some() {
            return;
        }
        self.error = None;
        self.reveal = false;
        self.resume = focus.unwrap_or(self.focus);
        self.sequence += 1;
        let asked = Asked::of(&operation);
        let command = Command::Settings {
            request: self.sequence,
            operation,
        };
        match self.port.try_send(command) {
            Ok(()) => {
                self.pending = Some((self.sequence, asked));
                if self.keyboard.is_none() {
                    self.focus = 0;
                }
            }
            Err(error) => self.error = Some(queue_failed(error)),
        }
    }
    /// The answer to the outstanding request; any other is stale. True when
    /// Settings closes.
    pub(super) fn done(&mut self, request: u64, result: Result<SettingsDocument, String>) -> bool {
        let Some((_, asked)) = self.pending.filter(|(pending, _)| *pending == request) else {
            return false;
        };
        self.pending = None;
        let answered = result.is_ok();
        match result {
            Ok(document) => {
                self.error = None;
                self.document = Some(document);
            }
            Err(error) => self.error = Some(error),
        }
        if answered && matches!(asked, Asked::Save | Asked::Discard) {
            match self.after_exit.take() {
                Some(AfterExit::Close) => return true,
                Some(AfterExit::Open(scope)) => {
                    self.open_scope(scope);
                    return false;
                }
                None => {}
            }
        }
        if answered && matches!(asked, Asked::Set | Asked::Generate | Asked::SetClock) {
            let multiple = self.view == View::Choices
                && asked == Asked::Set
                && self
                    .field()
                    .is_some_and(|field| matches!(field.editor, SettingEditor::Multiple { .. }));
            let text_actions = self.view == View::TextActions && self.keyboard.is_none();
            self.keyboard = None;
            self.view = if multiple {
                View::Choices
            } else if text_actions {
                View::TextActions
            } else {
                View::Fields
            };
        }
        if answered && asked == Asked::Reset {
            self.view = View::Categories;
            self.category = 0;
            self.field_focus = 0;
            self.resume = 0;
        }
        if !answered && asked == Asked::SetClock {
            self.resume = CLOCK_SET;
        }
        self.focus = self.resume.min(self.count().saturating_sub(1));
        false
    }
    /// The keyboard, while it is open, with why its text was not taken.
    pub(super) fn keyboard(&self) -> Option<(&Keyboard, Option<&str>)> {
        let (_, keyboard) = self.keyboard.as_ref()?;
        Some((keyboard, self.error.as_deref()))
    }
    pub(super) fn keyboard_mut(&mut self) -> Option<&mut Keyboard> {
        let (_, keyboard) = self.keyboard.as_mut()?;
        Some(keyboard)
    }
    pub(super) fn prompts(&self) -> Prompts {
        if let Some(page) = &self.system_files {
            return page.prompts();
        }
        Prompts {
            moves: true,
            accept: Some("Select"),
            back: Some("Back"),
            ..Default::default()
        }
    }
    pub(super) fn render(
        &self,
        view: &mut Document,
        prompts: &Prompts,
        system_files: Option<&SystemFilesStatus>,
    ) -> jinnxd_vulkan::Result<()> {
        if let Some(page) = &self.system_files {
            return page.render(view);
        }
        let shown = sheet::Shown {
            settings: self,
            system_files,
        };
        storage::render_sheet(view, &shown, prompts)
    }
    /// The document Settings draws in: the Keys and firmware page is a full
    /// sheet of `setup.rml` with its dialog over it; the other views fill the
    /// settings sheet of `storage.rml`.
    pub(super) fn layers(&self) -> Layers {
        match &self.system_files {
            Some(page) => Layers {
                mode: Mode::Modal,
                modal: Some(Doc::Setup),
                dialog: page.dialog_look(),
            },
            None => Layers {
                mode: Mode::Modal,
                modal: Some(Doc::Storage),
                dialog: None,
            },
        }
    }
    /// The services' answer for the Keys and firmware page; one that arrives
    /// after the page closed is dropped.
    pub(super) fn show_system_files(&mut self, view: SystemFilesView) {
        if let Some(page) = &mut self.system_files {
            page.show(view);
        }
    }
    fn categories(&self) -> Vec<&'static str> {
        let mut categories = Vec::new();
        for field in self.document.iter().flat_map(|document| &document.fields) {
            if !categories.contains(&field.category) {
                categories.push(field.category);
            }
        }
        categories
    }
    /// The fields of the category the fields view shows.
    fn fields(&self) -> Vec<&SettingField> {
        let category = self.categories().get(self.category).copied();
        self.document
            .iter()
            .flat_map(|document| &document.fields)
            .filter(|field| Some(field.category) == category)
            .collect()
    }
    /// The field an editor edits.
    fn field(&self) -> Option<&SettingField> {
        let key = self.key?;
        self.document
            .as_ref()?
            .fields
            .iter()
            .find(|field| field.key == key)
    }
    /// The edited field's options that match the search.
    fn matches(&self) -> Vec<&Choice> {
        let options = match self.field().map(|field| &field.editor) {
            Some(
                SettingEditor::Choices { options, .. } | SettingEditor::Multiple { options, .. },
            ) => options,
            _ => return Vec::new(),
        };
        let query = self.query.to_lowercase();
        options
            .iter()
            .filter(|option| option.label.to_lowercase().contains(&query))
            .collect()
    }
    /// The console defaults and Controllers rows show in All games only.
    fn global_scope(&self) -> bool {
        self.scope == SettingsScope::AllGames
    }
    fn controllers_row(&self) -> bool {
        self.global_scope()
    }
    /// The settings Back returns to: All games from a console's defaults.
    fn parent_scope(&self) -> Option<SettingsScope> {
        matches!(self.scope, SettingsScope::Console(_)).then_some(SettingsScope::AllGames)
    }
    fn can_reset(&self) -> bool {
        !self.global_scope()
            && self
                .document
                .as_ref()
                .is_some_and(|document| document.has_override)
    }
    fn console_rows(&self) -> usize {
        if self.global_scope() {
            GuestTarget::ALL.len()
        } else {
            0
        }
    }
    fn save_row(&self) -> usize {
        self.categories().len() + self.console_rows() + usize::from(self.controllers_row())
    }
    fn changes(&self) -> usize {
        self.document
            .as_ref()
            .map_or(0, |document| document.changes)
    }
    /// Restart game follows Save once every change is saved and some wait
    /// for the running game to restart.
    fn restart_row(&self) -> bool {
        self.changes() == 0
            && self
                .document
                .as_ref()
                .is_some_and(|document| document.restart_game)
    }
    fn reset_row(&self) -> usize {
        self.save_row() + 1 + usize::from(self.restart_row())
    }
    /// A game runs that saved changes reach.
    fn game_running(&self) -> bool {
        self.document
            .as_ref()
            .is_some_and(|document| document.game_running)
    }
    fn count(&self) -> usize {
        if self.document.is_none() {
            return 2;
        }
        match self.view {
            View::Categories => self.reset_row() + if self.can_reset() { 2 } else { 1 },
            View::Fields => self.fields().len(),
            View::Choices => match self.field().map(|field| &field.editor) {
                Some(SettingEditor::Multiple { .. }) => self.matches().len() + 3,
                Some(SettingEditor::Choices {
                    searchable: true, ..
                }) => self.matches().len() + 2,
                Some(SettingEditor::Choices { options, .. }) => options.len(),
                _ => 0,
            },
            View::Clock => CLOCK_ROWS,
            View::Reset => 2,
            View::TextActions => TEXT_ACTION_ROWS,
            View::Exit => 3,
        }
    }

    /// Applies `action`; `Some` when Settings closes or opens a page.
    pub(super) fn act(&mut self, action: Action) -> Option<Outcome> {
        if self.pending.is_some() {
            return None;
        }
        if self.keyboard.is_some() {
            self.type_action(action);
            return None;
        }
        if self.view == View::Clock {
            self.clock_action(action);
            return None;
        }
        if let Some(page) = &mut self.system_files {
            let port = &self.port;
            let send = |command| port.try_send(Command::SystemFiles(command)).is_ok();
            if page.act(action, send) {
                self.system_files = None;
                self.focus = self.field_focus;
            }
            return None;
        }
        if matches!(action, Action::Back | Action::Left) {
            return self.back();
        }
        let count = self.count();
        match action {
            Action::Up => self.focus = step(self.focus, count, -1, Ends::Wrap),
            Action::Down => self.focus = step(self.focus, count, 1, Ends::Wrap),
            Action::Accept | Action::Right if count > 0 => return self.activate(),
            _ => {}
        }
        None
    }
    fn back(&mut self) -> Option<Outcome> {
        if self.document.is_none() || (self.view == View::Categories && self.changes() == 0) {
            let Some(parent) = self.parent_scope() else {
                return Some(Outcome::Close);
            };
            self.open_scope(parent);
            return None;
        }
        match self.view {
            View::Categories => {
                self.after_exit = Some(
                    self.parent_scope()
                        .map_or(AfterExit::Close, AfterExit::Open),
                );
                self.view = View::Exit;
                self.focus = EXIT_CANCEL;
            }
            View::Choices | View::TextActions => self.return_to_fields(),
            View::Reset => {
                self.view = View::Categories;
                self.focus = self.reset_row();
            }
            View::Fields | View::Exit | View::Clock => {
                self.after_exit = None;
                self.view = View::Categories;
                self.focus = self.category;
            }
        }
        None
    }
    fn return_to_fields(&mut self) {
        self.reveal = false;
        self.keyboard = None;
        self.view = View::Fields;
        self.focus = self.field_focus;
    }
    fn activate(&mut self) -> Option<Outcome> {
        let selected = self.focus;
        if self.document.is_none() {
            if selected == 0 {
                self.request(SettingsOperation::Open(self.scope), None);
                return None;
            }
            return self.back();
        }
        match self.view {
            View::Categories => return self.activate_category(selected),
            View::Fields => return self.open_editor(selected),
            View::Choices => self.choose(selected),
            View::TextActions => self.text_action(selected),
            View::Reset if selected == RESET_CANCEL => return self.back(),
            View::Reset => {
                self.after_exit = None;
                self.request(SettingsOperation::ResetDefaults, Some(0));
            }
            View::Exit if selected == EXIT_CANCEL => {
                self.after_exit = None;
                self.view = View::Categories;
                self.focus = self.category;
            }
            View::Exit => {
                if self.after_exit.is_none() {
                    self.after_exit = Some(AfterExit::Close);
                }
                let operation = if selected == 0 {
                    SettingsOperation::Save
                } else {
                    SettingsOperation::Discard
                };
                self.request(operation, None);
            }
            View::Clock => {}
        }
        None
    }
    fn activate_category(&mut self, selected: usize) -> Option<Outcome> {
        let categories = self.categories().len();
        let console_start = categories;
        let controllers = console_start + self.console_rows();
        let save = self.save_row();
        if selected < categories {
            self.category = selected;
            self.view = View::Fields;
            self.focus = 0;
        } else if let Some(&target) = GuestTarget::ALL
            .get(selected - console_start)
            .filter(|_| self.global_scope())
        {
            self.open_console_defaults(target);
        } else if self.controllers_row() && selected == controllers {
            return Some(Outcome::Controllers);
        } else if selected == save {
            if self.changes() > 0 {
                self.after_exit = None;
                self.request(SettingsOperation::Save, None);
            }
        } else if self.restart_row() && selected == save + 1 {
            return Some(Outcome::RestartGame);
        } else if self.can_reset() && selected == self.reset_row() {
            self.view = View::Reset;
            self.focus = RESET_CANCEL;
        } else {
            return self.back();
        }
        None
    }
    fn open_console_defaults(&mut self, target: GuestTarget) {
        let scope = SettingsScope::Console(target);
        if self.changes() > 0 {
            self.after_exit = Some(AfterExit::Open(scope));
            self.view = View::Exit;
            self.focus = EXIT_CANCEL;
        } else {
            self.open_scope(scope);
        }
    }
    fn open_editor(&mut self, selected: usize) -> Option<Outcome> {
        let field = self.fields()[selected].clone();
        self.key = Some(field.key);
        self.field_focus = selected;
        match field.editor {
            // Keys and firmware is a page, not a value, and belongs to all games.
            SettingEditor::SystemFiles if self.global_scope() => {
                let port = &self.port;
                self.system_files = Some(SystemFilesPage::open(|command| {
                    port.try_send(Command::SystemFiles(command)).is_ok()
                }));
            }
            SettingEditor::SystemFiles | SettingEditor::Fixed => {}
            SettingEditor::Clock { parts, valid } => {
                self.clock = Some(ClockEditor::new(parts, valid));
                self.error = None;
                self.view = View::Clock;
                self.focus = 0;
            }
            SettingEditor::Text(TextField {
                generates: true, ..
            }) => {
                self.reveal = false;
                self.view = View::TextActions;
                self.focus = 0;
            }
            SettingEditor::Text(text) => self.type_value(&field, text),
            SettingEditor::Multiple { .. } => {
                self.view = View::Choices;
                self.query.clear();
                self.focus = 0;
            }
            SettingEditor::Choices {
                options,
                searchable,
            } => {
                self.view = View::Choices;
                self.query.clear();
                self.focus = if searchable {
                    0
                } else {
                    options
                        .iter()
                        .position(|option| option.value == field.value)
                        .unwrap_or(0)
                };
            }
        }
        None
    }
    fn set(&mut self, value: SettingValue, focus: usize) {
        if let Some(key) = self.key {
            self.request(SettingsOperation::Set { key, value }, Some(focus));
        }
    }
    fn choose(&mut self, selected: usize) {
        let Some(field) = self.field().cloned() else {
            return;
        };
        let matches: Vec<Choice> = self.matches().into_iter().cloned().collect();
        match field.editor {
            SettingEditor::Multiple {
                options,
                selected: current,
            } => {
                if selected == SEARCH {
                    self.search();
                } else if selected == matches.len() + 2 {
                    self.return_to_fields();
                } else if selected == ALL_OPTIONS {
                    if !current.is_empty() {
                        self.set(SettingValue::Selection(Vec::new()), ALL_OPTIONS);
                    }
                } else {
                    let toggled = &matches[selected - 2].value;
                    // An explicit choice drops the stored entries that are no option.
                    let chosen = options
                        .iter()
                        .filter(|option| {
                            current.contains(&option.value) != (&option.value == toggled)
                        })
                        .map(|option| option.value.clone())
                        .collect();
                    self.set(SettingValue::Selection(chosen), selected);
                }
            }
            SettingEditor::Choices {
                options,
                searchable: false,
            } => {
                let value = options[selected].value.clone();
                self.set(SettingValue::Text(value), self.field_focus);
            }
            SettingEditor::Choices { .. } => {
                if selected == SEARCH {
                    self.search();
                } else if selected > matches.len() {
                    self.return_to_fields();
                } else {
                    let value = matches[selected - 1].value.clone();
                    self.set(SettingValue::Text(value), self.field_focus);
                }
            }
            _ => {}
        }
    }
    fn text_action(&mut self, selected: usize) {
        let Some(field) = self.field().cloned() else {
            return;
        };
        match selected {
            EDIT_CODE => {
                if let SettingEditor::Text(text) = field.editor {
                    self.type_value(&field, text);
                }
            }
            GENERATE_CODE => self.request(SettingsOperation::Generate(field.key), Some(selected)),
            PUBLIC_NETWORK => self.set(SettingValue::Text(String::new()), selected),
            SHOW_CODE => self.reveal = !self.reveal,
            _ => self.return_to_fields(),
        }
    }
    fn clock_action(&mut self, action: Action) {
        let selected = self.focus;
        let Some(clock) = &mut self.clock else {
            return;
        };
        match action {
            Action::Back => self.return_to_fields(),
            Action::Up => self.focus = step(selected, CLOCK_ROWS, -1, Ends::Wrap),
            Action::Down => self.focus = step(selected, CLOCK_ROWS, 1, Ends::Wrap),
            Action::Left | Action::Right if selected < CLOCK_SET => {
                clock.adjust(selected, if action == Action::Left { -1 } else { 1 });
                self.error = None;
            }
            Action::Accept if selected < CLOCK_SET => {
                let initial = clock.part(selected).to_string();
                let length = if selected == 0 { 4 } else { 2 };
                let editor = text_editor(length, 1, Some(""), false, &initial);
                self.type_with(Typing::ClockPart(selected), editor);
            }
            Action::Accept if selected == CLOCK_BACK => self.return_to_fields(),
            Action::Accept if clock.unchanged() => self.return_to_fields(),
            Action::Accept => {
                let parts = clock.parts();
                self.request(SettingsOperation::SetClock(parts), Some(self.field_focus));
            }
            _ => {}
        }
    }

    /// Opens the keyboard on the field's text.
    fn type_value(&mut self, field: &SettingField, text: TextField) {
        self.reveal = false;
        let symbols = text.numeric.then_some(".");
        let editor = text_editor(text.maximum, 0, symbols, text.password, &field.value);
        self.type_with(Typing::Value, editor);
    }
    fn search(&mut self) {
        let editor = text_editor(SEARCH_LENGTH, 0, None, false, &self.query);
        self.type_with(Typing::Search, editor);
    }
    fn type_with(&mut self, typing: Typing, editor: Result<TextEditor, &'static str>) {
        self.error = None;
        match editor {
            Ok(editor) => {
                let labels = self.labels(typing);
                self.keyboard = Some((typing, Keyboard::new(editor, labels)));
            }
            Err(error) => self.error = Some(error.into()),
        }
    }
    /// The keyboard's heading and submit label for `typing`.
    fn labels(&self, typing: Typing) -> Labels {
        let field = self.field();
        let label = field.map_or("", |field| field.label);
        let (title, guide) = match typing {
            Typing::Value => (
                label.to_owned(),
                field.map(|field| field.help.clone()).unwrap_or_default(),
            ),
            Typing::ClockPart(part) => {
                let guide = self.clock.as_ref().map_or_else(String::new, |clock| {
                    let (minimum, maximum) = clock.bounds(part);
                    format!("{minimum}–{maximum}")
                });
                (PART_NAMES[part].to_owned(), guide)
            }
            Typing::Search => (format!("Search {}", label.to_lowercase()), String::new()),
        };
        Labels {
            title,
            subtitle: String::new(),
            guide,
            submit: if typing == Typing::Search {
                "Search"
            } else {
                "OK"
            }
            .into(),
        }
    }
    fn type_action(&mut self, action: Action) {
        let Some((typing, keyboard)) = &mut self.keyboard else {
            return;
        };
        let typing = *typing;
        let typed = keyboard.act(action);
        match (typing, typed) {
            (_, None) => {}
            (Typing::Value, Some(Typed::Submit(text))) => {
                self.set(SettingValue::Text(text), self.field_focus)
            }
            (Typing::Value, Some(Typed::Cancel)) => self.return_to_fields(),
            (Typing::ClockPart(part), Some(Typed::Submit(text))) => {
                let Some(clock) = &mut self.clock else {
                    return;
                };
                let (minimum, maximum) = clock.bounds(part);
                match text.parse::<u32>() {
                    Ok(value) if (minimum..=maximum).contains(&value) => {
                        clock.set(part, value);
                        self.end_typing(View::Clock, part);
                    }
                    _ => {
                        self.error =
                            Some(format!("Enter a whole number from {minimum} to {maximum}."))
                    }
                }
            }
            (Typing::ClockPart(part), Some(Typed::Cancel)) => self.end_typing(View::Clock, part),
            (Typing::Search, Some(Typed::Submit(text))) => {
                self.query = text;
                self.end_typing(View::Choices, 0);
            }
            (Typing::Search, Some(Typed::Cancel)) => self.end_typing(View::Choices, 0),
        }
    }
    fn end_typing(&mut self, view: View, focus: usize) {
        self.keyboard = None;
        self.error = None;
        self.view = view;
        self.focus = focus;
    }
}

/// An editor for `maximum` characters; `numeric` symbols besides the digits
/// make it a number field.
fn text_editor(
    maximum: usize,
    minimum: usize,
    numeric: Option<&str>,
    password: bool,
    initial: &str,
) -> Result<TextEditor, &'static str> {
    TextEditor::new(
        EditorOptions {
            minimum,
            maximum,
            maximum_bytes: maximum.saturating_mul(4).min(262_140),
            password,
            mode: u32::from(numeric.is_some()),
            numeric_symbols: numeric.unwrap_or_default().into(),
            ..Default::default()
        },
        initial,
    )
}
