//! Settings > Controllers: connected controllers, saved setups and their
//! mappings, tuning, motion settings and profiles. Rows come from the input
//! owner; changes are saved immediately by the controller worker, so pages
//! have no Save or Discard action.
use super::{
    focus::{Ends, step},
    input::Action,
    keyboard::{Keyboard, Labels, Typed},
    prompts::Prompts,
    services::queue_failed,
    storage,
    view::View as Document,
};
use crate::{
    frontend::{
        editor::{EditorOptions, TextEditor},
        services::{Command, ControllersOperation, MappingTarget, Services, WriteProblem},
    },
    native_input::{
        CaptureRequest, CaptureState, ConnectedController, ControllerList, ControllerRow,
        MotionReading, MotionRequest,
    },
};
use jinnxd_common::input::ControllerStyle;
use mappings::{Device, MappingSheet};
use motion::MotionPage;
use profiles::{ProfileName, ProfilesPage};
use std::time::Instant;
use tuning::TuningPage;

mod calibration;
mod mappings;
mod motion;
mod profiles;
mod sheet;
#[cfg(test)]
mod tests;
mod tuning;

/// What the screen asks of the frontend.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Outcome {
    Close,
    /// Opens Reorder controllers over the list.
    Reorder,
}

/// What a sheet or page over the setup page asks of the screen.
#[derive(Debug, PartialEq)]
enum Step {
    Stay,
    Send(ControllersOperation),
    /// Back to the setup page, or to the list for the shortcuts.
    Close,
    /// Opens the profile name keyboard.
    Keyboard(ProfileName),
}

/// A page of a controller's setup.
enum Page {
    Tuning(TuningPage),
    Motion(MotionPage),
    Profiles(ProfilesPage),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum View {
    Players,
    /// A controller's setup page.
    Setup,
    /// Its Controller type list.
    Types,
    /// Reset controller settings?
    Reset,
}

/// A row of the list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Entry {
    Reorder,
    /// A controller, by its row in the list the input owner sent.
    Controller(usize),
    Keyboard(usize),
    Shortcuts,
    /// Reset controller settings, while they are damaged.
    Reset,
}

/// A row of the setup page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SetupRow {
    Name,
    Type,
    Mappings,
    Tuning,
    Motion,
    Profiles,
}
const CONTROLLER_ROWS: [SetupRow; 6] = [
    SetupRow::Name,
    SetupRow::Type,
    SetupRow::Mappings,
    SetupRow::Tuning,
    SetupRow::Motion,
    SetupRow::Profiles,
];

/// The types a controller can be given, in list order.
const TYPES: [ControllerStyle; 4] = [
    ControllerStyle::JoyPair,
    ControllerStyle::Pro,
    ControllerStyle::JoyLeft,
    ControllerStyle::JoyRight,
];
const RESET_CANCEL: usize = 1;
/// The longest controller name, in characters.
const NAME_LENGTH: usize = 40;

pub(super) struct ControllersScreen {
    port: Services,
    view: View,
    focus: usize,
    /// The row whose setup page is open, by its key.
    setup: Option<String>,
    /// The outstanding request.
    pending: Option<u64>,
    sequence: u64,
    /// The row focused once the outstanding request is answered.
    resume: usize,
    /// Why the last request failed.
    error: Option<String>,
    /// The name keyboard over the setup page, or the profile name keyboard
    /// over the Profiles page.
    keyboard: Option<Keyboard>,
    /// Why the controller settings can't be saved.
    problem: WriteProblem,
    /// The mapping sheet over the setup page or the list.
    mapping: Option<MappingSheet>,
    /// A page over the setup page.
    page: Option<Page>,
    /// The last motion reading request.
    motion_sequence: u64,
}
impl ControllersScreen {
    pub(super) fn open(port: Services, problem: WriteProblem) -> Self {
        Self {
            port,
            view: View::Players,
            focus: 0,
            setup: None,
            pending: None,
            sequence: 0,
            resume: 0,
            error: None,
            keyboard: None,
            problem,
            mapping: None,
            page: None,
            motion_sequence: 0,
        }
    }
    pub(super) fn keyboard(&self) -> Option<&Keyboard> {
        self.keyboard.as_ref()
    }
    pub(super) fn keyboard_mut(&mut self) -> Option<&mut Keyboard> {
        self.keyboard.as_mut()
    }
    pub(super) fn prompts(&self) -> Prompts {
        match &self.mapping {
            // While capture runs the input owner listens instead.
            Some(mapping) if mapping.capture_request().is_some() => Prompts::default(),
            Some(_) => Prompts {
                moves: true,
                accept: Some("Select"),
                back: Some("Back"),
                groups: Some("Groups"),
                y: Some("Options"),
                unlisted: &[Action::X],
                back_first: true,
                ..Default::default()
            },
            None => Prompts {
                moves: true,
                adjust: matches!(self.page, Some(Page::Tuning(_))),
                accept: Some("Select"),
                back: Some(if self.view == View::Reset && self.page.is_none() {
                    "Cancel"
                } else {
                    "Back"
                }),
                ..Default::default()
            },
        }
    }
    /// The mapping sheet shows, in its own document.
    pub(super) fn mapping_shown(&self) -> bool {
        self.mapping.is_some()
    }
    /// L / R switch the mapping sheet's groups.
    pub(super) fn group_keys(&self) -> bool {
        self.mapping.as_ref().is_some_and(MappingSheet::group_keys)
    }
    /// The capture or input test the input owner should run.
    pub(super) fn capture_request(&self) -> Option<&CaptureRequest> {
        self.mapping.as_ref()?.capture_request()
    }
    /// The controller whose motion the input owner should read.
    pub(super) fn motion_request(&self) -> Option<&MotionRequest> {
        match &self.page {
            Some(Page::Motion(page)) => Some(page.request()),
            _ => None,
        }
    }
    pub(super) fn render(
        &self,
        view: &mut Document,
        list: Option<&ControllerList>,
        roster: &[ConnectedController],
        prompts: &Prompts,
    ) -> jinnxd_vulkan::Result<()> {
        if let Some(page) = &self.page {
            let (row, pending) = (self.current(list), self.pending.is_some());
            return match page {
                Page::Tuning(page) => {
                    storage::render_sheet(view, &tuning::Shown { page, row, pending }, prompts)
                }
                Page::Motion(page) => {
                    storage::render_sheet(view, &motion::Shown { page, row, pending }, prompts)
                }
                Page::Profiles(page) => {
                    storage::render_sheet(view, &profiles::Shown { page, row, pending }, prompts)
                }
            };
        }
        let Some(sheet) = &self.mapping else {
            let shown = sheet::Shown { screen: self, list };
            return storage::render_sheet(view, &shown, prompts);
        };
        let scope = match sheet.target() {
            MappingTarget::Setup(_) => self.current(list).map(sheet::setup_scope),
            MappingTarget::Shortcuts => None,
        };
        let shown = mappings::Shown {
            sheet,
            device: self.device(list, roster),
            scope,
            pending: self.pending.is_some(),
        };
        mappings::render(view, &shown, prompts)
    }
    /// The controller the mapping sheet edits, with its connection from the
    /// input owner's roster; the shortcuts are the keyboard's.
    fn device<'a>(
        &self,
        list: Option<&ControllerList>,
        roster: &'a [ConnectedController],
    ) -> Device<'a> {
        let row = self
            .mapping
            .as_ref()
            .filter(|sheet| *sheet.target() != MappingTarget::Shortcuts)
            .and_then(|_| self.current(list));
        let Some(row) = row else {
            return Device {
                keyboard: true,
                connected: None,
            };
        };
        Device {
            keyboard: row.keyboard,
            connected: row.driver_id.as_deref().and_then(|id| {
                roster
                    .iter()
                    .find(|controller| controller.info.id == id)
                    .map(|controller| &controller.info)
            }),
        }
    }
    /// Reorder controllers could not open over the list: a game's request
    /// for the same screen waits.
    pub(super) fn reorder_refused(&mut self) {
        self.error = Some("Answer the game's controller request first.".into());
    }

    /// The worker reported why the settings can't be saved; Reset
    /// controller settings comes and goes with it.
    pub(super) fn problem_changed(&mut self, problem: WriteProblem, list: Option<&ControllerList>) {
        let key = match (self.view, list) {
            (View::Players, Some(list)) => self.entry_key(list, self.focus),
            _ => None,
        };
        self.problem = problem;
        if let (Some(list), Some(key)) = (list, key) {
            self.focus = self.find_entry(list, &key).unwrap_or(self.focus);
        }
        if self.view == View::Reset && !self.resettable(list) {
            self.view = View::Players;
        }
        self.focus = self.focus.min(self.count(list).saturating_sub(1));
    }
    /// The input owner sent a new list: the list keeps its focus on the same
    /// row, or the nearest one when it has gone.
    pub(super) fn list_changed(&mut self, old: Option<&ControllerList>, new: &ControllerList) {
        let key = match (self.view, old) {
            (View::Players, Some(old)) => self.entry_key(old, self.focus),
            _ => None,
        };
        let found = key.and_then(|key| self.find_entry(new, &key));
        self.focus = found.unwrap_or(self.focus);
        self.focus = self.focus.min(self.count(Some(new)).saturating_sub(1));
        // A controller that reconnected is read through its new connection.
        if let (Some(Page::Motion(_)), Some(row)) = (&self.page, self.current(Some(new))) {
            let row = row.clone();
            self.motion_sequence += 1;
            if let Some(Page::Motion(page)) = &mut self.page {
                page.row_changed(&row, self.motion_sequence);
            }
        }
    }
    /// The answer to the outstanding request; any other is stale.
    pub(super) fn done(
        &mut self,
        request: u64,
        result: Result<(), String>,
        list: Option<&ControllerList>,
        roster: &[ConnectedController],
    ) {
        if self.pending != Some(request) {
            return;
        }
        self.pending = None;
        if let Some(page) = &mut self.page {
            let step = match page {
                Page::Tuning(page) => {
                    page.written(result);
                    Step::Stay
                }
                Page::Motion(page) => {
                    page.written(result);
                    Step::Stay
                }
                Page::Profiles(page) => page.done(result),
            };
            self.page_step(step, list);
            return;
        }
        if self.mapping.is_some() {
            let device = self.device(list, roster);
            let step = self
                .mapping
                .as_mut()
                .expect("the mapping sheet")
                .written(result, &device);
            self.mapping_step(step, list);
            return;
        }
        match result {
            Ok(()) => {
                self.error = None;
                if self.view == View::Types {
                    self.view = View::Setup;
                    self.resume = self.setup_focus(list, SetupRow::Type);
                }
            }
            Err(error) => self.error = Some(error),
        }
        self.focus = self.resume.min(self.count(list).saturating_sub(1));
    }

    /// The shortcuts the mapping sheet saved since the last call, for the
    /// game's window.
    pub(super) fn take_saved_shortcuts(&mut self) -> Option<crate::HotkeyBindings> {
        let saved = self.mapping.as_mut()?.take_saved_shortcuts()?;
        serde_json::from_value(saved)
            .inspect_err(|error| {
                log::error!(target: "Configuration", "The saved keyboard shortcuts don't read: {error}")
            })
            .ok()
    }
    /// The document a sheet or page asked for, as read.
    pub(super) fn read(
        &mut self,
        request: u64,
        result: Result<serde_json::Value, String>,
        list: Option<&ControllerList>,
    ) {
        if self.pending != Some(request) {
            return;
        }
        self.pending = None;
        match &mut self.page {
            Some(Page::Tuning(page)) => page.read(result),
            Some(Page::Motion(page)) => page.read(result),
            Some(Page::Profiles(page)) => {
                let step = page.read(result);
                self.page_step(step, list);
            }
            None => {
                if let Some(sheet) = &mut self.mapping {
                    sheet.read(result);
                }
            }
        }
    }
    /// The profile names the Profiles page asked for.
    pub(super) fn profiles_listed(&mut self, request: u64, result: Result<Vec<String>, String>) {
        if self.pending != Some(request) {
            return;
        }
        self.pending = None;
        if let Some(Page::Profiles(page)) = &mut self.page {
            page.listed(result);
        }
    }
    /// A motion reading for the Motion page's request `sequence`, taken at
    /// `at`: calibration times the readings, not their arrival. True when
    /// the screen shows something new.
    pub(super) fn motion_reading(
        &mut self,
        sequence: u64,
        reading: MotionReading,
        at: Instant,
        list: Option<&ControllerList>,
    ) -> bool {
        let Some(Page::Motion(page)) = &mut self.page else {
            return false;
        };
        let (step, shown) = page.reading(sequence, reading, at);
        self.page_step(step, list);
        shown
    }
    /// The input owner reports on the mapping sheet's capture; true when it
    /// ended.
    pub(super) fn capture_update(
        &mut self,
        sequence: u64,
        state: CaptureState,
        list: Option<&ControllerList>,
    ) -> bool {
        let ended = matches!(state, CaptureState::Ended(_));
        let Some(sheet) = &mut self.mapping else {
            return false;
        };
        let step = sheet.capture_update(sequence, state);
        self.mapping_step(step, list);
        ended
    }
    /// Carries out what the mapping sheet asks.
    fn mapping_step(&mut self, step: Step, list: Option<&ControllerList>) {
        match step {
            Step::Stay => {}
            Step::Send(operation) => {
                if let Err(error) = self.send(operation) {
                    self.mapping
                        .as_mut()
                        .expect("the mapping sheet")
                        .failed(error);
                }
            }
            Step::Keyboard(_) => {}
            Step::Close => {
                let shortcuts = self
                    .mapping
                    .take()
                    .is_some_and(|sheet| *sheet.target() == MappingTarget::Shortcuts);
                self.focus = match (shortcuts, list) {
                    (true, Some(list)) => self
                        .entries(Some(list))
                        .iter()
                        .position(|&entry| entry == Entry::Shortcuts)
                        .unwrap_or(0),
                    _ => self.setup_focus(list, SetupRow::Mappings),
                };
            }
        }
    }
    /// Carries out what the open page asks.
    fn page_step(&mut self, step: Step, list: Option<&ControllerList>) {
        match step {
            Step::Stay => {}
            Step::Send(operation) => {
                if let Err(error) = self.send(operation) {
                    match &mut self.page {
                        Some(Page::Tuning(page)) => page.written(Err(error)),
                        Some(Page::Motion(page)) => page.written(Err(error)),
                        Some(Page::Profiles(page)) => page.failed(error),
                        None => {}
                    }
                }
            }
            Step::Close => {
                let row = match self.page.take() {
                    Some(Page::Tuning(_)) => SetupRow::Tuning,
                    Some(Page::Motion(_)) => SetupRow::Motion,
                    _ => SetupRow::Profiles,
                };
                self.focus = self.setup_focus(list, row);
            }
            Step::Keyboard(name) => self.keyboard = Some(name.keyboard()),
        }
    }
    /// Opens the mapping sheet of `target`.
    fn open_mapping(&mut self, target: MappingTarget, keyboard: bool) {
        let (sheet, read) = MappingSheet::open(target, keyboard);
        self.mapping = Some(sheet);
        self.mapping_step(Step::Send(read), None);
    }

    /// The list in order: Reorder controllers, the controllers in player
    /// order, the keyboard, Keyboard shortcuts, and Reset controller settings
    /// while the settings are damaged and can be written.
    fn entries(&self, list: Option<&ControllerList>) -> Vec<Entry> {
        let rows = list.map_or(&[][..], |list| &list.rows[..]);
        let mut entries = vec![Entry::Reorder];
        entries.extend(
            rows.iter()
                .enumerate()
                .filter(|(_, row)| !row.keyboard)
                .map(|(index, _)| Entry::Controller(index)),
        );
        entries.extend(
            rows.iter()
                .position(|row| row.keyboard)
                .map(Entry::Keyboard),
        );
        entries.push(Entry::Shortcuts);
        if self.resettable(list) {
            entries.push(Entry::Reset);
        }
        entries
    }
    /// Damaged settings can be reset only when settings are writable.
    fn resettable(&self, list: Option<&ControllerList>) -> bool {
        list.is_some_and(|list| list.damaged) && self.problem != WriteProblem::ReadOnly
    }
    /// The key of the list's entry at `index`, to find it again in a new list.
    fn entry_key(&self, list: &ControllerList, index: usize) -> Option<String> {
        Some(match self.entries(Some(list)).get(index)? {
            Entry::Controller(row) | Entry::Keyboard(row) => {
                format!("row:{}", row_key(&list.rows, *row))
            }
            entry => format!("{entry:?}"),
        })
    }
    fn find_entry(&self, list: &ControllerList, key: &str) -> Option<usize> {
        (0..self.entries(Some(list)).len())
            .find(|&index| self.entry_key(list, index).as_deref() == Some(key))
    }
    /// The open setup page's row; `None` once its controller has gone.
    fn current<'a>(&self, list: Option<&'a ControllerList>) -> Option<&'a ControllerRow> {
        let list = list?;
        let key = self.setup.as_ref()?;
        (0..list.rows.len())
            .find(|&index| row_key(&list.rows, index) == *key)
            .map(|index| &list.rows[index])
    }
    /// The setup page's rows; the keyboard has no Name.
    fn setup_rows(&self, list: Option<&ControllerList>) -> &'static [SetupRow] {
        if self.current(list).is_some_and(|row| row.keyboard) {
            &CONTROLLER_ROWS[1..]
        } else {
            &CONTROLLER_ROWS
        }
    }
    fn setup_focus(&self, list: Option<&ControllerList>, row: SetupRow) -> usize {
        self.setup_rows(list)
            .iter()
            .position(|&setup| setup == row)
            .unwrap_or(0)
    }
    fn count(&self, list: Option<&ControllerList>) -> usize {
        if self.pending.is_some() || list.is_none() {
            return 1;
        }
        match self.view {
            View::Players => self.entries(list).len(),
            View::Setup => self.setup_rows(list).len(),
            View::Types => TYPES.len(),
            View::Reset => 2,
        }
    }

    /// Applies `action`; `Some` when the screen closes or opens another.
    pub(super) fn act(
        &mut self,
        action: Action,
        list: Option<&ControllerList>,
        roster: &[ConnectedController],
    ) -> Option<Outcome> {
        if self.keyboard.is_some() {
            self.type_action(action, list);
            return None;
        }
        if self.pending.is_some() {
            return None;
        }
        if self.page.is_some() {
            self.page_action(action, list);
            return None;
        }
        if self.mapping.is_some() {
            let device = self.device(list, roster);
            let step = self
                .mapping
                .as_mut()
                .expect("the mapping sheet")
                .act(action, &device);
            self.mapping_step(step, list);
            return None;
        }
        let Some(list) = list else {
            return (action == Action::Back).then_some(Outcome::Close);
        };
        if matches!(action, Action::Back | Action::Left) {
            self.error = None;
            return self.back(list);
        }
        let count = self.count(Some(list));
        self.focus = self.focus.min(count.saturating_sub(1));
        match action {
            Action::Up => self.focus = step(self.focus, count, -1, Ends::Wrap),
            Action::Down => self.focus = step(self.focus, count, 1, Ends::Wrap),
            Action::Accept | Action::Right => return self.activate(list),
            _ => {}
        }
        None
    }
    /// Applies `action` to the open page; a page whose controller has gone
    /// only goes back to the list.
    fn page_action(&mut self, action: Action, list: Option<&ControllerList>) {
        if self.current(list).is_none() {
            if matches!(
                action,
                Action::Back | Action::Left | Action::Accept | Action::Right
            ) {
                self.page = None;
                match list {
                    Some(list) => self.return_to_list(list),
                    None => self.view = View::Players,
                }
            }
            return;
        }
        let step = match self.page.as_mut().expect("an open page") {
            Page::Tuning(page) => page.act(action),
            Page::Motion(page) => page.act(action, Instant::now()),
            Page::Profiles(page) => page.act(action),
        };
        self.page_step(step, list);
    }
    fn back(&mut self, list: &ControllerList) -> Option<Outcome> {
        match self.view {
            View::Players => return Some(Outcome::Close),
            View::Types => {
                self.view = View::Setup;
                self.focus = self.setup_focus(Some(list), SetupRow::Type);
            }
            View::Reset => {
                self.view = View::Players;
                self.focus = self
                    .entries(Some(list))
                    .iter()
                    .position(|&entry| entry == Entry::Reset)
                    .unwrap_or(0);
            }
            View::Setup => self.return_to_list(list),
        }
        None
    }
    /// Back to the list, on the open controller's row (the top when it has
    /// gone).
    fn return_to_list(&mut self, list: &ControllerList) {
        let key = self.setup.take().map(|key| format!("row:{key}"));
        self.view = View::Players;
        self.focus = key.and_then(|key| self.find_entry(list, &key)).unwrap_or(0);
    }
    fn activate(&mut self, list: &ControllerList) -> Option<Outcome> {
        match self.view {
            View::Players => {
                self.error = None;
                match self.entries(Some(list))[self.focus] {
                    Entry::Reorder => return Some(Outcome::Reorder),
                    Entry::Shortcuts => self.open_mapping(MappingTarget::Shortcuts, true),
                    Entry::Reset => {
                        self.view = View::Reset;
                        self.focus = RESET_CANCEL;
                    }
                    Entry::Controller(row) | Entry::Keyboard(row) => {
                        self.setup = Some(row_key(&list.rows, row));
                        self.view = View::Setup;
                        self.focus = 0;
                    }
                }
            }
            View::Setup => return self.activate_setup(list),
            View::Types => {
                let identity = self.current(Some(list))?.identity.clone();
                let style = TYPES[self.focus];
                self.request(ControllersOperation::SetType { identity, style });
            }
            View::Reset if self.focus == RESET_CANCEL => return self.back(list),
            View::Reset => {
                self.request(ControllersOperation::Reset);
                self.view = View::Players;
                self.resume = 0;
            }
        }
        None
    }
    fn activate_setup(&mut self, list: &ControllerList) -> Option<Outcome> {
        let Some(row) = self.current(Some(list)) else {
            self.return_to_list(list);
            return None;
        };
        match self.setup_rows(Some(list))[self.focus] {
            SetupRow::Name => self.keyboard = Some(name_keyboard(&sheet::row_name(row))),
            SetupRow::Type => {
                self.view = View::Types;
                self.focus = TYPES
                    .iter()
                    .position(|&style| style == row.style)
                    .unwrap_or(0);
            }
            SetupRow::Mappings => {
                let (identity, keyboard) = (row.identity.clone(), row.keyboard);
                self.open_mapping(MappingTarget::Setup(identity), keyboard);
            }
            SetupRow::Tuning => {
                let (page, read) = TuningPage::open(row.identity.clone());
                self.open_page(Page::Tuning(page), read, list);
            }
            SetupRow::Motion => {
                self.motion_sequence += 1;
                let (page, read) = MotionPage::open(row, self.motion_sequence);
                self.open_page(Page::Motion(page), read, list);
            }
            SetupRow::Profiles => {
                let (page, read) = ProfilesPage::open(row);
                self.open_page(Page::Profiles(page), read, list);
            }
        }
        None
    }
    /// Opens `page`, reading what it shows with `read`.
    fn open_page(&mut self, page: Page, read: ControllersOperation, list: &ControllerList) {
        self.error = None;
        self.page = Some(page);
        self.page_step(Step::Send(read), Some(list));
    }
    /// Sends `operation`; the focus returns to the focused row once it is
    /// answered. A request waits for the one outstanding.
    fn request(&mut self, operation: ControllersOperation) {
        self.error = None;
        self.resume = self.focus;
        match self.send(operation) {
            Ok(()) => self.focus = 0,
            Err(error) => self.error = Some(error),
        }
    }
    /// Sends `operation` as the outstanding request.
    fn send(&mut self, operation: ControllersOperation) -> Result<(), String> {
        self.sequence += 1;
        let command = Command::Controllers {
            request: self.sequence,
            operation,
        };
        self.port.try_send(command).map_err(queue_failed)?;
        self.pending = Some(self.sequence);
        Ok(())
    }
    fn type_action(&mut self, action: Action, list: Option<&ControllerList>) {
        let Some(keyboard) = &mut self.keyboard else {
            return;
        };
        let typed = keyboard.act(action);
        let submitted = match typed {
            None => return,
            Some(Typed::Submit(name)) => Some(name.trim().to_owned()),
            Some(Typed::Cancel) => None,
        };
        self.keyboard = None;
        if let Some(Page::Profiles(page)) = &mut self.page {
            let step = page.named(submitted);
            self.page_step(step, list);
            return;
        }
        self.focus = self.setup_focus(list, SetupRow::Name);
        if let (Some(name), Some(row)) = (submitted, self.current(list)) {
            let identity = row.identity.clone();
            self.request(ControllersOperation::SetName { identity, name });
        }
    }
}

/// A row's key: its identity and its driver ID (two controllers of one
/// model without a serial number share an identity but are each their own
/// row), with a count for rows alike in both.
fn row_key(rows: &[ControllerRow], index: usize) -> String {
    let key = |row: &ControllerRow| {
        format!(
            "{}@{}",
            row.identity,
            row.driver_id.as_deref().unwrap_or("")
        )
    };
    let own = key(&rows[index]);
    let repeat = rows[..index].iter().filter(|row| key(row) == own).count();
    if repeat == 0 {
        own
    } else {
        format!("{own}#{repeat}")
    }
}

/// The name keyboard: 1 to 40 characters not counting surrounding white
/// space, starting from the shown name cut to fit.
fn name_keyboard(shown: &str) -> Keyboard {
    let options = EditorOptions {
        minimum: 1,
        maximum: NAME_LENGTH,
        maximum_bytes: NAME_LENGTH * 4,
        trimmed_minimum: true,
        ..Default::default()
    };
    let initial: String = shown.chars().take(NAME_LENGTH).collect();
    let editor = TextEditor::new(options, &initial).expect("a cut name fits the name keyboard");
    Keyboard::new(
        editor,
        Labels {
            title: "Name".into(),
            subtitle: String::new(),
            guide: String::new(),
            submit: "Done".into(),
        },
    )
}
