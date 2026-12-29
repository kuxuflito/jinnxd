//! Controller mappings and keyboard shortcuts, grouped with binding options,
//! capture, conflict confirmation, guided face-button setup and input tests.
//! Each change sends a whole setup body or shortcuts object for validation
//! and saving by the controller worker.
use super::{super::input::Action, Step};
use crate::{
    frontend::services::{ControllersOperation, MappingTarget},
    native_input::{
        CaptureDevice, CaptureError, CaptureKind, CaptureRequest, CaptureState, ControllerInfo,
    },
};
use bindings::{Binding, Layout, Table};
use serde_json::Value;

mod bindings;
mod sheet;
#[cfg(test)]
mod tests;

pub(super) use sheet::{Shown, render};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum View {
    /// The groups and their bindings, the tools and Back.
    Bindings,
    /// Rebind, Choose from list, Clear, Reset, Back.
    Options,
    /// The focused binding's values.
    Values,
    Capture,
    /// The input is in use: Move, Keep both, Cancel.
    Conflict,
    Test,
}
const OPTIONS: usize = 5;
/// Guided setup, Test inputs, Mapping options, then Back.
const TOOLS: usize = 3;
const BACK: usize = TOOLS;

/// The controller the sheet edits, with its connection from the input
/// owner's roster.
#[derive(Clone, Copy)]
pub(super) struct Device<'a> {
    pub(super) keyboard: bool,
    /// While it is connected.
    pub(super) connected: Option<&'a ControllerInfo>,
}
impl Device<'_> {
    fn layout(&self) -> Option<Layout> {
        let info = self.connected.filter(|_| !self.keyboard)?;
        Some(if info.nintendo_layout() {
            Layout::Nintendo
        } else {
            Layout::Xbox
        })
    }
}

/// Guided setup: the face buttons, one capture each.
struct Guide {
    keys: Vec<&'static str>,
    step: usize,
}

pub(super) struct MappingSheet {
    target: MappingTarget,
    table: Table,
    /// The document as read or last written; `None` until it is read.
    document: Option<Value>,
    /// The document written by the outstanding request.
    written: Option<Value>,
    /// Shortcuts the worker saved, until the frontend takes them.
    saved_shortcuts: Option<Value>,
    bindings: Vec<Binding>,
    view: View,
    focus: usize,
    group: &'static str,
    /// The focused binding, by its row in the group and its key.
    row: usize,
    key: &'static str,
    /// The tool Up from Back returns to.
    tool_column: usize,
    guide: Option<Guide>,
    /// The value a conflict is about.
    candidate: String,
    capture: Option<CaptureRequest>,
    sequence: u64,
    /// Nothing the capture waits for is held, so it listens.
    ready: bool,
    test_inputs: Vec<&'static str>,
    error: Option<String>,
}
impl MappingSheet {
    /// The sheet of `target`, waiting for its document (the request to send).
    pub(super) fn open(target: MappingTarget, keyboard: bool) -> (Self, ControllersOperation) {
        let table = match target {
            MappingTarget::Setup(_) => Table::Player { keyboard },
            MappingTarget::Shortcuts => Table::Shortcuts,
        };
        let sheet = Self {
            target: target.clone(),
            table,
            document: None,
            written: None,
            saved_shortcuts: None,
            bindings: Vec::new(),
            view: View::Bindings,
            focus: 0,
            group: "",
            row: 0,
            key: "",
            tool_column: 0,
            guide: None,
            candidate: String::new(),
            capture: None,
            sequence: 0,
            ready: false,
            test_inputs: Vec::new(),
            error: None,
        };
        (sheet, ControllersOperation::Read(target))
    }
    pub(super) fn target(&self) -> &MappingTarget {
        &self.target
    }
    fn shortcuts(&self) -> bool {
        self.table == Table::Shortcuts
    }
    /// The shortcuts saved since the last call.
    pub(super) fn take_saved_shortcuts(&mut self) -> Option<Value> {
        self.saved_shortcuts.take()
    }
    /// A request could not be sent.
    pub(super) fn failed(&mut self, error: String) {
        self.written = None;
        self.guide = None;
        self.error = Some(error);
    }
    /// The capture or input test the input owner should run.
    pub(super) fn capture_request(&self) -> Option<&CaptureRequest> {
        self.capture.as_ref()
    }
    /// L / R switch groups.
    pub(super) fn group_keys(&self) -> bool {
        self.capture.is_none()
    }

    /// The document was read.
    pub(super) fn read(&mut self, result: Result<Value, String>) {
        match result {
            Ok(document) => {
                self.bindings = self.table.read(&document);
                self.document = Some(document);
                self.group = self.groups().first().copied().unwrap_or("");
                self.row = 0;
                self.key = self.group_bindings().first().map_or("", |b| b.entry.key);
                self.view = View::Bindings;
                self.focus = 0;
            }
            Err(error) => self.error = Some(error),
        }
    }
    /// Handles a write result, returning to bindings and advancing guided
    /// setup to its next button on success.
    pub(super) fn written(&mut self, result: Result<(), String>, device: &Device) -> Step {
        self.return_to_bindings(false);
        match result {
            Ok(()) => {
                if let Some(document) = self.written.take() {
                    self.bindings = self.table.read(&document);
                    if self.shortcuts() {
                        self.saved_shortcuts = Some(document.clone());
                    }
                    self.document = Some(document);
                }
            }
            Err(error) => {
                self.written = None;
                self.error = Some(error);
                self.guide = None;
                return Step::Stay;
            }
        }
        let Some(guide) = &mut self.guide else {
            return Step::Stay;
        };
        guide.step += 1;
        match guide.keys.get(guide.step).copied() {
            Some(key) => {
                self.key = key;
                self.row = self
                    .group_bindings()
                    .iter()
                    .position(|b| b.entry.key == key)
                    .unwrap_or(0);
                self.start_capture(false, device)
            }
            None => {
                self.guide = None;
                self.error = Some("Face buttons set.".into());
                Step::Stay
            }
        }
    }
    /// The input owner reports on the capture `sequence`; its end may bind.
    pub(super) fn capture_update(&mut self, sequence: u64, state: CaptureState) -> Step {
        let current = self
            .capture
            .as_ref()
            .is_some_and(|capture| capture.sequence == sequence);
        if !current || !matches!(self.view, View::Capture | View::Test) {
            return Step::Stay;
        }
        match state {
            CaptureState::Listening { ready, inputs } => {
                self.ready = ready;
                if self.view == View::Test {
                    self.test_inputs = inputs;
                }
                Step::Stay
            }
            CaptureState::Ended(result) => {
                self.capture = None;
                self.return_to_bindings(result.is_err());
                match result {
                    Ok(value) => self.select_candidate(value.to_owned()),
                    Err(error) => {
                        self.error = Some(capture_error(error).into());
                        Step::Stay
                    }
                }
            }
        }
    }

    /// Binding groups in display order.
    fn groups(&self) -> Vec<&'static str> {
        let mut groups: Vec<&'static str> = Vec::new();
        for binding in &self.bindings {
            if !groups.contains(&binding.entry.group) {
                groups.push(binding.entry.group);
            }
        }
        groups
    }
    /// The rows of the open group; the shortcuts are one group.
    fn group_bindings(&self) -> Vec<&Binding> {
        self.bindings
            .iter()
            .filter(|binding| self.shortcuts() || binding.entry.group == self.group)
            .collect()
    }
    fn current(&self) -> Option<&Binding> {
        self.bindings
            .iter()
            .find(|binding| binding.entry.key == self.key)
    }
    fn count(&self) -> usize {
        match self.view {
            View::Bindings => self.group_bindings().len() + TOOLS + 1,
            View::Values => self
                .current()
                .map_or(1, |binding| self.table.options(&binding.entry).len().max(1)),
            View::Capture | View::Test => 1,
            View::Conflict if self.shortcuts() => 2,
            View::Conflict => 3,
            View::Options => OPTIONS,
        }
    }
    fn return_to_bindings(&mut self, stop_guide: bool) {
        if stop_guide {
            self.guide = None;
        }
        self.view = View::Bindings;
        self.focus = self.row.min(self.group_bindings().len().saturating_sub(1));
    }

    /// Ignores navigation during capture and input tests while the input
    /// owner listens directly.
    pub(super) fn act(&mut self, action: Action, device: &Device) -> Step {
        if matches!(self.view, View::Capture | View::Test) {
            return Step::Stay;
        }
        if action == Action::Back {
            self.error = None;
            if self.view == View::Bindings {
                return Step::Close;
            }
            self.return_to_bindings(true);
            return Step::Stay;
        }
        if self.view == View::Bindings {
            if let Some(step) = self.bindings_shortcut(action, device) {
                return step;
            }
            self.navigate_grid(action);
            let rows = self.group_bindings();
            if let Some(binding) = rows.get(self.focus) {
                self.key = binding.entry.key;
                self.row = self.focus;
            }
        } else {
            let count = self.count();
            match action {
                Action::Up => self.focus = (self.focus + count - 1) % count,
                Action::Down => self.focus = (self.focus + 1) % count,
                _ => {}
            }
        }
        if action != Action::Accept {
            return Step::Stay;
        }
        match self.view {
            View::Bindings => self.activate_bindings(device),
            View::Values => {
                let value = self.current().and_then(|binding| {
                    self.table.options(&binding.entry).get(self.focus).copied()
                });
                value.map_or(Step::Stay, |value| self.select_candidate(value.to_owned()))
            }
            View::Conflict => match self.focus {
                0 => self.write(&self.candidate.clone(), true),
                1 if !self.shortcuts() => self.write(&self.candidate.clone(), false),
                _ => {
                    self.return_to_bindings(true);
                    Step::Stay
                }
            },
            View::Options => self.activate_option(device),
            View::Capture | View::Test => Step::Stay,
        }
    }
    /// Group switches, Options (Y) and Test inputs (X) on the bindings.
    fn bindings_shortcut(&mut self, action: Action, device: &Device) -> Option<Step> {
        let on_row = self.focus < self.group_bindings().len();
        let switch = match action {
            Action::PreviousGroup => Some(-1),
            Action::NextGroup => Some(1),
            Action::Left if on_row => Some(-1),
            Action::Right if on_row => Some(1),
            _ => None,
        };
        let groups = self.groups();
        if let Some(delta) = switch.filter(|_| !self.shortcuts() && !groups.is_empty()) {
            let at = groups
                .iter()
                .position(|&group| group == self.group)
                .unwrap_or(0);
            self.group = groups[(at as isize + delta).rem_euclid(groups.len() as isize) as usize];
            self.focus = 0;
            self.row = 0;
            self.key = self.group_bindings().first().map_or("", |b| b.entry.key);
            self.error = None;
            return Some(Step::Stay);
        }
        match action {
            Action::Y if self.current().is_some() => {
                self.view = View::Options;
                self.focus = 0;
                Some(Step::Stay)
            }
            Action::X => Some(self.start_capture(true, device)),
            _ => None,
        }
    }
    /// Navigates binding rows, then a row of three tools with
    /// Back under it.
    fn navigate_grid(&mut self, action: Action) {
        let rows = self.group_bindings().len();
        let selected = self.focus;
        if selected < rows {
            match action {
                Action::Up => self.focus = selected.saturating_sub(1),
                Action::Down => self.focus = selected + 1,
                _ => {}
            }
            return;
        }
        let footer = selected - rows;
        if footer == BACK {
            if action == Action::Up {
                self.focus = rows + self.tool_column;
            }
            return;
        }
        self.tool_column = footer;
        self.focus = match action {
            Action::Left if footer > 0 => selected - 1,
            Action::Right if footer < TOOLS - 1 => selected + 1,
            Action::Down => rows + BACK,
            Action::Up if rows > 0 => self.row.min(rows - 1),
            _ => selected,
        };
    }
    fn activate_bindings(&mut self, device: &Device) -> Step {
        let rows = self.group_bindings().len();
        if self.focus < rows {
            return self.start_capture(false, device);
        }
        match self.focus - rows {
            0 => self.start_guide(device),
            1 => self.start_capture(true, device),
            2 => {
                if self.current().is_some() {
                    self.view = View::Options;
                    self.focus = 0;
                }
                Step::Stay
            }
            _ => Step::Close,
        }
    }
    fn start_guide(&mut self, device: &Device) -> Step {
        let keys: Vec<&'static str> = self
            .bindings
            .iter()
            .map(|binding| binding.entry.key)
            .filter(|key| bindings::FACE_BUTTONS.contains(key))
            .collect();
        if self.shortcuts() || keys.is_empty() {
            self.error = Some(
                if self.shortcuts() {
                    "Not available for shortcuts."
                } else {
                    "Connect this controller first."
                }
                .into(),
            );
            return Step::Stay;
        }
        self.group = self.current_group(keys[0]);
        self.key = keys[0];
        self.row = 0;
        self.guide = Some(Guide { keys, step: 0 });
        self.start_capture(false, device)
    }
    fn current_group(&self, key: &str) -> &'static str {
        self.bindings
            .iter()
            .find(|binding| binding.entry.key == key)
            .map_or(self.group, |binding| binding.entry.group)
    }
    fn activate_option(&mut self, device: &Device) -> Step {
        let Some(binding) = self.current().cloned() else {
            return Step::Stay;
        };
        match self.focus {
            0 => self.start_capture(false, device),
            1 => {
                self.open_values();
                Step::Stay
            }
            2 => self.select_candidate(binding.entry.kind.cleared().to_owned()),
            3 => match self.default_value(&binding, device) {
                Some(value) => self.select_candidate(value),
                None => {
                    self.error = Some("Reconnect the controller to reset.".into());
                    Step::Stay
                }
            },
            _ => {
                self.return_to_bindings(true);
                Step::Stay
            }
        }
    }
    /// Reset uses the connected controller's layout defaults. Disconnected
    /// controllers have no reset value; shortcuts reset to Unbound.
    fn default_value(&self, binding: &Binding, device: &Device) -> Option<String> {
        if self.shortcuts() {
            return Some(binding.entry.kind.cleared().to_owned());
        }
        let info = device.connected?;
        let defaults = info
            .default_profile(0, jinnxd_common::input::ControllerStyle::JoyPair)
            .to_value();
        self.table
            .read(&defaults)
            .into_iter()
            .find(|default| default.entry.key == binding.entry.key)
            .map(|default| default.value)
    }
    fn open_values(&mut self) {
        self.view = View::Values;
        self.focus = self
            .current()
            .and_then(|binding| {
                self.table
                    .options(&binding.entry)
                    .iter()
                    .position(|&option| option == binding.value)
            })
            .unwrap_or(0);
    }
    /// Starts capture or an input test; a toggle opens its values instead.
    fn start_capture(&mut self, test: bool, device: &Device) -> Step {
        let kind = if test {
            CaptureKind::Test
        } else {
            match self.current().map(|binding| binding.entry.kind.capture()) {
                None => return Step::Stay,
                Some(None) => {
                    self.open_values();
                    return Step::Stay;
                }
                Some(Some(kind)) => kind,
            }
        };
        let device = match device.connected {
            _ if self.shortcuts() || device.keyboard => CaptureDevice::Keyboard,
            Some(info) => CaptureDevice::Pad(info.id.clone()),
            None => {
                self.error = Some("Connect this controller first.".into());
                return Step::Stay;
            }
        };
        self.ready = false;
        self.test_inputs.clear();
        self.error = None;
        self.sequence += 1;
        self.capture = Some(CaptureRequest {
            sequence: self.sequence,
            device,
            kind,
        });
        self.view = if test { View::Test } else { View::Capture };
        self.focus = 0;
        Step::Stay
    }
    /// Confirms an input already in use before assigning it.
    fn select_candidate(&mut self, value: String) -> Step {
        let Some(binding) = self.current() else {
            return Step::Stay;
        };
        let in_use = !bindings::duplicates(&self.bindings, &binding.entry, &value).is_empty();
        if in_use && binding.value != value {
            self.candidate = value;
            self.view = View::Conflict;
            self.focus = 0;
            return Step::Stay;
        }
        self.write(&value, false)
    }
    /// Writes the document with the focused binding set to `value`; `moved`
    /// unbinds the bindings that used it.
    fn write(&mut self, value: &str, moved: bool) -> Step {
        let (Some(mut document), Some(binding)) = (self.document.clone(), self.current()) else {
            return Step::Stay;
        };
        bindings::write(&mut document, &binding.entry, value);
        if moved {
            for duplicate in bindings::duplicates(&self.bindings, &binding.entry, value) {
                bindings::write(&mut document, &duplicate.entry, bindings::UNBOUND);
            }
        }
        self.written = Some(document.clone());
        Step::Send(ControllersOperation::Write {
            target: self.target.clone(),
            value: document,
        })
    }
}

/// The help line of a capture that ended without a binding.
fn capture_error(error: CaptureError) -> &'static str {
    match error {
        CaptureError::Cancelled => "Cancelled.",
        CaptureError::Disconnected => {
            "Device disconnected. Reconnect it, or choose an input from the list."
        }
        CaptureError::NoInput => "No input. Try again.",
    }
}
