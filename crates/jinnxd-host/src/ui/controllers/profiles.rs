//! Saved copies of controller mappings and tuning, kept separately for
//! keyboards and controllers. The screen lists profiles, loads and saves
//! them, and confirms replacement, deletion and reset.
use super::{
    super::{
        focus::{Ends, step},
        input::Action,
        keyboard::{Keyboard, Labels},
        markup::preview,
        storage::{Sheet, write_row},
    },
    Step,
    sheet::target_scope,
    tuning,
};
use crate::{
    frontend::{
        editor::{EditorOptions, TextEditor},
        services::{ControllersOperation, MappingTarget, ProfileOperation},
    },
    native_input::ControllerRow,
};
use serde_json::{Map, Value};
use std::borrow::Cow;

const TITLE_LENGTH: usize = 44;
const SCOPE_LENGTH: usize = 70;
const ROW_LENGTHS: (usize, usize) = (44, 40);
const HELP_LENGTH: usize = 190;
/// The confirmation's preview of the profile's name.
const NAME_PREVIEW: usize = 48;
/// The longest profile name, in characters.
const NAME_LENGTH: usize = 64;
/// Save as profile, Reset to defaults and Refresh profiles come first.
const FIRST_PROFILE: usize = 3;
/// Load, Overwrite with current, Rename, Delete, Back.
const PROFILE_ROWS: usize = 5;
const CONFIRM_CANCEL: usize = 1;
/// What a loaded profile never changes: the controller's identity, place and
/// type.
const KEPT: [&str; 7] = [
    "id",
    "name",
    "player_index",
    "controller_type",
    "backend",
    "version",
    "enable_dynamic_gamepad_swap",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum View {
    List,
    /// A profile's page.
    Profile,
    Confirm,
}
/// The change a confirmation or the name keyboard is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Change {
    Create,
    Replace,
    Rename,
    Delete,
    Restore,
}
/// What the outstanding request answers.
#[derive(Clone, Debug, PartialEq)]
enum Awaiting {
    Nothing,
    /// The setup, then the profile list.
    Setup,
    List,
    /// A profile's contents, to load.
    Load,
    /// The loaded profile written into the setup.
    Write(Value),
    File(Change),
}

pub(super) struct ProfilesPage {
    identity: String,
    keyboard: bool,
    document: Option<Value>,
    names: Vec<String>,
    /// Why the list could not be read.
    list_error: Option<String>,
    view: View,
    focus: usize,
    /// The profile whose page is open.
    selected: String,
    /// The name typed for the last refused save, offered again.
    draft: String,
    change: Change,
    /// The focus the confirmation or the keyboard returns to.
    return_focus: usize,
    awaiting: Awaiting,
    error: Option<String>,
    /// What the last profile change did.
    notice: Option<&'static str>,
}
impl ProfilesPage {
    /// The page of `row`'s profiles, waiting for its setup (the request to
    /// send).
    pub(super) fn open(row: &ControllerRow) -> (Self, ControllersOperation) {
        let read = ControllersOperation::Read(MappingTarget::Setup(row.identity.clone()));
        let page = Self {
            identity: row.identity.clone(),
            keyboard: row.keyboard,
            document: None,
            names: Vec::new(),
            list_error: None,
            view: View::List,
            focus: 0,
            selected: String::new(),
            draft: String::new(),
            change: Change::Create,
            return_focus: 0,
            awaiting: Awaiting::Setup,
            error: None,
            notice: None,
        };
        (page, read)
    }
    fn count(&self) -> usize {
        match self.view {
            View::List => self.names.len() + FIRST_PROFILE + 1,
            View::Profile => PROFILE_ROWS,
            View::Confirm => 2,
        }
    }
    fn profiles(&self, operation: ProfileOperation) -> ControllersOperation {
        ControllersOperation::Profiles {
            keyboard: self.keyboard,
            operation,
        }
    }
    /// Sends `operation`, answered as `awaiting`.
    fn send(&mut self, operation: ControllersOperation, awaiting: Awaiting) -> Step {
        self.awaiting = awaiting;
        Step::Send(operation)
    }
    fn list(&mut self) -> Step {
        let list = self.profiles(ProfileOperation::List);
        self.send(list, Awaiting::List)
    }
    /// A request could not be sent.
    pub(super) fn failed(&mut self, error: String) {
        self.awaiting = Awaiting::Nothing;
        self.error = Some(error);
    }

    /// The setup or a profile's contents, as read.
    pub(super) fn read(&mut self, result: Result<Value, String>) -> Step {
        let awaiting = std::mem::replace(&mut self.awaiting, Awaiting::Nothing);
        let read = match result {
            Ok(read) => read,
            Err(error) => {
                self.error = Some(error);
                return Step::Stay;
            }
        };
        match awaiting {
            Awaiting::Setup => {
                self.document = Some(read);
                self.list()
            }
            Awaiting::Load => self.load(read),
            _ => Step::Stay,
        }
    }
    /// The profile names, as listed.
    pub(super) fn listed(&mut self, result: Result<Vec<String>, String>) {
        self.awaiting = Awaiting::Nothing;
        match result {
            Ok(names) => {
                self.names = names;
                self.list_error = None;
            }
            Err(error) => {
                self.names.clear();
                self.list_error = Some(error);
            }
        }
        self.focus = self.focus.min(self.count() - 1);
    }
    /// Handles a change result. Successful file changes return to the list
    /// and request fresh data.
    pub(super) fn done(&mut self, result: Result<(), String>) -> Step {
        let awaiting = std::mem::replace(&mut self.awaiting, Awaiting::Nothing);
        if let Err(error) = result {
            self.error = Some(error);
            return Step::Stay;
        }
        match awaiting {
            Awaiting::Write(document) => {
                self.document = Some(document);
                Step::Stay
            }
            Awaiting::File(change) => {
                self.notice = match change {
                    Change::Rename => Some("Profile renamed."),
                    Change::Delete => Some("Profile deleted."),
                    Change::Create | Change::Replace => Some("Profile saved."),
                    Change::Restore => None,
                };
                self.draft.clear();
                self.view = View::List;
                self.focus = 0;
                if change == Change::Restore {
                    let read =
                        ControllersOperation::Read(MappingTarget::Setup(self.identity.clone()));
                    self.send(read, Awaiting::Setup)
                } else {
                    self.list()
                }
            }
            _ => Step::Stay,
        }
    }
    /// Validates tuning values, merges the loaded profile into the setup
    /// and requests a write.
    fn load(&mut self, profile: Value) -> Step {
        let (Some(mut document), Some(source)) = (self.document.clone(), profile.as_object())
        else {
            return Step::Stay;
        };
        for field in tuning::read(&profile) {
            if let Err(error) = tuning::edit(&mut profile.clone(), field.key(), &field.value) {
                self.error = Some(error.into());
                return Step::Stay;
            }
        }
        if let Some(target) = document.as_object_mut() {
            merge(target, source, &KEPT);
        }
        let write = ControllersOperation::Write {
            target: MappingTarget::Setup(self.identity.clone()),
            value: document.clone(),
        };
        self.send(write, Awaiting::Write(document))
    }

    /// Back from the profile list closes the page.
    pub(super) fn act(&mut self, action: Action) -> Step {
        if matches!(action, Action::Back | Action::Left) {
            self.error = None;
            match self.view {
                View::List => return Step::Close,
                View::Confirm => {
                    self.view = if self.change == Change::Restore {
                        View::List
                    } else {
                        View::Profile
                    };
                    self.focus = self.return_focus;
                }
                View::Profile => {
                    self.view = View::List;
                    let at = self
                        .names
                        .iter()
                        .position(|name| *name == self.selected)
                        .unwrap_or(0);
                    self.focus = at + FIRST_PROFILE;
                }
            }
            return Step::Stay;
        }
        let count = self.count();
        match action {
            Action::Up => self.focus = step(self.focus, count, -1, Ends::Wrap),
            Action::Down => self.focus = step(self.focus, count, 1, Ends::Wrap),
            _ => {}
        }
        if !matches!(action, Action::Accept | Action::Right) {
            return Step::Stay;
        }
        match self.view {
            View::Confirm if self.focus == CONFIRM_CANCEL => self.act(Action::Back),
            View::Confirm => self.confirmed(),
            View::Profile => match self.focus {
                0 => {
                    self.notice = None;
                    let load = self.profiles(ProfileOperation::Load(self.selected.clone()));
                    self.send(load, Awaiting::Load)
                }
                1 => self.confirm(Change::Replace),
                2 => self.name_keyboard(Change::Rename),
                3 => self.confirm(Change::Delete),
                _ => self.act(Action::Back),
            },
            View::List => match self.focus {
                0 => self.name_keyboard(Change::Create),
                1 => self.confirm(Change::Restore),
                2 => {
                    self.notice = None;
                    self.list()
                }
                at if at < self.names.len() + FIRST_PROFILE => {
                    self.selected = self.names[at - FIRST_PROFILE].clone();
                    self.draft.clear();
                    self.view = View::Profile;
                    self.focus = 0;
                    Step::Stay
                }
                _ => self.act(Action::Back),
            },
        }
    }
    fn confirm(&mut self, change: Change) -> Step {
        self.return_focus = self.focus;
        self.change = change;
        self.view = View::Confirm;
        self.focus = CONFIRM_CANCEL;
        self.error = None;
        Step::Stay
    }
    /// The confirmed change of the profile's page or the list.
    fn confirmed(&mut self) -> Step {
        self.notice = None;
        let operation = match self.change {
            Change::Restore => ControllersOperation::RestoreDefaults(self.identity.clone()),
            Change::Delete => self.profiles(ProfileOperation::Delete(self.selected.clone())),
            Change::Replace => self.save(self.selected.clone(), true),
            Change::Create | Change::Rename => return Step::Stay,
        };
        self.send(operation, Awaiting::File(self.change))
    }
    fn save(&self, name: String, replace: bool) -> ControllersOperation {
        self.profiles(ProfileOperation::Save {
            name,
            body: self.document.clone().unwrap_or_default(),
            replace,
        })
    }
    /// The profile name keyboard for a new profile or a rename.
    fn name_keyboard(&mut self, change: Change) -> Step {
        self.change = change;
        self.return_focus = self.focus;
        let initial = match change {
            _ if !self.draft.is_empty() => self.draft.clone(),
            Change::Rename => self.selected.clone(),
            _ => String::new(),
        };
        let title = if change == Change::Rename {
            "Rename profile"
        } else {
            "Save as profile"
        };
        Step::Keyboard(ProfileName {
            title,
            initial: initial.chars().take(NAME_LENGTH).collect(),
        })
    }
    /// The name keyboard closed with `name`, or `None` when cancelled.
    pub(super) fn named(&mut self, name: Option<String>) -> Step {
        self.focus = self.return_focus;
        let Some(name) = name.map(|name| name.trim().to_owned()) else {
            self.draft.clear();
            return Step::Stay;
        };
        self.draft = name.clone();
        self.notice = None;
        let operation = match self.change {
            Change::Rename => self.profiles(ProfileOperation::Rename {
                from: self.selected.clone(),
                to: name,
            }),
            _ => self.save(name, false),
        };
        self.send(operation, Awaiting::File(self.change))
    }
}

/// The profile name keyboard to open: 1 to 64 characters.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ProfileName {
    title: &'static str,
    initial: String,
}
impl ProfileName {
    pub(super) fn keyboard(&self) -> Keyboard {
        let options = EditorOptions {
            minimum: 1,
            maximum: NAME_LENGTH,
            maximum_bytes: NAME_LENGTH * 4,
            ..Default::default()
        };
        let editor =
            TextEditor::new(options, &self.initial).expect("a cut name fits the profile keyboard");
        Keyboard::new(
            editor,
            Labels {
                title: self.title.into(),
                subtitle: String::new(),
                guide: "Profile name".into(),
                submit: "Save".into(),
            },
        )
    }
}

/// Merges `source` over `target`: objects merge, `kept`
/// top-level keys, the calibration and the gyro inversions stay because they
/// belong to the controller, and a missing motion section keeps the setup's.
fn merge(target: &mut Map<String, Value>, source: &Map<String, Value>, kept: &[&str]) {
    for (key, value) in source {
        if kept.contains(&key.as_str())
            || key == "calibration_device_id"
            || key.contains("gyro_bias")
            || key.starts_with("invert_gyro_")
        {
            continue;
        }
        match (value, target.get_mut(key)) {
            (Value::Object(source), Some(Value::Object(existing))) => merge(existing, source, &[]),
            (Value::Null, _) if key == "motion" => {}
            _ => {
                target.insert(key.clone(), value.clone());
            }
        }
    }
}

/// The page with its controller, as it shows.
pub(super) struct Shown<'a> {
    pub(super) page: &'a ProfilesPage,
    pub(super) row: Option<&'a ControllerRow>,
    pub(super) pending: bool,
}
impl Sheet for Shown<'_> {
    fn title(&self) -> Cow<'_, str> {
        let page = self.page;
        match page.view {
            View::List => "Controller profiles".into(),
            View::Profile => page.selected.as_str().into(),
            View::Confirm => match page.change {
                Change::Delete => "Delete profile",
                Change::Restore => "Reset to defaults",
                _ => "Overwrite profile",
            }
            .into(),
        }
    }
    fn title_length(&self) -> usize {
        TITLE_LENGTH
    }
    fn scope(&self) -> Option<Cow<'_, str>> {
        Some(self.row.map(target_scope).unwrap_or_default().into())
    }
    fn scope_length(&self) -> usize {
        SCOPE_LENGTH
    }
    fn write_list(&self, out: &mut String) {
        let page = self.page;
        if self.pending {
            write_row(out, "Working…", "", ROW_LENGTHS);
            return;
        }
        if self.row.is_none() {
            write_row(out, "Back", "", ROW_LENGTHS);
            return;
        }
        let rows: Vec<&str> = match page.view {
            View::List => {
                let mut rows = vec!["Save as profile", "Reset to defaults", "Refresh profiles"];
                rows.extend(page.names.iter().map(String::as_str));
                rows.push("Back");
                rows
            }
            View::Profile => vec!["Load", "Overwrite with current", "Rename", "Delete", "Back"],
            View::Confirm => {
                let action = match page.change {
                    Change::Delete => "Delete",
                    Change::Restore => "Reset",
                    _ => "Overwrite",
                };
                vec![action, "Cancel"]
            }
        };
        for label in rows {
            write_row(out, label, "", ROW_LENGTHS);
        }
    }
    /// Help precedence: the view's line, the list's read error, the last
    /// error, then on the list what the last profile change did.
    fn help(&self) -> Cow<'_, str> {
        let page = self.page;
        if let Some(error) = &page.error {
            return error.as_str().into();
        }
        if let (View::List, Some(notice)) = (page.view, page.notice) {
            return notice.into();
        }
        if let Some(error) = &page.list_error {
            return error.as_str().into();
        }
        match page.view {
            _ if self.pending => "Load a saved layout for this controller.".into(),
            _ if self.row.is_none() => "Connect this controller first.".into(),
            View::List if page.names.is_empty() => "No profiles yet.".into(),
            View::Confirm if page.change == Change::Restore => {
                "Resets mappings, sticks and vibration.".into()
            }
            View::Confirm => format!(
                "{} · This can't be undone.",
                preview(&page.selected, NAME_PREVIEW)
            )
            .into(),
            View::List | View::Profile => "Load a saved layout for this controller.".into(),
        }
    }
    fn help_length(&self) -> usize {
        HELP_LENGTH
    }
    fn focus(&self) -> usize {
        if self.pending || self.row.is_none() {
            0
        } else {
            self.page.focus
        }
    }
}
