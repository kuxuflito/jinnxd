//! Markup for Settings > Controllers.
use super::{ControllersScreen, Entry, SetupRow, TYPES, View};
use crate::{
    frontend::services::WriteProblem,
    native_input::{ControllerList, ControllerRow},
    ui::{
        controller_applet::style_label,
        storage::{Sheet, write_row},
    },
};
use std::borrow::Cow;

/// Graphemes shown of the heading, the scope line, a row's label and value,
/// and the help line.
const HEADING_LENGTH: usize = 40;
const SCOPE_LENGTH: usize = 70;
const ROW_LENGTHS: (usize, usize) = (45, 40);
const HELP_LENGTH: usize = 170;

/// The screen with the rows it shows.
pub(super) struct Shown<'a> {
    pub(super) screen: &'a ControllersScreen,
    pub(super) list: Option<&'a ControllerList>,
}
/// When the screen's changes apply: the controller worker saves each at
/// once and the input owner plays it at once, in a running game too.
const APPLIES: &str = "Changes apply at once, also in a running game.";

impl Shown<'_> {
    fn row(&self) -> Option<&ControllerRow> {
        self.screen.current(self.list)
    }
    /// The open setup page's controller, on its page or its type list.
    fn setup_row(&self) -> Option<&ControllerRow> {
        matches!(self.screen.view, View::Setup | View::Types)
            .then(|| self.row())
            .flatten()
    }
    fn write_players(&self, out: &mut String, list: &ControllerList) {
        for entry in self.screen.entries(Some(list)) {
            match entry {
                Entry::Reorder => write_row(out, "Reorder controllers", "", ROW_LENGTHS),
                Entry::Shortcuts => write_row(out, "Keyboard shortcuts", "", ROW_LENGTHS),
                Entry::Reset => write_row(out, "Reset controller settings", "", ROW_LENGTHS),
                Entry::Controller(index) | Entry::Keyboard(index) => {
                    let row = &list.rows[index];
                    write_row(out, &row_label(row), row_value(row), ROW_LENGTHS);
                }
            }
        }
    }
    fn write_setup(&self, out: &mut String, row: &ControllerRow) {
        for setup in self.screen.setup_rows(self.list) {
            match setup {
                SetupRow::Name => write_row(out, "Name", &row_name(row), ROW_LENGTHS),
                SetupRow::Type => {
                    write_row(out, "Controller type", style_label(row.style), ROW_LENGTHS)
                }
                SetupRow::Mappings => write_row(out, "Mappings", "", ROW_LENGTHS),
                SetupRow::Tuning => write_row(out, "Sticks & vibration", "", ROW_LENGTHS),
                SetupRow::Motion => write_row(out, "Motion", "", ROW_LENGTHS),
                SetupRow::Profiles => write_row(out, "Profiles", "", ROW_LENGTHS),
            }
        }
    }
    fn players_help(&self, list: &ControllerList) -> &'static str {
        match self.screen.entries(Some(list)).get(self.screen.focus) {
            Some(Entry::Reorder) => "Press L + R on each controller in the order you want.",
            Some(Entry::Controller(index)) if list.rows[*index].held => {
                "The spot is kept for this controller until the game ends."
            }
            Some(Entry::Controller(index)) if list.rows[*index].sitting_out => {
                "It didn't join on the game's L + R screen, so it sits out until the game ends."
            }
            Some(Entry::Controller(_) | Entry::Keyboard(_) | Entry::Shortcuts) => APPLIES,
            _ => "",
        }
    }
    fn setup_help(&self, row: &ControllerRow) -> Cow<'static, str> {
        if row.identity.is_empty() {
            "This controller reports no serial number or model, so it can't be changed.".into()
        } else if row.model {
            format!(
                "This controller has no serial number, so changes apply to every {}.",
                model_name(row)
            )
            .into()
        } else if self.screen.setup_rows(self.list).get(self.screen.focus) == Some(&SetupRow::Name)
        {
            "Shown in Controllers and on the L + R screen.".into()
        } else {
            APPLIES.into()
        }
    }
}
impl Sheet for Shown<'_> {
    fn title(&self) -> Cow<'_, str> {
        match (self.screen.view, self.row()) {
            (View::Setup, Some(row)) => row_name(row).into(),
            (View::Types, _) => "Controller type".into(),
            (View::Reset, _) => "Reset controller settings?".into(),
            _ => "Controllers".into(),
        }
    }
    fn title_length(&self) -> usize {
        HEADING_LENGTH
    }
    fn scope(&self) -> Option<Cow<'_, str>> {
        let scope = match self.setup_row().filter(|_| self.screen.pending.is_none()) {
            None => "All games".into(),
            Some(row) if self.screen.view == View::Types => target_scope(row),
            Some(row) => setup_scope(row),
        };
        Some(scope.into())
    }
    fn scope_length(&self) -> usize {
        SCOPE_LENGTH
    }
    /// Chooses a notice for the list and setup page:
    /// read-only settings first, then damaged ones, then a failed write.
    fn notice(&self) -> Option<Cow<'_, str>> {
        let list = self.list?;
        if !matches!(self.screen.view, View::Players | View::Setup) {
            return None;
        }
        let cannot_save = "Couldn't save controller settings. Changes last until you quit.";
        match self.screen.problem {
            WriteProblem::ReadOnly => Some(cannot_save.into()),
            _ if list.damaged => {
                Some("Couldn't read controller settings. Changes last until you quit.".into())
            }
            WriteProblem::CannotWrite => Some(cannot_save.into()),
            WriteProblem::None => None,
        }
    }
    fn classes(&self) -> &'static [&'static str] {
        if self.notice().is_some() {
            &["controllers", "with-notice"]
        } else {
            &["controllers"]
        }
    }
    fn write_list(&self, out: &mut String) {
        let Some(list) = self.list.filter(|_| self.screen.pending.is_none()) else {
            write_row(out, "Working…", "", ROW_LENGTHS);
            return;
        };
        match self.screen.view {
            View::Players => self.write_players(out, list),
            View::Setup => {
                if let Some(row) = self.row() {
                    self.write_setup(out, row);
                }
            }
            View::Types => {
                let current = self.row().map(|row| row.style);
                for style in TYPES {
                    let marker = if Some(style) == current {
                        "Current"
                    } else {
                        ""
                    };
                    write_row(out, style_label(style), marker, ROW_LENGTHS);
                }
            }
            View::Reset => {
                write_row(out, "Reset", "", ROW_LENGTHS);
                write_row(out, "Cancel", "", ROW_LENGTHS);
            }
        }
    }
    fn help(&self) -> Cow<'_, str> {
        if let Some(error) = &self.screen.error {
            return error.as_str().into();
        }
        let Some(list) = self.list.filter(|_| self.screen.pending.is_none()) else {
            return "".into();
        };
        match self.screen.view {
            View::Players => self.players_help(list).into(),
            View::Setup => self.row().map_or("".into(), |row| self.setup_help(row)),
            View::Types => "".into(),
            View::Reset => "Every controller's changes and the player order are removed.".into(),
        }
    }
    fn help_length(&self) -> usize {
        HELP_LENGTH
    }
    fn focus(&self) -> usize {
        self.screen.focus
    }
}

/// "Keyboard", the row's name, or "Controller" for one without a name.
pub(super) fn row_name(row: &ControllerRow) -> String {
    if row.keyboard {
        "Keyboard".into()
    } else if row.name.is_empty() {
        "Controller".into()
    } else {
        row.name.clone()
    }
}
/// The setup page's scope line: "Player 1 · This controller", or "All
/// <model>" for a controller without a serial number.
pub(super) fn setup_scope(row: &ControllerRow) -> String {
    let whom = if row.model {
        format!("All {}", model_name(row))
    } else {
        "This controller".into()
    };
    format!("{}{whom}", player_prefix(row))
}
/// The scope line of the type list and the pages: the controller, and
/// whether it is disconnected.
pub(super) fn target_scope(row: &ControllerRow) -> String {
    let away = if row.connected() || row.keyboard {
        ""
    } else {
        " · Disconnected"
    };
    format!("{}{away}", row_label(row))
}
/// "Player 1 · " for a controller that plays now.
fn player_prefix(row: &ControllerRow) -> String {
    if row.player > 0 {
        format!("Player {} · ", row.player)
    } else {
        String::new()
    }
}
/// "Player 1 · DualSense"; a controller that doesn't play has no number.
fn row_label(row: &ControllerRow) -> String {
    format!("{}{}", player_prefix(row), row_name(row))
}
fn row_value(row: &ControllerRow) -> &'static str {
    if row.keyboard {
        ""
    } else if row.sitting_out {
        "Not playing"
    } else if row.connected() {
        style_label(row.style)
    } else {
        "Disconnected"
    }
}
/// The model's name for "All <model>": the name the controller reports.
fn model_name(row: &ControllerRow) -> String {
    if row.device_name.is_empty() {
        row_name(row)
    } else {
        row.device_name.clone()
    }
}
