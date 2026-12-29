//! Markup for the Settings sheet and its editors.
use super::{
    Asked, PART_NAMES, Settings, View,
    storage::{Sheet, write_action_row, write_row, write_tagged_row},
    system_files,
};
use crate::{
    frontend::services::{
        SettingApplies, SettingEditor, SettingField, SettingsScope, SystemFilesStatus,
    },
    ui::markup::{ActionIcon, preview},
};
use jinnxd_content::GuestTarget;
use std::borrow::Cow;

/// Graphemes shown of the heading, the game's name in the scope line, a
/// field's value and the search query; other text shows whole.
const HEADING_LENGTH: usize = 32;
const GAME_LENGTH: usize = 45;
const VALUE_LENGTH: (usize, usize) = (usize::MAX, 48);
const QUERY_LENGTH: (usize, usize) = (usize::MAX, 35);
const WHOLE: (usize, usize) = (usize::MAX, usize::MAX);

/// Settings with the installed keys and firmware, which the Keys and
/// firmware row shows.
pub(super) struct Shown<'a> {
    pub(super) settings: &'a Settings,
    pub(super) system_files: Option<&'a SystemFilesStatus>,
}
impl Shown<'_> {
    fn write_categories(&self, out: &mut String) {
        let settings = self.settings;
        for category in settings.categories() {
            write_row(out, category, "", WHOLE);
        }
        if settings.global_scope() {
            for target in GuestTarget::ALL {
                let custom = settings
                    .document
                    .as_ref()
                    .is_some_and(|document| document.custom_consoles.contains(&target));
                let value = if custom { "Custom" } else { "Using All games" };
                write_row(out, &format!("{target} defaults"), value, WHOLE);
            }
        }
        if settings.controllers_row() {
            write_action_row(out, "Controllers", "", ActionIcon::Controllers);
        }
        let changes = settings.changes();
        let unsaved = if changes == 0 {
            String::new()
        } else {
            format!("{changes} unsaved")
        };
        write_action_row(out, "Save", &unsaved, ActionIcon::Save);
        if settings.restart_row() {
            write_action_row(out, "Restart game", "", ActionIcon::Refresh);
        }
        if settings.can_reset() {
            write_row(out, &reset_label(settings.scope), "", WHOLE);
        }
        write_row(out, "Back", "", WHOLE);
    }
    fn write_fields(&self, out: &mut String) {
        for field in self.settings.fields() {
            let value = match field.editor {
                SettingEditor::SystemFiles if self.settings.global_scope() => {
                    Cow::Owned(firmware_value(self.system_files))
                }
                _ => Cow::Borrowed(field.display.as_str()),
            };
            match self.settings.tag(field) {
                Some(tag) => write_tagged_row(out, field.label, tag, &value, VALUE_LENGTH),
                None => write_row(out, field.label, &value, VALUE_LENGTH),
            }
        }
    }
    fn write_choices(&self, out: &mut String) {
        let settings = self.settings;
        let Some(field) = settings.field() else {
            return;
        };
        let matches = settings.matches();
        match &field.editor {
            SettingEditor::Multiple { selected, .. } => {
                write_row(out, "Search", &settings.query, QUERY_LENGTH);
                write_row(
                    out,
                    "All classes",
                    marker(selected.is_empty(), "Selected"),
                    WHOLE,
                );
                for option in matches {
                    let chosen = selected.contains(&option.value);
                    write_row(out, &option.label, marker(chosen, "Selected"), WHOLE);
                }
                write_row(out, "Back", "", WHOLE);
            }
            SettingEditor::Choices {
                options,
                searchable,
            } => {
                let current = |value: &String| marker(*value == field.value, "Current");
                if *searchable {
                    write_row(out, "Search", &settings.query, QUERY_LENGTH);
                    for option in matches {
                        write_row(out, &option.label, current(&option.value), WHOLE);
                    }
                    write_row(out, "Back", "", WHOLE);
                } else {
                    for option in options {
                        write_row(out, &option.label, current(&option.value), WHOLE);
                    }
                }
            }
            _ => {}
        }
    }
    fn write_text_actions(&self, out: &mut String) {
        let settings = self.settings;
        let public = settings.field().is_some_and(|field| field.value.is_empty());
        write_row(out, "Edit code", "", WHOLE);
        write_row(out, "Generate code", "", WHOLE);
        write_row(out, "Use public network", marker(public, "Current"), WHOLE);
        let show = if settings.reveal {
            "Hide code"
        } else {
            "Show code"
        };
        write_row(out, show, "", WHOLE);
        write_row(out, "Back", "", WHOLE);
    }
    fn write_clock(&self, out: &mut String) {
        if let Some(clock) = &self.settings.clock {
            for (part, name) in PART_NAMES.iter().enumerate() {
                write_row(out, name, &clock.part(part).to_string(), WHOLE);
            }
        }
        write_row(out, "Set", "", WHOLE);
        write_row(out, "Back", "", WHOLE);
    }
}
impl Settings {
    /// The field's tag: the restart its saved changes wait for, and while a
    /// game runs also that they apply now.
    fn tag(&self, field: &SettingField) -> Option<(&'static str, &'static str)> {
        let running = self.game_running();
        match field.applies? {
            SettingApplies::Saved | SettingApplies::RunningGame if running => {
                Some(("Applies now", "applies-now"))
            }
            SettingApplies::GameStart if running => Some(("Restart game", "applies-game")),
            SettingApplies::JinnxdStart => Some(("Restart jinnxd", "applies-jinnxd")),
            SettingApplies::Saved | SettingApplies::RunningGame | SettingApplies::GameStart => None,
        }
    }
    /// When the field's saved changes apply, then its help; the help line
    /// cuts long help, so the timing comes first.
    fn field_help<'a>(&self, field: &'a SettingField) -> Cow<'a, str> {
        let applies = match field.applies {
            Some(SettingApplies::Saved) => "Applies when saved.",
            Some(SettingApplies::RunningGame) if self.game_running() => {
                "Applies to the running game when saved."
            }
            Some(SettingApplies::RunningGame) => {
                "Applies when a game starts, and to a running game when saved."
            }
            Some(SettingApplies::GameStart) if self.game_running() => {
                "Applies when the game restarts."
            }
            Some(SettingApplies::GameStart) => "Applies when a game starts.",
            Some(SettingApplies::JinnxdStart) => "Applies after restarting jinnxd.",
            None => return field.help.as_str().into(),
        };
        if field.help.is_empty() {
            applies.into()
        } else {
            format!("{applies} {}", field.help).into()
        }
    }
    /// The sheet's heading.
    pub(in crate::ui) fn heading(&self) -> Cow<'_, str> {
        if self.system_files.is_some() {
            return "Keys and firmware".into();
        }
        let root: Cow<'_, str> = match self.scope {
            SettingsScope::AllGames => "All games".into(),
            SettingsScope::Console(target) => format!("{target} defaults").into(),
            SettingsScope::Game { .. } => self.game_name.as_str().into(),
        };
        match self.view {
            View::Fields => self
                .categories()
                .get(self.category)
                .map_or(root, |category| (*category).into()),
            View::Choices | View::TextActions | View::Clock => {
                self.field().map_or(root, |field| field.label.into())
            }
            View::Reset => format!("{}?", reset_label(self.scope)).into(),
            View::Exit => "Save changes?".into(),
            View::Categories => root,
        }
    }
}
impl Sheet for Shown<'_> {
    fn title(&self) -> Cow<'_, str> {
        self.settings.heading()
    }
    fn title_length(&self) -> usize {
        HEADING_LENGTH
    }
    fn scope(&self) -> Option<Cow<'_, str>> {
        let settings = self.settings;
        // A scope without settings of its own names the one it uses.
        let (own, used) = match settings.scope {
            SettingsScope::AllGames => return Some("All games".into()),
            SettingsScope::Console(target) => (format!("{target} defaults"), "All games".into()),
            SettingsScope::Game { target, .. } => {
                ("This game".to_owned(), format!("{target} defaults"))
            }
        };
        let scope = if settings.can_reset() {
            own
        } else {
            format!("{own} (using {used})")
        };
        let names_game = matches!(settings.scope, SettingsScope::Game { .. })
            && matches!(
                settings.view,
                View::Fields | View::Choices | View::Reset | View::TextActions | View::Clock
            );
        Some(if names_game {
            format!("{scope} · {}", preview(&settings.game_name, GAME_LENGTH)).into()
        } else {
            scope.into()
        })
    }
    fn write_list(&self, out: &mut String) {
        let settings = self.settings;
        if let Some((_, asked)) = settings.pending {
            let row = if asked == Asked::Open {
                "Loading settings…"
            } else {
                "Updating settings…"
            };
            write_row(out, row, "", WHOLE);
            return;
        }
        if settings.document.is_none() {
            write_row(out, "Retry", "", WHOLE);
            write_row(out, "Back", "", WHOLE);
            return;
        }
        match settings.view {
            View::Categories => self.write_categories(out),
            View::Fields => self.write_fields(out),
            View::Choices => self.write_choices(out),
            View::TextActions => self.write_text_actions(out),
            View::Clock => self.write_clock(out),
            View::Reset => {
                write_row(out, &reset_label(settings.scope), "", WHOLE);
                write_row(out, "Cancel", "", WHOLE);
            }
            View::Exit => {
                for row in ["Save", "Discard", "Cancel"] {
                    write_row(out, row, "", WHOLE);
                }
            }
        }
    }
    fn help(&self) -> Cow<'_, str> {
        let settings = self.settings;
        if let Some(error) = &settings.error {
            return error.into();
        }
        let notice = settings
            .document
            .as_ref()
            .map_or("", |document| document.notice.as_str());
        if settings.pending.is_some() {
            return notice.into();
        }
        let field = settings.field();
        match settings.view {
            View::Categories => notice.into(),
            View::Fields => settings
                .fields()
                .get(settings.focus)
                .map_or(notice.into(), |field| settings.field_help(field)),
            View::Choices => {
                let Some(field) = field else {
                    return notice.into();
                };
                let searched = matches!(
                    field.editor,
                    SettingEditor::Multiple { .. }
                        | SettingEditor::Choices {
                            searchable: true,
                            ..
                        }
                );
                if searched && settings.matches().is_empty() {
                    return "No matches.".into();
                }
                // A long or filtered list may not show the "Current" marker,
                // and the stored value may be none of its options.
                if matches!(
                    field.editor,
                    SettingEditor::Choices {
                        searchable: true,
                        ..
                    }
                ) {
                    let current = format!("Current: {}", field.display);
                    let help = settings.field_help(field);
                    return if help.is_empty() {
                        current.into()
                    } else {
                        format!("{current} · {help}").into()
                    };
                }
                settings.field_help(field)
            }
            View::TextActions => match field {
                Some(field) if settings.reveal && field.value.is_empty() => "Public".into(),
                Some(field) if settings.reveal => field.value.as_str().into(),
                Some(field) => settings.field_help(field),
                None => notice.into(),
            },
            View::Clock => "Left / Right Adjust · A / Enter Type a number".into(),
            View::Reset => reset_help(settings.scope).into(),
            View::Exit => "".into(),
        }
    }
    fn focus(&self) -> usize {
        self.settings.focus
    }
}

/// The reset row: back to the settings the console or the game lies over.
fn reset_label(scope: SettingsScope) -> String {
    match scope {
        SettingsScope::Game { target, .. } => format!("Reset to {target} defaults"),
        SettingsScope::AllGames | SettingsScope::Console(_) => "Reset to All games settings".into(),
    }
}

fn reset_help(scope: SettingsScope) -> &'static str {
    match scope {
        SettingsScope::Game { .. } => "This game's custom settings will be removed.",
        SettingsScope::AllGames | SettingsScope::Console(_) => {
            "This console's custom defaults will be removed."
        }
    }
}

/// `text` when `shown`, else nothing.
fn marker(shown: bool, text: &'static str) -> &'static str {
    if shown { text } else { "" }
}

/// The Keys and firmware row's value: the installed firmware, or nothing
/// before the status is first read.
fn firmware_value(status: Option<&SystemFilesStatus>) -> String {
    status.map_or_else(String::new, |status| {
        system_files::firmware_value(status.firmware.as_deref())
    })
}
