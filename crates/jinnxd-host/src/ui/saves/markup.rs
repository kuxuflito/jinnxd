//! The Saves screens' markup: the page or Restore in `saves.rml`, and the
//! top layer's dialog in the shared compact dialog.
use super::{
    Availability, Import, ImportFocus, PageRow, Pictures, Playing, Question, Reason, SaveAction,
    SavesModel, page_rows,
};
use crate::frontend::services::{SaveRow, SavesListing, SavesPage};
use crate::ui::markup::write_size;
use crate::ui::{
    dialog::{self, Heading, Kind},
    markup::push_escaped,
    prompts::Prompts,
    view::{Group, Look, Slot, View},
};
use jinnxd_diagnostics::saves::SaveError;
use std::{fmt::Write, path::Path, sync::Arc, time::SystemTime};
use unicode_segmentation::UnicodeSegmentation;

type Result = jinnxd_vulkan::Result<()>;

impl SavesModel {
    /// The compact dialog shows: progress, a confirmation, the import target,
    /// or the save actions (which Restore covers).
    pub(super) fn dialog_shown(&self) -> bool {
        self.job.as_ref().and_then(|job| job.shown()).is_some()
            || self.question.is_some()
            || self.import.is_some()
            || (self.restore.is_none() && self.actions.is_some())
    }
    /// The dialog's look while one shows.
    pub(in crate::ui) fn dialog_look(&self) -> Option<Look> {
        if self.job.as_ref().and_then(|job| job.shown()).is_some() {
            return Some(Look::SavesProgress);
        }
        self.dialog_shown().then_some(Look::Saves)
    }
    /// Writes the sheet and the dialog over it. Under a dialog the sheet keeps
    /// its focused row lit and shows no notes and no hint.
    pub(in crate::ui) fn render(
        &self,
        view: &mut View,
        prompts: &Prompts,
        playing: Playing,
        pictures: &mut Pictures,
    ) -> Result {
        let Some(listing) = &self.listing else {
            return Ok(());
        };
        let rows = listing.rows.iter().filter_map(|row| row.picture.as_ref());
        let users = listing
            .users
            .iter()
            .filter_map(|user| user.picture.as_ref());
        pictures.show(view, rows.chain(users))?;
        let covered = self.dialog_shown();
        view.slot(Slot::SavesHeading, |out| self.write_heading(out, listing))?;
        let focus = self.sheet_focus(listing);
        view.slot(Slot::SavesBody, |out| match &self.restore {
            Some(_) => self.write_backups(out, playing),
            None => self.write_page(out, listing, pictures, playing),
        })?;
        view.slot(Slot::SavesNotes, |out| {
            if !covered {
                write_notes(out, None, &self.error, self.sheet_reason(playing));
            }
        })?;
        view.slot(Slot::SavesHint, |out| {
            if !covered {
                prompts.write(out)
            }
        })?;
        view.focus(Group::SavesRows, Some(focus))?;
        self.render_dialog(view, listing, pictures, playing)?;
        pictures.release_hidden(view)
    }
    fn write_heading(&self, out: &mut String, listing: &SavesListing) {
        let Some(row) = self.restore.as_ref().and(self.actions_row()) else {
            out.push_str("<h1>Saves</h1><p class=\"subtitle\">");
            push_escaped(out, &listing.title);
            out.push_str("</p>");
            return;
        };
        out.push_str("<h1>Restore</h1><p class=\"subtitle\">");
        push_escaped(out, owner(row));
        out.push_str(" · ");
        push_escaped(out, &row.game);
        out.push_str("</p>");
    }
    fn write_page(
        &self,
        out: &mut String,
        listing: &SavesListing,
        pictures: &Pictures,
        playing: Playing,
    ) {
        if listing.rows.is_empty() {
            // A user's page has no other row, so its empty line holds the focus.
            out.push_str(match listing.page {
                SavesPage::Game(_) => "<p class=\"saves-empty\">No saves yet.</p>",
                SavesPage::User(_) => "<div class=\"control saves-empty\">No saves yet.</div>",
            });
        }
        out.push_str("<div class=\"saves-list\">");
        for row in &listing.rows {
            write_save_row(out, row, listing.page, pictures);
        }
        if let SavesPage::Game(_) = listing.page {
            out.push_str("<div class=\"control saves-import scroll-row");
            if self.import_row(playing).is_err() {
                out.push_str(" row-disabled");
            }
            out.push_str("\"><span class=\"content-name\">Import</span></div>");
        }
        out.push_str("</div>");
    }
    fn write_backups(&self, out: &mut String, playing: Playing) {
        let Some(restore) = &self.restore else {
            return;
        };
        out.push_str("<div class=\"saves-backups\">");
        if restore.backups.is_empty() {
            out.push_str("<div class=\"control saves-empty\">No backups.</div>");
        }
        let dimmed = self.backup_rows(playing).is_err();
        for backup in &restore.backups {
            out.push_str("<div class=\"control saves-backup scroll-row");
            if backup.automatic {
                out.push_str(" automatic");
            }
            if dimmed {
                out.push_str(" row-disabled");
            }
            out.push_str("\"><span class=\"content-name\">");
            write_date(out, backup.created);
            if backup.automatic {
                out.push_str("<span class=\"saves-tag\">Automatic</span>");
            }
            out.push_str("</span><span class=\"value saves-size\">");
            write_size(out, backup.size);
            out.push_str("</span></div>");
        }
        out.push_str("</div>");
    }
    /// The reason of the sheet's focused row, when it is dimmed.
    fn sheet_reason(&self, playing: Playing) -> Availability {
        match &self.restore {
            Some(restore) if !restore.backups.is_empty() => self.backup_rows(playing),
            Some(_) => Ok(()),
            None if self.focus == Some(PageRow::Import) => self.import_row(playing),
            None => Ok(()),
        }
    }
    /// The focused row of the sheet; an empty list's line holds the focus.
    fn sheet_focus(&self, listing: &SavesListing) -> usize {
        let at = match &self.restore {
            Some(restore) => restore
                .focus
                .as_ref()
                .and_then(|name| restore.backups.iter().position(|b| b.name == *name)),
            None => self
                .focus
                .and_then(|focus| page_rows(listing).iter().position(|row| *row == focus)),
        };
        at.unwrap_or(0)
    }
    fn actions_row(&self) -> Option<&SaveRow> {
        let save = self.actions.as_ref()?.save;
        self.listing
            .as_ref()?
            .rows
            .iter()
            .find(|row| row.record.key == save)
    }

    fn render_dialog(
        &self,
        view: &mut View,
        listing: &SavesListing,
        pictures: &Pictures,
        playing: Playing,
    ) -> Result {
        if let Some((title, done)) = self.job.as_ref().and_then(|job| job.shown()) {
            let heading = Heading {
                title,
                detail: self.job_game(listing).unwrap_or_default(),
                error: "",
            };
            return dialog::render_progress(view, &heading, done);
        }
        if let Some((question, choices)) = &self.question {
            let (title, answer) = self.question_text(question);
            let heading = Heading {
                title: &title,
                detail: "",
                error: &self.error,
            };
            return dialog::render_confirmation(view, &heading, [answer, "Cancel"], *choices);
        }
        if let Some(import) = &self.import {
            return self.render_import(view, listing, import, pictures);
        }
        if self.restore.is_none()
            && let Some(row) = self.actions_row()
        {
            return self.render_actions(view, row, playing);
        }
        Ok(())
    }
    /// The game a job works on: the actions' save's, else the game page's.
    fn job_game<'a>(&'a self, listing: &'a SavesListing) -> Option<&'a str> {
        match (self.actions_row(), listing.page) {
            (Some(row), _) => Some(&row.game),
            (None, SavesPage::Game(_)) => Some(&listing.title),
            (None, SavesPage::User(_)) => None,
        }
    }
    fn question_text(&self, question: &Question) -> (String, &'static str) {
        let created = |name: &str| {
            let restore = self.restore.as_ref()?;
            let backup = restore.backups.iter().find(|b| b.name == name)?;
            let mut date = String::new();
            write_date(&mut date, backup.created);
            Some(date)
        };
        match question {
            Question::DeleteSave => {
                let row = self.actions_row();
                let whose = match row.and_then(|row| row.owner.as_deref()) {
                    Some(owner) => format!("{owner}’s save"),
                    None => "the device save".into(),
                };
                let game = row.map_or("", |row| &row.game);
                (format!("Delete {whose} for “{game}”?"), "Delete")
            }
            Question::Restore(name) => (
                format!(
                    "Restore the backup from {}?",
                    created(name).unwrap_or_default()
                ),
                "Restore",
            ),
            Question::DeleteBackup(name) => (
                format!(
                    "Delete the backup from {}?",
                    created(name).unwrap_or_default()
                ),
                "Delete",
            ),
        }
    }
    fn render_actions(&self, view: &mut View, row: &SaveRow, playing: Playing) -> Result {
        let record = &row.record;
        let focus = self.actions.as_ref().map(|actions| actions.focus);
        view.slot(Slot::DialogHeading, |out| {
            let heading = Heading {
                title: owner(row),
                detail: &row.game,
                error: "",
            };
            dialog::write_heading(out, &heading, Kind::Confirmation);
        })?;
        view.slot(Slot::DialogBody, |out| {
            out.push_str("<div class=\"saves-dialog-rows\">");
            for &action in SaveAction::ALL.iter().filter(|action| action.shown(record)) {
                out.push_str("<div class=\"control saves-action");
                if action.availability(record, playing).is_err() {
                    out.push_str(" row-disabled");
                }
                out.push_str("\"><span class=\"content-name\">");
                out.push_str(match action {
                    SaveAction::BackUp => "Back up",
                    SaveAction::Restore => "Restore",
                    SaveAction::Export => "Export",
                    SaveAction::Import => "Import",
                    SaveAction::Delete => "Delete save",
                });
                out.push_str("</span>");
                match action {
                    SaveAction::BackUp => {
                        out.push_str("<span class=\"value\">");
                        match record.last_backup {
                            Some(time) => {
                                out.push_str("Last ");
                                write_date(out, time);
                            }
                            None => out.push_str("No backups"),
                        }
                        out.push_str("</span>");
                    }
                    SaveAction::Restore if record.backups > 0 => {
                        out.push_str("<span class=\"value\">");
                        write_backup_count(out, record.backups);
                        out.push_str("</span>");
                    }
                    _ => {}
                }
                out.push_str("</div>");
            }
            out.push_str("</div>");
            let reason = focus.map_or(Ok(()), |focus| focus.availability(record, playing));
            write_notes(out, Some("saves-dialog-notes"), &self.error, reason);
            dialog::write_hint(out, &self.prompts());
        })?;
        let index = SaveAction::ALL
            .iter()
            .filter(|action| action.shown(record))
            .position(|action| Some(*action) == focus);
        view.focus(Group::DialogControls, Some(index.unwrap_or(0)))
    }
    fn render_import(
        &self,
        view: &mut View,
        listing: &SavesListing,
        import: &Import,
        pictures: &Pictures,
    ) -> Result {
        let game = game_name(listing, import.target.title);
        let focus = match &import.focus {
            ImportFocus::Device(choices) => {
                let heading = Heading {
                    title: &format!("Import into the device save for “{game}”?"),
                    detail: "",
                    error: &self.error,
                };
                return dialog::render_confirmation(view, &heading, ["Import", "Cancel"], *choices);
            }
            ImportFocus::User(focus) => focus,
        };
        view.slot(Slot::DialogHeading, |out| {
            let heading = Heading {
                title: "Import into which user?",
                detail: &file_name(&import.source),
                error: "",
            };
            dialog::write_heading(out, &heading, Kind::Confirmation);
        })?;
        view.slot(Slot::DialogBody, |out| {
            out.push_str("<div class=\"saves-dialog-rows saves-import-users\">");
            for user in &listing.users {
                out.push_str("<div class=\"control saves-user scroll-row\">");
                write_picture(out, pictures, user.picture.as_ref(), &user.name, "saves-user-pic");
                out.push_str("<span class=\"content-name\">");
                push_escaped(out, &user.name);
                out.push_str("</span></div>");
            }
            out.push_str(
                "<div class=\"control saves-cancel scroll-row\"><span class=\"content-name\">Cancel</span></div></div>",
            );
            write_notes(out, Some("saves-dialog-notes"), &self.error, Ok(()));
            dialog::write_hint(out, &self.prompts());
        })?;
        let index = focus
            .and_then(|focus| listing.users.iter().position(|user| user.id == focus))
            .unwrap_or(listing.users.len());
        view.focus(Group::DialogControls, Some(index))
    }
}

fn write_save_row(out: &mut String, row: &SaveRow, page: SavesPage, pictures: &Pictures) {
    let record = &row.record;
    out.push_str("<div class=\"control saves-row scroll-row");
    if record.key.user.is_none() {
        out.push_str(" saves-device");
    }
    if !record.has_save {
        out.push_str(" saves-no-save");
    }
    out.push_str("\">");
    let name = match page {
        SavesPage::User(_) => &row.game,
        SavesPage::Game(_) => owner(row),
    };
    if matches!(page, SavesPage::Game(_)) && record.key.user.is_none() {
        out.push_str(
            "<span class=\"saves-pic saves-device-pic\"><span class=\"saves-device-body\"><span \
             class=\"saves-device-screen\"></span><span class=\"saves-device-button left\"></span><span \
             class=\"saves-device-button right\"></span></span></span>",
        );
    } else {
        write_picture(out, pictures, row.picture.as_ref(), name, "saves-pic");
    }
    out.push_str("<span class=\"saves-text\"><span class=\"content-name\">");
    push_escaped(out, name);
    out.push_str("</span><span class=\"saves-sub\">");
    if !record.has_save {
        out.push_str("No save · ");
        write_backup_count(out, record.backups);
    } else if let Some(changed) = record.changed {
        write_date(out, changed);
    }
    out.push_str("</span></span>");
    if record.has_save {
        out.push_str("<span class=\"value saves-size\">");
        write_size(out, record.size);
        out.push_str("</span>");
    }
    out.push_str("</div>");
}

/// The picture's texture, or the name's first letter when it has none.
fn write_picture(
    out: &mut String,
    pictures: &Pictures,
    picture: Option<&Arc<[u8]>>,
    name: &str,
    class: &str,
) {
    match picture.and_then(|picture| pictures.texture(picture)) {
        Some(texture) => {
            write!(out, "<img class=\"{class}\" src=\"").expect("String formatting");
            push_escaped(out, texture);
            out.push_str("\" />");
        }
        None => {
            write!(out, "<span class=\"{class} saves-letter\">").expect("String formatting");
            push_escaped(out, name.graphemes(true).next().unwrap_or_default());
            out.push_str("</span>");
        }
    }
}

/// The error and the focused dimmed row's reason, under the rows; in a
/// container of `class` when there are any.
fn write_notes(out: &mut String, class: Option<&str>, error: &str, reason: Availability) {
    let reason = reason.err().flatten().map(|reason| match reason {
        Reason::StopTheGameFirst => SaveError::StopTheGameFirst.to_string(),
        Reason::NoBackups => "No backups.".into(),
    });
    if error.is_empty() && reason.is_none() {
        return;
    }
    if let Some(class) = class {
        write!(out, "<div class=\"{class}\">").expect("String formatting");
    }
    if !error.is_empty() {
        out.push_str("<p class=\"operation-error saves-error\">");
        push_escaped(out, error);
        out.push_str("</p>");
    }
    if let Some(reason) = reason {
        out.push_str("<p class=\"saves-help\">");
        push_escaped(out, &reason);
        out.push_str("</p>");
    }
    if class.is_some() {
        out.push_str("</div>");
    }
}

/// The owner's name on a game's page, "Device" for the device save.
fn owner(row: &SaveRow) -> &str {
    row.owner.as_deref().unwrap_or("Device")
}

fn game_name(listing: &SavesListing, title: u64) -> String {
    match listing
        .rows
        .iter()
        .find(|row| row.record.key.title == title)
    {
        Some(row) => row.game.clone(),
        None if listing.page == SavesPage::Game(title) => listing.title.clone(),
        None => format!("{title:016x}"),
    }
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .unwrap_or(path.as_os_str())
        .to_string_lossy()
        .into_owned()
}

/// Local time as "8 Oct 2026, 21:14", kept on one line.
fn write_date(out: &mut String, time: SystemTime) {
    let local = chrono::DateTime::<chrono::Local>::from(time);
    let date = local.format("%-d %b %Y, %H:%M").to_string();
    out.push_str(&date.replace(' ', "\u{a0}"));
}

fn write_backup_count(out: &mut String, count: usize) {
    let noun = if count == 1 { "backup" } else { "backups" };
    write!(out, "{count} {noun}").expect("String formatting");
}
