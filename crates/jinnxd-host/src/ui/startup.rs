//! The startup screens: the data-folder message, which holds the start while
//! the data folder cannot be written, and the notice of how the settings
//! were loaded, whose dialog other notices share.
use super::{
    dialog,
    focus::{Ends, step},
    input::Action,
    markup::push_escaped,
    prompts::Prompts,
    view::{Group, Look, Slot, View},
};
use crate::frontend::services::{DataFolderAnswer, DataFolderMessage, SettingsNotice};
use std::time::SystemTime;

/// The message's rows, in order; focus starts on Retry.
const DATA_FOLDER_ROWS: [DataFolderAnswer; 2] = [DataFolderAnswer::Retry, DataFolderAnswer::Quit];

/// A full sheet that takes all input until the services close it: Retry and
/// Quit go to the services, and B does nothing.
pub(super) struct DataFolder {
    message: DataFolderMessage,
    focus: usize,
    /// An answer was sent and the services have not shown or closed the
    /// message since. Further input waits.
    awaiting: bool,
}
impl DataFolder {
    pub(super) fn new(message: DataFolderMessage) -> Self {
        Self {
            message,
            focus: 0,
            awaiting: false,
        }
    }
    pub(super) fn prompts() -> Prompts {
        Prompts {
            moves: true,
            accept: Some("Select"),
            ..Default::default()
        }
    }
    /// Up and Left focus Retry, Down and Right focus Quit; A gives the
    /// focused answer to `send`, once.
    pub(super) fn act(&mut self, action: Action, send: impl FnOnce(DataFolderAnswer) -> bool) {
        if self.awaiting {
            return;
        }
        let delta = match action {
            Action::Up | Action::Left => -1,
            Action::Down | Action::Right => 1,
            Action::Accept => {
                let answer = DATA_FOLDER_ROWS[self.focus];
                self.awaiting = send(answer);
                // A new Retry drops the last one's reason.
                self.message.retry_failed &= !(self.awaiting && answer == DataFolderAnswer::Retry);
                return;
            }
            _ => return,
        };
        self.focus = step(self.focus, DATA_FOLDER_ROWS.len(), delta, Ends::Clamp);
    }
    pub(super) fn render(&self, view: &mut View) -> jinnxd_vulkan::Result<()> {
        view.slot(Slot::SetupSheet, |out| {
            out.push_str(
                "<div class=\"sheet data-folder\"><h1 class=\"data-folder-title\">Couldn't write to the \
                 data folder</h1><p class=\"data-folder-path\">",
            );
            push_escaped(out, &self.message.folder.to_string_lossy());
            out.push_str("</p>");
            if self.message.retry_failed {
                out.push_str(
                    "<p class=\"data-folder-reason\">The folder still can't be written.</p>",
                );
            }
            out.push_str(
                "<div class=\"data-folder-rows\"><div class=\"control data-folder-retry\">Retry</div>\
                 <div class=\"control data-folder-quit\">Quit</div></div><p class=\"modal-hint\">",
            );
            Self::prompts().write(out);
            out.push_str("</p></div>");
        })?;
        view.focus(Group::SetupControls, Some(self.focus))
    }
}

/// The settings notice: one OK button; A or B closes it and sends nothing.
pub(super) fn notice_prompts() -> Prompts {
    Prompts {
        moves: true,
        accept: Some("Select"),
        back: Some("Close"),
        ..Default::default()
    }
}

/// The settings notice's look.
pub(super) fn notice_look(notice: SettingsNotice) -> Look {
    match notice {
        SettingsNotice::Restored(_) => Look::SettingsRestored,
        SettingsNotice::Defaults => Look::SettingsDefaults,
        SettingsNotice::Unreadable => Look::SettingsUnreadable,
        SettingsNotice::Newer => Look::SettingsNewer,
    }
}

/// The settings notice.
pub(super) fn render_notice(view: &mut View, notice: SettingsNotice) -> jinnxd_vulkan::Result<()> {
    let line = match notice {
        SettingsNotice::Restored(_) => "",
        SettingsNotice::Defaults => "Default settings are in use.",
        SettingsNotice::Unreadable => "Default settings are in use. Changes won't be saved.",
        SettingsNotice::Newer => "They were kept. Changes won't be saved.",
    };
    render_dialog(
        view,
        |out| match notice {
            SettingsNotice::Restored(saved) => {
                out.push_str("Your settings were restored from ");
                push_escaped(out, &date(saved));
                out.push('.');
            }
            SettingsNotice::Defaults | SettingsNotice::Unreadable => {
                out.push_str("Your settings couldn't be read.");
            }
            // Nonbreaking spaces keep "a newer version" on one line.
            SettingsNotice::Newer => {
                out.push_str("Your settings are from a\u{a0}newer\u{a0}version.")
            }
        },
        line,
    )
}

/// A notice: a compact dialog over the dimmed screen, with a wrapping title,
/// an optional detail line and OK. `title` writes the title's markup.
pub(super) fn render_dialog(
    view: &mut View,
    title: impl FnOnce(&mut String),
    line: &str,
) -> jinnxd_vulkan::Result<()> {
    view.slot(Slot::DialogHeading, |out| {
        out.push_str("<h1 class=\"notice-title\">");
        title(out);
        out.push_str("</h1>");
        if !line.is_empty() {
            out.push_str("<p class=\"notice-line\">");
            push_escaped(out, line);
            out.push_str("</p>");
        }
    })?;
    view.slot(Slot::DialogBody, |out| {
        out.push_str(
            "<div class=\"mods-confirm-actions\"><div class=\"control confirm-ok\">OK</div></div>",
        );
        dialog::write_hint(out, &notice_prompts());
    })?;
    view.focus(Group::DialogControls, Some(0))
}

/// The frontend's one date format, local time with the year: "10 Oct 2026,
/// 21:40", with no-break spaces so it never splits.
pub(super) fn date(time: SystemTime) -> String {
    chrono::DateTime::<chrono::Local>::from(time)
        .format("%-d %b %Y, %H:%M")
        .to_string()
        .replace(' ', "\u{a0}")
}
