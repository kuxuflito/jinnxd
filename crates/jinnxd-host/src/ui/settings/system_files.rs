//! Keys and firmware status, installation confirmation and progress. Services
//! perform the work; this model keeps focus and sends commands.
use crate::{
    frontend::services::{SetupDialog, SystemFilesCommand, SystemFilesResult, SystemFilesView},
    ui::{
        dialog::{Choices, Outcome},
        focus::{Ends, step},
        input::Action,
        markup::{push_escaped, push_preview},
        prompts::Prompts,
        setup,
        view::{Group, Look, Slot, View},
    },
};

const INSTALL_KEYS: usize = 0;
const INSTALL_FIRMWARE: usize = 1;
const ROWS: usize = 2;
/// Maximum graphemes in the status line under the rows.
const RESULT_LENGTH: usize = 150;

pub(super) struct SystemFilesPage {
    /// `None` until the services first answer.
    view: Option<SystemFilesView>,
    focus: usize,
    /// The firmware confirmation's answers, Install and Cancel.
    confirm: Choices,
    /// A command was sent and the services have not answered since: A and B
    /// wait, and so do Left and Right on the rows; Up and Down still move.
    awaiting: bool,
}
impl SystemFilesPage {
    /// Opens on Install keys and asks the services for the page.
    pub(super) fn open(send: impl FnOnce(SystemFilesCommand) -> bool) -> Self {
        Self {
            view: None,
            focus: INSTALL_KEYS,
            confirm: Choices::new(2),
            awaiting: send(SystemFilesCommand::Open),
        }
    }
    fn dialog(&self) -> Option<&SetupDialog> {
        self.view.as_ref()?.dialog.as_ref()
    }
    /// Takes the services' new view. A confirmation that appears focuses
    /// Cancel; when a dialog closes, focus returns to the row it came from.
    pub(super) fn show(&mut self, view: SystemFilesView) {
        let before = self.view.replace(view).and_then(|view| view.dialog);
        let confirming =
            |dialog: Option<&SetupDialog>| matches!(dialog, Some(SetupDialog::Confirm { .. }));
        if confirming(self.dialog()) && !confirming(before.as_ref()) {
            self.confirm = Choices::new(2);
        } else if self.dialog().is_none() && before.is_some() {
            self.focus = match before {
                Some(SetupDialog::InstallingKeys) => INSTALL_KEYS,
                _ => INSTALL_FIRMWARE,
            };
        }
        self.awaiting = false;
    }
    pub(super) fn prompts(&self) -> Prompts {
        match self.dialog() {
            Some(SetupDialog::Confirm { .. }) => Choices::prompts(),
            // Progress takes no input; it ends when the work does.
            Some(_) => Prompts::default(),
            None => Prompts {
                moves: true,
                accept: Some("Select"),
                back: Some("Back"),
                ..Default::default()
            },
        }
    }
    /// Moves focus or gives the command for `action` to `send`. True when
    /// Back or Left leaves the page.
    pub(super) fn act(
        &mut self,
        action: Action,
        send: impl FnOnce(SystemFilesCommand) -> bool,
    ) -> bool {
        let confirming = matches!(self.dialog(), Some(SetupDialog::Confirm { .. }));
        let answers = matches!(action, Action::Accept | Action::Back)
            || (!confirming && matches!(action, Action::Left | Action::Right));
        if self.awaiting && answers {
            return false;
        }
        let command = match self.dialog() {
            Some(SetupDialog::Confirm { .. }) => match self.confirm.act(action) {
                Some(Outcome::Choose(0)) => SystemFilesCommand::Install,
                Some(_) => SystemFilesCommand::Cancel,
                None => return false,
            },
            Some(_) => return false,
            None => match action {
                Action::Back | Action::Left => return true,
                Action::Up | Action::Down => {
                    let delta = if action == Action::Up { -1 } else { 1 };
                    self.focus = step(self.focus, ROWS, delta, Ends::Wrap);
                    return false;
                }
                Action::Accept | Action::Right if self.focus == INSTALL_KEYS => {
                    SystemFilesCommand::InstallKeys
                }
                Action::Accept | Action::Right => SystemFilesCommand::InstallFirmware,
                _ => return false,
            },
        };
        self.awaiting = send(command);
        false
    }
    /// The confirmation's or the progress's look, while one shows.
    pub(super) fn dialog_look(&self) -> Option<Look> {
        self.dialog().map(setup::dialog_look)
    }
    /// The keys and firmware page with its dialog over it.
    /// Under a dialog the rows are scenery, the one that led there lit.
    pub(super) fn render(&self, view: &mut View) -> jinnxd_vulkan::Result<()> {
        let covered = self.dialog().is_some();
        view.slot(Slot::SetupSheet, |out| self.write_page(out))?;
        view.focus(Group::SetupControls, (!covered).then_some(self.focus))?;
        match self.dialog() {
            Some(dialog) => setup::render_dialog(view, dialog, self.confirm),
            None => Ok(()),
        }
    }
    fn write_page(&self, out: &mut String) {
        let covered = self.dialog().is_some();
        out.push_str(if covered {
            "<div class=\"sheet settings system-files covered\">"
        } else {
            "<div class=\"sheet settings system-files\">"
        });
        out.push_str(
            "<h1>Keys and firmware</h1><p class=\"eyebrow\">Switch</p><p class=\"subtitle\">Encrypted Switch games need keys. Plaintext NUP games don't.</p><div class=\"system-files-rows\">",
        );
        let lit = match self.dialog() {
            Some(SetupDialog::InstallingKeys) => INSTALL_KEYS,
            _ => INSTALL_FIRMWARE,
        };
        let status = self.view.as_ref().map(|view| &view.status);
        let keys = status.map_or("", |status| keys_value(status.keys));
        let firmware = status.map_or_else(String::new, |status| {
            firmware_value(status.firmware.as_deref())
        });
        for (row, kind, label, value) in [
            (INSTALL_KEYS, "system-files-keys", "Install keys", keys),
            (
                INSTALL_FIRMWARE,
                "system-files-firmware",
                "Install firmware",
                firmware.as_str(),
            ),
        ] {
            out.push_str(if covered {
                "<div class=\"scenery setting-row "
            } else {
                "<div class=\"control setting-row "
            });
            out.push_str(kind);
            if covered && row == lit {
                out.push_str(" selected");
            }
            out.push_str("\"><span class=\"setting-label\">");
            out.push_str(label);
            out.push_str("</span><span class=\"setting-value\">");
            push_escaped(out, value);
            out.push_str("</span></div>");
        }
        out.push_str("</div>");
        let result = self
            .view
            .as_ref()
            .and_then(|view| view.result.as_ref())
            .filter(|_| !covered);
        self.write_result(out, result);
        if !covered {
            out.push_str("<p class=\"modal-hint\">");
            self.prompts().write(out);
            out.push_str("</p>");
        }
        out.push_str("</div>");
    }
    /// The line under the rows, and under a failure the file or folder it
    /// is about.
    fn write_result(&self, out: &mut String, result: Option<&SystemFilesResult>) {
        let (text, path) = match result {
            None => {
                out.push_str("<p class=\"system-files-result\"></p>");
                return;
            }
            Some(SystemFilesResult::KeysInstalled) => ("Keys installed.", None),
            Some(SystemFilesResult::FirmwareInstalled) => ("Firmware installed.", None),
            Some(SystemFilesResult::Failed(failure, path)) => {
                (setup::failure_text(*failure), Some(path.as_ref()))
            }
        };
        out.push_str(if path.is_some() {
            "<p class=\"system-files-result failed\">"
        } else {
            "<p class=\"system-files-result\">"
        });
        push_preview(out, text, RESULT_LENGTH);
        out.push_str("</p>");
        if let Some(Some(path)) = path {
            out.push_str("<p class=\"system-files-path\">");
            push_escaped(out, &path.to_string_lossy());
            out.push_str("</p>");
        }
    }
}

fn keys_value(installed: bool) -> &'static str {
    if installed {
        "Installed"
    } else {
        "Not installed"
    }
}
/// The firmware row's value, and the Settings row's: "Firmware <version>",
/// or optional when not installed.
pub(super) fn firmware_value(version: Option<&str>) -> String {
    match version {
        Some(version) => format!("Firmware {version}"),
        None => "Not installed (optional)".into(),
    }
}
