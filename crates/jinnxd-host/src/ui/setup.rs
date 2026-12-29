//! The setup page the services show: a step's rows, the line under them,
//! and the firmware confirmation or the progress of an install over it. The
//! services own the flow; this model keeps focus and sends the commands.
//! Also the library's key-install banner and prompts that offer a fix for a
//! game failure.
use super::{
    Entry,
    dialog::{self, Choices, Done, Heading, Outcome},
    focus::{Ends, step},
    frontend::UserPicture,
    input::Action,
    markup::{push_escaped, push_preview},
    prompts::Prompts,
    view::{Group, Look, Slot, View},
};
use crate::{
    frontend::services::{
        Command, SetupCommand, SetupDialog, SetupLine, SetupStep, SetupView, SystemFilesFailure,
    },
    guest::failure::HOST_DRIVER_FAILURE_PREFIX,
};

/// A row of a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Row {
    InstallKeys,
    InstallFirmware,
    AddFolder,
    Name,
    Avatar,
    Skip,
    Done,
}
impl Row {
    fn label(self) -> &'static str {
        match self {
            Self::InstallKeys => "Install keys",
            Self::InstallFirmware => "Install firmware",
            Self::AddFolder => "Add folder",
            Self::Name => "Name",
            Self::Avatar => "Avatar",
            Self::Skip => "Skip",
            Self::Done => "Done",
        }
    }
    fn class(self) -> &'static str {
        match self {
            Self::InstallKeys => "setup-installkeys",
            Self::InstallFirmware => "setup-installfirmware",
            Self::AddFolder => "setup-addfolder",
            Self::Name => "setup-name",
            Self::Avatar => "setup-avatar",
            Self::Skip => "setup-skip",
            Self::Done => "setup-done",
        }
    }
    /// The services' command, or the user row the Users screens open.
    fn command(self) -> Result<SetupCommand, UserRow> {
        Ok(match self {
            Self::InstallKeys => SetupCommand::InstallKeys,
            Self::InstallFirmware => SetupCommand::InstallFirmware,
            Self::AddFolder => SetupCommand::AddFolder,
            Self::Name => return Err(UserRow::Name),
            Self::Avatar => return Err(UserRow::Avatar),
            Self::Skip | Self::Done => SetupCommand::Next,
        })
    }
}

/// Name and avatar's rows: the name keyboard and the avatar picker of the
/// user games start with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum UserRow {
    Name,
    Avatar,
}

/// The step's rows, the action first. Without keys, Firmware dims Install
/// firmware (it still takes focus and answers why) and offers Install keys.
/// Name and avatar save as they change, so the step ends with Done.
fn rows(step: SetupStep, keys: bool) -> &'static [Row] {
    match step {
        SetupStep::Keys => &[Row::InstallKeys, Row::Skip],
        SetupStep::Firmware if keys => &[Row::InstallFirmware, Row::Skip],
        SetupStep::Firmware => &[Row::InstallFirmware, Row::InstallKeys, Row::Skip],
        SetupStep::GamesFolder => &[Row::AddFolder, Row::Skip],
        SetupStep::NameAndAvatar => &[Row::Name, Row::Avatar, Row::Done],
    }
}
/// The row a step starts on: the action, or Install keys on Firmware without keys.
fn initial_focus(step: SetupStep, keys: bool) -> usize {
    usize::from(step == SetupStep::Firmware && !keys)
}
fn title(step: SetupStep) -> &'static str {
    match step {
        SetupStep::Keys => "Keys",
        SetupStep::Firmware => "Firmware",
        SetupStep::GamesFolder => "Games folder",
        SetupStep::NameAndAvatar => "Name and avatar",
    }
}
fn purpose(step: SetupStep) -> &'static str {
    match step {
        SetupStep::Keys => {
            "Encrypted Switch games need keys from your Switch. Plaintext NUP games don't."
        }
        SetupStep::Firmware => "Firmware from your Switch is optional.",
        SetupStep::GamesFolder => "Choose the folder with your games.",
        SetupStep::NameAndAvatar => "Games show this name and avatar.",
    }
}
fn step_class(step: SetupStep) -> &'static str {
    match step {
        SetupStep::Keys => "setup-keys",
        SetupStep::Firmware => "setup-firmware",
        SetupStep::GamesFolder => "setup-gamesfolder",
        SetupStep::NameAndAvatar => "setup-nameandavatar",
    }
}
const STEPS: [SetupStep; 4] = [
    SetupStep::Keys,
    SetupStep::Firmware,
    SetupStep::GamesFolder,
    SetupStep::NameAndAvatar,
];

/// The line for an install that did not happen.
pub(super) fn failure_text(failure: SystemFilesFailure) -> &'static str {
    match failure {
        SystemFilesFailure::NoProdKeys => "This folder has no prod.keys.",
        SystemFilesFailure::CouldNotReadKeys => "Couldn't read these keys.",
        SystemFilesFailure::KeysNeeded => "Keys are needed to read firmware.",
        SystemFilesFailure::CouldNotReadFirmware => "Couldn't read this firmware.",
        SystemFilesFailure::NotEnoughSpace => "Not enough space.",
        SystemFilesFailure::CouldNotInstallKeys => "Couldn't install keys.",
        SystemFilesFailure::CouldNotInstallFirmware => "Couldn't install firmware.",
        SystemFilesFailure::GameRunning => "Stop the game first.",
    }
}

pub(super) struct SetupModel {
    view: SetupView,
    /// The focused row.
    focus: usize,
    /// The firmware confirmation's answers, Install and Cancel.
    confirm: Choices,
    /// A command was sent and the services have not answered with a view
    /// since. A and B wait; moves still work.
    awaiting: bool,
}
impl SetupModel {
    pub(super) fn new(view: SetupView) -> Self {
        Self {
            focus: initial_focus(view.step, view.keys_installed),
            confirm: Choices::new(2),
            view,
            awaiting: false,
        }
    }
    /// Takes the services' new view. A new step, changed rows or a closing
    /// dialog focus the step's action; a confirmation that appears focuses
    /// Cancel.
    pub(super) fn show(&mut self, view: SetupView) {
        let before = std::mem::replace(&mut self.view, view);
        let now = &self.view;
        let confirming =
            |view: &SetupView| matches!(view.dialog, Some(SetupDialog::Confirm { .. }));
        if confirming(now) && !confirming(&before) {
            self.confirm = Choices::new(2);
        } else if now.dialog.is_none()
            && (before.dialog.is_some()
                || before.step != now.step
                || rows(before.step, before.keys_installed).len()
                    != rows(now.step, now.keys_installed).len())
        {
            self.focus = initial_focus(now.step, now.keys_installed);
        }
        self.awaiting = false;
    }
    fn first_step(&self) -> bool {
        self.view.first_run && self.view.step == SetupStep::Keys
    }
    pub(super) fn prompts(&self) -> Prompts {
        match &self.view.dialog {
            Some(SetupDialog::Confirm { .. }) => Choices::prompts(),
            // Progress takes no input; it ends when the work does.
            Some(_) => Prompts::default(),
            None => Prompts {
                moves: true,
                accept: Some("Select"),
                // The first step of the first run has nowhere to go back to.
                back: (!self.first_step()).then_some("Back"),
                ..Default::default()
            },
        }
    }
    /// Moves focus, or gives the command A or B stands for to `send`, once
    /// per view. Name and Avatar give their row instead.
    pub(super) fn act(
        &mut self,
        action: Action,
        send: impl FnOnce(SetupCommand) -> bool,
    ) -> Option<UserRow> {
        let command = match &self.view.dialog {
            Some(SetupDialog::Confirm { .. }) => match self.confirm.act(action) {
                Some(Outcome::Choose(0)) => SetupCommand::Install,
                Some(_) => SetupCommand::Cancel,
                None => return None,
            },
            Some(_) => return None,
            None => {
                let rows = rows(self.view.step, self.view.keys_installed);
                match action {
                    Action::Up | Action::Down => {
                        let delta = if action == Action::Up { -1 } else { 1 };
                        self.focus = step(self.focus, rows.len(), delta, Ends::Wrap);
                        return None;
                    }
                    Action::Back if !self.first_step() => SetupCommand::Back,
                    Action::Accept => match rows[self.focus.min(rows.len() - 1)].command() {
                        Ok(command) => command,
                        Err(row) => return Some(row),
                    },
                    _ => return None,
                }
            }
        };
        if !self.awaiting {
            self.awaiting = send(command);
        }
        None
    }
    /// The firmware confirmation's or the progress's look, while one shows.
    pub(super) fn dialog_look(&self) -> Option<Look> {
        self.view.dialog.as_ref().map(dialog_look)
    }
    /// The setup page: step dots on the title line on
    /// the first run, the step's purpose, the rows, the line under them and
    /// the hint. Name and avatar puts the user's picture at the left of its
    /// rows. Under a dialog the page is scenery, its action still lit.
    /// `error` says why the user's name or avatar was not changed.
    pub(super) fn render(
        &self,
        view: &mut View,
        user: Option<&UserPicture>,
        error: Option<&str>,
    ) -> jinnxd_vulkan::Result<()> {
        let covered = self.view.dialog.is_some();
        view.slot(Slot::SetupSheet, |out| self.write_page(out, user, error))?;
        view.focus(Group::SetupControls, (!covered).then_some(self.focus))?;
        self.render_dialog(view)
    }
    fn write_page(&self, out: &mut String, user: Option<&UserPicture>, error: Option<&str>) {
        let setup = &self.view;
        let covered = setup.dialog.is_some();
        out.push_str("<div class=\"sheet tools setup ");
        out.push_str(step_class(setup.step));
        out.push_str(if setup.first_run {
            " first-run"
        } else {
            " single"
        });
        if covered {
            out.push_str(" covered");
        }
        out.push_str("\"><div class=\"setup-heading\"><h1>");
        out.push_str(title(setup.step));
        out.push_str("</h1><div class=\"setup-dots\">");
        if setup.first_run {
            let current = STEPS
                .iter()
                .position(|&step| step == setup.step)
                .unwrap_or(0);
            for index in 0..STEPS.len() {
                out.push_str("<span class=\"setup-dot ");
                out.push_str(match index.cmp(&current) {
                    std::cmp::Ordering::Less => "done",
                    std::cmp::Ordering::Equal => "current",
                    std::cmp::Ordering::Greater => "todo",
                });
                out.push_str("\"></span>");
            }
        }
        out.push_str("</div></div><p class=\"setup-line\">");
        out.push_str(purpose(setup.step));
        out.push_str("</p><div class=\"setup-body\">");
        if setup.step == SetupStep::NameAndAvatar {
            out.push_str("<div class=\"setup-picture\">");
            match user {
                Some(user) => user.write(out),
                None => out.push_str("<span class=\"user-placeholder\"></span>"),
            }
            out.push_str("</div>");
        }
        self.write_rows(out, user);
        out.push_str("</div>");
        let failed = matches!(
            setup.line,
            Some(SetupLine::Failed(..) | SetupLine::FolderFailed(_))
        );
        out.push_str(if failed {
            "<p class=\"setup-result failed\">"
        } else {
            "<p class=\"setup-result\">"
        });
        match (covered, &setup.line, error) {
            (true, ..) => {}
            (false, None, Some(error)) => push_preview(out, error, 150),
            (false, line, _) => write_line(out, line.as_ref()),
        }
        out.push_str("</p>");
        if let Some(SetupLine::Failed(_, Some(path))) = &setup.line
            && !covered
        {
            out.push_str("<p class=\"setup-path\">");
            push_escaped(out, &path.to_string_lossy());
            out.push_str("</p>");
        }
        if !covered {
            out.push_str("<p class=\"modal-hint\">");
            self.prompts().write(out);
            out.push_str("</p>");
        }
        out.push_str("</div>");
    }
    fn write_rows(&self, out: &mut String, user: Option<&UserPicture>) {
        let setup = &self.view;
        let covered = setup.dialog.is_some();
        let lit = match setup.dialog {
            Some(SetupDialog::InstallingKeys) => Row::InstallKeys,
            _ => Row::InstallFirmware,
        };
        out.push_str("<div class=\"setup-rows\">");
        for &row in rows(setup.step, setup.keys_installed) {
            let dimmed = row == Row::InstallFirmware && !setup.keys_installed;
            out.push_str(if covered {
                "<div class=\"scenery "
            } else {
                "<div class=\"control "
            });
            out.push_str("setup-row ");
            out.push_str(row.class());
            if dimmed {
                out.push_str(" disabled row-disabled");
            }
            if covered && row == lit {
                out.push_str(" selected");
            }
            // Text in a flex row needs its own element: RmlUi lays out no
            // bare text in a flex container.
            out.push_str("\"><span class=\"setup-label\">");
            out.push_str(row.label());
            out.push_str("</span>");
            if let Some(user) = user.filter(|user| row == Row::Name && !user.name.is_empty()) {
                out.push_str("<span class=\"setup-value\">");
                push_escaped(out, &user.name);
                out.push_str("</span>");
            }
            out.push_str("</div>");
        }
        out.push_str("</div>");
    }
    fn render_dialog(&self, view: &mut View) -> jinnxd_vulkan::Result<()> {
        match &self.view.dialog {
            Some(dialog) => render_dialog(view, dialog, self.confirm),
            None => Ok(()),
        }
    }
}

/// The look of the firmware confirmation or the progress.
pub(super) fn dialog_look(dialog: &SetupDialog) -> Look {
    match dialog {
        SetupDialog::Confirm { .. } => Look::SystemFilesConfirm,
        _ => Look::SystemFilesProgress,
    }
}
/// The firmware confirmation or the progress over a setup step or the Keys
/// and firmware page. The confirmation names the
/// package's version and under it the firmware it replaces, or the file;
/// progress has no button, and only the firmware install counts.
pub(super) fn render_dialog(
    view: &mut View,
    dialog: &SetupDialog,
    confirm: Choices,
) -> jinnxd_vulkan::Result<()> {
    match dialog {
        SetupDialog::Confirm {
            version,
            replaces,
            file,
        } => {
            let title = format!("Install firmware {version}?");
            let detail = match replaces {
                Some(installed) => format!("Replaces firmware {installed}."),
                None => file.clone(),
            };
            dialog::render_confirmation(
                view,
                &Heading {
                    title: &title,
                    detail: &detail,
                    error: "",
                },
                ["Install", "Cancel"],
                confirm,
            )
        }
        work => {
            let (title, detail, done) = match work {
                SetupDialog::InstallingFirmware { version, percent } => (
                    "Installing firmware…",
                    format!("Firmware {version}"),
                    Done::Fraction(f64::from(*percent) / 100.0),
                ),
                SetupDialog::ReadingFirmware => ("Reading firmware…", String::new(), Done::Unknown),
                _ => ("Installing keys…", String::new(), Done::Unknown),
            };
            dialog::render_progress(
                view,
                &Heading {
                    title,
                    detail: &detail,
                    error: "",
                },
                done,
            )
        }
    }
}

/// The line under the rows, on one line and cut after `RESULT_LENGTH`
/// graphemes.
fn write_line(out: &mut String, line: Option<&SetupLine>) {
    let text = match line {
        None => return,
        Some(SetupLine::KeysInstalled) => "Keys installed.".into(),
        Some(SetupLine::FirmwareInstalled(version)) => format!("Firmware {version} installed."),
        Some(SetupLine::KeysFirst) => "Keys are needed to install firmware.".into(),
        Some(SetupLine::Failed(failure, _)) => failure_text(*failure).into(),
        Some(SetupLine::FolderFailed(error)) => error.clone(),
    };
    push_preview(out, &text, RESULT_LENGTH);
}
/// The characters the line under the rows shows.
const RESULT_LENGTH: usize = 150;

/// The key-install banner: an advisory at the left, the
/// action A takes at the right; ember while focused.
pub(super) fn write_banner(out: &mut String, focused: bool) {
    out.push_str("<div class=\"setup-banner");
    if focused {
        out.push_str(" focused");
    }
    out.push_str("\"><span class=\"setup-banner-text\">");
    out.push_str("Encrypted Switch games need keys.");
    out.push_str("</span><span class=\"setup-banner-action\">");
    out.push_str(Row::InstallKeys.label());
    out.push_str("</span></div>");
}

/// A game failure with an offered fix. Focus starts on the fix.
pub(super) struct FixPrompt {
    reason: String,
    entry: Entry,
    fix: Fix,
    /// 0 accepts the fix, 1 declines it.
    focus: usize,
}
#[derive(Clone, Copy)]
enum Fix {
    Keys,
    EmulatedGpu,
}
/// What an answer on the fix prompt does.
pub(super) enum FixAnswer {
    Close,
    Fix(Command),
}
impl FixPrompt {
    pub(super) fn new(reason: String, entry: Entry) -> Self {
        Self {
            reason,
            entry,
            fix: Fix::Keys,
            focus: 0,
        }
    }
    pub(super) fn emulated_gpu(reason: String, entry: Entry) -> Self {
        Self {
            reason,
            entry,
            fix: Fix::EmulatedGpu,
            focus: 0,
        }
    }
    pub(super) fn prompts() -> Prompts {
        Prompts {
            moves: true,
            accept: Some("Select"),
            back: Some("Back"),
            ..Default::default()
        }
    }
    pub(super) fn act(&mut self, action: Action) -> Option<FixAnswer> {
        match action {
            Action::Up | Action::Left => self.focus = 0,
            Action::Down | Action::Right => self.focus = 1,
            Action::Back => return Some(FixAnswer::Close),
            Action::Accept if self.focus == 0 => {
                let entry = self.entry.clone();
                return Some(FixAnswer::Fix(match self.fix {
                    Fix::Keys => Command::Setup(SetupCommand::FixKeys { entry }),
                    Fix::EmulatedGpu => Command::UseEmulatedGpu { entry },
                }));
            }
            Action::Accept => return Some(FixAnswer::Close),
            _ => {}
        }
        None
    }
    pub(super) fn render(&self, view: &mut View) -> jinnxd_vulkan::Result<()> {
        let (heading, accept, cancel, prefix) = match self.fix {
            Fix::Keys => (
                "Couldn't start the game",
                Row::InstallKeys.label(),
                "Cancel",
                "",
            ),
            Fix::EmulatedGpu => (
                "Use Emulated GPU for this game?",
                "Use Emulated GPU",
                "Not now",
                HOST_DRIVER_FAILURE_PREFIX,
            ),
        };
        view.slot(Slot::SetupSheet, |out| {
            out.push_str("<div class=\"sheet launch-prompt\"><h1>");
            push_escaped(out, heading);
            out.push_str("</h1><p class=\"subtitle\">");
            push_escaped(out, &self.entry.name);
            out.push_str("</p><p class=\"launch-reason\">");
            push_escaped(out, prefix);
            push_escaped(out, &self.reason);
            out.push_str("</p><div class=\"launch-actions\"><div class=\"control\">");
            push_escaped(out, accept);
            out.push_str("</div><div class=\"control\">");
            push_escaped(out, cancel);
            out.push_str("</div></div><p class=\"modal-hint\">");
            Self::prompts().write(out);
            out.push_str("</p></div>");
        })?;
        view.focus(Group::SetupControls, Some(self.focus))
    }
}
