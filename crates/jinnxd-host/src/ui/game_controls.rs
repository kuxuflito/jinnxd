//! The running game's pause, console mode, turbo, screenshot and restart
//! controls, opened from the pause menu.
use super::{
    focus::{Ends, step},
    input::Action,
    markup::{push_escaped, push_preview},
    prompts::Prompts,
    view::{Group, Slot, View},
};

/// A host operation on the running game, which the frontend loop carries out
/// and answers with [`super::FrontendUpdate::GameOperationDone`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GameOperation {
    /// Docks or undocks the console.
    ConsoleMode,
    Turbo,
    Screenshot,
    Restart,
}

/// The running game's state as the frontend loop applies it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GameStatus {
    pub(crate) paused: bool,
    /// Docked, or handheld when false; `None` until the runtime reports it.
    pub(crate) docked: Option<bool>,
    pub(crate) turbo: bool,
    /// The guest clock's speed while turbo is on.
    pub(crate) turbo_percent: u32,
}
impl Default for GameStatus {
    fn default() -> Self {
        Self {
            paused: false,
            docked: None,
            turbo: false,
            turbo_percent: 100,
        }
    }
}

/// What the page asks of the frontend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Request {
    Operation(GameOperation),
    ReturnToGame,
    /// Back to the pause menu.
    Close,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Page {
    Rows,
    RestartConfirmation,
}

/// The rows, in order.
const PAUSE_ROW: usize = 0;
const CONSOLE_MODE_ROW: usize = 1;
const TURBO_ROW: usize = 2;
const SCREENSHOT_ROW: usize = 3;
const RESTART_ROW: usize = 4;
const ROWS: usize = 6;
/// The restart confirmation's and a pending operation's rows: the action
/// (or the working row), then the way back.
const SHORT_ROWS: usize = 2;
const BACK_SHORT_ROW: usize = 1;
/// The scope line's and the help line's lengths, in graphemes.
const GAME_PREVIEW: usize = 60;
const HELP_PREVIEW: usize = 150;

/// The page and the running game's state behind it, from the game's start
/// until it stops.
#[derive(Default)]
pub(super) struct GameControls {
    /// The page shown, `None` while closed.
    page: Option<Page>,
    focus: usize,
    status: GameStatus,
    pending: Option<GameOperation>,
    /// The row focused again when the pending operation completes.
    resume_focus: usize,
    /// The last operation's notice or error, shown in the help line.
    notice: Option<String>,
}
impl GameControls {
    pub(super) fn open(&mut self) {
        self.page = Some(Page::Rows);
        self.focus = 0;
    }
    /// Opens on the restart confirmation, which goes back to the rows.
    pub(super) fn confirm_restart(&mut self) {
        self.page = Some(Page::RestartConfirmation);
        self.focus = BACK_SHORT_ROW;
    }
    pub(super) fn shown(&self) -> bool {
        self.page.is_some()
    }
    pub(super) fn close(&mut self) {
        self.page = None;
    }
    pub(super) fn set_status(&mut self, status: GameStatus) {
        self.status = status;
    }
    /// The pending operation's outcome: a notice, or an error.
    pub(super) fn done(&mut self, result: Result<Option<String>, String>) {
        if self.pending.take().is_none() {
            return;
        }
        self.notice = result.unwrap_or_else(Some);
        if self.page.is_some() {
            self.focus = self.resume_focus;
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
    fn rows(&self) -> usize {
        if self.pending.is_some() || self.page == Some(Page::RestartConfirmation) {
            SHORT_ROWS
        } else {
            ROWS
        }
    }
    /// A or Right activates the focused row, B or Left goes back.
    pub(super) fn act(&mut self, action: Action) -> Option<Request> {
        let confirmation = self.page == Some(Page::RestartConfirmation);
        match action {
            Action::Back | Action::Left if confirmation => self.leave_confirmation(),
            Action::Back | Action::Left => Some(Request::Close),
            Action::Up | Action::Down => {
                let delta = if action == Action::Up { -1 } else { 1 };
                self.focus = step(self.focus, self.rows(), delta, Ends::Wrap);
                None
            }
            Action::Accept | Action::Right if self.pending.is_some() => {
                (self.focus == BACK_SHORT_ROW).then_some(Request::Close)
            }
            Action::Accept | Action::Right if confirmation => {
                if self.focus == BACK_SHORT_ROW {
                    self.leave_confirmation()
                } else {
                    self.request(GameOperation::Restart)
                }
            }
            Action::Accept | Action::Right => match self.focus {
                PAUSE_ROW if self.status.paused => Some(Request::ReturnToGame),
                // The open menu already pauses the game.
                PAUSE_ROW => None,
                CONSOLE_MODE_ROW => self.request(GameOperation::ConsoleMode),
                TURBO_ROW => self.request(GameOperation::Turbo),
                SCREENSHOT_ROW => self.request(GameOperation::Screenshot),
                RESTART_ROW => {
                    self.confirm_restart();
                    None
                }
                _ => Some(Request::Close),
            },
            _ => None,
        }
    }
    fn leave_confirmation(&mut self) -> Option<Request> {
        self.page = Some(Page::Rows);
        self.focus = RESTART_ROW;
        None
    }
    /// One operation at a time: the page shows it working until it is done.
    fn request(&mut self, operation: GameOperation) -> Option<Request> {
        if self.pending.is_some() {
            return None;
        }
        self.resume_focus = if self.page == Some(Page::RestartConfirmation) {
            RESTART_ROW
        } else {
            self.focus
        };
        self.notice = None;
        self.pending = Some(operation);
        self.page = Some(Page::Rows);
        self.focus = 0;
        Some(Request::Operation(operation))
    }
    pub(super) fn render(
        &self,
        view: &mut View,
        game: &str,
        prompts: &Prompts,
    ) -> jinnxd_vulkan::Result<()> {
        let confirmation = self.page == Some(Page::RestartConfirmation);
        view.slot(Slot::GameControlsHeading, |out| {
            out.push_str("<h1>");
            out.push_str(if confirmation {
                "Restart game?"
            } else {
                "Game controls"
            });
            out.push_str("</h1><p class=\"settings-scope\">");
            push_preview(out, game, GAME_PREVIEW);
            out.push_str(if self.status.paused {
                " · Paused"
            } else {
                " · Running"
            });
            out.push_str("</p>");
        })?;
        view.slot(Slot::GameControlsRows, |out| self.write_rows(out))?;
        view.slot(Slot::GameControlsHelp, |out| {
            if confirmation && self.pending.is_none() {
                out.push_str("Unsaved progress will be lost.");
            } else if let Some(notice) = &self.notice {
                push_preview(out, notice, HELP_PREVIEW);
            }
        })?;
        view.slot(Slot::GameControlsHint, |out| prompts.write(out))?;
        view.focus(Group::GameControlRows, Some(self.focus))
    }
    fn write_rows(&self, out: &mut String) {
        let mut row = |label: &str, value: &str| {
            out.push_str("<div class=\"control setting-row\"><span class=\"setting-label\">");
            push_escaped(out, label);
            out.push_str("</span><span class=\"setting-value\">");
            push_escaped(out, value);
            out.push_str("</span></div>");
        };
        if let Some(operation) = self.pending {
            row(
                if operation == GameOperation::Screenshot {
                    "Saving screenshot…"
                } else {
                    "Working…"
                },
                "",
            );
            row("Back", "");
        } else if self.page == Some(Page::RestartConfirmation) {
            row("Restart game", "");
            row("Cancel", "");
        } else {
            let status = self.status;
            row(
                if status.paused {
                    "Resume game"
                } else {
                    "Pause game"
                },
                "",
            );
            row(
                "Console mode",
                match status.docked {
                    Some(true) => "Docked",
                    Some(false) => "Handheld",
                    None => "",
                },
            );
            let turbo = format!(
                "{} · {}%",
                if status.turbo { "On" } else { "Off" },
                status.turbo_percent
            );
            row("Turbo", &turbo);
            row("Screenshot", "");
            row("Restart game", "");
            row("Back", "");
        }
    }
}
