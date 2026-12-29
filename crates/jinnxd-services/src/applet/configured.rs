//! CLI applet provider: answers from configuration, without input or dialogs.
//!
//! Every answer is given inside the provider call and logged with the applet
//! and its outcome.
use super::provider::{
    AmiiboSettingsAnswer, AmiiboSettingsRequest, AppletProvider, ControllerSupportAnswer,
    ControllerSupportRequest, ErrorAcknowledgement, ErrorKind, ErrorReport, InlineEvents,
    InlineKeyboardFrontend, InlineKeyboardOpen, InlineKeyboardView, Reply, TextInputAnswer,
    TextInputRequest, UserSelectRequest, UserSelection, WebExit, WebRequest,
};
use crate::application::{AccountStore, UserId};
use std::sync::Arc;

/// Configured answers. The configuration file owner builds and validates it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AppletAnswers {
    /// Profile chosen by the user-selection applet.
    pub user: Option<UserId>,
    /// Ask the error applet for its details text so it is logged as well.
    pub error_details: bool,
    /// New amiibo nickname for the cabinet applet; without one the applet
    /// uses "Player".
    pub amiibo_nickname: Option<String>,
    /// Software keyboard texts. Without a matching entry the keyboard cancels.
    pub keyboard: Vec<KeyboardAnswer>,
}

/// Text entered into a software keyboard.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KeyboardAnswer {
    /// Applies only to foreground keyboards with this header text (control
    /// codes removed); `None` applies to every keyboard, including inline ones.
    pub header: Option<String>,
    pub text: String,
}
impl AppletAnswers {
    /// The entry for `header`, else the first entry without a header.
    fn keyboard_text(&self, header: Option<&str>) -> Option<&str> {
        let entries = &self.keyboard;
        entries
            .iter()
            .find(|entry| header.is_some() && entry.header.as_deref() == header)
            .or_else(|| entries.iter().find(|entry| entry.header.is_none()))
            .map(|entry| entry.text.as_str())
    }
}

pub struct ConfiguredProvider {
    answers: AppletAnswers,
    accounts: Arc<AccountStore>,
}
impl ConfiguredProvider {
    pub fn new(answers: AppletAnswers, accounts: Arc<AccountStore>) -> Self {
        Self { answers, accounts }
    }
}
impl AppletProvider for ConfiguredProvider {
    /// The configured profile, else the last opened profile, else cancel.
    fn select_user(&self, _: UserSelectRequest, reply: Reply<UserSelection>) {
        let selection = match self.answers.user {
            Some(user) if self.accounts.contains(user) => UserSelection::Selected(user),
            Some(user) => {
                log::warn!(target: "ServiceAm", "Configured user {user} does not exist");
                UserSelection::Cancelled
            }
            None => self
                .accounts
                .last_opened_user()
                .map_or(UserSelection::Cancelled, UserSelection::Selected),
        };
        match selection {
            UserSelection::Selected(user) => {
                log::info!(target: "ServiceAm", "User selection: selected {user}")
            }
            UserSelection::Skipped => log::info!(target: "ServiceAm", "User selection: skipped"),
            UserSelection::Cancelled => {
                log::info!(target: "ServiceAm", "User selection: cancelled")
            }
        }
        reply.send(selection);
    }
    fn controller_support(
        &self,
        _: ControllerSupportRequest,
        reply: Reply<ControllerSupportAnswer>,
    ) {
        log::info!(target: "ServiceAm", "Controller support: dismissed");
        reply.send(ControllerSupportAnswer::Dismissed);
    }
    fn text_input(&self, request: TextInputRequest, reply: Reply<TextInputAnswer>) {
        let header = &request.header;
        match self.answers.keyboard_text(Some(header)) {
            Some(text) => {
                log::info!(target: "ServiceAm", "Software keyboard \"{header}\": entered the configured text");
                reply.send(TextInputAnswer::Accepted(text.to_owned()));
            }
            None => {
                log::info!(target: "ServiceAm", "Software keyboard \"{header}\": cancelled (no text configured)");
                reply.send(TextInputAnswer::Cancelled);
            }
        }
    }
    fn inline_keyboard(&self, _: InlineKeyboardOpen) -> Box<dyn InlineKeyboardFrontend> {
        Box::new(ConfiguredInlineKeyboard {
            text: self.answers.keyboard_text(None).map(str::to_owned),
            shown: false,
        })
    }
    /// Logs the message page and, when the details are asked for, the
    /// details page.
    fn show_error(&self, report: ErrorReport, reply: Reply<ErrorAcknowledgement>) {
        let code = match report.kind {
            ErrorKind::Common {
                module,
                description,
            } => format!("{module}-{description:04}"),
            ErrorKind::Application { number } => format!("application {number}"),
        };
        let details = Some(&report.details).filter(|_| self.answers.error_details);
        for page in std::iter::once(&report.message).chain(details) {
            log::info!(
                target: "ServiceAm",
                "Error applet: {} ({code}): {}",
                page.title,
                page.message.trim_start_matches('\n')
            );
        }
        reply.send(ErrorAcknowledgement);
    }
    /// The browser applet always exits with the exit button.
    fn web_session(&self, request: WebRequest, reply: Reply<WebExit>) {
        log::info!(
            target: "ServiceAm",
            "Web applet {:?}: exit button (url {:?})",
            request.shim,
            request.url
        );
        reply.send(WebExit {
            reason: super::provider::WebExitReason::ExitButton,
            last_url: None,
        });
    }
    fn amiibo_settings(&self, request: AmiiboSettingsRequest, reply: Reply<AmiiboSettingsAnswer>) {
        let answer = match &self.answers.amiibo_nickname {
            Some(nickname) => {
                log::info!(
                    target: "ServiceAm",
                    "Amiibo settings {:?}: nickname {nickname:?}",
                    request.operation
                );
                AmiiboSettingsAnswer::Renamed {
                    nickname: nickname.clone(),
                }
            }
            None => {
                log::info!(
                    target: "ServiceAm",
                    "Amiibo settings {:?}: default nickname",
                    request.operation
                );
                AmiiboSettingsAnswer::Renamed {
                    nickname: "Player".to_owned(),
                }
            }
        };
        reply.send(answer);
    }
    /// Logs the scan prompt; the scan itself comes from NFP.
    fn amiibo_scan_prompt(&self) {
        log::info!(target: "ServiceAm", "Cabinet applet: waiting for an amiibo scan");
    }
}

/// Decides each time the guest shows the keyboard: enters the configured
/// text and accepts, or cancels.
struct ConfiguredInlineKeyboard {
    text: Option<String>,
    shown: bool,
}
impl InlineKeyboardFrontend for ConfiguredInlineKeyboard {
    fn update(&mut self, view: &InlineKeyboardView, events: &InlineEvents) {
        let appeared = view.active && !self.shown;
        self.shown = view.active;
        if !appeared {
            return;
        }
        match &self.text {
            Some(text) => {
                log::info!(target: "ServiceAm", "Inline software keyboard: entered the configured text");
                events.change_text(text, text.chars().count());
                events.decide_enter();
            }
            None => {
                log::info!(target: "ServiceAm", "Inline software keyboard: cancelled (no text configured)");
                events.decide_cancel();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::applet::provider::UserSelectMode;
    use std::sync::Mutex;

    fn select(provider: &ConfiguredProvider) -> UserSelection {
        let answer = Arc::new(Mutex::new(None));
        let sink = answer.clone();
        provider.select_user(
            UserSelectRequest {
                mode: UserSelectMode::Select,
                invalid_users: Vec::new(),
                permit_creation: false,
                show_skip: false,
            },
            Reply::new(move |selection| *sink.lock().unwrap() = Some(selection)),
        );
        answer
            .lock()
            .unwrap()
            .take()
            .expect("answered inside the call")
    }

    #[test]
    fn user_selection_prefers_configured_then_last_opened() {
        let root = std::env::temp_dir().join(format!("applet-configured-{}", std::process::id()));
        let accounts = Arc::new(AccountStore::open(&root, None).unwrap());
        let other = UserId([0x22, 0x33]);
        accounts.add_user(other, "Second", Vec::new()).unwrap();
        let unconfigured = ConfiguredProvider::new(AppletAnswers::default(), accounts.clone());
        assert_eq!(
            select(&unconfigured),
            UserSelection::Selected(UserId::DEFAULT)
        );
        accounts.open_user(other).unwrap();
        assert_eq!(select(&unconfigured), UserSelection::Selected(other));
        let configured = |user| {
            ConfiguredProvider::new(
                AppletAnswers {
                    user: Some(user),
                    ..AppletAnswers::default()
                },
                accounts.clone(),
            )
        };
        assert_eq!(
            select(&configured(UserId::DEFAULT)),
            UserSelection::Selected(UserId::DEFAULT)
        );
        assert_eq!(
            select(&configured(UserId([9, 9]))),
            UserSelection::Cancelled
        );
        std::fs::remove_dir_all(root).unwrap();
    }
}
