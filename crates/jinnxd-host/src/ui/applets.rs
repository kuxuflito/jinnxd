//! Guest applets: the guest's text prompt on the full-screen keyboard, the
//! inline keyboard docked over the running game, the error screen over it,
//! and the other prompts on one generic sheet until each has its own screen.
use super::{
    focus::{Ends, step},
    input::Action,
    keyboard::{
        Keyboard, Labels, Typed,
        inline::{InlineKeyboard, Report},
    },
    markup::{push_escaped, push_preview},
    prompts::Prompts,
    view::{Group, Slot, View},
};
use crate::{
    frontend::{applets::*, editor::*},
    input::Input,
};
use jinnxd_services::applet::provider::*;
use std::{fmt::Write, sync::Arc};
use unicode_segmentation::UnicodeSegmentation;

/// A prompt on the generic sheet.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AppletView {
    pub id: UiRequestId,
    pub title: String,
    pub message: String,
    pub buttons: Vec<String>,
    pub selected: usize,
}
/// How the shown guest applet draws.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Presence {
    /// A sheet over the paused or running game: the text prompt or the
    /// generic sheet.
    Sheet,
    /// The inline keyboard, docked over the running game.
    Inline,
    /// The error screen, over the dimmed game.
    ErrorScreen,
}
pub struct AppletModel {
    mailbox: Arc<InteractiveApplets>,
    snapshot: AppletSnapshot,
    /// The prompt the state below belongs to.
    prompt: Option<UiRequestId>,
    /// The guest's text prompt.
    keyboard: Option<Keyboard>,
    /// The inline keyboard and its request; a prompt over it leaves it as it is.
    inline: Option<(UiRequestId, InlineKeyboard)>,
    /// The focused control.
    selected: usize,
    /// The shown page of the error screen's text.
    page: usize,
    /// The error screen shows its Details page.
    details: bool,
    /// Why the text prompt could not open; the sheet shows it with Close.
    error: Option<String>,
}
impl AppletModel {
    pub fn new(mailbox: Arc<InteractiveApplets>) -> Self {
        Self {
            mailbox,
            snapshot: AppletSnapshot::default(),
            prompt: None,
            keyboard: None,
            inline: None,
            selected: 0,
            page: 0,
            details: false,
            error: None,
        }
    }
    pub fn captures_input(&self) -> bool {
        self.snapshot.captures_input
    }
    pub fn pauses_game(&self) -> bool {
        self.snapshot.pauses_game
    }
    /// How the guest applet in front draws, while one shows. A controller
    /// request and a user request have their own screens.
    pub(crate) fn presence(&self) -> Option<Presence> {
        match self.snapshot.prompt.as_ref().map(|prompt| &prompt.request) {
            Some(Prompt::Controllers(_) | Prompt::User(_) | Prompt::Cabinet(_)) => None,
            Some(Prompt::Error(_)) => Some(Presence::ErrorScreen),
            Some(_) => Some(Presence::Sheet),
            None => self.snapshot.inline.as_ref().map(|_| Presence::Inline),
        }
    }
    /// The guest's controller request, while it is the prompt in front.
    pub(super) fn controller_request(&self) -> Option<(UiRequestId, &ControllerSupportRequest)> {
        match self.snapshot.prompt.as_ref()? {
            PromptView {
                id,
                request: Prompt::Controllers(request),
            } => Some((*id, request)),
            _ => None,
        }
    }
    pub(super) fn answer_controllers(&mut self, id: UiRequestId, answer: ControllerSupportAnswer) {
        self.mailbox.answer(id, AppletAnswer::Controllers(answer));
        self.refresh();
    }
    /// The guest's user request, while it is the prompt in front.
    pub(super) fn user_request(&self) -> Option<(UiRequestId, &UserSelectRequest)> {
        match self.snapshot.prompt.as_ref()? {
            PromptView {
                id,
                request: Prompt::User(request),
            } => Some((*id, request)),
            _ => None,
        }
    }
    pub(super) fn answer_user(&mut self, id: UiRequestId, answer: UserSelection) {
        self.mailbox.answer(id, AppletAnswer::User(answer));
        self.refresh();
    }
    pub(super) fn cabinet_request(&self) -> Option<(UiRequestId, AmiiboSettingsRequest)> {
        match self.snapshot.prompt.as_ref()? {
            PromptView {
                id,
                request: Prompt::Cabinet(request),
            } => Some((*id, request.clone())),
            _ => None,
        }
    }
    pub(super) fn answer_cabinet(&mut self, id: UiRequestId, answer: AmiiboSettingsAnswer) {
        self.mailbox.answer(id, AppletAnswer::Cabinet(answer));
        self.refresh();
    }
    /// The guest's text prompt, while it is the prompt in front.
    pub(super) fn keyboard(&self) -> Option<&Keyboard> {
        self.keyboard.as_ref().filter(|_| self.prompt.is_some())
    }
    pub(super) fn keyboard_mut(&mut self) -> Option<&mut Keyboard> {
        self.keyboard.as_mut().filter(|_| self.prompt.is_some())
    }
    /// The inline keyboard, while no prompt covers it.
    pub(super) fn inline(&self) -> Option<&InlineKeyboard> {
        self.inline
            .as_ref()
            .filter(|_| self.snapshot.prompt.is_none())
            .map(|(_, keyboard)| keyboard)
    }
    /// The error screen in front and its shown page.
    fn error_screen(&self) -> Option<(UiRequestId, &ErrorPage)> {
        match self.snapshot.prompt.as_ref()? {
            PromptView {
                id,
                request: Prompt::Error(report),
            } => Some((
                *id,
                if self.details {
                    &report.details
                } else {
                    &report.message
                },
            )),
            _ => None,
        }
    }
    /// The error screen's text has more than one page; L / R and PageUp /
    /// PageDown page it.
    pub(crate) fn error_paged(&self) -> bool {
        self.error_screen()
            .is_some_and(|(_, page)| error_pages(error_text(page)).len() > 1)
    }
    /// Poll once per UI tick and whenever the transport wake callback fires.
    /// True when the guest's requests changed.
    pub fn refresh(&mut self) -> bool {
        let snapshot = self.mailbox.snapshot();
        if snapshot == self.snapshot {
            return false;
        }
        let prompt = snapshot.prompt.as_ref();
        if self.prompt != prompt.map(|p| p.id) {
            self.prompt = prompt.map(|p| p.id);
            // The error screen starts on its last button.
            self.selected = match prompt.map(|p| &p.request) {
                Some(Prompt::Error(report)) => last_button(&report.message),
                _ => 0,
            };
            self.page = 0;
            self.details = false;
            self.error = None;
            self.keyboard = None;
            if let Some(PromptView {
                request: Prompt::Text(request),
                ..
            }) = prompt
            {
                match text_keyboard(request) {
                    Ok(keyboard) => self.keyboard = Some(keyboard),
                    Err(error) => self.error = Some(error.into()),
                }
            }
        }
        match (&snapshot.inline, &mut self.inline) {
            (Some(shown), Some((id, keyboard))) if *id == shown.id => keyboard.follow(&shown.view),
            (Some(shown), _) => self.inline = Some((shown.id, InlineKeyboard::new(&shown.view))),
            (None, _) => self.inline = None,
        }
        self.snapshot = snapshot;
        true
    }
    /// The prompt the generic sheet shows: a text prompt that could not open,
    /// a browser or an Amiibo settings request.
    pub fn view(&self) -> Option<AppletView> {
        let prompt = self.snapshot.prompt.as_ref()?;
        let (title, message) = match &prompt.request {
            Prompt::Controllers(_) | Prompt::User(_) | Prompt::Error(_) | Prompt::Cabinet(_) => {
                return None;
            }
            Prompt::Text(_) if self.error.is_none() => return None,
            Prompt::Text(r) => (text_title(r), self.error.clone().unwrap_or_default()),
            Prompt::Web(_) => (
                "Browser unavailable".into(),
                "jinnxd can't open the browser the game asked for.".into(),
            ),
        };
        Some(AppletView {
            id: prompt.id,
            title,
            message,
            selected: 0,
            buttons: vec!["Close".into()],
        })
    }
    /// The generic sheet's Close and Back: the request's cancel answer.
    fn cancel(&mut self) {
        if let Some(prompt) = &self.snapshot.prompt {
            let answer = match prompt.request {
                Prompt::Text(_) => AppletAnswer::Text(TextInputAnswer::Cancelled),
                Prompt::Web(_) => AppletAnswer::Web(WebExit::cancelled()),
                Prompt::Cabinet(_) => AppletAnswer::Cabinet(AmiiboSettingsAnswer::Cancelled),
                Prompt::User(_) | Prompt::Controllers(_) | Prompt::Error(_) => return,
            };
            self.mailbox.answer(prompt.id, answer);
        }
        self.refresh();
    }
    /// The inline keyboard's report, to the game.
    fn report(&self, report: Report) {
        let Some((id, _)) = &self.inline else {
            return;
        };
        let event = match report {
            Report::Changed { text, cursor } => InlineKeyboardEvent::TextChanged { text, cursor },
            Report::Enter => InlineKeyboardEvent::DecidedEnter,
            Report::Cancel => InlineKeyboardEvent::DecidedCancel,
        };
        self.mailbox.inline_event(*id, event);
    }
    pub(crate) fn prompts(&self) -> Prompts {
        if let Some(inline) = self.inline() {
            return inline.prompts();
        }
        if let Some((_, page)) = self.error_screen() {
            let pages = error_pages(error_text(page)).len();
            return Prompts {
                page: (pages > 1).then_some((self.page, pages)),
                moves: true,
                accept: Some("Select"),
                back: Some(if self.details { "Back" } else { "Close" }),
                ..Default::default()
            };
        }
        Prompts {
            moves: true,
            accept: Some("Select"),
            back: Some("Cancel"),
            ..Default::default()
        }
    }
    pub(crate) fn act(&mut self, action: Action) {
        if let Some(keyboard) = self.keyboard_mut() {
            let answer = match keyboard.act(action) {
                Some(Typed::Submit(text)) => TextInputAnswer::Accepted(text),
                Some(Typed::Cancel) => TextInputAnswer::Cancelled,
                None => return,
            };
            if let Some(prompt) = &self.snapshot.prompt {
                self.mailbox.answer(prompt.id, AppletAnswer::Text(answer));
            }
            self.refresh();
            return;
        }
        if self.inline().is_some() {
            let report = self
                .inline
                .as_mut()
                .and_then(|(_, inline)| inline.act(action));
            if let Some(report) = report {
                self.report(report);
                self.refresh();
            }
            return;
        }
        if self.error_screen().is_some() {
            self.act_error_screen(action);
        } else if matches!(action, Action::Accept | Action::Back) {
            self.cancel();
        }
    }
    /// L / R page the
    /// text, the directions move over the buttons without wrapping, an earlier
    /// button of the message opens Details, B on Details returns to the
    /// message, and anything else closes the screen.
    fn act_error_screen(&mut self, action: Action) {
        let Some((id, page)) = self.error_screen() else {
            return;
        };
        let last = last_button(page);
        let pages = error_pages(error_text(page)).len();
        let close = match action {
            Action::PreviousGroup => {
                self.page = step(self.page, pages, -1, Ends::Clamp);
                false
            }
            Action::NextGroup => {
                self.page = step(self.page, pages, 1, Ends::Clamp);
                false
            }
            Action::Left | Action::Up => {
                self.selected = step(self.selected, last + 1, -1, Ends::Clamp);
                false
            }
            Action::Right | Action::Down => {
                self.selected = step(self.selected, last + 1, 1, Ends::Clamp);
                false
            }
            Action::Accept if !self.details && self.selected < last => {
                self.show_error_page(true);
                false
            }
            Action::Back if self.details => {
                self.show_error_page(false);
                false
            }
            Action::Accept | Action::Back => true,
            _ => false,
        };
        if close {
            self.mailbox
                .answer(id, AppletAnswer::Error(ErrorAcknowledgement));
            self.refresh();
        }
    }
    /// Shows the error's Details page or its message, from the first text
    /// page with focus on the last button.
    fn show_error_page(&mut self, details: bool) {
        self.details = details;
        self.page = 0;
        self.selected = self.error_screen().map_or(0, |(_, page)| last_button(page));
    }
    /// Typed text, compositions and focus for the inline keyboard.
    pub fn input(&mut self, input: &Input) {
        if self.inline().is_none() {
            return;
        }
        let report = self
            .inline
            .as_mut()
            .and_then(|(_, inline)| inline.input(input));
        if let Some(report) = report {
            self.report(report);
            self.refresh();
        }
    }
    pub(crate) fn render(&self, view: &mut View, prompts: &Prompts) -> jinnxd_vulkan::Result<()> {
        let inline = self.inline();
        let error = self.error_screen();
        view.slot(Slot::AppletLayer, |out| {
            if let Some(inline) = inline {
                inline.write(out);
            } else if let Some((_, page)) = error {
                self.write_error_screen(out, page);
            }
        })?;
        if let Some(inline) = inline {
            return view.focus(Group::LayerControls, Some(inline.focus()));
        }
        if error.is_some() {
            return view.focus(Group::LayerControls, Some(self.selected));
        }
        let Some(applet) = self.view() else {
            return Ok(());
        };
        view.slot(Slot::AppletHint, |out| prompts.write(out))?;
        view.slot(Slot::AppletBody, |out| write_body(out, &applet))?;
        view.focus(Group::AppletControls, Some(applet.selected))
    }
    /// Writes the error screen inside `#applet-layer`.
    fn write_error_screen(&self, out: &mut String, page: &ErrorPage) {
        let Some(PromptView {
            request: Prompt::Error(report),
            ..
        }) = &self.snapshot.prompt
        else {
            return;
        };
        let pages = error_pages(error_text(page));
        let paged = pages.len() > 1;
        out.push_str("<div class=\"applet-dim\"></div><div class=\"details-frame\"><div class=\"sheet error-screen");
        if self.details {
            out.push_str(" error-details");
        }
        out.push_str("\"><h1 class=\"error-title error-code\">Error code ");
        match report.kind {
            ErrorKind::Common {
                module,
                description,
            } => write!(out, "{module}-{description:04}"),
            ErrorKind::Application { number } => write!(out, "{number}"),
        }
        .expect("String formatting");
        out.push_str("</h1>");
        if self.details {
            out.push_str("<p class=\"error-details-label\">Details</p>");
        }
        out.push_str(if paged {
            "<div class=\"error-text paged\">"
        } else {
            "<div class=\"error-text\">"
        });
        for line in pages[self.page.min(pages.len() - 1)].split('\n') {
            out.push_str("<p class=\"error-line\">");
            if line.is_empty() {
                out.push_str("&#160;");
            } else {
                push_escaped(out, line);
            }
            out.push_str("</p>");
        }
        out.push_str("</div>");
        if paged {
            write!(
                out,
                "<p class=\"error-page\">Page {} of {}</p>",
                self.page + 1,
                pages.len()
            )
            .expect("String formatting");
        }
        out.push_str("<div class=\"error-actions\">");
        for button in error_buttons(page) {
            out.push_str("<div class=\"control error-button\">");
            push_preview(out, &button, ERROR_BUTTON_LENGTH);
            out.push_str("</div>");
        }
        out.push_str("</div><p class=\"modal-hint\">D-pad / Arrows Move · A / Enter Select");
        if paged {
            out.push_str(" · L / R or PgUp / PgDn Page");
        }
        out.push_str(if self.details {
            " · B / Esc Back</p></div></div>"
        } else {
            " · B / Esc Close</p></div></div>"
        });
    }
}
/// The guest's header, or "Enter text" when it gives none.
fn text_title(request: &TextInputRequest) -> String {
    if request.header.trim().is_empty() {
        "Enter text".into()
    } else {
        request.header.clone()
    }
}
/// The full-screen keyboard for the guest's text prompt, with its limits.
fn text_keyboard(request: &TextInputRequest) -> Result<Keyboard, &'static str> {
    let minimum = usize::try_from(request.min_length);
    let maximum = usize::try_from(request.max_length);
    let (Ok(minimum), Ok(maximum)) = (minimum, maximum) else {
        return Err("Invalid text length limits");
    };
    let mut editor = TextEditor::new(
        EditorOptions {
            minimum,
            maximum,
            maximum_bytes: request.max_encoded_bytes,
            utf8: request.utf8,
            password: request.password,
            mode: request.keyboard_mode,
            invalid_chars: request.invalid_chars,
            numeric_symbols: request.numeric_symbols.clone(),
            multiline: request.multiline,
            ..Default::default()
        },
        &request.initial_text,
    )?;
    if request.start_at_beginning {
        editor.edit(crate::frontend::editor::EditCommand::Home { select: false });
    }
    Ok(Keyboard::configured(
        editor,
        Labels {
            title: text_title(request),
            subtitle: request.subtitle.clone(),
            guide: request.guide.clone(),
            submit: request.submit.clone(),
        },
        super::keyboard::Options {
            allow_cancel: !request.cancel_disabled,
            text_box: request.text_box,
        },
    ))
}
fn write_body(out: &mut String, view: &AppletView) {
    out.push_str("<h1>");
    push_escaped(out, &view.title);
    out.push_str("</h1><p class=\"applet-message\">");
    push_escaped(out, &view.message);
    out.push_str("</p><div class=\"applet-actions\">");
    for label in &view.buttons {
        out.push_str("<div class=\"control\">");
        push_escaped(out, label);
        out.push_str("</div>");
    }
    out.push_str("</div>");
}

/// Columns of an error screen line (a wide grapheme counts two) and lines of
/// a page.
const ERROR_LINE_WIDTH: usize = 52;
const ERROR_LINES_PER_PAGE: usize = 6;
/// Maximum graphemes in an error screen button label.
const ERROR_BUTTON_LENGTH: usize = 24;
/// Maximum buttons on an error screen page.
const ERROR_MAX_BUTTONS: usize = 3;

/// Omits one leading line break from the page's message.
fn error_text(page: &ErrorPage) -> &str {
    page.message.strip_prefix('\n').unwrap_or(&page.message)
}
/// Prepares the page's buttons:
/// trimmed, blank ones dropped, at most three keeping the last (which
/// acknowledges), and OK when none is left.
fn error_buttons(page: &ErrorPage) -> Vec<String> {
    let mut buttons: Vec<String> = page
        .buttons
        .iter()
        .map(|button| button.trim())
        .filter(|button| !button.is_empty())
        .map(str::to_owned)
        .collect();
    if buttons.is_empty() {
        return vec!["OK".into()];
    }
    if buttons.len() > ERROR_MAX_BUTTONS {
        buttons.drain(ERROR_MAX_BUTTONS - 1..buttons.len() - 1);
    }
    buttons
}
/// The index of the page's last button.
fn last_button(page: &ErrorPage) -> usize {
    error_buttons(page).len() - 1
}
/// Splits text into lines of at most [`ERROR_LINE_WIDTH`]
/// columns, broken after the last space or wide grapheme that fits, right-
/// trimmed, with the spaces at a break not starting the next line; blank
/// lines kept; [`ERROR_LINES_PER_PAGE`] lines a page.
fn error_pages(text: &str) -> Vec<String> {
    let mut lines = Vec::new();
    for paragraph in text.replace("\r\n", "\n").replace('\r', "\n").split('\n') {
        let graphemes: Vec<&str> = paragraph.graphemes(true).collect();
        if graphemes.is_empty() {
            lines.push(String::new());
            continue;
        }
        let mut start = 0;
        while start < graphemes.len() {
            let (mut end, mut width, mut break_after) = (start, 0, None);
            while end < graphemes.len() {
                let next = grapheme_width(graphemes[end]);
                if end > start && width + next > ERROR_LINE_WIDTH {
                    break;
                }
                width += next;
                if graphemes[end].trim().is_empty() || next == 2 {
                    break_after = Some(end);
                }
                end += 1;
            }
            if end < graphemes.len()
                && let Some(after) = break_after
            {
                end = after + 1;
            }
            lines.push(graphemes[start..end].concat().trim_end().to_owned());
            start = end;
            while start < graphemes.len() && graphemes[start].trim().is_empty() {
                start += 1;
            }
        }
    }
    lines
        .chunks(ERROR_LINES_PER_PAGE)
        .map(|page| page.join("\n"))
        .collect()
}
/// Counts two columns for East Asian wide and full-width
/// characters (CJK, Hangul, kana, full-width forms, most emoji), else one.
fn grapheme_width(grapheme: &str) -> usize {
    match grapheme.chars().next().map_or(0, u32::from) {
        0x1100..=0x115f
        | 0x2e80..=0xa4cf
        | 0xac00..=0xd7a3
        | 0xf900..=0xfaff
        | 0xfe30..=0xfe4f
        | 0xff00..=0xff60
        | 0xffe0..=0xffe6
        | 0x1f300..=0x1f64f
        | 0x1f900..=0x1f9ff
        | 0x20000..=0x3fffd => 2,
        _ => 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    /// An application error with `message`, its buttons and the Details
    /// page's buttons.
    fn report(message: &str, buttons: &[&str], details: &[&str]) -> ErrorReport {
        let page = |message: &str, buttons: &[&str]| ErrorPage {
            title: String::new(),
            message: format!("\n{message}"),
            buttons: buttons.iter().map(|&b| b.into()).collect(),
        };
        ErrorReport {
            kind: ErrorKind::Application { number: 4508 },
            message: page(message, buttons),
            details: page("The details", details),
            language: "en-US".into(),
        }
    }
    /// A model with one guest request from `ask`, and the answers it got.
    fn asked<T: Cancellable + Clone>(
        ask: impl FnOnce(&GuestApplets, Reply<T>),
    ) -> (AppletModel, GuestApplets, Arc<Mutex<Vec<T>>>) {
        let mailbox = InteractiveApplets::new();
        let guest = mailbox.guest();
        let mut model = AppletModel::new(mailbox);
        let answers = Arc::new(Mutex::new(Vec::new()));
        let sink = answers.clone();
        ask(&guest, Reply::new(move |a| sink.lock().unwrap().push(a)));
        model.refresh();
        (model, guest, answers)
    }
    fn error(
        report: ErrorReport,
    ) -> (
        AppletModel,
        GuestApplets,
        Arc<Mutex<Vec<ErrorAcknowledgement>>>,
    ) {
        asked(|guest, reply| guest.provider().show_error(report, reply))
    }
    fn error_markup(model: &AppletModel) -> String {
        let mut out = String::new();
        model.write_error_screen(&mut out, model.error_screen().unwrap().1);
        out
    }

    #[test]
    fn text_stays_running_error_pauses_and_back_cancels_the_text() {
        let (mut model, guest, answer) = asked(|guest, reply| {
            guest.provider().text_input(
                TextInputRequest {
                    keyboard_mode: 0,
                    header: "Name".into(),
                    subtitle: String::new(),
                    guide: String::new(),
                    submit: "OK".into(),
                    initial_text: "secret".into(),
                    min_length: 0,
                    max_length: 20,
                    invalid_chars: 0,
                    password: true,
                    utf8: true,
                    max_encoded_bytes: 80,
                    start_at_beginning: false,
                    numeric_symbols: String::new(),
                    text_box: false,
                    multiline: false,
                    cancel_disabled: false,
                    validation_attempt: 0,
                },
                reply,
            )
        });
        assert!(!model.refresh());
        assert!(model.captures_input());
        assert!(!model.pauses_game());
        assert!(model.keyboard().is_some());
        model.act(Action::Back);
        assert_eq!(*answer.lock().unwrap(), [TextInputAnswer::Cancelled]);
        guest
            .provider()
            .show_error(report("Something failed", &["OK"], &[]), Reply::new(|_| {}));
        model.refresh();
        assert_eq!(model.presence(), Some(Presence::ErrorScreen));
        assert!(model.pauses_game());
        guest.close();
        assert!(model.refresh());
        assert!(!model.pauses_game());
    }
    #[test]
    fn guest_keyboard_honors_caret_symbols_and_disabled_cancel() {
        let request = |numeric| TextInputRequest {
            keyboard_mode: if numeric { 1 } else { 0 },
            header: String::new(),
            subtitle: String::new(),
            guide: String::new(),
            submit: String::new(),
            initial_text: "12".into(),
            min_length: 0,
            max_length: 50,
            invalid_chars: 0,
            password: false,
            utf8: true,
            max_encoded_bytes: 200,
            validation_attempt: 0,
            start_at_beginning: !numeric,
            numeric_symbols: "+".into(),
            text_box: true,
            multiline: !numeric,
            cancel_disabled: true,
        };
        for numeric in [false, true] {
            let (mut model, _guest, answers) = asked(|guest, reply| {
                guest.provider().text_input(request(numeric), reply);
            });
            model.act(Action::Back);
            assert!(answers.lock().unwrap().is_empty());
            model
                .keyboard_mut()
                .unwrap()
                .input(&Input::Text(if numeric { ".-+3" } else { "a\n" }.into()));
            model.act(Action::Submit);
            assert_eq!(
                *answers.lock().unwrap(),
                [TextInputAnswer::Accepted(
                    if numeric { "12+3" } else { "a\n12" }.into()
                )]
            );
        }
    }
    #[test]
    fn cabinet_request_is_owned_by_its_dedicated_screen() {
        let (mut model, _guest, answers) = asked(|guest, reply| {
            guest.provider().amiibo_settings(
                AmiiboSettingsRequest {
                    operation: AmiiboOperation::Format,
                    target: 1,
                    nickname: String::new(),
                    owner: String::new(),
                },
                reply,
            )
        });
        assert!(model.view().is_none());
        let (id, _) = model.cabinet_request().unwrap();
        model.answer_cabinet(id, AmiiboSettingsAnswer::Cancelled);
        assert_eq!(*answers.lock().unwrap(), [AmiiboSettingsAnswer::Cancelled]);
        assert!(!model.captures_input());
    }
    #[test]
    fn error_pages_wrap_and_paginate_mixed_width_text() {
        // Expected pages recorded from a reference implementation.
        let text = "Unable to connect to the server. Please try again later, or check the network settings of your console.\n\n接続できませんでした。しばらく待ってからもう一度お試しください。サーバーが混み合っている可能性があります。\nThe 🎮 game 🥇 reported 🪀 an error: 서버에 연결할 수 없습니다 and Supercalifragilisticexpialidociousextraordinarilylongword end.\r\nLast   line   with   spaces.";
        assert_eq!(
            error_pages(text),
            [
                "Unable to connect to the server. Please try again|later, or check the network settings of your|console.||接続できませんでした。しばらく待ってからもう一度お試|しください。サーバーが混み合っている可能性があります",
                "。|The 🎮 game 🥇 reported 🪀 an error: 서버에 연결할 수|없습니다 and|Supercalifragilisticexpialidociousextraordinarilylon|gword end.|Last   line   with   spaces.",
            ]
            .map(|page| page.replace('|', "\n"))
        );
        assert_eq!(error_pages(""), [""]);
    }
    #[test]
    fn error_buttons_keep_the_last_and_default_to_one() {
        let page = |buttons: &[&str]| ErrorPage {
            title: String::new(),
            message: String::new(),
            buttons: buttons.iter().map(|&b| b.into()).collect(),
        };
        assert_eq!(error_buttons(&page(&[])), ["OK"]);
        assert_eq!(error_buttons(&page(&["", " "])).len(), 1);
        assert_eq!(
            error_buttons(&page(&["A", " ", "B", "C", " D "])),
            ["A", "B", "D"]
        );
    }
    #[test]
    fn error_screen_focuses_last_button_and_l_r_page_text() {
        let long = "line\n".repeat(13);
        let (mut model, _guest, answers) =
            error(report(&long, &["Help", "Details", "OK"], &["OK"]));
        assert_eq!(model.selected, 2);
        assert!(model.error_paged());
        assert!(model.prompts().accepts(Action::NextGroup));
        model.act(Action::NextGroup);
        model.act(Action::NextGroup);
        model.act(Action::NextGroup);
        assert_eq!((model.page, model.selected), (2, 2), "the last page holds");
        model.act(Action::Left);
        model.act(Action::Left);
        model.act(Action::Left);
        assert_eq!(
            (model.page, model.selected),
            (2, 0),
            "Left stops on the first"
        );
        model.act(Action::Right);
        assert_eq!(model.selected, 1);
        assert!(answers.lock().unwrap().is_empty());
        assert_eq!(error_markup(&model).matches("error-button").count(), 3);
    }
    #[test]
    fn earlier_error_button_opens_details_and_back_returns() {
        let (mut model, _guest, answers) =
            error(report("Failed", &["Details", "OK"], &["Retry", "OK"]));
        assert!(!error_markup(&model).contains("error-details-label"));
        model.act(Action::Left);
        model.act(Action::Accept);
        assert!(model.details);
        assert_eq!(model.selected, 1, "Details opens on its last button");
        assert!(error_markup(&model).contains("error-details-label"));
        model.act(Action::Back);
        assert!(!model.details);
        assert_eq!(model.selected, 1);
        assert!(answers.lock().unwrap().is_empty());
        model.act(Action::Back);
        assert_eq!(answers.lock().unwrap().len(), 1, "B on the message closes");
        assert!(!model.captures_input());
    }
    #[test]
    fn any_button_on_details_and_the_last_on_the_message_close() {
        let (mut model, _guest, answers) =
            error(report("Failed", &["Details", "OK"], &["Retry", "OK"]));
        model.act(Action::Accept);
        assert_eq!(answers.lock().unwrap().len(), 1);
        let (mut model, _guest, answers) =
            error(report("Failed", &["Details", "OK"], &["Retry", "OK"]));
        model.act(Action::Left);
        model.act(Action::Accept);
        model.act(Action::Left);
        model.act(Action::Accept);
        assert_eq!(answers.lock().unwrap().len(), 1);
    }
    #[test]
    fn error_screen_covers_inline_keyboard_and_preserves_text() {
        let mailbox = InteractiveApplets::new();
        let guest = mailbox.guest();
        let mut model = AppletModel::new(mailbox);
        let mut keyboard = guest.provider().inline_keyboard(InlineKeyboardOpen {
            lib_mode: 0,
            five_plus: false,
        });
        let text = Arc::new(Mutex::new(String::new()));
        let sink = text.clone();
        let events = InlineEvents::new(move |event| {
            if let InlineKeyboardEvent::TextChanged { text, .. } = event {
                *sink.lock().unwrap() = text;
            }
        });
        keyboard.update(
            &InlineKeyboardView {
                active: true,
                ..Default::default()
            },
            &events,
        );
        model.refresh();
        model.input(&Input::Text("a👩‍🚀b".into()));
        model.act(Action::SelectLeft);
        guest
            .provider()
            .show_error(report("Something failed", &["OK"], &[]), Reply::new(|_| {}));
        model.refresh();
        assert!(
            model.inline().is_none(),
            "the error screen covers the keyboard"
        );
        assert_eq!(model.presence(), Some(Presence::ErrorScreen));
        model.act(Action::Back);
        assert_eq!(model.presence(), Some(Presence::Inline));
        model.input(&Input::Text("x".into()));
        assert_eq!(*text.lock().unwrap(), "a👩‍🚀x");
        model.act(Action::Back);
        assert!(!model.captures_input());
    }
}
