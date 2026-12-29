//! Provider contract for the user interactions of guest library applets.
//!
//! Requests and answers are plain host data; guest wire formats stay inside the
//! applets. A provider answers through a one-shot [`Reply`], either inside the
//! call (CLI) or later from any host thread (an interactive frontend). No
//! service thread waits for the answer.
use super::layers::LayerSurface;
use super::seams::AmiiboScan;
use crate::application::UserId;
use std::{
    marker::PhantomData,
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicBool, Ordering},
    },
};

/// An answer type with a defined outcome for an abandoned request.
pub trait Cancellable: Send + 'static {
    fn cancelled() -> Self;
}

/// One-shot answer channel. Dropping it without [`Reply::send`] delivers
/// `T::cancelled()`, so a closed or crashed frontend cannot hang the guest.
/// When the requesting applet session has closed, the answer is discarded.
pub struct Reply<T: Cancellable> {
    sink: Option<Box<dyn FnOnce(T) + Send>>,
    lifetime: Option<Weak<ReplyLifetime>>,
    close_listener: Option<Arc<dyn Fn() + Send + Sync>>,
    _answer: PhantomData<fn(T)>,
}
impl<T: Cancellable> Reply<T> {
    pub fn new(sink: impl FnOnce(T) + Send + 'static) -> Self {
        Self {
            sink: Some(Box::new(sink)),
            lifetime: None,
            close_listener: None,
            _answer: PhantomData,
        }
    }
    /// Tracks the requesting accessor without retaining its guest session.
    pub(crate) fn with_lifetime(mut self, lifetime: &Arc<ReplyLifetime>) -> Self {
        self.lifetime = Some(Arc::downgrade(lifetime));
        self
    }
    /// False after the requesting accessor closes. Unscoped host replies are live.
    pub fn is_live(&self) -> bool {
        self.lifetime.as_ref().is_none_or(|lifetime| {
            lifetime
                .upgrade()
                .is_some_and(|live| live.alive.load(Ordering::Acquire))
        })
    }
    /// Wakes a deferred frontend when its accessor closes. The callback may run
    /// immediately; callers must register before taking their mailbox lock.
    pub fn on_close(&mut self, callback: Arc<dyn Fn() + Send + Sync>) {
        self.close_listener = Some(callback.clone());
        if let Some(lifetime) = &self.lifetime {
            if let Some(lifetime) = lifetime.upgrade() {
                let mut listeners = lifetime.listeners.lock().unwrap();
                listeners.retain(|listener| listener.strong_count() != 0);
                let closed = !lifetime.alive.load(Ordering::Acquire);
                if !closed {
                    listeners.push(Arc::downgrade(&callback));
                }
                drop(listeners);
                if closed {
                    callback();
                }
            } else {
                callback();
            }
        }
    }
    pub fn send(mut self, answer: T) {
        if let Some(sink) = self.sink.take() {
            sink(answer);
        }
    }
}
/// Accessor-owned lifetime. Listeners are weak, so completed requests do not
/// retain frontends or accumulate live callbacks until guest shutdown.
pub(crate) struct ReplyLifetime {
    alive: AtomicBool,
    listeners: Mutex<Vec<Weak<dyn Fn() + Send + Sync>>>,
}
impl ReplyLifetime {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self {
            alive: AtomicBool::new(true),
            listeners: Mutex::new(Vec::new()),
        })
    }
    pub(crate) fn close(&self) {
        self.alive.store(false, Ordering::Release);
        let listeners = std::mem::take(&mut *self.listeners.lock().unwrap());
        for listener in listeners {
            if let Some(callback) = listener.upgrade() {
                callback();
            }
        }
    }
}
impl<T: Cancellable> Drop for Reply<T> {
    fn drop(&mut self) {
        if let Some(sink) = self.sink.take() {
            sink(T::cancelled());
        }
    }
}

/// UI interactions of the library applets.
///
/// Every method is called with the requesting applet's session lock held. It
/// must not block: answer inside the call or later through the [`Reply`]. A
/// frontend that waits for a thread which draws the applet's indirect layer
/// (or otherwise enters the session) would deadlock.
pub trait AppletProvider: Send + Sync {
    fn select_user(&self, request: UserSelectRequest, reply: Reply<UserSelection>);
    fn controller_support(
        &self,
        request: ControllerSupportRequest,
        reply: Reply<ControllerSupportAnswer>,
    );
    fn text_input(&self, request: TextInputRequest, reply: Reply<TextInputAnswer>);
    /// Opens the frontend of one inline (background) software keyboard. The
    /// frontend lives until the guest finalizes the keyboard or closes the applet.
    fn inline_keyboard(&self, request: InlineKeyboardOpen) -> Box<dyn InlineKeyboardFrontend>;
    fn show_error(&self, report: ErrorReport, reply: Reply<ErrorAcknowledgement>);
    fn web_session(&self, request: WebRequest, reply: Reply<WebExit>);
    fn amiibo_settings(&self, request: AmiiboSettingsRequest, reply: Reply<AmiiboSettingsAnswer>);
    /// The cabinet applet waits for an amiibo scan. A notification only: the
    /// scan arrives through the NFP owner.
    fn amiibo_scan_prompt(&self) {}
    /// The frontend creates users for the guest (the user creator and Select
    /// a user's Add user), so applications may ask for registration.
    fn creates_users(&self) -> bool {
        false
    }
}

/// What the guest's user selection applet asks for (libnx `PselUiMode`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UserSelectMode {
    /// Select a user.
    Select,
    /// Create a user and answer with it.
    Create,
    /// Change this user's picture.
    IconEditor(UserId),
    /// Change this user's name.
    NicknameEditor(UserId),
}
/// A user selection request, as the guest's `PselUiSettings` give it. Modes
/// without a screen never reach the provider: the applet answers them with
/// the user the running game started with.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UserSelectRequest {
    pub mode: UserSelectMode,
    /// Users the game does not accept (selection only).
    pub invalid_users: Vec<UserId>,
    /// Selection offers adding a user.
    pub permit_creation: bool,
    /// Selection offers Skip, which answers with no user.
    pub show_skip: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UserSelection {
    /// The chosen user; for the creator the new user, for an editor the edited one.
    Selected(UserId),
    Skipped,
    Cancelled,
}
impl Cancellable for UserSelection {
    fn cancelled() -> Self {
        Self::Cancelled
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ControllerSupportRequest {
    /// Player range, clamped to 1..1 in single mode.
    pub min_players: i32,
    pub max_players: i32,
    pub single_mode: bool,
    /// HID `NpadStyleTag` bits the game accepts.
    pub supported_styles: u32,
    pub supported_players: Vec<u32>,
    pub docked: bool,
    /// Each slot's identification colour, RGBA with R in the low byte; empty
    /// when the game did not enable them.
    pub identification_colors: Vec<u32>,
    /// Each slot's explanation text; empty when the game did not enable them.
    pub explain_texts: Vec<String>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControllerSupportAnswer {
    /// The player continued once the chosen controllers play and the game's
    /// input has been updated; the applet validates once more and reports it.
    Continued,
    /// Legacy noninteractive dismissal: retain the configured provider behavior.
    Dismissed,
    /// The player cancelled without claiming a valid controller assignment.
    Cancelled,
}
impl Cancellable for ControllerSupportAnswer {
    fn cancelled() -> Self {
        Self::Cancelled
    }
}

/// A foreground software keyboard request. Lengths count UTF-16 code units, as
/// the guest does; the guest's values are passed unvalidated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextInputRequest {
    /// Guest `KeyboardMode` (0 default, 1 numeric, 2 ASCII, ...).
    pub keyboard_mode: u32,
    /// Header, subtitle and guide with guest control codes removed.
    pub header: String,
    pub subtitle: String,
    pub guide: String,
    /// The guest's submit label, or "OK" when it is empty or blank.
    pub submit: String,
    pub initial_text: String,
    pub start_at_beginning: bool,
    pub numeric_symbols: String,
    /// A larger entry field, independently of whether newlines are allowed.
    pub text_box: bool,
    pub multiline: bool,
    pub cancel_disabled: bool,
    pub min_length: i32,
    /// The guest's maximum, or 100 when the guest sends 0.
    pub max_length: i32,
    /// Guest `InvalidCharFlags`: characters the game does not accept (bit 1
    /// space, 2 `@`, 3 `%`, 4 `/`, 5 `\`, 6 numbers, 7 download code, 8 user name).
    pub invalid_chars: u32,
    pub password: bool,
    /// Encoding and payload capacity of the response storage.
    pub utf8: bool,
    pub max_encoded_bytes: usize,
    /// Reserved for guest revalidation; the current service sends zero.
    pub validation_attempt: u32,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TextInputAnswer {
    Accepted(String),
    Cancelled,
}
impl Cancellable for TextInputAnswer {
    fn cancelled() -> Self {
        Self::Cancelled
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    Common { module: u32, description: u32 },
    Application { number: u32 },
}
/// One page of the error screen.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ErrorPage {
    /// The page title, such as `Error Code: 2002-0001` or `Details: ...`.
    pub title: String,
    /// Starts with a line break.
    pub message: String,
    /// Empty when the system archive has no button text.
    pub buttons: Vec<String>,
}
/// An error the guest shows: its message page and the Details page an
/// earlier button of the message opens. The frontend moves between the two
/// and acknowledges once.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ErrorReport {
    pub kind: ErrorKind,
    pub message: ErrorPage,
    pub details: ErrorPage,
    /// Message archive language key, such as `en-US`.
    pub language: String,
}
/// The error screen closed; the error applet has no reply for the game.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ErrorAcknowledgement;
impl Cancellable for ErrorAcknowledgement {
    fn cancelled() -> Self {
        Self
    }
}

/// Browser shim kinds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WebShim {
    Shop,
    Login,
    Offline,
    Share,
    Web,
    Wifi,
    Lobby,
    /// Any other value, kept as the guest sent it.
    Unknown(u32),
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WebRequest {
    pub shim: WebShim,
    pub applet_version: u32,
    /// The last `InitialURL` argument.
    pub url: Option<String>,
    /// The last `DocumentPath` argument.
    pub document_path: Option<String>,
}
/// Exit reasons the browser applet reports to the guest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WebExitReason {
    ExitButton = 0,
    BackButton = 1,
    Requested = 2,
    LastUrl = 3,
    ErrorDialog = 7,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WebExit {
    pub reason: WebExitReason,
    /// With a last URL, the applet adds the `LastUrl`/`LastUrlSize` outputs.
    pub last_url: Option<String>,
}
impl Cancellable for WebExit {
    fn cancelled() -> Self {
        Self {
            reason: WebExitReason::ExitButton,
            last_url: None,
        }
    }
}

/// The cabinet applet's requested figure operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AmiiboOperation {
    NicknameAndOwner,
    EraseGameData,
    Restore,
    Format,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AmiiboSettingsRequest {
    pub operation: AmiiboOperation,
    pub target: u64,
    pub nickname: String,
    pub owner: String,
}
impl AmiiboSettingsRequest {
    pub const MAX_NICKNAME_LENGTH: usize = 10;
    pub const MAX_NICKNAME_BYTES: usize = 40;
    pub fn clamp_nickname(text: &str) -> String {
        let mut result = String::new();
        let mut units = 0;
        for character in text.chars() {
            if units + character.len_utf16() > Self::MAX_NICKNAME_LENGTH
                || result.len() + character.len_utf8() > Self::MAX_NICKNAME_BYTES
            {
                break;
            }
            units += character.len_utf16();
            result.push(character);
        }
        result
    }
}
/// Cancellation leaves tag storage and the NFC search unchanged.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AmiiboSettingsAnswer {
    Cancelled,
    Done {
        figure: String,
        nickname: Option<String>,
    },
    Failed,
    Renamed {
        nickname: String,
    },
}
impl Cancellable for AmiiboSettingsAnswer {
    fn cancelled() -> Self {
        Self::Cancelled
    }
}

/// The guest's inline keyboard start argument.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InlineKeyboardOpen {
    pub lib_mode: u8,
    pub five_plus: bool,
}

/// The inline protocol carries at most this many UTF-16 units in either encoding.
const INLINE_KEYBOARD_MAX_LENGTH: usize = 500;

/// Appearance options of the latest guest calc that carried them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct InlineKeyboardAppearance {
    /// Guest `KeyboardMode`.
    pub keyboard_mode: u32,
    pub ok_text: String,
    pub min_length: i32,
    pub max_length: i32,
    pub cancel_disabled: bool,
    pub numeric_symbols: String,
    pub new_line: bool,
    /// Guest `InvalidCharFlags`, as in [`TextInputRequest::invalid_chars`].
    pub invalid_chars: u32,
}

impl InlineKeyboardAppearance {
    /// The guest's maximum within the text capacity; nonpositive values use that capacity.
    pub fn maximum_length(&self) -> usize {
        usize::try_from(self.max_length)
            .ok()
            .filter(|&maximum| maximum > 0)
            .map_or(INLINE_KEYBOARD_MAX_LENGTH, |maximum| {
                maximum.min(INLINE_KEYBOARD_MAX_LENGTH)
            })
    }
}

/// What an inline keyboard frontend shows.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct InlineKeyboardView {
    pub text: String,
    /// Cursor position in characters (Unicode scalar values) from the start.
    pub cursor: usize,
    /// The keyboard is shown and accepts edits and decisions.
    pub active: bool,
    /// The guest receives UTF-8 rather than UTF-16 strings.
    pub utf8: bool,
    pub appearance: InlineKeyboardAppearance,
}

/// Frontend input to an inline keyboard.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InlineKeyboardEvent {
    /// The edited text and the cursor position in characters.
    TextChanged {
        text: String,
        cursor: usize,
    },
    DecidedEnter,
    DecidedCancel,
}

/// Sink for frontend input. Clonable and usable from any thread; events reach
/// the keyboard in order and are ignored while it is not active or after the
/// applet closed.
#[derive(Clone)]
pub struct InlineEvents {
    sink: Arc<dyn Fn(InlineKeyboardEvent) + Send + Sync>,
}
impl InlineEvents {
    pub fn new(sink: impl Fn(InlineKeyboardEvent) + Send + Sync + 'static) -> Self {
        Self {
            sink: Arc::new(sink),
        }
    }
    pub fn change_text(&self, text: &str, cursor: usize) {
        (self.sink)(InlineKeyboardEvent::TextChanged {
            text: text.to_owned(),
            cursor,
        });
    }
    pub fn decide_enter(&self) {
        (self.sink)(InlineKeyboardEvent::DecidedEnter);
    }
    pub fn decide_cancel(&self) {
        (self.sink)(InlineKeyboardEvent::DecidedCancel);
    }
}

/// The frontend of one inline software keyboard: it supplies the text, cursor
/// and decisions and may draw the keyboard.
///
/// Both methods run under the applet session lock: `update` on the guest's
/// service thread, `draw` on the VI thread that maps the indirect layer. They
/// must not block. Posting through [`InlineEvents`] from inside them is safe;
/// the events are applied after the current operation.
pub trait InlineKeyboardFrontend: Send {
    /// The shown text, cursor or visibility changed.
    fn update(&mut self, view: &InlineKeyboardView, events: &InlineEvents);
    /// Optional drawing into the guest's indirect layer: `pixels` is the
    /// A8B8G8R8 image, `surface.pitch` bytes per row, already cleared to
    /// transparent.
    fn draw(&mut self, _surface: &LayerSurface, _pixels: &mut [u8]) {}
}

/// A provider or seam answer as delivered back to the requesting applet.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProviderAnswer {
    UserSelection(UserSelection),
    ControllerSupport(ControllerSupportAnswer),
    TextInput(TextInputAnswer),
    Error(ErrorAcknowledgement),
    Web(WebExit),
    AmiiboSettings(AmiiboSettingsAnswer),
    AmiiboScan(AmiiboScan),
    InlineKeyboard(InlineKeyboardEvent),
}
macro_rules! answer_from {
    ($($variant:ident($answer:ty)),* $(,)?) => {$(
        impl From<$answer> for ProviderAnswer {
            fn from(answer: $answer) -> Self {
                Self::$variant(answer)
            }
        }
    )*};
}
answer_from!(
    UserSelection(UserSelection),
    ControllerSupport(ControllerSupportAnswer),
    TextInput(TextInputAnswer),
    Error(ErrorAcknowledgement),
    Web(WebExit),
    AmiiboSettings(AmiiboSettingsAnswer),
    AmiiboScan(AmiiboScan),
);

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    #[test]
    fn dropped_reply_delivers_the_cancel_outcome_once() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let sink = seen.clone();
        drop(Reply::<WebExit>::new(move |answer| {
            sink.lock().unwrap().push(answer)
        }));
        let sink = seen.clone();
        Reply::<WebExit>::new(move |answer| sink.lock().unwrap().push(answer)).send(WebExit {
            reason: WebExitReason::LastUrl,
            last_url: Some("https://example.invalid/".into()),
        });
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[0], WebExit::cancelled());
        assert_eq!(seen[1].reason, WebExitReason::LastUrl);
    }
}
