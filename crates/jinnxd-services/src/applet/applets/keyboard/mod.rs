//! Software keyboard applet.
//!
//! Foreground mode asks the provider for one text and answers through the
//! normal (and, with `CheckText`, interactive) output. Inline mode runs the
//! request/response state machine on the interactive channels; an
//! [`InlineKeyboardFrontend`] shows the keyboard, reads its input and draws it.
use super::super::{
    layers::LayerSurface,
    library::engine::{AppletIo, LibraryApplet},
    provider::{
        InlineEvents, InlineKeyboardAppearance, InlineKeyboardEvent, InlineKeyboardFrontend,
        InlineKeyboardOpen, InlineKeyboardView, ProviderAnswer, TextInputAnswer, TextInputRequest,
    },
};
use crate::application::wire;
use jinnxd_ipc::ServiceFault;
use responses::InlineState;
use types::{Calc, KeyboardConfig, calc_flags, lossy, strip_control_codes};

mod responses;
#[cfg(test)]
mod tests;
mod types;

/// User word count above which `SetUserWordInfo` data is logged as invalid.
const MAX_USER_WORDS: i32 = 0x1388;

pub(crate) struct SoftwareKeyboard {
    mode: Mode,
}
enum Mode {
    NotStarted,
    Foreground(Box<Foreground>),
    Inline(Box<Inline>),
}
impl SoftwareKeyboard {
    pub(crate) fn new() -> Self {
        Self {
            mode: Mode::NotStarted,
        }
    }
}

impl LibraryApplet for SoftwareKeyboard {
    fn start(&mut self, io: &mut AppletIo<'_>) -> Result<u32, ServiceFault> {
        let launch = io.require_normal()?;
        let config = io.require_normal()?;
        if config.len() == types::INITIALIZE_SIZE {
            self.mode = Mode::Inline(Box::new(Inline::start(&config, io)));
            return Ok(0);
        }
        let cancel_disabled = types::cancel_disabled(&launch, &config);
        let config = if config.len() < types::CONFIG_SIZE {
            log::error!(
                target: "ServiceAm",
                "Start: SoftwareKeyboardConfig size mismatch. Expected {:x}. Got {:x}",
                types::CONFIG_SIZE,
                config.len()
            );
            KeyboardConfig::default()
        } else {
            KeyboardConfig::parse(&config)
        };
        let work_buffer = io.pop_normal();
        if work_buffer.is_none() {
            log::error!(target: "ServiceAm", "Start: SwKbd Transfer Memory is null");
        }
        let foreground = Foreground::start(config, work_buffer.as_deref(), cancel_disabled, io)?;
        self.mode = Mode::Foreground(Box::new(foreground));
        Ok(0)
    }

    fn interactive(&mut self, io: &mut AppletIo<'_>) -> Result<(), ServiceFault> {
        let data = io
            .pop_interactive()
            .ok_or_else(|| wire::native("software keyboard interactive input queue is empty"))?;
        match &mut self.mode {
            Mode::Foreground(foreground) => foreground.interactive(io),
            Mode::Inline(inline) => inline.request(&data, io),
            Mode::NotStarted => Ok(()),
        }
    }

    fn answer(
        &mut self,
        answer: ProviderAnswer,
        io: &mut AppletIo<'_>,
    ) -> Result<(), ServiceFault> {
        match (&mut self.mode, answer) {
            (Mode::Foreground(foreground), ProviderAnswer::TextInput(answer)) => {
                foreground.answer(answer, io)
            }
            (Mode::Inline(inline), ProviderAnswer::InlineKeyboard(event)) => {
                inline.event(event, io);
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// Draws only while the inline frontend exists. The image is cleared
    /// first, so where the frontend draws nothing it stays fully transparent
    /// and the game's own interface shows through.
    fn draw(&mut self, surface: &LayerSurface, pixels: &mut [u8]) -> bool {
        let Mode::Inline(inline) = &mut self.mode else {
            return false;
        };
        let Some(frontend) = inline.frontend.as_mut() else {
            return false;
        };
        if surface.pitch == 0 {
            return false;
        }
        // Only whole rows are written: pitch * (size / pitch) bytes.
        let extent =
            (surface.pitch as usize * (surface.size / surface.pitch) as usize).min(pixels.len());
        let image = &mut pixels[..extent];
        image.fill(0);
        frontend.draw(surface, image);
        true
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ForegroundState {
    /// Waiting for the provider.
    Ready,
    ValidationPending,
    Complete,
}

struct Foreground {
    config: KeyboardConfig,
    utf8: bool,
    initial_text: Option<Vec<u16>>,
    state: ForegroundState,
    text: Vec<u16>,
    accepted: bool,
}
impl Foreground {
    /// Reads the configuration and initial text and asks the provider for the
    /// text.
    fn start(
        mut config: KeyboardConfig,
        work_buffer: Option<&[u8]>,
        cancel_disabled: bool,
        io: &mut AppletIo<'_>,
    ) -> Result<Self, ServiceFault> {
        // The initial text is UTF-16 in the work buffer; the length counts code units.
        let initial_text = match work_buffer {
            Some(buffer) if config.initial_string_length > 0 => {
                let offset = usize::try_from(config.initial_string_offset).ok();
                let bytes = offset.and_then(|offset| {
                    let length =
                        usize::try_from(config.initial_string_length.checked_mul(2)?).ok()?;
                    buffer.get(offset..offset.checked_add(length)?)
                });
                let bytes = bytes.ok_or_else(|| {
                    wire::native("software keyboard initial text lies outside the work buffer")
                })?;
                let units: Vec<u16> = bytes
                    .chunks_exact(2)
                    .map(|unit| u16::from_le_bytes([unit[0], unit[1]]))
                    .collect();
                // Decoding replaces lone surrogates.
                Some(lossy(&units).encode_utf16().collect())
            }
            _ => None,
        };
        if config.string_length_max == 0 {
            config.string_length_max = 100;
        }
        let text = |field: &Option<Vec<u16>>| field.as_deref().map(lossy).unwrap_or_default();
        let stripped = |field: &Option<Vec<u16>>| text(&field.as_deref().map(strip_control_codes));
        let submit = match &config.submit_text {
            Some(units) if !lossy(units).chars().all(char::is_whitespace) => lossy(units),
            _ => "OK".to_owned(),
        };
        let text_box = config.string_length_max > 32 || config.input_form_mode == 1;
        let request = TextInputRequest {
            keyboard_mode: config.mode,
            header: stripped(&config.header_text),
            subtitle: stripped(&config.subtitle_text),
            guide: stripped(&config.guide_text),
            submit,
            initial_text: initial_text.as_deref().map(lossy).unwrap_or_default(),
            start_at_beginning: config.initial_cursor_position == 0,
            numeric_symbols: config.numeric_symbols.clone(),
            text_box,
            multiline: text_box && config.use_new_line,
            cancel_disabled,
            min_length: config.string_length_min,
            max_length: config.string_length_max,
            invalid_chars: config.invalid_char_flag,
            password: config.password_mode == 1,
            utf8: config.use_utf8,
            max_encoded_bytes: if config.check_text {
                0x7D4 - 8
            } else {
                0x7D8 - 4
            },
            validation_attempt: 0,
        };
        let foreground = Self {
            utf8: config.use_utf8,
            config,
            initial_text,
            state: ForegroundState::Ready,
            text: Vec::new(),
            accepted: false,
        };
        io.context().provider.text_input(request, io.reply());
        Ok(foreground)
    }

    /// Handles the provider's answer. A cancel carries the initial text. Text
    /// shorter than the minimum length cancels instead of being padded.
    fn answer(
        &mut self,
        answer: TextInputAnswer,
        io: &mut AppletIo<'_>,
    ) -> Result<(), ServiceFault> {
        if self.state != ForegroundState::Ready {
            return Ok(());
        }
        let initial = || self.initial_text.clone().unwrap_or_default();
        let min = self.config.string_length_min;
        (self.accepted, self.text) = match answer {
            TextInputAnswer::Accepted(text) => {
                let units: Vec<u16> = text.encode_utf16().collect();
                if (units.len() as i64) < i64::from(min) {
                    log::warn!(
                        target: "ServiceAm",
                        "ExecuteForegroundKeyboard: Text of {} UTF-16 units is shorter than the minimum length {min}; cancelling",
                        units.len()
                    );
                    (false, initial())
                } else {
                    (true, units)
                }
            }
            TextInputAnswer::Cancelled => (false, initial()),
        };
        let max = self.config.string_length_max;
        if self.text.len() as i64 > i64::from(max) {
            let max = usize::try_from(max).map_err(|_| {
                wire::native(format!(
                    "software keyboard maximum length {max} is negative"
                ))
            })?;
            self.text.truncate(max);
        }
        if self.config.check_text {
            // The game validates the text first and answers on the interactive channel.
            self.state = ForegroundState::ValidationPending;
            io.push_interactive(responses::foreground(
                &self.text,
                self.utf8,
                self.accepted,
                true,
            )?);
        } else {
            self.state = ForegroundState::Complete;
            self.push_result(io)?;
        }
        Ok(())
    }

    /// The game's answer to the text sent for validation. Its verdict is not
    /// read: the text is returned as accepted and the player is not asked again.
    fn interactive(&mut self, io: &mut AppletIo<'_>) -> Result<(), ServiceFault> {
        match self.state {
            ForegroundState::ValidationPending => {
                self.push_result(io)?;
                self.state = ForegroundState::Complete;
                Ok(())
            }
            ForegroundState::Complete => self.push_result(io),
            ForegroundState::Ready => Err(wire::native(
                "software keyboard got interactive data before the text was entered",
            )),
        }
    }

    fn push_result(&self, io: &mut AppletIo<'_>) -> Result<(), ServiceFault> {
        io.push_normal(responses::foreground(
            &self.text,
            self.utf8,
            self.accepted,
            false,
        )?);
        io.complete();
        Ok(())
    }
}

/// The player's decision in a frontend update.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Decision {
    NotSet,
    Accept,
    Cancel,
}

struct Inline {
    state: InlineState,
    text: Vec<u16>,
    cursor: i32,
    utf8: bool,
    appearance: InlineKeyboardAppearance,
    /// Shows the keyboard, reads its input and draws it; dropped on `Finalize`.
    frontend: Option<Box<dyn InlineKeyboardFrontend>>,
    events: InlineEvents,
}
impl Inline {
    fn start(initialize: &[u8], io: &mut AppletIo<'_>) -> Self {
        let open = InlineKeyboardOpen {
            lib_mode: initialize[4],
            five_plus: initialize[5] != 0,
        };
        let post = io.poster();
        Self {
            state: InlineState::Uninitialized,
            text: Vec::new(),
            cursor: 0,
            utf8: false,
            appearance: InlineKeyboardAppearance::default(),
            frontend: Some(io.context().provider.inline_keyboard(open)),
            events: InlineEvents::new(move |event| post(ProviderAnswer::InlineKeyboard(event))),
        }
    }

    /// The keyboard is on screen and takes input: from appearing until it
    /// starts disappearing.
    fn active(&self) -> bool {
        (InlineState::Appearing..InlineState::Disappearing).contains(&self.state)
    }

    /// Shows the current text, cursor and appearance to the frontend.
    fn refresh(&mut self) {
        let cursor = usize::try_from(self.cursor)
            .unwrap_or(0)
            .min(self.text.len());
        let view = InlineKeyboardView {
            text: lossy(&self.text),
            cursor: char::decode_utf16(self.text[..cursor].iter().copied()).count(),
            active: self.active(),
            utf8: self.utf8,
            appearance: self.appearance.clone(),
        };
        if let Some(frontend) = self.frontend.as_mut() {
            frontend.update(&view, &self.events);
        }
    }

    fn push_changed_string(&self, io: &mut AppletIo<'_>) {
        io.push_interactive(responses::changed_string(
            &self.text,
            self.cursor as u32,
            self.state,
            self.utf8,
        ));
    }

    /// Handles one inline request. State changes are signalled only on
    /// `Finalize`: the inline keyboard keeps running in the background.
    fn request(&mut self, data: &[u8], io: &mut AppletIo<'_>) -> Result<(), ServiceFault> {
        let Some((request, body)) = data.split_first_chunk::<4>() else {
            return Err(wire::native(
                "software keyboard inline request is shorter than its request code",
            ));
        };
        let request = Request(u32::from_le_bytes(*request));
        log::debug!(
            target: "ServiceAm",
            "OnBackgroundInteractiveData: Keyboard received command {request} in state {}",
            self.state
        );
        match request {
            Request::USE_CHANGED_STRING_V2 => log::warn!(
                target: "Stub::ServiceAm",
                "OnBackgroundInteractiveData: Inline keyboard request UseChangedStringV2"
            ),
            Request::USE_MOVED_CURSOR_V2 => log::warn!(
                target: "Stub::ServiceAm",
                "OnBackgroundInteractiveData: Inline keyboard request UseMovedCursorV2"
            ),
            Request::SET_USER_WORD_INFO => {
                check_user_words(body);
                io.push_interactive(responses::released_user_word_info(self.state));
            }
            // Valid dictionaries are accepted and not used.
            Request::SET_CUSTOMIZE_DIC if body.len() != types::CUSTOMIZE_DIC_SIZE => log::warn!(
                target: "ServiceAm",
                "OnBackgroundInteractiveData: Received invalid Software Keyboard Customize Dic of {} bytes",
                body.len()
            ),
            Request::SET_CUSTOMIZED_DICTIONARIES if body.len() != types::DICT_SET_SIZE => {
                log::warn!(
                    target: "ServiceAm",
                    "OnBackgroundInteractiveData: Received invalid Software Keyboard DictSet of {} bytes",
                    body.len()
                )
            }
            Request::SET_CUSTOMIZE_DIC | Request::SET_CUSTOMIZED_DICTIONARIES => {}
            Request::CALC => self.calc(body, io)?,
            Request::FINALIZE => {
                log::debug!(target: "ServiceAm", "DestroyFrontend: Destroying software keyboard frontend");
                self.frontend = None;
                // The game waits for the state change after finalizing.
                self.state = InlineState::Uninitialized;
                io.complete();
            }
            _ => {
                log::warn!(
                    target: "ServiceAm",
                    "OnBackgroundInteractiveData: Invalid Software Keyboard request {request} during state {}",
                    self.state
                );
                io.push_interactive(responses::default(self.state));
            }
        }
        Ok(())
    }
    /// The `Calc` request: configuration changes and commands masked by its flags.
    fn calc(&mut self, body: &[u8], io: &mut AppletIo<'_>) -> Result<(), ServiceFault> {
        let calc = Calc::parse(body).unwrap_or_else(|| {
            log::error!(
                target: "ServiceAm",
                "OnBackgroundInteractiveData: Received invalid Software Keyboard Calc of {} bytes",
                body.len()
            );
            Calc::default()
        });
        let mut update_text = false;
        if calc.flags & calc_flags::INITIALIZE != 0 {
            io.push_interactive(responses::finished_initialize(self.state));
            self.state = InlineState::Initialized;
        }
        if calc.flags & calc_flags::SET_CURSOR_POS != 0 {
            self.cursor = calc.cursor_pos;
            update_text = true;
            log::debug!(
                target: "ServiceAm",
                "OnBackgroundInteractiveData: Cursor position set to {}",
                self.cursor
            );
        }
        if calc.flags & calc_flags::SET_INPUT_TEXT != 0 {
            self.text = calc.input_text;
            self.cursor = self.text.len() as i32;
            update_text = true;
            log::debug!(
                target: "ServiceAm",
                "OnBackgroundInteractiveData: Input text set to {}",
                lossy(&self.text)
            );
        }
        if calc.flags & calc_flags::SET_UTF8_MODE != 0 {
            // Turning UTF-8 off selects the UTF-16 responses.
            self.utf8 = calc.use_utf8;
            log::debug!(
                target: "ServiceAm",
                "OnBackgroundInteractiveData: Responses use {}",
                if self.utf8 { "UTF-8" } else { "UTF-16" }
            );
        }
        if calc.flags & calc_flags::APPEAR != 0 {
            // Appearance belongs to the frontend; the guest selects the editable limits.
            self.appearance = InlineKeyboardAppearance {
                keyboard_mode: calc.appear.keyboard_mode,
                ok_text: lossy(&calc.appear.ok_text),
                min_length: calc.appear.text_min_length,
                max_length: calc.appear.text_max_length,
                cancel_disabled: calc.appear.cancel_button_disabled,
                numeric_symbols: calc.appear.numeric_symbols,
                new_line: calc.appear.use_new_line,
                invalid_chars: calc.appear.invalid_chars,
            };
        }
        let must_show = calc.flags & calc_flags::MUST_SHOW != 0;
        if (update_text || must_show) && self.frontend.is_none() {
            // After `Finalize` there is no frontend to update or show: the
            // request faults, a show request after logging its activation.
            if !update_text {
                log::debug!(target: "ServiceAm", "ActivateFrontend: Activating software keyboard frontend");
            }
            return Err(wire::native(
                "software keyboard request needs the frontend after Finalize",
            ));
        }
        if must_show {
            log::debug!(target: "ServiceAm", "ActivateFrontend: Activating software keyboard frontend");
            self.state = InlineState::Shown;
        }
        if update_text || must_show {
            self.refresh();
        }
        if must_show {
            self.push_changed_string(io);
        }
        io.push_interactive(responses::default(self.state));
        Ok(())
    }

    /// Frontend input: text changes and the player's decision. Nothing is
    /// processed while the keyboard is not active.
    fn event(&mut self, event: InlineKeyboardEvent, io: &mut AppletIo<'_>) {
        if !self.active() {
            return;
        }
        match event {
            InlineKeyboardEvent::TextChanged { text, cursor } => {
                let mut units: Vec<u16> = text.encode_utf16().collect();
                let mut cursor: usize = text.chars().take(cursor).map(char::len_utf16).sum();
                let maximum = self.appearance.maximum_length();
                let truncated = units.len() > maximum;
                if truncated {
                    units.truncate(maximum);
                    if units
                        .last()
                        .is_some_and(|unit| (0xd800..=0xdbff).contains(unit))
                    {
                        units.pop();
                    }
                    cursor = cursor.min(units.len());
                }
                self.text = units;
                self.cursor = cursor as i32;
                if truncated {
                    self.refresh();
                }
                self.push_updated_state(Decision::NotSet, io);
            }
            InlineKeyboardEvent::DecidedEnter => self.push_updated_state(Decision::Accept, io),
            InlineKeyboardEvent::DecidedCancel => self.push_updated_state(Decision::Cancel, io),
        }
    }

    /// Sends a frontend update to the game: the changed text, or the decision
    /// followed by the return to `Initialized`.
    fn push_updated_state(&mut self, decision: Decision, io: &mut AppletIo<'_>) {
        if decision == Decision::NotSet {
            log::debug!(
                target: "ServiceAm",
                "PushUpdatedState: Updating keyboard text to {} and cursor position to {}",
                lossy(&self.text),
                self.cursor
            );
            self.push_changed_string(io);
            return;
        }
        log::debug!(target: "ServiceAm", "DeactivateFrontend: Deactivating software keyboard frontend");
        self.state = InlineState::Disappearing;
        self.refresh();
        if decision == Decision::Accept {
            log::debug!(
                target: "ServiceAm",
                "PushUpdatedState: Sending keyboard OK with text {}",
                lossy(&self.text)
            );
            io.push_interactive(responses::decided_enter(&self.text, self.state, self.utf8));
        } else {
            log::debug!(target: "ServiceAm", "PushUpdatedState: Sending keyboard Cancel");
            io.push_interactive(responses::decided_cancel(self.state));
        }
        io.push_interactive(responses::default(self.state));
        log::debug!(
            target: "ServiceAm",
            "PushUpdatedState: Resetting state of the keyboard to {}",
            self.state
        );
        self.state = InlineState::Initialized;
        io.push_interactive(responses::default(self.state));
    }
}

/// An inline keyboard request code; undefined values remain representable.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Request(u32);
impl Request {
    const FINALIZE: Self = Self(0x4);
    const SET_USER_WORD_INFO: Self = Self(0x6);
    const SET_CUSTOMIZE_DIC: Self = Self(0x7);
    const CALC: Self = Self(0xA);
    const SET_CUSTOMIZED_DICTIONARIES: Self = Self(0xB);
    const USE_CHANGED_STRING_V2: Self = Self(0xD);
    const USE_MOVED_CURSOR_V2: Self = Self(0xE);
}
/// The request's name, or the number when undefined.
impl std::fmt::Display for Request {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let name = match self.0 {
            0x4 => "Finalize",
            0x6 => "SetUserWordInfo",
            0x7 => "SetCustomizeDic",
            0xA => "Calc",
            0xB => "SetCustomizedDictionaries",
            0xC => "UnsetCustomizedDictionaries",
            0xD => "UseChangedStringV2",
            0xE => "UseMovedCursorV2",
            other => return write!(f, "{other}"),
        };
        f.write_str(name)
    }
}

/// Checks `SetUserWordInfo` data and logs invalid data; the words are not used.
fn check_user_words(body: &[u8]) {
    let Some((count, words)) = body.split_first_chunk::<4>() else {
        log::warn!(
            target: "ServiceAm",
            "OnBackgroundInteractiveData: Received invalid Software Keyboard User Word Info of {} bytes",
            body.len()
        );
        return;
    };
    let count = i32::from_le_bytes(*count);
    if count > MAX_USER_WORDS {
        log::warn!(
            target: "ServiceAm",
            "OnBackgroundInteractiveData: Received {count} User Words but the maximum is {MAX_USER_WORDS}"
        );
    } else if i64::from(count.wrapping_mul(types::USER_WORD_SIZE as i32)) != words.len() as i64 {
        log::warn!(
            target: "ServiceAm",
            "OnBackgroundInteractiveData: Received invalid Software Keyboard User Word Info data of {} bytes for {count} words",
            words.len()
        );
    }
}
