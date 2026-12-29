//! Keyboard keys docked over a running game, with a character count and no
//! text field because the game draws its own.
use super::{
    keys::{self, Ending, Key, Typing},
    write_status,
};
use crate::{
    frontend::editor::{EditorOptions, TextEditor},
    input::Input,
    ui::{
        input::Action,
        markup::{preview, push_escaped},
        prompts::Prompts,
    },
};
use jinnxd_services::applet::provider::InlineKeyboardView;

/// Graphemes the OK key and the hint show of the game's OK label.
const LABEL_PREVIEW: usize = 16;
/// The guest's response capacity in bytes for UTF-8 and UTF-16 text.
const UTF8_BYTES: usize = 0x7d4;
const UTF16_BYTES: usize = 0x3ec;

/// What the game hears of the player's input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::ui) enum Report {
    /// The text or the cursor changed; the cursor counts characters.
    Changed {
        text: String,
        cursor: usize,
    },
    Enter,
    Cancel,
}

pub(in crate::ui) struct InlineKeyboard {
    editor: TextEditor,
    /// The OK key's label.
    ok: String,
    cancel: bool,
    typing: Typing,
}
impl InlineKeyboard {
    pub(in crate::ui) fn new(view: &InlineKeyboardView) -> Self {
        let mut keyboard = Self {
            editor: editor(view),
            ok: String::new(),
            cancel: true,
            typing: Typing::default(),
        };
        keyboard.follow(view);
        keyboard
    }
    /// The game's latest view: new options replace the editor and keep the
    /// focus where the keys allow; text or a cursor the game set replaces
    /// the editor's and ends selecting. The editor's own edits come back as
    /// the same text and change nothing.
    pub(in crate::ui) fn follow(&mut self, view: &InlineKeyboardView) {
        let appearance = &view.appearance;
        self.ok = if appearance.ok_text.trim().is_empty() {
            "Done".into()
        } else {
            appearance.ok_text.clone()
        };
        self.cancel = !appearance.cancel_disabled;
        if options(view) != *self.editor.options() {
            self.editor = editor(view);
            self.typing.focus = self.typing.focus.min(self.keys().len() - 1);
        } else if self.editor.text() != view.text || self.editor.cursor_scalar() != view.cursor {
            self.editor.set_text(&view.text, view.cursor);
            self.typing.selecting = false;
        }
    }
    pub(in crate::ui) fn composing(&self) -> bool {
        self.editor.composing()
    }
    /// The full-screen keyboard's keys, without Cancel when the game does not
    /// allow it.
    fn keys(&self) -> Vec<Key> {
        let mut keys = keys::keys(&self.editor, self.typing.layer);
        if !self.cancel {
            keys.pop();
        }
        keys
    }
    fn widths(&self) -> Vec<usize> {
        let mut widths = keys::widths(&self.editor);
        if !self.cancel
            && let Some(last) = widths.last_mut()
        {
            *last -= 1;
        }
        widths
    }
    pub(in crate::ui) fn focus(&self) -> usize {
        self.typing.focus
    }
    /// Typed text and compositions; a lost focus drops the composition.
    pub(in crate::ui) fn input(&mut self, input: &Input) -> Option<Report> {
        match input {
            Input::Focus(false) | Input::Capture(false) => {
                self.editor.cancel_composition();
                None
            }
            Input::Text(text) => self.edit(|editor, typing| typing.type_text(editor, text)),
            Input::Composition(text) => {
                self.editor.composition(text);
                None
            }
            _ => None,
        }
    }
    /// Applies `action`. B drops a composition first, then cancels when the
    /// game allows it; OK needs text the editor accepts.
    pub(in crate::ui) fn act(&mut self, action: Action) -> Option<Report> {
        if action == Action::Back {
            if self.editor.cancel_composition() || !self.cancel {
                return None;
            }
            return Some(Report::Cancel);
        }
        let (keys, widths, cancel) = (self.keys(), self.widths(), self.cancel);
        let mut ending = None;
        let changed = self.edit(|editor, typing| {
            ending = typing.act(action, editor, &keys, &widths, cancel);
        });
        match ending {
            Some(Ending::Submit) => self.editor.can_submit().then_some(Report::Enter),
            Some(Ending::Cancel) => Some(Report::Cancel),
            None => changed,
        }
    }
    /// Runs `edit`; the new text and cursor when either changed.
    fn edit(&mut self, edit: impl FnOnce(&mut TextEditor, &mut Typing)) -> Option<Report> {
        let before = (self.editor.text().to_owned(), self.editor.cursor_scalar());
        edit(&mut self.editor, &mut self.typing);
        let cursor = self.editor.cursor_scalar();
        (before != (self.editor.text().to_owned(), cursor)).then(|| Report::Changed {
            text: self.editor.text().into(),
            cursor,
        })
    }
    pub(in crate::ui) fn prompts(&self) -> Prompts {
        let composing = self.composing();
        Prompts {
            moves: !composing,
            accept: (!composing).then_some("Select"),
            back: (composing || self.cancel).then_some("Cancel"),
            back_first: true,
            ..Default::default()
        }
    }
    /// The dock: the count, the keys and the hint.
    pub(in crate::ui) fn write(&self, out: &mut String) {
        let editor = &self.editor;
        out.push_str("<div class=\"inline-dock");
        if keys::numeric(editor) {
            out.push_str(" numeric");
        }
        out.push_str("\"><p class=\"inline-count\">");
        write_status(out, &editor.view());
        out.push_str("</p><div class=\"keys inline-keys\">");
        let ok = preview(&self.ok, LABEL_PREVIEW);
        let layer = self.typing.layer;
        keys::write_rows(out, &self.keys(), &self.widths(), |out, key| {
            // Without Cancel, OK takes its place too.
            let classes = if key == Key::Submit && !self.cancel {
                " double"
            } else {
                ""
            };
            let label = key.label(layer.symbols, &ok);
            keys::write_key(out, &label, classes, key.enabled(editor, self.cancel));
        });
        out.push_str("</div><p class=\"modal-hint inline-hint\">");
        if self.composing() {
            out.push_str("B / Esc Cancel");
        } else {
            out.push_str("D-pad / Arrows Move · A Select · X Delete · Plus / Enter ");
            push_escaped(out, &ok);
            if self.cancel {
                out.push_str("<span class=\"hint-cancel\"> · B / Esc Cancel</span>");
            }
        }
        out.push_str("</p></div>");
    }
}

/// The editor options of the game's view: its limits within the guest's
/// capacity, the minimum at most the maximum.
fn options(view: &InlineKeyboardView) -> EditorOptions {
    let appearance = &view.appearance;
    let maximum = appearance.maximum_length();
    EditorOptions {
        minimum: usize::try_from(appearance.min_length)
            .unwrap_or_default()
            .min(maximum),
        maximum,
        maximum_bytes: if view.utf8 { UTF8_BYTES } else { UTF16_BYTES },
        utf8: view.utf8,
        mode: appearance.keyboard_mode,
        invalid_chars: appearance.invalid_chars,
        multiline: appearance.new_line,
        numeric_symbols: appearance.numeric_symbols.clone(),
        ..Default::default()
    }
}

fn editor(view: &InlineKeyboardView) -> TextEditor {
    let mut editor = TextEditor::new(options(view), "")
        .expect("the inline limits fit the guest capacity and the minimum fits the maximum");
    editor.set_text(&view.text, view.cursor);
    editor
}

#[cfg(test)]
mod tests {
    use super::*;
    use jinnxd_services::applet::provider::InlineKeyboardAppearance;

    #[test]
    fn without_cancel_ok_spans_two_keys_and_b_does_not_answer() {
        let view = |cancel_disabled| InlineKeyboardView {
            active: true,
            text: "ab".into(),
            cursor: 2,
            appearance: InlineKeyboardAppearance {
                cancel_disabled,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut keyboard = InlineKeyboard::new(&view(true));
        assert!(!keyboard.keys().contains(&Key::Cancel));
        assert_eq!(keyboard.widths().last(), Some(&4));
        let mut markup = String::new();
        keyboard.write(&mut markup);
        assert_eq!(markup.matches("key double").count(), 1);
        assert_eq!(keyboard.act(Action::Back), None);
        keyboard.follow(&view(false));
        assert_eq!(keyboard.act(Action::Back), Some(Report::Cancel));
    }

    #[test]
    fn inline_accepts_long_text_and_bounds_numeric_options() {
        let mut keyboard = InlineKeyboard::new(&InlineKeyboardView {
            active: true,
            utf8: true,
            appearance: InlineKeyboardAppearance {
                keyboard_mode: 1,
                numeric_symbols: "+".into(),
                ..Default::default()
            },
            ..Default::default()
        });
        let text = format!("{}+", "1".repeat(499));
        assert_eq!(
            keyboard.input(&Input::Text(format!("{text}.-2"))),
            Some(Report::Changed {
                text: text.clone(),
                cursor: 500
            })
        );
        assert_eq!(keyboard.act(Action::Submit), Some(Report::Enter));
        keyboard.follow(&InlineKeyboardView {
            active: true,
            utf8: true,
            appearance: InlineKeyboardAppearance {
                max_length: 120,
                ..Default::default()
            },
            ..Default::default()
        });
        assert_eq!(
            keyboard.input(&Input::Text("a".repeat(121))),
            Some(Report::Changed {
                text: "a".repeat(120),
                cursor: 120
            })
        );
    }

    #[test]
    fn inline_edits_report_changes_and_game_text_replaces_editor() {
        let mut keyboard = InlineKeyboard::new(&InlineKeyboardView {
            active: true,
            ..Default::default()
        });
        assert_eq!(
            keyboard.input(&Input::Text("a👩‍🚀".into())),
            Some(Report::Changed {
                text: "a👩‍🚀".into(),
                cursor: 4
            })
        );
        assert_eq!(keyboard.act(Action::Right), None, "a move changes no text");
        keyboard.follow(&InlineKeyboardView {
            active: true,
            text: "xyz".into(),
            cursor: 1,
            ..Default::default()
        });
        assert_eq!(
            keyboard.act(Action::Backspace),
            Some(Report::Changed {
                text: "yz".into(),
                cursor: 0
            })
        );
    }
}
