//! Shared key layouts, grid navigation and typing state for both keyboards.
use crate::{
    frontend::editor::{EditCommand, TextEditor},
    ui::{input::Action, markup::push_escaped},
};
use std::borrow::Cow;

/// The text layout's characters, without Shift and Delete.
const LETTERS: &str = "1234567890qwertyuiopasdfghjkl-zxcvbnm.";
const SYMBOLS: &str = "1234567890!@#$%&*()?-_=+/:;[]\\zxcvbnm.";
/// Where Shift sits among the text layout's keys.
const SHIFT_INDEX: usize = 30;
/// The character Return replaces when the field takes new lines.
const RETURN_INDEX: usize = 37;
/// The text layout's rows.
const TEXT_ROWS: [usize; 5] = [10, 10, 10, 10, 5];
/// The numeric pad's digit keys.
const DIGITS: usize = 10;
/// The numeric pad's rows; the last takes a sixth key with two symbols.
const NUMERIC_ROW: usize = 5;
/// The numeric pad shows at most this many of the field's symbols.
const NUMERIC_SYMBOLS: usize = 2;
/// The guest's `KeyboardMode` for numbers.
const NUMERIC_MODE: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Key {
    Text(char),
    /// One of the field's numeric symbols; `None` is the blank key of a
    /// field without any.
    NumericSymbol(Option<char>),
    Shift,
    Delete,
    Space,
    /// Switches between letters and symbols.
    Symbols,
    Clear,
    Submit,
    Cancel,
    Return,
}
impl Key {
    /// The key's label; `submit` is the submit key's.
    pub(super) fn label<'a>(self, symbols: bool, submit: &'a str) -> Cow<'a, str> {
        match self {
            Self::Text(character) | Self::NumericSymbol(Some(character)) => {
                character.to_string().into()
            }
            Self::NumericSymbol(None) => "".into(),
            Self::Shift => "Shift".into(),
            Self::Delete => "Delete".into(),
            Self::Space => "Space".into(),
            Self::Symbols if symbols => "Letters".into(),
            Self::Symbols => "Symbols".into(),
            Self::Clear => "Clear".into(),
            Self::Submit => submit.into(),
            Self::Cancel => "Cancel".into(),
            Self::Return => "Return".into(),
        }
    }
    /// A disabled key takes focus and does nothing: a refused character,
    /// Submit below the minimum, Cancel the field does not allow, the
    /// layers of a download code, and every key while text is composed.
    pub(super) fn enabled(self, editor: &TextEditor, cancel: bool) -> bool {
        let types = |character: char| editor.allows(character.encode_utf8(&mut [0; 4]));
        !editor.composing()
            && match self {
                Self::Text(character) | Self::NumericSymbol(Some(character)) => types(character),
                Self::NumericSymbol(None) => false,
                Self::Space => types(' '),
                Self::Return => types('\n'),
                Self::Cancel => cancel,
                Self::Submit => editor.can_submit(),
                Self::Shift | Self::Symbols => !editor.download_code(),
                Self::Delete | Self::Clear => true,
            }
    }
}

/// The text layout's layer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Layer {
    pub(super) shift: bool,
    pub(super) symbols: bool,
}

/// The field takes numbers: the numeric pad shows.
pub(super) fn numeric(editor: &TextEditor) -> bool {
    editor.options().mode == NUMERIC_MODE
}

/// The field's numeric symbols the pad shows.
fn numeric_symbols(editor: &TextEditor) -> impl Iterator<Item = char> + '_ {
    editor
        .options()
        .numeric_symbols
        .chars()
        .take(NUMERIC_SYMBOLS)
}

/// The keys in grid order, with Cancel last.
pub(super) fn keys(editor: &TextEditor, layer: Layer) -> Vec<Key> {
    if numeric(editor) {
        let mut keys: Vec<Key> = ('1'..='9').chain(['0']).map(Key::Text).collect();
        keys.extend(numeric_symbols(editor).map(|symbol| Key::NumericSymbol(Some(symbol))));
        if keys.len() == DIGITS {
            keys.push(Key::NumericSymbol(None));
        }
        keys.extend([Key::Delete, Key::Clear, Key::Submit, Key::Cancel]);
        return keys;
    }
    let characters = if layer.symbols { SYMBOLS } else { LETTERS };
    let upper = layer.shift || editor.download_code();
    let mut keys: Vec<Key> = characters
        .chars()
        .map(|character| {
            Key::Text(if upper {
                character.to_ascii_uppercase()
            } else {
                character
            })
        })
        .collect();
    if editor.options().multiline {
        keys[RETURN_INDEX] = Key::Return;
    }
    keys.insert(SHIFT_INDEX, Key::Shift);
    keys.extend([
        Key::Delete,
        Key::Space,
        Key::Symbols,
        Key::Clear,
        Key::Submit,
        Key::Cancel,
    ]);
    keys
}

/// The keys per row of [`keys`].
pub(super) fn widths(editor: &TextEditor) -> Vec<usize> {
    if numeric(editor) {
        let last = if numeric_symbols(editor).count() == NUMERIC_SYMBOLS {
            NUMERIC_ROW + 1
        } else {
            NUMERIC_ROW
        };
        vec![NUMERIC_ROW, NUMERIC_ROW, last]
    } else {
        TEXT_ROWS.to_vec()
    }
}

/// The focus after a move in a grid of rows `widths` long: Left and Right
/// stop at the row's ends, Up and Down keep the proportional column.
pub(super) fn move_focus(action: Action, widths: &[usize], focus: usize) -> usize {
    let (mut row, mut column) = (0, focus);
    while row + 1 < widths.len() && column >= widths[row] {
        column -= widths[row];
        row += 1;
    }
    match action {
        Action::Left => column = column.saturating_sub(1),
        Action::Right => column = (column + 1).min(widths[row] - 1),
        Action::Up | Action::Down => {
            let next = if action == Action::Up {
                row.saturating_sub(1)
            } else {
                (row + 1).min(widths.len() - 1)
            };
            column = (column * widths[next] / widths[row]).min(widths[next] - 1);
            row = next;
        }
        _ => {}
    }
    widths[..row].iter().sum::<usize>() + column
}

/// How a key or action ends the keyboard; the owner checks the editor
/// before submitting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Ending {
    Submit,
    Cancel,
}

/// The focused key, the layer, and whether caret moves extend the selection.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Typing {
    pub(super) focus: usize,
    pub(super) layer: Layer,
    pub(super) selecting: bool,
}
impl Typing {
    /// Typed text replaces the selection.
    pub(super) fn type_text(&mut self, editor: &mut TextEditor, text: &str) {
        editor.commit(text);
        self.selecting = false;
    }
    pub(super) fn select_all(&mut self, editor: &mut TextEditor) {
        editor.edit(EditCommand::SelectAll);
        self.selecting = true;
    }
    /// Applies an editing action, a move or the focused key of `keys`
    /// (in rows `widths`). Nothing happens while text is composed.
    pub(super) fn act(
        &mut self,
        action: Action,
        editor: &mut TextEditor,
        keys: &[Key],
        widths: &[usize],
        cancel: bool,
    ) -> Option<Ending> {
        if editor.composing() {
            return None;
        }
        let selecting = self.selecting;
        let command = match action {
            Action::Submit => return Some(Ending::Submit),
            Action::Newline => {
                self.type_text(editor, "\n");
                return None;
            }
            Action::SelectAll => {
                self.select_all(editor);
                return None;
            }
            Action::Backspace => EditCommand::Backspace,
            Action::Delete => EditCommand::Delete,
            Action::CaretLeft => EditCommand::Left { select: selecting },
            Action::CaretRight => EditCommand::Right { select: selecting },
            Action::CaretHome => EditCommand::Home { select: selecting },
            Action::CaretEnd => EditCommand::End { select: selecting },
            Action::SelectLeft => EditCommand::Left { select: true },
            Action::SelectRight => EditCommand::Right { select: true },
            Action::SelectHome => EditCommand::Home { select: true },
            Action::SelectEnd => EditCommand::End { select: true },
            Action::Up | Action::Down | Action::Left | Action::Right => {
                self.focus = move_focus(action, widths, self.focus);
                return None;
            }
            Action::Accept => return self.press(editor, keys, cancel),
            _ => return None,
        };
        if matches!(command, EditCommand::Backspace | EditCommand::Delete) {
            self.selecting = false;
        }
        editor.edit(command);
        None
    }
    fn press(&mut self, editor: &mut TextEditor, keys: &[Key], cancel: bool) -> Option<Ending> {
        let key = *keys.get(self.focus)?;
        if !key.enabled(editor, cancel) {
            return None;
        }
        if !matches!(key, Key::Shift | Key::Symbols) {
            self.selecting = false;
        }
        match key {
            Key::Text(character) | Key::NumericSymbol(Some(character)) => {
                editor.commit(character.encode_utf8(&mut [0; 4]));
            }
            Key::NumericSymbol(None) => {}
            Key::Shift => self.layer.shift = !self.layer.shift,
            Key::Symbols => self.layer.symbols = !self.layer.symbols,
            Key::Delete => editor.edit(EditCommand::Backspace),
            Key::Space => {
                editor.commit(" ");
            }
            Key::Return => {
                editor.commit("\n");
            }
            Key::Clear => editor.edit(EditCommand::Clear),
            Key::Submit => return Some(Ending::Submit),
            Key::Cancel => return Some(Ending::Cancel),
        }
        None
    }
}

/// Writes `keys` in rows `widths` long, the rows [`move_focus`] moves in,
/// each key through `write`.
pub(super) fn write_rows(
    out: &mut String,
    keys: &[Key],
    widths: &[usize],
    mut write: impl FnMut(&mut String, Key),
) {
    let mut keys = keys.iter();
    for &width in widths {
        out.push_str("<div class=\"key-row\">");
        for &key in keys.by_ref().take(width) {
            write(out, key);
        }
        out.push_str("</div>");
    }
}

/// A `.control.key` labelled `label`, with `classes` (each led by a space).
pub(super) fn write_key(out: &mut String, label: &str, classes: &str, enabled: bool) {
    out.push_str("<div class=\"control key");
    out.push_str(classes);
    if !enabled {
        out.push_str(" disabled");
    }
    out.push_str("\">");
    push_escaped(out, label);
    out.push_str("</div>");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::editor::EditorOptions;

    fn editor(options: EditorOptions) -> TextEditor {
        TextEditor::new(options, "").unwrap()
    }

    #[test]
    fn text_grid_rows_preserve_proportional_column_on_move() {
        let plain = editor(EditorOptions::default());
        let keys = keys(&plain, Layer::default());
        let widths = widths(&plain);
        assert_eq!(keys.len(), widths.iter().sum::<usize>());
        assert_eq!(widths, [10, 10, 10, 10, 5]);
        assert_eq!(keys[SHIFT_INDEX], Key::Shift);
        assert_eq!(keys.last(), Some(&Key::Cancel));
        let multiline = editor(EditorOptions {
            multiline: true,
            ..Default::default()
        });
        // Return replaces the character before Shift was inserted.
        assert_eq!(
            super::keys(&multiline, Layer::default())[RETURN_INDEX + 1],
            Key::Return
        );
        // From the last key of the fourth row, Down reaches the last of five.
        assert_eq!(move_focus(Action::Down, &widths, 39), 44);
        assert_eq!(move_focus(Action::Down, &widths, 35), 42);
        assert_eq!(move_focus(Action::Up, &widths, 44), 38);
        assert_eq!(move_focus(Action::Right, &widths, 9), 9);
    }

    #[test]
    fn download_codes_show_upper_case_keys_and_refuse_i_o_and_z() {
        let code = editor(EditorOptions {
            invalid_chars: 128,
            ..Default::default()
        });
        let keys = keys(&code, Layer::default());
        let key = |character| {
            *keys
                .iter()
                .find(|key| **key == Key::Text(character))
                .unwrap()
        };
        assert!(key('A').enabled(&code, true));
        for refused in ['I', 'O', 'Z', '-'] {
            assert!(!key(refused).enabled(&code, true), "{refused}");
        }
        assert!(!Key::Shift.enabled(&code, true));
    }

    #[test]
    fn submit_waits_for_the_minimum() {
        let mut short = editor(EditorOptions {
            minimum: 3,
            ..Default::default()
        });
        short.commit("ab");
        assert!(!Key::Submit.enabled(&short, true));
        short.commit("c");
        assert!(Key::Submit.enabled(&short, true));
    }
}
