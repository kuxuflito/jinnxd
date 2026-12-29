//! Unicode text editing shared by guest keyboards and host service forms.
use unicode_segmentation::UnicodeSegmentation;

/// The guest's `InvalidCharFlags` bit for download codes.
const DOWNLOAD_CODE: u32 = 128;
/// The guest's text capacity in UTF-16 units.
const CAPACITY: usize = 65535;
/// The largest encoded size an editor takes; as `maximum_bytes`, no cap
/// beyond the grapheme count.
pub(crate) const MAXIMUM_BYTES: usize = 262140;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EditorOptions {
    pub minimum: usize,
    pub maximum: usize,
    pub maximum_bytes: usize,
    pub utf8: bool,
    pub password: bool,
    pub mode: u32,
    pub invalid_chars: u32,
    pub multiline: bool,
    pub numeric_symbols: String,
    /// The minimum counts the text without leading and trailing white space.
    pub trimmed_minimum: bool,
    /// The count shows encoded bytes against `maximum_bytes`.
    pub count_bytes: bool,
}
impl Default for EditorOptions {
    fn default() -> Self {
        Self {
            minimum: 0,
            maximum: 100,
            maximum_bytes: 400,
            utf8: true,
            password: false,
            mode: 0,
            invalid_chars: 0,
            multiline: false,
            numeric_symbols: String::new(),
            trimmed_minimum: false,
            count_bytes: false,
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EditCommand {
    Left { select: bool },
    Right { select: bool },
    Home { select: bool },
    End { select: bool },
    Backspace,
    Delete,
    SelectAll,
    Clear,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EditorView {
    /// Safe for display and logging; passwords never appear in cleartext.
    pub text: String,
    pub composition: String,
    pub cursor: usize,
    pub selection_start: usize,
    pub selection_length: usize,
    pub count: usize,
    pub minimum: usize,
    pub maximum: usize,
    /// The text is longer than the maximum or its encoded limit.
    pub over_limit: bool,
    pub can_submit: bool,
}
/// Cursor/anchor are UTF-8 byte offsets at extended grapheme boundaries.
/// Raw text is available only through `text`, for delivering a committed answer.
pub struct TextEditor {
    options: EditorOptions,
    text: String,
    cursor: usize,
    anchor: usize,
    composition: String,
}
impl TextEditor {
    pub fn new(options: EditorOptions, initial: &str) -> Result<Self, &'static str> {
        if options.maximum > CAPACITY
            || options.minimum > options.maximum
            || options.maximum_bytes > MAXIMUM_BYTES
            || options.maximum_bytes < options.minimum * if options.utf8 { 1 } else { 2 }
        {
            return Err("Invalid text length limits");
        }
        if initial.encode_utf16().count() > CAPACITY {
            return Err("Initial text is too long");
        }
        Ok(Self {
            options,
            text: initial.into(),
            cursor: initial.len(),
            anchor: initial.len(),
            composition: String::new(),
        })
    }
    pub fn text(&self) -> &str {
        &self.text
    }
    pub fn options(&self) -> &EditorOptions {
        &self.options
    }
    pub fn cursor_scalar(&self) -> usize {
        self.text[..self.cursor].chars().count()
    }
    /// The minimum is met, the text is within its limits and nothing is
    /// being composed.
    pub fn can_submit(&self) -> bool {
        let counted = if self.options.trimmed_minimum {
            self.text.trim()
        } else {
            &self.text
        };
        self.composition.is_empty()
            && counted.encode_utf16().count() >= self.options.minimum
            && !self.over_limit()
    }
    fn over_limit(&self) -> bool {
        self.text.encode_utf16().count() > self.options.maximum
            || self.encoded_len(&self.text) > self.options.maximum_bytes
    }
    /// Some character of `text` can be typed.
    pub fn allows(&self, text: &str) -> bool {
        text.chars().any(|c| self.allowed(c).is_some())
    }
    /// Download codes take upper-case letters and digits only.
    pub fn download_code(&self) -> bool {
        self.options.invalid_chars & DOWNLOAD_CODE != 0
    }
    fn encoded_len(&self, text: &str) -> usize {
        if self.options.utf8 {
            text.len()
        } else {
            text.encode_utf16().count() * 2
        }
    }
    fn mask(&self, text: &str) -> String {
        if self.options.password {
            text.graphemes(true)
                .map(|g| if g == "\n" { "\n" } else { "•" })
                .collect()
        } else {
            text.into()
        }
    }
    pub fn view(&self) -> EditorView {
        let low = self.cursor.min(self.anchor);
        let high = self.cursor.max(self.anchor);
        EditorView {
            text: self.mask(&self.text),
            composition: self.mask(&self.composition),
            cursor: self.text[..self.cursor].graphemes(true).count(),
            selection_start: self.text[..low].graphemes(true).count(),
            selection_length: self.text[low..high].graphemes(true).count(),
            count: if self.options.count_bytes {
                self.encoded_len(&self.text)
            } else {
                self.text.encode_utf16().count()
            },
            minimum: self.options.minimum,
            maximum: if self.options.count_bytes {
                self.options.maximum_bytes
            } else {
                self.options.maximum
            },
            over_limit: self.over_limit(),
            can_submit: self.can_submit(),
        }
    }
    fn boundaries(&self) -> Vec<usize> {
        self.text
            .grapheme_indices(true)
            .map(|(i, _)| i)
            .chain(std::iter::once(self.text.len()))
            .collect()
    }
    fn set_cursor(&mut self, cursor: usize, select: bool) {
        self.cursor = cursor;
        if !select {
            self.anchor = cursor;
        }
    }
    /// Replaces the text, as the guest set it, cut to the guest capacity.
    /// Guest inline cursors count Unicode scalars; the cursor snaps
    /// backwards to a grapheme boundary.
    pub fn set_text(&mut self, text: &str, scalar_cursor: usize) {
        self.composition.clear();
        let mut units = 0;
        self.text = text
            .chars()
            .take_while(|c| {
                units += c.len_utf16();
                units <= CAPACITY
            })
            .collect();
        let byte = self
            .text
            .char_indices()
            .nth(scalar_cursor)
            .map_or(self.text.len(), |(i, _)| i);
        self.cursor = self
            .boundaries()
            .into_iter()
            .take_while(|&i| i <= byte)
            .last()
            .unwrap_or(0);
        self.anchor = self.cursor;
    }
    pub fn composition(&mut self, text: &str) {
        self.composition = text.chars().take(CAPACITY).collect();
    }
    pub fn composing(&self) -> bool {
        !self.composition.is_empty()
    }
    pub fn cancel_composition(&mut self) -> bool {
        let active = !self.composition.is_empty();
        self.composition.clear();
        active
    }
    fn allowed(&self, mut c: char) -> Option<char> {
        let flags = self.options.invalid_chars;
        let has = |bits| flags & bits != 0;
        if c == '\n' {
            return (self.options.multiline && !has(DOWNLOAD_CODE)).then_some(c);
        }
        if c.is_control() || matches!(c, '\u{fffd}' | '\u{2028}' | '\u{2029}') {
            return None;
        }
        if has(DOWNLOAD_CODE) {
            c = c.to_ascii_uppercase();
            if !c.is_ascii_alphanumeric() || matches!(c, 'I' | 'O' | 'Z') {
                return None;
            }
        }
        if has(2) && c.is_whitespace()
            || has(64) && c.is_numeric()
            || c == '@' && has(4 | 256)
            || c == '%' && has(8 | 256)
            || c == '/' && has(16)
            || c == '\\' && has(32 | 256)
        {
            return None;
        }
        if self.options.mode == 1
            && !c.is_ascii_digit()
            && !self.options.numeric_symbols.contains(c)
        {
            return None;
        }
        if self.options.mode == 2 && !(' '..='~').contains(&c) {
            return None;
        }
        Some(c)
    }
    /// A fully prohibited paste leaves the selection intact. Limits count guest UTF-16 units.
    pub fn commit(&mut self, value: &str) -> bool {
        self.composition.clear();
        let start = self.cursor.min(self.anchor);
        let end = self.cursor.max(self.anchor);
        let mut inserted = String::new();
        let mut units =
            self.text[..start].encode_utf16().count() + self.text[end..].encode_utf16().count();
        let mut bytes = self.encoded_len(&self.text[..start]) + self.encoded_len(&self.text[end..]);
        let bounded: String = value.chars().take(65536).collect();
        let allowed: String = bounded
            .replace("\r\n", "\n")
            .replace('\r', "\n")
            .chars()
            .filter_map(|c| self.allowed(c))
            .collect();
        for grapheme in allowed.graphemes(true) {
            let next_units = units + grapheme.encode_utf16().count();
            let next_bytes = bytes + self.encoded_len(grapheme);
            if next_units > self.options.maximum || next_bytes > self.options.maximum_bytes {
                break;
            }
            inserted.push_str(grapheme);
            units = next_units;
            bytes = next_bytes;
        }
        if inserted.is_empty() {
            return false;
        }
        self.text.replace_range(start..end, &inserted);
        let intended = start + inserted.len();
        self.cursor = self
            .boundaries()
            .into_iter()
            .find(|&i| i >= intended)
            .unwrap_or(self.text.len());
        self.anchor = self.cursor;
        true
    }
    fn remove_selection(&mut self) -> bool {
        if self.cursor == self.anchor {
            return false;
        }
        let start = self.cursor.min(self.anchor);
        let end = self.cursor.max(self.anchor);
        self.text.replace_range(start..end, "");
        self.cursor = self
            .boundaries()
            .into_iter()
            .take_while(|&i| i <= start)
            .last()
            .unwrap_or(0);
        self.anchor = self.cursor;
        true
    }
    pub fn edit(&mut self, command: EditCommand) {
        self.composition.clear();
        match command {
            EditCommand::Home { select } => self.set_cursor(0, select),
            EditCommand::End { select } => self.set_cursor(self.text.len(), select),
            EditCommand::SelectAll => {
                self.anchor = 0;
                self.cursor = self.text.len();
            }
            EditCommand::Clear => {
                self.text.clear();
                self.cursor = 0;
                self.anchor = 0;
            }
            EditCommand::Left { select } | EditCommand::Right { select } => {
                let right = matches!(command, EditCommand::Right { .. });
                let next = if !select && self.cursor != self.anchor {
                    if right {
                        self.cursor.max(self.anchor)
                    } else {
                        self.cursor.min(self.anchor)
                    }
                } else if right {
                    self.boundaries()
                        .into_iter()
                        .find(|&i| i > self.cursor)
                        .unwrap_or(self.text.len())
                } else {
                    self.boundaries()
                        .into_iter()
                        .take_while(|&i| i < self.cursor)
                        .last()
                        .unwrap_or(0)
                };
                self.set_cursor(next, select);
            }
            EditCommand::Backspace | EditCommand::Delete => {
                if !self.remove_selection() {
                    self.edit(if command == EditCommand::Backspace {
                        EditCommand::Left { select: true }
                    } else {
                        EditCommand::Right { select: true }
                    });
                    self.remove_selection();
                }
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn grapheme_editing_and_scalar_cursor_preserve_unicode() {
        let mut e = TextEditor::new(EditorOptions::default(), "a👩‍🚀é").unwrap();
        e.edit(EditCommand::Backspace);
        assert_eq!(e.text(), "a👩‍🚀");
        e.edit(EditCommand::Left { select: true });
        e.commit("界");
        assert_eq!(e.text(), "a界");
        e.set_text("a👩‍🚀é", 3);
        assert_eq!(e.cursor_scalar(), 1);
    }
    #[test]
    fn utf16_and_encoded_limits_mask_password_and_composition() {
        let mut e = TextEditor::new(
            EditorOptions {
                maximum: 3,
                maximum_bytes: 6,
                password: true,
                ..Default::default()
            },
            "",
        )
        .unwrap();
        e.commit("😀éa");
        assert_eq!(e.text(), "😀é");
        assert_eq!(e.view().text, "••");
        e.composition("secret");
        assert_eq!(e.view().composition, "••••••");
        assert!(!e.can_submit());
        assert!(e.cancel_composition());
        assert!(e.can_submit());
    }
    #[test]
    fn prohibited_paste_preserves_selection_and_modes_filter_input() {
        let mut e = TextEditor::new(
            EditorOptions {
                mode: 1,
                invalid_chars: 2 | 4,
                ..Default::default()
            },
            "12",
        )
        .unwrap();
        e.edit(EditCommand::SelectAll);
        assert!(!e.commit(" @x"));
        assert_eq!(e.text(), "12");
        e.commit("3a4");
        assert_eq!(e.text(), "34");
        let mut e = TextEditor::new(
            EditorOptions {
                invalid_chars: 128,
                ..Default::default()
            },
            "",
        )
        .unwrap();
        e.commit("abioz12");
        assert_eq!(e.text(), "AB12");
    }
    #[test]
    fn insertion_limits_never_split_an_extended_grapheme() {
        let mut e = TextEditor::new(
            EditorOptions {
                maximum: 3,
                ..Default::default()
            },
            "",
        )
        .unwrap();
        assert!(!e.commit("👩‍🚀"));
        assert_eq!(e.text(), "");
        e.commit("é");
        assert_eq!(e.text(), "é");
        e.edit(EditCommand::Backspace);
        assert_eq!(e.text(), "");
    }
    #[test]
    fn trimmed_minimum_rejects_blank_text_and_supports_byte_counts() {
        let options = EditorOptions {
            minimum: 1,
            maximum: 32,
            maximum_bytes: 32,
            trimmed_minimum: true,
            count_bytes: true,
            ..Default::default()
        };
        let mut e = TextEditor::new(options, "  ").unwrap();
        assert!(!e.can_submit());
        e.commit("界");
        let view = e.view();
        assert!(view.can_submit);
        assert_eq!((view.count, view.maximum), (5, 32));
    }
}
