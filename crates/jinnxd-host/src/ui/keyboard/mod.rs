//! Full-screen keyboard with an entry field, key grid, edit-text sheet and
//! prompt instructions. The opening screen owns it and handles the result;
//! the frontend draws it in `keyboard.rml` above that screen.
pub(super) mod inline;
mod keys;

use super::{
    input::Action,
    markup::{message_pages, push_escaped, push_preview},
    prompts::Prompts,
    view::{Group, Slot, View},
};
use crate::{
    frontend::editor::{EditCommand, EditorView, TextEditor},
    input::Input,
};
use keys::{Ending, Typing};
use std::fmt::Write;
use unicode_segmentation::UnicodeSegmentation;

/// Graphemes the heading shows of the title, and of the subtitle and guide.
const TITLE_PREVIEW: usize = 32;
const LINE_PREVIEW: usize = 54;
/// The edit-text sheet's rows.
const TOOLS_ROWS: [usize; 3] = [3, 3, 1];
const SELECT_TEXT: usize = 0;
const SELECT_ALL: usize = 1;
const GO_TO_START: usize = 2;
const GO_TO_END: usize = 3;
const DELETE_FORWARD: usize = 4;
const SHOW_PROMPT: usize = 5;
/// The instructions' Back, then Previous page and Next page.
const INSTRUCTIONS_BACK: usize = 0;
const PREVIOUS_PAGE: usize = 1;
const PAGE_CONTROLS: usize = 3;

/// How the keyboard ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Typed {
    Submit(String),
    Cancel,
}

/// What the keyboard shows besides the text: the heading and the submit
/// key's label.
pub(super) struct Labels {
    pub(super) title: String,
    pub(super) subtitle: String,
    pub(super) guide: String,
    pub(super) submit: String,
}

enum Page {
    Keys,
    /// The edit-text sheet; the keys keep their focus for the return.
    Tools {
        focus: usize,
    },
    /// The prompt's full text, a page at a time.
    Instructions {
        pages: Vec<String>,
        page: usize,
        focus: usize,
    },
}

pub(super) struct Options {
    pub(super) allow_cancel: bool,
    pub(super) text_box: bool,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            allow_cancel: true,
            text_box: false,
        }
    }
}

pub(super) struct Keyboard {
    options: Options,
    editor: TextEditor,
    pub(super) labels: Labels,
    typing: Typing,
    page: Page,
}
impl Keyboard {
    pub(super) fn new(editor: TextEditor, labels: Labels) -> Self {
        Self::configured(editor, labels, Options::default())
    }
    pub(super) fn configured(editor: TextEditor, labels: Labels, options: Options) -> Self {
        Self {
            options,
            editor,
            labels,
            typing: Typing::default(),
            page: Page::Keys,
        }
    }
    /// The keys take typed text; the edit-text sheet and the instructions do not.
    pub(super) fn text_entry(&self) -> bool {
        matches!(self.page, Page::Keys)
    }
    pub(super) fn composing(&self) -> bool {
        self.editor.composing()
    }
    /// Typed text and compositions while the keys show; a lost focus drops
    /// the composition.
    pub(super) fn input(&mut self, input: &Input) {
        match input {
            Input::Focus(false) | Input::Capture(false) => {
                self.editor.cancel_composition();
            }
            Input::Text(text) if self.text_entry() => self.typing.type_text(&mut self.editor, text),
            Input::Composition(text) if self.text_entry() => self.editor.composition(text),
            _ => {}
        }
    }
    /// Applies `action`; `Some` when the keyboard ends. Back first drops a
    /// composition; Submit needs text the editor accepts.
    pub(super) fn act(&mut self, action: Action) -> Option<Typed> {
        match &mut self.page {
            Page::Keys => return self.act_keys(action),
            Page::Tools { focus } => {
                if matches!(action, Action::Back | Action::Y) {
                    self.page = Page::Keys;
                } else {
                    *focus = keys::move_focus(action, &TOOLS_ROWS, *focus);
                    if action == Action::Accept {
                        let focus = *focus;
                        self.tool(focus);
                    }
                }
            }
            Page::Instructions { pages, page, focus } => match action {
                Action::Y => self.page = Page::Keys,
                Action::Back => self.page = Page::Tools { focus: SHOW_PROMPT },
                Action::Accept if *focus == INSTRUCTIONS_BACK => {
                    self.page = Page::Tools { focus: SHOW_PROMPT }
                }
                Action::Accept => {
                    *page = if *focus == PREVIOUS_PAGE {
                        page.saturating_sub(1)
                    } else {
                        (*page + 1).min(pages.len() - 1)
                    }
                }
                Action::Up | Action::Left | Action::Down | Action::Right => {
                    let count = if pages.len() > 1 { PAGE_CONTROLS } else { 1 };
                    let delta = if matches!(action, Action::Up | Action::Left) {
                        count - 1
                    } else {
                        1
                    };
                    *focus = (*focus + delta) % count;
                }
                _ => {}
            },
        }
        None
    }
    fn act_keys(&mut self, action: Action) -> Option<Typed> {
        match action {
            Action::Back if self.editor.cancel_composition() => None,
            Action::Back => self.options.allow_cancel.then_some(Typed::Cancel),
            Action::Y => {
                self.editor.cancel_composition();
                self.page = Page::Tools { focus: 0 };
                None
            }
            _ => {
                let keys = keys::keys(&self.editor, self.typing.layer);
                let widths = keys::widths(&self.editor);
                match self.typing.act(
                    action,
                    &mut self.editor,
                    &keys,
                    &widths,
                    self.options.allow_cancel,
                )? {
                    Ending::Submit => self
                        .editor
                        .can_submit()
                        .then(|| Typed::Submit(self.editor.text().into())),
                    Ending::Cancel => Some(Typed::Cancel),
                }
            }
        }
    }
    /// An edit-text action; all but Select text, Select all and Show prompt
    /// return to the keys.
    fn tool(&mut self, focus: usize) {
        let selecting = self.typing.selecting;
        match focus {
            SELECT_TEXT => self.typing.selecting = !selecting,
            SELECT_ALL => self.typing.select_all(&mut self.editor),
            GO_TO_START => self.editor.edit(EditCommand::Home { select: selecting }),
            GO_TO_END => self.editor.edit(EditCommand::End { select: selecting }),
            DELETE_FORWARD => {
                self.editor.edit(EditCommand::Delete);
                self.typing.selecting = false;
            }
            SHOW_PROMPT => {
                let labels = &self.labels;
                let text = [&labels.title, &labels.subtitle, &labels.guide]
                    .into_iter()
                    .filter(|text| !text.trim().is_empty())
                    .map(String::as_str)
                    .collect::<Vec<_>>()
                    .join("\n\n");
                self.page = Page::Instructions {
                    pages: message_pages(&text),
                    page: 0,
                    focus: 0,
                };
                return;
            }
            _ => {}
        }
        self.page = Page::Keys;
    }
    /// The hint and the buttons the open page takes. Y / Tab works on every
    /// page: it opens the edit-text sheet from the keys and returns to them.
    pub(super) fn prompts(&self) -> Prompts {
        match self.page {
            Page::Keys if self.composing() => Prompts {
                back: Some("Cancel"),
                unlisted: &[Action::Y],
                back_first: true,
                ..Default::default()
            },
            Page::Keys => Prompts {
                moves: true,
                accept: Some("Type"),
                x: Some("Delete"),
                back: self.options.allow_cancel.then_some("Cancel"),
                groups: Some(if self.typing.selecting {
                    "Select"
                } else {
                    "Cursor"
                }),
                y: Some("More"),
                back_first: true,
                ..Default::default()
            },
            Page::Tools { .. } | Page::Instructions { .. } => Prompts {
                moves: true,
                accept: Some("Select"),
                back: Some("Back"),
                unlisted: &[Action::Y],
                ..Default::default()
            },
        }
    }
    /// Draws the open page in `keyboard.rml`, with `error`, the owner's
    /// reason the text was not taken, in the status line.
    pub(super) fn render(&self, view: &mut View, error: Option<&str>) -> jinnxd_vulkan::Result<()> {
        view.slot(Slot::Keyboard, |out| self.write(out, error))?;
        let focus = match &self.page {
            Page::Keys => self.typing.focus,
            Page::Tools { focus } | Page::Instructions { focus, .. } => *focus,
        };
        view.focus(Group::KeyboardControls, Some(focus))
    }
    fn write(&self, out: &mut String, error: Option<&str>) {
        match &self.page {
            Page::Keys => self.write_keys(out, error),
            Page::Tools { .. } => self.write_tools(out, error),
            Page::Instructions { pages, page, .. } => self.write_instructions(out, pages, *page),
        }
    }
    fn write_keys(&self, out: &mut String, error: Option<&str>) {
        let editor = &self.editor;
        let labels = &self.labels;
        out.push_str("<div class=\"sheet keyboard");
        if editor.options().multiline || self.options.text_box {
            out.push_str(" multiline");
        }
        out.push_str("\"><div class=\"keyboard-heading\"><h1>");
        push_preview(out, &labels.title, TITLE_PREVIEW);
        out.push_str("</h1><p class=\"subtitle\">");
        push_preview(out, &labels.subtitle, LINE_PREVIEW);
        out.push_str("</p><p class=\"guide\">");
        push_preview(out, &labels.guide, LINE_PREVIEW);
        out.push_str("</p></div>");
        self.write_entry(out, error);
        out.push_str("<div class=\"keys\">");
        let layer = self.typing.layer;
        let (keys, widths) = (keys::keys(editor, layer), keys::widths(editor));
        keys::write_rows(out, &keys, &widths, |out, key| {
            let label = key.label(layer.symbols, &labels.submit);
            keys::write_key(
                out,
                &label,
                "",
                key.enabled(editor, self.options.allow_cancel),
            );
        });
        out.push_str("</div>");
        self.write_hint(out);
        out.push_str("</div>");
    }
    fn write_tools(&self, out: &mut String, error: Option<&str>) {
        out.push_str("<div class=\"sheet keyboard-editor\"><h1>Edit text</h1>");
        self.write_entry(out, error);
        out.push_str("<div class=\"choice-actions editor-actions\">");
        let selecting = self.typing.selecting;
        let pick = |selecting_label, label| if selecting { selecting_label } else { label };
        for label in [
            pick("Stop selecting", "Select text"),
            "Select all",
            pick("Select to start", "Go to start"),
            pick("Select to end", "Go to end"),
            "Delete forward",
            "Show prompt",
            "Back",
        ] {
            write!(out, "<div class=\"control\">{label}</div>").expect("String formatting");
        }
        out.push_str("</div>");
        self.write_hint(out);
        out.push_str("</div>");
    }
    fn write_instructions(&self, out: &mut String, pages: &[String], page: usize) {
        out.push_str("<div class=\"sheet choice\"><h1>Prompt</h1><div class=\"choice-message\">");
        for (index, line) in pages[page].split('\n').enumerate() {
            if index > 0 {
                out.push_str("<br />");
            }
            push_escaped(out, line);
        }
        out.push_str("</div><div class=\"choice-actions\"><div class=\"control\">Back</div>");
        if pages.len() > 1 {
            out.push_str(
                "<div class=\"control\">Previous page</div><div class=\"control\">Next page</div>",
            );
        }
        write!(
            out,
            "</div><p class=\"modal-hint\">Page {} of {} · ",
            page + 1,
            pages.len()
        )
        .expect("String formatting");
        self.prompts().write(out);
        out.push_str("</p></div>");
    }
    fn write_hint(&self, out: &mut String) {
        out.push_str("<p class=\"modal-hint\">");
        self.prompts().write(out);
        out.push_str("</p>");
    }
    /// `#entry-value` and `#entry-status`.
    fn write_entry(&self, out: &mut String, error: Option<&str>) {
        let view = self.editor.view();
        out.push_str("<div id=\"entry-value\">");
        write_entry_value(out, &view);
        out.push_str("</div><p id=\"entry-status\">");
        write_status(out, &view);
        if let Some(error) = error {
            out.push_str(" · ");
            push_escaped(out, error);
        }
        out.push_str("</p>");
    }
}

/// "n / limit", with a note while text is composed, over the limit or under
/// the minimum.
fn write_status(out: &mut String, view: &EditorView) {
    write!(out, "{} / {}", view.count, view.maximum).expect("String formatting");
    if !view.composition.is_empty() {
        out.push_str(" · Typing…");
    } else if view.over_limit {
        out.push_str(" · Shorten text to continue");
    } else if !view.can_submit {
        let unit = if view.minimum == 1 {
            "character"
        } else {
            "characters"
        };
        write!(out, " · Enter at least {} {unit}", view.minimum).expect("String formatting");
    }
}

/// Writes the caret, selection and composition from the editor's display
/// view, so passwords show their mask.
fn write_entry_value(out: &mut String, view: &EditorView) {
    const CARET: &str = "<span id=\"entry-caret\">|</span>";
    let graphemes: Vec<&str> = view.text.graphemes(true).collect();
    let start = view.selection_start;
    let end = start + view.selection_length;
    write_text(out, &graphemes[..start]);
    if !view.composition.is_empty() {
        out.push_str("<span class=\"composition\">");
        write_text(out, &view.composition.graphemes(true).collect::<Vec<_>>());
        out.push_str(CARET);
        out.push_str("</span>");
    } else {
        let caret_first = view.cursor == start;
        if caret_first {
            out.push_str(CARET);
        }
        if end > start {
            out.push_str("<span class=\"text-selection\">");
            write_text(out, &graphemes[start..end]);
            out.push_str("</span>");
        }
        if !caret_first {
            out.push_str(CARET);
        }
    }
    write_text(out, &graphemes[end..]);
}

/// Text in the single-line field: spaces do not break and new lines are
/// line breaks.
fn write_text(out: &mut String, graphemes: &[&str]) {
    for grapheme in graphemes {
        match *grapheme {
            " " => out.push_str("&#160;"),
            "\n" => out.push_str("<br />"),
            grapheme => push_escaped(out, grapheme),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::editor::EditorOptions;

    fn keyboard(text: &str, guide: &str) -> Keyboard {
        let editor = TextEditor::new(EditorOptions::default(), text).unwrap();
        Keyboard::new(
            editor,
            Labels {
                title: "Name".into(),
                subtitle: String::new(),
                guide: guide.into(),
                submit: "Done".into(),
            },
        )
    }

    #[test]
    fn edit_sheet_selects_deletes_and_restores_key_focus() {
        let mut keyboard = keyboard("a👩‍🚀b", "");
        keyboard.act(Action::Right);
        keyboard.act(Action::Y);
        assert_eq!(keyboard.prompts().accept, Some("Select"));
        keyboard.act(Action::Back);
        assert_eq!(keyboard.typing.focus, 1, "Back returns to the focused key");
        keyboard.act(Action::Y);
        keyboard.act(Action::Right);
        keyboard.act(Action::Accept);
        assert!(keyboard.text_entry(), "Select all returns to the keys");
        keyboard.act(Action::Backspace);
        assert_eq!(keyboard.editor.text(), "");
        // Down twice reaches Back, the seventh action.
        keyboard.act(Action::Y);
        for action in [Action::Down, Action::Down, Action::Accept] {
            keyboard.act(action);
        }
        assert!(keyboard.text_entry());
    }

    #[test]
    fn show_prompt_pages_the_whole_guide() {
        let guide = "word ".repeat(60);
        let mut keyboard = keyboard("", &guide);
        keyboard.act(Action::Y);
        for action in [Action::Down, Action::Right, Action::Right, Action::Accept] {
            keyboard.act(action);
        }
        let Page::Instructions { pages, .. } = &keyboard.page else {
            panic!("Show prompt opens the instructions");
        };
        let shown: String = pages.concat().split_whitespace().collect();
        assert_eq!(shown, format!("Name{}", "word".repeat(60)));
        assert!(pages.len() > 1);
        // Next page, then Back returns to Show prompt.
        keyboard.act(Action::Right);
        keyboard.act(Action::Right);
        keyboard.act(Action::Accept);
        assert!(matches!(keyboard.page, Page::Instructions { page: 1, .. }));
        keyboard.act(Action::Back);
        assert!(matches!(keyboard.page, Page::Tools { focus: SHOW_PROMPT }));
    }

    #[test]
    fn a_password_field_shows_its_mask_and_submits_the_text() {
        let editor = TextEditor::new(
            EditorOptions {
                password: true,
                ..Default::default()
            },
            "secret",
        )
        .unwrap();
        let mut keyboard = Keyboard::new(
            editor,
            Labels {
                title: String::new(),
                subtitle: String::new(),
                guide: String::new(),
                submit: "Done".into(),
            },
        );
        let mut markup = String::new();
        keyboard.write(&mut markup, None);
        assert!(!markup.contains("secret"));
        assert_eq!(
            keyboard.act(Action::Submit),
            Some(Typed::Submit("secret".into()))
        );
    }
}
