//! Game folders and the storage browser share `storage.rml` with Settings.
//! A browser opened to pick a path takes the requesting screen's place until
//! the pick ends.
use super::{
    input::Action,
    keyboard::Keyboard,
    markup::{ActionIcon, push_action_icon, push_escaped, push_preview},
    prompts::Prompts,
    view::{Doc, Group, Slot, View},
};
use crate::frontend::services::{Command, FoldersEvent, Services, StorageCommand, StorageEvent};
use browser::Browser;
use folders::Folders;

mod browser;
mod folders;
#[cfg(test)]
mod tests;

/// Request numbers, unique across the screens, so an answer to a request of
/// a closed screen is never taken for a later one.
#[derive(Default)]
struct Requests(u64);
impl Requests {
    fn next(&mut self) -> u64 {
        self.0 += 1;
        self.0
    }
}

#[derive(Default)]
pub(super) struct StorageScreens {
    browser: Option<Browser>,
    folders: Option<Folders>,
    requests: Requests,
}
impl StorageScreens {
    pub(super) fn shown(&self) -> bool {
        self.browser.is_some() || self.folders.is_some()
    }
    /// The browser's search keyboard, while it is open.
    pub(super) fn keyboard(&self) -> Option<&Keyboard> {
        self.browser.as_ref()?.keyboard()
    }
    pub(super) fn keyboard_mut(&mut self) -> Option<&mut Keyboard> {
        self.browser.as_mut()?.keyboard_mut()
    }
    pub(super) fn storage_event(&mut self, port: &Services, event: StorageEvent) {
        match event {
            StorageEvent::Close => self.browser = None,
            // The worker answers a second pick itself while one is open, so
            // an open browser goes on.
            StorageEvent::Open(options) => {
                if self.browser.is_none() {
                    self.browser = Some(Browser::open(port.clone(), options, &mut self.requests));
                }
            }
            StorageEvent::Page(page) => {
                if let Some(browser) = &mut self.browser {
                    browser.page(page);
                }
            }
        }
    }
    /// Opens Game folders over the screen that asked; Back closes it.
    pub(super) fn open_folders(&mut self, port: &Services) {
        self.folders = Some(Folders::open(port.clone(), &mut self.requests));
    }
    pub(super) fn folders_event(&mut self, event: FoldersEvent) {
        if let Some(folders) = &mut self.folders {
            folders.done(event.request, event.result);
        }
    }
    pub(super) fn prompts(&self) -> Prompts {
        Prompts {
            moves: true,
            accept: Some("Select"),
            back: Some("Back"),
            ..Default::default()
        }
    }
    pub(super) fn act(&mut self, action: Action) {
        if let Some(browser) = &mut self.browser {
            // The browser closes once the services have its choice; a full
            // queue keeps it open to choose again.
            if let Some(chosen) = browser.act(action, &mut self.requests)
                && browser.send(Command::Storage(StorageCommand::Chosen(chosen)))
            {
                self.browser = None;
            }
        } else if let Some(folders) = &mut self.folders
            && folders.act(action, &mut self.requests)
        {
            self.folders = None;
        }
    }
    pub(super) fn cancel_browser(&mut self) {
        if let Some(browser) = &mut self.browser
            && browser.send(Command::Storage(StorageCommand::Chosen(None)))
        {
            self.browser = None;
        }
    }
    /// The screen on show: the browser over Game folders.
    fn sheet(&self) -> Option<&dyn Sheet> {
        match (&self.browser, &self.folders) {
            (Some(browser), _) => Some(browser),
            (None, Some(folders)) => Some(folders),
            (None, None) => None,
        }
    }
    pub(super) fn render(&self, view: &mut View, prompts: &Prompts) -> jinnxd_vulkan::Result<()> {
        match self.sheet() {
            Some(sheet) => render_sheet(view, sheet, prompts),
            None => Ok(()),
        }
    }
}

/// Writes `sheet` into the settings sheet of `storage.rml`.
pub(super) fn render_sheet(
    view: &mut View,
    sheet: &dyn Sheet,
    prompts: &Prompts,
) -> jinnxd_vulkan::Result<()> {
    view.classes(Doc::Storage, "storage-sheet", sheet.classes())?;
    view.slot(Slot::StorageHeading, |out| {
        out.push_str("<h1>");
        push_preview(out, &sheet.title(), sheet.title_length());
        out.push_str("</h1>");
        if let Some(scope) = sheet.scope() {
            out.push_str("<p class=\"settings-scope\">");
            push_preview(out, &scope, sheet.scope_length());
            out.push_str("</p>");
        }
        if let Some(notice) = sheet.notice() {
            out.push_str("<p class=\"controllers-notice\">");
            push_escaped(out, &notice);
            out.push_str("</p>");
        }
    })?;
    view.slot(Slot::StorageList, |out| sheet.write_list(out))?;
    view.slot(Slot::StorageHelp, |out| {
        push_preview(out, &sheet.help(), sheet.help_length())
    })?;
    view.slot(Slot::StorageHint, |out| prompts.write(out))?;
    view.focus(Group::StorageControls, Some(sheet.focus()))
}

/// What a screen shows in the sheet.
pub(super) trait Sheet {
    fn title(&self) -> std::borrow::Cow<'_, str>;
    /// Graphemes shown of the title.
    fn title_length(&self) -> usize {
        TITLE_LENGTH
    }
    /// The line under the title.
    fn scope(&self) -> Option<std::borrow::Cow<'_, str>>;
    /// Graphemes shown of the line under the title.
    fn scope_length(&self) -> usize {
        SCOPE_LENGTH
    }
    /// The notice under that line: Controllers says why changes can't be
    /// saved.
    fn notice(&self) -> Option<std::borrow::Cow<'_, str>> {
        None
    }
    /// The sheet's classes besides `sheet settings`.
    fn classes(&self) -> &'static [&'static str] {
        &[]
    }
    /// The rows, each a `.control`.
    fn write_list(&self, out: &mut String);
    /// The line under the rows.
    fn help(&self) -> std::borrow::Cow<'_, str>;
    /// Graphemes shown of the line under the rows.
    fn help_length(&self) -> usize {
        HELP_LENGTH
    }
    fn focus(&self) -> usize;
}

/// Graphemes shown of the title, the line under it and the line under the
/// rows.
const TITLE_LENGTH: usize = 40;
const SCOPE_LENGTH: usize = 90;
const HELP_LENGTH: usize = 150;

/// A settings row: the label and the value, cut to `lengths` graphemes.
pub(super) fn write_row(out: &mut String, label: &str, value: &str, lengths: (usize, usize)) {
    write_row_content(out, label, value, lengths, Mark::None);
}

/// A settings action with an icon beside its label and an optional value.
pub(super) fn write_action_row(out: &mut String, label: &str, value: &str, icon: ActionIcon) {
    write_row_content(
        out,
        label,
        value,
        (usize::MAX, usize::MAX),
        Mark::Icon(icon),
    );
}

/// A setting with a tag of `class` after its label.
pub(super) fn write_tagged_row(
    out: &mut String,
    label: &str,
    (text, class): (&str, &str),
    value: &str,
    lengths: (usize, usize),
) {
    write_row_content(out, label, value, lengths, Mark::Tag { text, class });
}

/// What a row shows with its label.
enum Mark<'a> {
    None,
    /// An icon before the label.
    Icon(ActionIcon),
    /// A tag after the label.
    Tag {
        text: &'a str,
        class: &'a str,
    },
}

fn write_row_content(
    out: &mut String,
    label: &str,
    value: &str,
    lengths: (usize, usize),
    mark: Mark,
) {
    out.push_str("<div class=\"control setting-row scroll-row\"><span class=\"setting-label\">");
    if let Mark::Icon(icon) = mark {
        push_action_icon(out, icon);
    }
    push_preview(out, label, lengths.0);
    if let Mark::Tag { text, class } = mark {
        out.push_str("<span class=\"setting-tag ");
        out.push_str(class);
        out.push_str("\">");
        push_escaped(out, text);
        out.push_str("</span>");
    }
    out.push_str("</span><span class=\"setting-value\">");
    push_preview(out, value, lengths.1);
    out.push_str("</span></div>");
}
