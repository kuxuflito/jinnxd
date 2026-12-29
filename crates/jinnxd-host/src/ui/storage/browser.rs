//! A folder's entries, navigation, search and paging. Services list each page;
//! the browser owns navigation history and focus.
use super::{Requests, Sheet, write_row};
use crate::{
    frontend::{
        editor::{EditorOptions, TextEditor},
        services::{
            Command, Services, StorageCommand, StorageEntry, StorageError, StorageOptions,
            StoragePage, StorageRequest, StorageSelect,
        },
    },
    ui::{
        focus::{Ends, step},
        input::Action,
        keyboard::{Keyboard, Labels, Typed},
    },
};
use std::{borrow::Cow, path::PathBuf};

/// The fixed rows before the entries.
const PARENT: usize = 0;
const LOCATIONS: usize = 1;
const SEARCH: usize = 2;
const HIDDEN: usize = 3;
const REFRESH: usize = 4;
/// "Select this folder", for a pick that takes folders.
const SELECT: usize = 5;
/// The rows after the entries: Previous page, Next page, Cancel.
const TAIL_ROWS: usize = 3;
/// Graphemes shown of a row's label and value.
const ROW_LENGTHS: (usize, usize) = (65, 35);
/// The longest search.
const QUERY_LENGTH: usize = 160;

/// A listed page with the focus it had when it was left.
struct StorageView {
    request: StorageRequest,
    page: StoragePage,
    focus: usize,
    /// The page Next page came from, which Previous page returns to.
    previous_page: Option<Box<StorageView>>,
}

/// What the view before an outstanding listing becomes once it arrives.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Arrival {
    /// Another folder: Back returns to the view before.
    Enter,
    /// The same folder listed again (refresh, hidden files, search).
    Replace,
    /// The next page: Previous page returns to the view before.
    NextPage,
}

struct Pending {
    request: StorageRequest,
    /// The view before; `None` for the first listing.
    before: Option<StorageView>,
    arrival: Arrival,
    /// The focus once the page arrives.
    focus: usize,
}

enum Row<'a> {
    Parent,
    Locations,
    Search,
    HiddenFiles,
    Refresh,
    SelectFolder,
    Entry(&'a StorageEntry),
    PreviousPage,
    NextPage,
    Cancel,
}

pub(super) struct Browser {
    port: Services,
    options: StorageOptions,
    view: Option<StorageView>,
    /// The views Back returns to, the latest last.
    history: Vec<StorageView>,
    pending: Option<Pending>,
    /// The Locations rows replace the folder's.
    locations: bool,
    search: Option<Keyboard>,
    focus: usize,
}
impl Browser {
    /// Opens on the options' start folder and lists it.
    pub(super) fn open(port: Services, options: StorageOptions, requests: &mut Requests) -> Self {
        let request = StorageRequest {
            sequence: 0,
            folder: options.start.clone(),
            select: options.select,
            extensions: options.extensions.clone(),
            query: String::new(),
            show_hidden: false,
            after: None,
        };
        let mut browser = Self {
            port,
            options,
            view: None,
            history: Vec::new(),
            pending: None,
            locations: false,
            search: None,
            focus: 0,
        };
        browser.browse(request, 0, Arrival::Replace, requests);
        browser
    }
    pub(super) fn keyboard(&self) -> Option<&Keyboard> {
        self.search.as_ref()
    }
    pub(super) fn keyboard_mut(&mut self) -> Option<&mut Keyboard> {
        self.search.as_mut()
    }
    /// True when the services took `command`.
    pub(super) fn send(&self, command: Command) -> bool {
        self.port.try_send(command).is_ok()
    }
    /// Lists `request`'s folder; the view shows again with `focus` once the
    /// page arrives.
    fn browse(
        &mut self,
        mut request: StorageRequest,
        focus: usize,
        arrival: Arrival,
        requests: &mut Requests,
    ) {
        let mut before = self.view.take();
        if let Some(before) = &mut before {
            before.focus = if self.search.is_some() {
                SEARCH
            } else {
                self.focus
            };
        }
        self.locations = false;
        self.search = None;
        request.sequence = requests.next();
        // A request the services did not take waits until it is cancelled.
        self.send(Command::Storage(StorageCommand::List(request.clone())));
        self.pending = Some(Pending {
            request,
            before,
            arrival,
            focus,
        });
        self.focus = 0;
    }
    /// The answer to the outstanding listing; any other page is stale.
    pub(super) fn page(&mut self, page: StoragePage) {
        if self
            .pending
            .as_ref()
            .is_none_or(|pending| pending.request.sequence != page.sequence)
        {
            return;
        }
        let pending = self.pending.take().expect("pending listing");
        let previous_page = match (pending.arrival, pending.before) {
            (Arrival::NextPage, before) => before.map(Box::new),
            (Arrival::Enter, Some(before)) => {
                self.history.push(before);
                None
            }
            (Arrival::Enter | Arrival::Replace, _) => None,
        };
        self.view = Some(StorageView {
            request: pending.request,
            page,
            focus: pending.focus,
            previous_page,
        });
        self.focus = pending.focus;
    }
    /// The rows before the entries.
    fn entries_start(&self) -> usize {
        if self.options.select != StorageSelect::File {
            SELECT + 1
        } else {
            SELECT
        }
    }
    fn count(&self) -> usize {
        match &self.view {
            _ if self.pending.is_some() => 1,
            _ if self.locations => self.options.locations.len() + 1,
            Some(view) => self.entries_start() + view.page.entries.len() + TAIL_ROWS,
            None => 0,
        }
    }
    fn row<'a>(&self, view: &'a StorageView, index: usize) -> Row<'a> {
        let start = self.entries_start();
        let entries = &view.page.entries;
        match index {
            PARENT => Row::Parent,
            LOCATIONS => Row::Locations,
            SEARCH => Row::Search,
            HIDDEN => Row::HiddenFiles,
            REFRESH => Row::Refresh,
            SELECT if start > SELECT => Row::SelectFolder,
            index if index - start < entries.len() => Row::Entry(&entries[index - start]),
            index => match index - start - entries.len() {
                0 => Row::PreviousPage,
                1 => Row::NextPage,
                _ => Row::Cancel,
            },
        }
    }
    /// Applies `action`; `Some` when the pick ends, with the path chosen or
    /// `None` when cancelled. The browser is left as it was then, so it can
    /// stay open when the choice cannot be sent.
    pub(super) fn act(
        &mut self,
        action: Action,
        requests: &mut Requests,
    ) -> Option<Option<PathBuf>> {
        if let Some(search) = &mut self.search {
            match search.act(action) {
                Some(Typed::Submit(query)) => {
                    let view = self.view.as_ref().expect("searched view");
                    let request = StorageRequest {
                        query,
                        after: None,
                        ..view.request.clone()
                    };
                    self.browse(request, SEARCH, Arrival::Replace, requests);
                }
                Some(Typed::Cancel) => {
                    self.search = None;
                    self.focus = SEARCH;
                }
                None => {}
            }
            return None;
        }
        if let Some(pending) = &self.pending {
            if matches!(action, Action::Back | Action::Accept) {
                if pending.before.is_none() {
                    return Some(None);
                }
                let before = self.pending.take().and_then(|p| p.before);
                self.restore(before.expect("view before"));
            }
            return None;
        }
        if action == Action::Back {
            if self.locations {
                self.locations = false;
                self.focus = LOCATIONS;
            } else if let Some(previous) = self.history.pop() {
                self.restore(previous);
            } else {
                return Some(None);
            }
            return None;
        }
        match action {
            Action::Up => self.focus = step(self.focus, self.count(), -1, Ends::Wrap),
            Action::Down => self.focus = step(self.focus, self.count(), 1, Ends::Wrap),
            Action::Accept | Action::Right if self.locations => self.choose_location(requests),
            Action::Accept | Action::Right => return self.activate(requests),
            _ => {}
        }
        None
    }
    fn restore(&mut self, view: StorageView) {
        self.focus = view.focus;
        self.view = Some(view);
    }
    fn choose_location(&mut self, requests: &mut Requests) {
        let Some(location) = self.options.locations.get(self.focus) else {
            self.locations = false;
            self.focus = LOCATIONS;
            return;
        };
        let folder = location.path.clone();
        // The view is remembered with Locations focused.
        self.locations = false;
        self.focus = LOCATIONS;
        self.enter(folder, requests);
    }
    /// Lists `folder` with an empty query; Back returns here.
    fn enter(&mut self, folder: PathBuf, requests: &mut Requests) {
        let view = self.view.as_ref().expect("listed view");
        let request = StorageRequest {
            folder,
            query: String::new(),
            after: None,
            ..view.request.clone()
        };
        self.browse(request, 0, Arrival::Enter, requests);
    }
    fn activate(&mut self, requests: &mut Requests) -> Option<Option<PathBuf>> {
        let view = self.view.as_ref()?;
        let failed = view.page.error.is_some();
        let request = view.request.clone();
        match self.row(view, self.focus) {
            Row::Parent => {
                if let Some(parent) = view.page.parent.clone() {
                    self.enter(parent, requests);
                }
            }
            Row::Locations => {
                self.locations = true;
                self.focus = 0;
            }
            Row::Search => {
                let editor = TextEditor::new(
                    EditorOptions {
                        maximum: QUERY_LENGTH,
                        maximum_bytes: QUERY_LENGTH * 4,
                        ..Default::default()
                    },
                    &request.query,
                );
                // The query was typed into the same editor, so it fits.
                if let Ok(editor) = editor {
                    let labels = Labels {
                        title: "Search this folder".into(),
                        subtitle: String::new(),
                        guide: "Filter by name".into(),
                        submit: "Search".into(),
                    };
                    self.search = Some(Keyboard::new(editor, labels));
                }
            }
            Row::HiddenFiles => {
                let request = StorageRequest {
                    show_hidden: !request.show_hidden,
                    after: None,
                    ..request
                };
                self.browse(request, HIDDEN, Arrival::Replace, requests);
            }
            Row::Refresh => {
                let request = StorageRequest {
                    after: None,
                    ..request
                };
                self.browse(request, REFRESH, Arrival::Replace, requests);
            }
            Row::SelectFolder if !failed => return Some(Some(view.page.folder.clone())),
            Row::Entry(entry) if entry.folder => {
                let folder = entry.path.clone();
                self.enter(folder, requests);
            }
            Row::Entry(entry) if self.options.select.takes_files() && !failed => {
                return Some(Some(entry.path.clone()));
            }
            Row::PreviousPage => {
                let view = self.view.as_mut().expect("listed view");
                if let Some(previous) = view.previous_page.take() {
                    self.restore(*previous);
                }
            }
            Row::NextPage => {
                if view.page.more {
                    let request = StorageRequest {
                        after: view.page.entries.last().cloned(),
                        ..request
                    };
                    let start = self.entries_start();
                    self.browse(request, start, Arrival::NextPage, requests);
                }
            }
            Row::Cancel => return Some(None),
            Row::SelectFolder | Row::Entry(_) => {}
        }
        None
    }
    /// A row's label and value.
    fn cells<'a>(&self, row: Row<'a>, view: &'a StorageView) -> (&'a str, &'a str) {
        let page = &view.page;
        let either = |condition: bool, value: &'static str| if condition { value } else { "" };
        match row {
            Row::Parent => ("Parent folder", either(page.parent.is_none(), "At root")),
            Row::Locations => ("Locations", ""),
            Row::Search => ("Search", &view.request.query),
            Row::HiddenFiles => (
                "Hidden files",
                if view.request.show_hidden {
                    "Shown"
                } else {
                    "Hidden"
                },
            ),
            Row::Refresh => ("Refresh", ""),
            Row::SelectFolder => (
                "Select this folder",
                either(page.error.is_some(), "Unavailable"),
            ),
            Row::Entry(entry) => (&entry.name, if entry.folder { "Folder" } else { "File" }),
            Row::PreviousPage => (
                "Previous page",
                either(view.previous_page.is_none(), "First page"),
            ),
            Row::NextPage => ("Next page", either(!page.more, "Last page")),
            Row::Cancel => ("Cancel", ""),
        }
    }
}
impl Sheet for Browser {
    fn title(&self) -> Cow<'_, str> {
        self.options.title.as_str().into()
    }
    fn scope(&self) -> Option<Cow<'_, str>> {
        let folder = match (&self.pending, &self.view) {
            (Some(pending), _) => &pending.request.folder,
            (None, Some(view)) => &view.page.folder,
            (None, None) => return None,
        };
        Some(folder.to_string_lossy())
    }
    fn write_list(&self, out: &mut String) {
        if self.pending.is_some() {
            write_row(out, "Cancel", "", ROW_LENGTHS);
            return;
        }
        if self.locations {
            for location in &self.options.locations {
                let path = location.path.to_string_lossy();
                write_row(out, &location.label, &path, ROW_LENGTHS);
            }
            write_row(out, "Back", "", ROW_LENGTHS);
            return;
        }
        let Some(view) = &self.view else {
            return;
        };
        for index in 0..self.count() {
            let (label, value) = self.cells(self.row(view, index), view);
            write_row(out, label, value, ROW_LENGTHS);
        }
    }
    fn help(&self) -> Cow<'_, str> {
        if self.pending.is_some() {
            return "Loading…".into();
        }
        let Some(view) = self.view.as_ref().filter(|_| !self.locations) else {
            return "".into();
        };
        let page = &view.page;
        if let Some(error) = page.error {
            return match error {
                StorageError::NotAFolder => "Choose a folder.",
                StorageError::CouldNotOpen => "Couldn't open this folder.",
            }
            .into();
        }
        if let Row::Entry(entry) = self.row(view, self.focus) {
            return entry.path.to_string_lossy();
        }
        match (page.entries.is_empty(), view.request.query.is_empty()) {
            (true, true) => "This folder is empty.".into(),
            (true, false) => "No matches.".into(),
            (false, _) => "".into(),
        }
    }
    fn focus(&self) -> usize {
        self.focus
    }
}
