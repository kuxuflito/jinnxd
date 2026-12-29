//! Folders scanned for the library. Services read, add and remove them;
//! the screen owns focus and the removal confirmation.
use super::{Requests, Sheet, write_row};
use crate::{
    frontend::services::{Command, FoldersDocument, FoldersNotice, FoldersOperation, Services},
    ui::{
        focus::{Ends, step},
        input::Action,
        services::queue_failed,
    },
};
use std::{borrow::Cow, path::PathBuf};

/// Graphemes shown of a row's label; the value shows whole.
const ROW_LENGTHS: (usize, usize) = (80, usize::MAX);
/// Add folder, the first row of the list.
const ADD: usize = 0;
/// Cancel, the second row of the remove confirmation.
const CANCEL: usize = 1;

pub(super) struct Folders {
    port: Services,
    /// `None` until the first answer.
    document: Option<FoldersDocument>,
    /// The outstanding request.
    pending: Option<u64>,
    /// Why the last request failed.
    error: Option<String>,
    /// The folder the remove confirmation asks about.
    remove: Option<PathBuf>,
    /// The row the focus returns to after a request or the confirmation.
    resume: usize,
    focus: usize,
}
impl Folders {
    pub(super) fn open(port: Services, requests: &mut Requests) -> Self {
        let mut folders = Self {
            port,
            document: None,
            pending: None,
            error: None,
            remove: None,
            resume: 0,
            focus: 0,
        };
        folders.request(FoldersOperation::Open, ADD, requests);
        folders
    }
    fn request(&mut self, operation: FoldersOperation, focus: usize, requests: &mut Requests) {
        self.resume = focus;
        self.error = None;
        self.focus = 0;
        let request = requests.next();
        match self.port.try_send(Command::Folders { request, operation }) {
            Ok(()) => self.pending = Some(request),
            Err(error) => self.error = Some(queue_failed(error)),
        }
    }
    /// The answer to the outstanding request; any other is stale.
    pub(super) fn done(&mut self, request: u64, result: Result<FoldersDocument, String>) {
        if self.pending != Some(request) {
            return;
        }
        self.pending = None;
        self.remove = None;
        match result {
            Ok(document) => self.document = Some(document),
            Err(error) => self.error = Some(error),
        }
        self.focus = self.resume.min(self.count() - 1);
    }
    fn folders(&self) -> &[crate::frontend::services::GameFolder] {
        self.document
            .as_ref()
            .map_or(&[], |document| &document.folders)
    }
    /// Add folder, the folders, Refresh and Back; two rows while confirming.
    fn count(&self) -> usize {
        if self.remove.is_some() {
            2
        } else {
            self.folders().len() + 3
        }
    }
    /// Applies `action`. True when the screen closes.
    pub(super) fn act(&mut self, action: Action, requests: &mut Requests) -> bool {
        if action == Action::Back {
            if self.remove.is_some() && self.pending.is_none() {
                self.remove = None;
                self.focus = self.resume;
                return false;
            }
            return true;
        }
        if self.pending.is_some() {
            return false;
        }
        match action {
            Action::Up => self.focus = step(self.focus, self.count(), -1, Ends::Wrap),
            Action::Down => self.focus = step(self.focus, self.count(), 1, Ends::Wrap),
            Action::Accept | Action::Right => return self.activate(requests),
            _ => {}
        }
        false
    }
    fn activate(&mut self, requests: &mut Requests) -> bool {
        if let Some(path) = &self.remove {
            if self.focus == CANCEL {
                self.remove = None;
                self.focus = self.resume;
            } else {
                let operation = FoldersOperation::Remove(path.clone());
                self.request(operation, self.resume, requests);
            }
            return false;
        }
        let folders = self.folders().len();
        match self.focus {
            ADD => self.request(FoldersOperation::Add, ADD, requests),
            focus if focus <= folders => {
                self.resume = focus;
                self.remove = Some(self.folders()[focus - 1].path.clone());
                self.focus = CANCEL;
            }
            focus if focus == folders + 1 => self.request(FoldersOperation::Open, focus, requests),
            _ => return true,
        }
        false
    }
}
impl Sheet for Folders {
    fn title(&self) -> Cow<'_, str> {
        if self.remove.is_some() {
            "Remove folder?"
        } else {
            "Folders"
        }
        .into()
    }
    fn scope(&self) -> Option<Cow<'_, str>> {
        None
    }
    fn write_list(&self, out: &mut String) {
        if self.pending.is_some() {
            write_row(out, "Working…", "", ROW_LENGTHS);
            return;
        }
        if self.remove.is_some() {
            write_row(out, "Remove from library", "", ROW_LENGTHS);
            write_row(out, "Cancel", "", ROW_LENGTHS);
            return;
        }
        write_row(out, "Add folder", "", ROW_LENGTHS);
        for folder in self.folders() {
            let path = folder.path.to_string_lossy();
            let value = if folder.available { "" } else { "Unavailable" };
            write_row(out, &path, value, ROW_LENGTHS);
        }
        write_row(out, "Refresh", "", ROW_LENGTHS);
        write_row(out, "Back", "", ROW_LENGTHS);
    }
    fn help(&self) -> Cow<'_, str> {
        if let Some(error) = &self.error {
            return error.into();
        }
        if self.pending.is_some() {
            return "".into();
        }
        if let Some(path) = &self.remove {
            return path.to_string_lossy();
        }
        let folders = self.folders();
        if let Some(folder) = self
            .focus
            .checked_sub(1)
            .and_then(|index| folders.get(index))
        {
            return if folder.available {
                "A / Enter  Remove from library"
            } else {
                "Not found. Reconnect the drive and refresh."
            }
            .into();
        }
        if folders.is_empty() {
            return "Add a folder with your games.".into();
        }
        match self.document.as_ref().and_then(|document| document.notice) {
            Some(FoldersNotice::Added) => "Folder added. Refreshing the library.",
            Some(FoldersNotice::AlreadyThere) => "This folder is already in the library.",
            Some(FoldersNotice::Removed) => "Folder removed.",
            None => "",
        }
        .into()
    }
    fn focus(&self) -> usize {
        self.focus
    }
}
