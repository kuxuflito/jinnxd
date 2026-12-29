//! The game folders on the worker: the Game folders screen's requests and
//! the folder a pick adds, for that screen and the setup step. The list is
//! the settings document's `game_dirs`.
use super::{Backend, picks::Purpose};
use crate::frontend_services::{
    lease::{Target, base_title},
    storage::same_folder,
    store::{self, CommitError, ConfigStore, Draft, Result, durable_json, read_json},
    worker::Output,
};
use jinnxd_host::frontend::services::{
    Event, FoldersDocument, FoldersEvent, FoldersNotice, FoldersOperation, GameFolder,
};
use jinnxd_host::ui::Entry;
use serde_json::Value;
use std::path::{Path, PathBuf};

/// Why a game folder was not added.
#[derive(Debug)]
pub(super) enum FolderError {
    /// The path is not absolute.
    NotAFolder,
    NotFound,
    /// The settings refused the change; the message says why.
    Refused(String),
    Save(store::SaveError),
}
impl From<CommitError> for FolderError {
    fn from(error: CommitError) -> Self {
        match error {
            CommitError::Refused(message) => Self::Refused(message),
            CommitError::Save(error) => Self::Save(error),
        }
    }
}
impl std::fmt::Display for FolderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotAFolder => f.write_str("Choose a folder."),
            Self::NotFound => f.write_str("Folder not found."),
            Self::Refused(message) => f.write_str(message),
            Self::Save(error) if error.disk_full() => f.write_str("Not enough space."),
            Self::Save(error) => error.fmt(f),
        }
    }
}

impl Backend {
    /// Answers every request with a [`FoldersEvent`]; Add answers once
    /// its pick ends.
    pub(super) fn folders_command(
        &mut self,
        request: u64,
        operation: FoldersOperation,
        output: &Output,
    ) -> Result<()> {
        match operation {
            FoldersOperation::Open => {
                self.folders_done(request, Ok(None), output);
                Ok(())
            }
            FoldersOperation::Add => self.browse(Purpose::Folders(request), output).map(drop),
            FoldersOperation::Remove(path) => {
                let removed = self.remove_folder(&path);
                let changed = removed.is_ok();
                self.folders_done(
                    request,
                    removed.map(|()| Some(FoldersNotice::Removed)),
                    output,
                );
                if changed {
                    self.refresh(output)
                } else {
                    Ok(())
                }
            }
        }
    }
    /// Add's pick ended: the folder is added, or the list comes back as it was.
    pub(super) fn folder_chosen(
        &mut self,
        request: u64,
        path: Option<PathBuf>,
        output: &Output,
    ) -> Result<()> {
        let Some(path) = path else {
            self.folders_done(request, Ok(None), output);
            return Ok(());
        };
        match self.add_folder(&path) {
            Ok(true) => {
                self.folders_done(request, Ok(Some(FoldersNotice::Added)), output);
                self.refresh(output)
            }
            Ok(false) => {
                self.folders_done(request, Ok(Some(FoldersNotice::AlreadyThere)), output);
                Ok(())
            }
            Err(error) => {
                self.folders_done(request, Err(error.to_string()), output);
                Ok(())
            }
        }
    }
    fn folders_done(
        &self,
        request: u64,
        notice: std::result::Result<Option<FoldersNotice>, String>,
        output: &Output,
    ) {
        let result = notice.map(|notice| FoldersDocument {
            folders: self
                .folders
                .iter()
                .map(|path| GameFolder {
                    path: path.clone(),
                    available: path.is_dir(),
                })
                .collect(),
            notice,
        });
        output.deliver(Event::Folders(FoldersEvent { request, result }));
    }
    /// Adds a game folder at the end of the list and saves it. False when
    /// the folder is already in the list.
    pub(super) fn add_folder(&mut self, path: &Path) -> std::result::Result<bool, FolderError> {
        if !path.is_absolute() {
            return Err(FolderError::NotAFolder);
        }
        let path = std::path::absolute(path).map_err(|_| FolderError::NotAFolder)?;
        if !path.is_dir() {
            return Err(FolderError::NotFound);
        }
        let (draft, mut folders) = settings_folders(&self.store)?;
        if folders.iter().any(|folder| same_folder(folder, &path)) {
            self.folders = folders;
            return Ok(false);
        }
        folders.push(path);
        self.folders = save_folders(&self.store, draft, &folders)?;
        Ok(true)
    }
    fn remove_folder(&mut self, path: &Path) -> std::result::Result<(), String> {
        let (draft, mut folders) = settings_folders(&self.store).map_err(String::from)?;
        if !folders.iter().any(|folder| same_folder(folder, path)) {
            return Err("Folder list changed. Try again.".into());
        }
        folders.retain(|folder| !same_folder(folder, path));
        self.folders = save_folders(&self.store, draft, &folders)
            .map_err(|error| FolderError::from(error).to_string())?;
        self.remove_decompressed_files(path);
        Ok(())
    }
    /// Removes the decompressed copies of the NSZ and XCZ games that left
    /// the library with `folder`. A game still found in a remaining folder
    /// keeps them, and so does a game being played: its next launch would
    /// otherwise decompress it again.
    fn remove_decompressed_files(&self, folder: &Path) {
        let within = |entry: &Entry, folders: &[PathBuf]| {
            entry
                .path
                .ancestors()
                .skip(1)
                .any(|parent| folders.iter().any(|folder| same_folder(folder, parent)))
        };
        let remaining = self.library_folders();
        let removed_folder = [folder.to_path_buf()];
        let (kept, removed): (Vec<&Entry>, Vec<&Entry>) = self
            .entries
            .iter()
            .filter(|entry| within(entry, &remaining) || within(entry, &removed_folder))
            .partition(|entry| within(entry, &remaining));
        let games = self.store.data.join("games");
        for entry in removed {
            let title = base_title(entry.application_id);
            let compressed = jinnxd_catalog::PackageFormat::of(&entry.path)
                .is_some_and(jinnxd_catalog::PackageFormat::is_compressed);
            if !compressed
                || kept
                    .iter()
                    .any(|kept| base_title(kept.application_id) == title)
            {
                continue;
            }
            if Target::new(title, &entry.path)
                .map_or(true, |target| self.resources.playing(&target))
            {
                log::info!(target: "Application", "Kept the decompressed files of {title:016x}, which is being played");
                continue;
            }
            if let Err(error) = jinnxd_diagnostics::game_tools::clear_cache(
                &games,
                title,
                jinnxd_diagnostics::game_tools::CachePart::Decompressed,
            ) {
                log::warn!(target: "Application", "Couldn't remove the decompressed files of {title:016x}: {error}");
            }
        }
    }
    /// The folders the library scans: the game folders, then this session's
    /// others not among them.
    pub(super) fn library_folders(&self) -> Vec<PathBuf> {
        let mut folders = self.folders.clone();
        for folder in &self.session_folders {
            if !folders.iter().any(|kept| same_folder(kept, folder)) {
                folders.push(folder.clone());
            }
        }
        folders
    }
}

/// A settings draft and its game folders.
fn settings_folders(
    store: &ConfigStore,
) -> std::result::Result<(Draft, Vec<PathBuf>), CommitError> {
    let draft = store.begin()?;
    let folders = serde_json::from_value(draft.values["game_dirs"].clone())
        .map_err(|_| "Folder list is damaged.")?;
    Ok((draft, folders))
}
/// Saves `folders` as the game folders; the saved list comes back.
fn save_folders(
    store: &ConfigStore,
    mut draft: Draft,
    folders: &[PathBuf],
) -> std::result::Result<Vec<PathBuf>, CommitError> {
    let value = serde_json::to_value(folders).map_err(|error| error.to_string())?;
    store.edit(&mut draft, "game_dirs", value)?;
    store.try_commit(&draft)?;
    Ok(folders.to_vec())
}

/// The game folders an earlier version kept in `frontend.json` beside the
/// data, still to be moved to the settings document.
pub(super) struct EarlierFolders {
    path: PathBuf,
    document: Value,
    folders: Vec<PathBuf>,
}
/// The earlier folders, or `None` when there are none to move.
pub(super) fn earlier_folders(data: &Path) -> Result<Option<EarlierFolders>> {
    let path = data.join("frontend.json");
    let Some(mut document) = read_json(&path)? else {
        return Ok(None);
    };
    let Some(folders) = document
        .as_object_mut()
        .and_then(|fields| fields.remove("folders"))
    else {
        return Ok(None);
    };
    let folders = serde_json::from_value(folders).map_err(|_| "Folder list is damaged.")?;
    Ok(Some(EarlierFolders {
        path,
        document,
        folders,
    }))
}
impl EarlierFolders {
    /// Adds the folders not already among the settings' game folders, in
    /// their order, then drops them from `frontend.json`; a start after a
    /// failure in between adds nothing twice. The saved list comes back;
    /// on failure, why, and the folders.
    pub(super) fn move_to_settings(
        self,
        store: &ConfigStore,
    ) -> std::result::Result<Vec<PathBuf>, (String, Vec<PathBuf>)> {
        let moved = || -> std::result::Result<Vec<PathBuf>, String> {
            let (draft, mut folders) = settings_folders(store)?;
            let before = folders.len();
            for folder in &self.folders {
                if !folders.iter().any(|kept| same_folder(kept, folder)) {
                    folders.push(folder.clone());
                }
            }
            if folders.len() != before {
                save_folders(store, draft, &folders)?;
            }
            durable_json(&self.path, &self.document)?;
            Ok(store.effective()?.game_dirs)
        };
        moved().map_err(|error| (error, self.folders.clone()))
    }
}
