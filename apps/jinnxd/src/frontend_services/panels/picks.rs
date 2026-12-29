//! What the storage browser is opened for, its options per caller, and what
//! a pick does when it ends.
use super::{
    Backend,
    setup::{At, Pick},
};
use crate::frontend_services::{storage, store::Result, worker::Output};
use jinnxd_host::frontend::services::{
    Event, FileChoice, StorageEvent, StorageOptions, StorageSelect,
};
use std::path::{Path, PathBuf};

#[derive(Clone)]
pub(in crate::frontend_services) enum Purpose {
    Amiibo(u64),
    /// Game folders' Add, answering its request.
    Folders(u64),
    /// A setup step's or the Keys and firmware page's pick; choosing it
    /// continues there.
    Setup(Pick, At),
    /// For a screen that asked with `Command::ChooseFile`.
    Choice(FileChoice),
    GameContent {
        request: u64,
        token: u64,
        mods: bool,
    },
}
impl Backend {
    /// Opens the storage browser for `purpose` over whatever shows. One
    /// browser is open at a time: while one is, `purpose` is answered as
    /// cancelled and the open one goes on. False when refused.
    pub(super) fn browse(&mut self, purpose: Purpose, output: &Output) -> Result<bool> {
        if self.picking.is_some() {
            self.answer(purpose, None, output)?;
            return Ok(false);
        }
        let options = self.storage_options(&purpose);
        self.picking = Some(purpose);
        output.deliver(Event::Storage(StorageEvent::Open(options)));
        Ok(true)
    }
    fn storage_options(&self, purpose: &Purpose) -> StorageOptions {
        let folders = &self.library_folders();
        let content = |title: &str, start: PathBuf, select, extensions: &[&str]| StorageOptions {
            title: title.into(),
            start,
            select,
            extensions: extensions
                .iter()
                .map(|&extension| extension.into())
                .collect(),
            locations: storage::content_locations(folders),
        };
        let start = storage::content_start(folders);
        match purpose {
            Purpose::Amiibo(_) => content(
                "Load figure file",
                self.file_folder.clone().unwrap_or(start),
                StorageSelect::File,
                &[".bin"],
            ),
            Purpose::Folders(_) | Purpose::Setup(Pick::Folder, _) => self.folder_options(),
            Purpose::Setup(Pick::Keys, _) => content(
                "Install keys",
                self.setup_pick_start(),
                StorageSelect::FolderOrFile,
                &[".keys"],
            ),
            Purpose::Setup(Pick::Firmware, _) => content(
                "Install firmware",
                self.setup_pick_start(),
                StorageSelect::FolderOrFile,
                &[".zip", ".xci"],
            ),
            // As it was, even if since removed: the browser says so.
            Purpose::GameContent { mods: false, .. } => content(
                "Add file",
                self.file_folder.clone().unwrap_or(start),
                StorageSelect::File,
                &[".nsp", ".xci", ".nup"],
            ),
            Purpose::GameContent { mods: true, .. } => {
                content("Add mod", start, StorageSelect::FolderOrFile, &[".zip"])
            }
            Purpose::Choice(choice) => {
                // The session's last export or import folder, as it was.
                let saves = self.save_folder.clone().unwrap_or(start);
                match choice {
                    FileChoice::SaveExport => content("Export", saves, StorageSelect::Folder, &[]),
                    FileChoice::SaveImport => {
                        content("Import", saves, StorageSelect::FolderOrFile, &[".zip"])
                    }
                    // The session's last picture folder, as it was.
                    FileChoice::AvatarImage => StorageOptions {
                        title: "Choose image".into(),
                        start: self
                            .image_folder
                            .clone()
                            .unwrap_or_else(storage::image_start),
                        select: StorageSelect::File,
                        extensions: vec![".png".into(), ".jpg".into(), ".jpeg".into()],
                        locations: storage::image_locations(),
                    },
                }
            }
        }
    }
    /// Adding a game folder: folders only, from the first game folder that
    /// exists or home.
    fn folder_options(&self) -> StorageOptions {
        let folders = &self.folders;
        StorageOptions {
            title: "Add library folder".into(),
            start: storage::content_start(folders),
            select: StorageSelect::Folder,
            extensions: Vec::new(),
            locations: storage::folder_locations(folders),
        }
    }
    /// The open pick ended with `path`, or `None` when cancelled.
    pub(super) fn chosen(&mut self, path: Option<PathBuf>, output: &Output) -> Result<()> {
        match self.picking.take() {
            Some(purpose) => self.answer(purpose, path, output),
            None => Ok(()),
        }
    }
    fn answer(&mut self, purpose: Purpose, path: Option<PathBuf>, output: &Output) -> Result<()> {
        match purpose {
            Purpose::GameContent {
                request,
                token,
                mods,
            } => self.game_content_picked(request, token, mods, path, output),
            Purpose::Amiibo(visit) => {
                if let Some(path) = path {
                    self.file_folder = path.parent().map(Path::to_path_buf);
                    if let Some(amiibo) = &self.amiibo {
                        amiibo.file(visit, path)?;
                    }
                }
                Ok(())
            }
            Purpose::Folders(request) => self.folder_chosen(request, path, output),
            Purpose::Setup(pick, at) => match path {
                Some(path) => self.setup_picked(pick, at, path, output),
                None => self.setup_pick_cancelled(at, output),
            },
            Purpose::Choice(choice) => {
                if let Some(path) = &path {
                    match choice {
                        // The next picture pick starts beside this one.
                        FileChoice::AvatarImage => {
                            self.image_folder = path.parent().map(Path::to_path_buf)
                        }
                        // An export's folder, or the folder that holds what was imported.
                        FileChoice::SaveExport if path.is_dir() => {
                            self.save_folder = Some(path.clone())
                        }
                        _ => self.save_folder = path.parent().map(Path::to_path_buf),
                    }
                }
                output.deliver(Event::FileChosen(path));
                Ok(())
            }
        }
    }
}
