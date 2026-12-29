//! Discovery and persisted choices for a game's mods and cheat files, and the mods of the mod
//! repository.
mod choosing;
mod folders;
mod importing;
mod installing;
mod repository;
#[cfg(test)]
mod tests;

use super::{
    content::Content,
    store::{self, ConfigStore, Result},
};
use folders::{
    Choices, TitleFolders, directories, enabled_cheats_path, mod_roots, read_enabled_cheats,
};
pub(super) use folders::{EnabledMods, EnabledModsReader};
use jinnxd_catalog::{ApplicationStore, ContentLoader, LaunchOptions, ModSelection};
use jinnxd_content::GuestTarget;
use jinnxd_host::{
    frontend::services::{CheatFileState, ModsDocument, RepositoryState, RepositoryView},
    ui::Entry,
};
use jinnxd_mods::{CONTENT_FOLDERS, EXEFS_CONTAINER, ROMFS_CONTAINER};
use repository::Listing;
pub(super) use repository::RepositoryReads;
use std::{
    collections::{BTreeSet, HashMap},
    path::{Path, PathBuf},
};

const SAVE_FAILED: &str = "Couldn't save changes.";

pub(super) struct GameMods {
    title: u64,
    target: GuestTarget,
    roots: [PathBuf; 2],
    /// The SD card root, where repository mods place their `sdcard` files.
    sd_card: PathBuf,
    applications: ApplicationStore,
    /// The build id of the game's `main` module.
    build_id: Option<Vec<u8>>,
    /// The first eight bytes of `build_id` in hex, which cheat files are named by.
    build: Option<String>,
    /// The `mods.repository` setting.
    base: Option<String>,
    /// The repository's index as the menu has it.
    index: RepositoryIndex,
    /// The repository mod folders installed for the game.
    installed: Vec<installing::InstalledFolder>,
    /// The settings the last enabled repository mod suggests, until answered.
    offer: Option<choosing::Offer>,
    dlc: Vec<u64>,
    live: bool,
    disabled_paths: BTreeSet<String>,
    document: ModsDocument,
}

/// The repository's index as the Mods menu has it.
enum RepositoryIndex {
    /// The `mods.repository` setting is empty, or the page shows the running game's cheats.
    Off,
    Read(Listing),
    /// Why the index could not be read.
    Unreadable(String),
}

/// The complete enabled-key set, ready for runtime application before saving.
pub(super) struct CheatChange {
    keys: Vec<String>,
}
impl CheatChange {
    pub(super) fn keys(&self) -> &[String] {
        &self.keys
    }
}

impl RepositoryIndex {
    fn of(read: Result<Listing>) -> Self {
        match read {
            Ok(listing) => Self::Read(listing),
            Err(error) => Self::Unreadable(error),
        }
    }
}

impl GameMods {
    pub(super) fn load(
        loader: &mut ContentLoader,
        entry: &Entry,
        options: LaunchOptions,
        store: &ConfigStore,
        live: bool,
        disabled_paths: Option<&BTreeSet<String>>,
        reads: &mut RepositoryReads,
    ) -> Result<Self> {
        let config = store.effective()?;
        let roots = mod_roots(store, &config)?;
        let base = config.mods.repository;
        let content = Content::load(loader, entry, options)?;
        let dlc = content
            .dlc
            .iter()
            .filter(|item| item.readable)
            .map(|item| item.title)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let launch_options = LaunchOptions {
            application_id: entry.application_id,
            ..options
        };
        let build_id = loader
            .prepare_with_registration(&entry.path, launch_options, |_, _| Ok(()))
            .ok()
            .and_then(|launch| {
                launch
                    .modules
                    .iter()
                    .find(|module| module.name == "main")
                    .or_else(|| launch.modules.first())
                    .map(|module| module.image.build_id().to_vec())
            });
        let build = build_id
            .as_ref()
            .map(|id| id[..8].iter().map(|byte| format!("{byte:02X}")).collect());
        let index = match (&base, live) {
            (Some(base), false) => RepositoryIndex::of(reads.listing(base, &store.data, false)),
            _ => RepositoryIndex::Off,
        };
        let mut state = Self {
            title: entry.application_id,
            target: entry.target,
            roots,
            sd_card: absolute(store.data.join("sdcard"))?,
            applications: ApplicationStore::new(store.data.join("games")),
            build_id,
            build,
            base,
            index,
            installed: Vec::new(),
            offer: None,
            dlc,
            live,
            disabled_paths: disabled_paths.cloned().unwrap_or_default(),
            document: ModsDocument {
                mods: Vec::new(),
                cheats: Vec::new(),
                live,
                repository: RepositoryView::default(),
            },
        };
        state.refresh()?;
        Ok(state)
    }

    pub(super) fn view(&self) -> ModsDocument {
        self.document.clone()
    }

    /// Reads the repository's index again.
    pub(super) fn reread(&mut self, reads: &mut RepositoryReads, data: &Path) -> Result<()> {
        if let Some(base) = &self.base
            && !self.live
        {
            self.index = RepositoryIndex::of(reads.listing(base, data, true));
        }
        self.refresh()
    }

    fn refresh(&mut self) -> Result<()> {
        let folders = TitleFolders::read(&self.roots);
        self.installed = folders
            .in_mods_directory(self.title)
            .map(|title| installing::installed_folders(title, self.title))
            .unwrap_or_default();
        let selections = self.applications.mod_entries(self.title).unwrap_or_else(|error| {
            log::warn!(target: "Application", "Couldn't read mod choices for {:016x}: {error}", self.title);
            Vec::new()
        });
        let mut enabled_mods = HashMap::new();
        for item in &selections {
            enabled_mods
                .entry(item.path.clone())
                .or_insert(item.enabled);
        }
        let enabled_cheats = self.read_enabled().unwrap_or_else(|error| {
            log::warn!(target: "Application", "Couldn't read enabled cheats for {:016x}: {error}", self.title);
            Vec::new()
        }).into_iter().collect();
        let found = Choices {
            mods: &selections,
            cheats: &enabled_cheats,
            build: self.build.as_deref(),
            not_running: self.live.then_some(&self.disabled_paths),
        }
        .search(&folders, self.title, &self.dlc)?;
        let mut document = ModsDocument {
            mods: found.mods,
            cheats: found.cheats,
            live: self.live,
            repository: self.repository_view(&enabled_mods),
        };
        for item in &mut document.mods {
            item.deletable = self.deletable(Path::new(&item.key));
        }
        let collation = super::collation::Collation::for_user();
        document
            .mods
            .sort_by(|a, b| collation.compare(&a.name, &b.name).then(a.key.cmp(&b.key)));
        document.mods.dedup_by(|a, b| a.key == b.key);
        let listed = self.listed_keys();
        document.mods.retain(|item| !listed.contains(&item.key));
        document.cheats.sort_by(|a, b| {
            (!a.name.is_empty())
                .cmp(&(!b.name.is_empty()))
                .then_with(|| collation.compare(&a.name, &b.name))
        });
        self.document = document;
        Ok(())
    }

    pub(super) fn set_mod(&mut self, key: &str, enabled: bool) -> Result<()> {
        self.change_mods(Some(key), enabled)
    }
    pub(super) fn all_mods(&mut self, enabled: bool) -> Result<()> {
        self.change_mods(None, enabled)
    }
    fn change_mods(&mut self, key: Option<&str>, enabled: bool) -> Result<()> {
        if self.live {
            return Err(SAVE_FAILED.into());
        }
        self.refresh()?;
        if key.is_some_and(|key| !self.document.mods.iter().any(|item| item.key == key)) {
            return Err(SAVE_FAILED.into());
        }
        let mut choices = self
            .document
            .mods
            .iter()
            .map(|item| ModSelection {
                name: Some(item.name.clone()),
                path: item.key.clone(),
                enabled: if key.is_none_or(|key| key == item.key) {
                    enabled
                } else {
                    item.enabled
                },
            })
            .collect::<Vec<_>>();
        let listed = self.listed_keys();
        choices.extend(
            self.mod_selections()?
                .into_iter()
                .filter(|entry| listed.contains(&entry.path)),
        );
        self.save_selections(&choices)?;
        self.refresh()
    }

    /// The game's `mods.json` entries.
    fn mod_selections(&self) -> Result<Vec<ModSelection>> {
        match self.applications.mod_entries(self.title) {
            Ok(entries) => Ok(entries),
            Err(jinnxd_catalog::CatalogError::Json(_)) => Ok(Vec::new()),
            Err(_) => Err(SAVE_FAILED.into()),
        }
    }
    fn save_selections(&self, entries: &[ModSelection]) -> Result<()> {
        self.applications
            .save_mod_entries(self.title, entries)
            .map_err(|_| SAVE_FAILED.to_owned())
    }

    pub(super) fn prepare_cheat(&mut self, key: &str, enabled: bool) -> Result<CheatChange> {
        self.prepare_cheats(Some(key), enabled)
    }
    pub(super) fn prepare_all_cheats(&mut self, enabled: bool) -> Result<CheatChange> {
        self.prepare_cheats(None, enabled)
    }
    fn prepare_cheats(&mut self, key: Option<&str>, enabled: bool) -> Result<CheatChange> {
        self.refresh()?;
        let switchable = self
            .document
            .cheats
            .iter()
            .filter(|group| group.mod_enabled)
            .flat_map(|group| &group.files)
            .filter(|file| file.state == CheatFileState::Current)
            .flat_map(|file| &file.cheats)
            .map(|cheat| cheat.key.clone())
            .collect::<BTreeSet<_>>();
        if key.is_some_and(|key| !switchable.contains(key)) {
            return Err(SAVE_FAILED.into());
        }
        let mut keys = self.read_enabled().map_err(|_| SAVE_FAILED.to_owned())?;
        for current in switchable
            .iter()
            .filter(|current| key.is_none_or(|key| key == *current))
        {
            if enabled {
                if !keys.contains(current) {
                    keys.push(current.clone());
                }
            } else {
                keys.retain(|key| key != current);
            }
        }
        Ok(CheatChange { keys })
    }
    pub(super) fn save_cheats(&mut self, change: CheatChange) -> Result<()> {
        store::durable_bytes(&self.enabled_path()?, change.keys.join("\n").as_bytes())
            .map_err(|_| SAVE_FAILED.to_owned())?;
        self.refresh()
    }
    fn enabled_path(&self) -> Result<PathBuf> {
        let directory = find_title(&self.roots[1], self.title)?
            .unwrap_or_else(|| self.roots[1].join(format!("contents/{:016x}", self.title)));
        Ok(enabled_cheats_path(&directory))
    }
    fn read_enabled(&self) -> Result<Vec<String>> {
        read_enabled_cheats(&self.enabled_path()?)
    }
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}
fn find_title(root: &Path, title: u64) -> Result<Option<PathBuf>> {
    let contents = root.join("contents");
    if !contents.is_dir() {
        return Ok(None);
    }
    let name = format!("{title:016x}");
    Ok(directories(&contents)
        .into_iter()
        .find(|path| file_name(path).eq_ignore_ascii_case(&name)))
}

fn absolute(path: PathBuf) -> Result<PathBuf> {
    if path.is_absolute() {
        Ok(path)
    } else {
        Ok(std::env::current_dir()
            .map_err(|error| error.to_string())?
            .join(path))
    }
}
