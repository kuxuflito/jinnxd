//! The mods and cheat files in a game's mod folders, with the saved choices about them.
use super::{
    super::{
        lease::base_title,
        store::{ConfigStore, Result},
    },
    absolute, file_name,
    installing::installed_folders,
    repository::{Index, kept_index},
};
use crate::config::Config;
use jinnxd_catalog::{ApplicationStore, ModSelection};
use jinnxd_host::frontend::services::{CheatFile, CheatFileState, CheatGroup, GameCheat, GameMod};
use jinnxd_mods::{CHEAT_DIR, CONTENT_FOLDERS, EXEFS_CONTAINER, ROMFS_CONTAINER};
use std::{
    cell::OnceCell,
    collections::{BTreeSet, HashMap},
    fs,
    path::{Path, PathBuf},
};

pub(super) const MAX_DEPTH: usize = 64;

/// The two folders whose `contents` folder holds mods by title: the SD card's `atmosphere`
/// folder, then the mods directory.
pub(super) fn mod_roots(store: &ConfigStore, config: &Config) -> Result<[PathBuf; 2]> {
    let mods = config
        .paths
        .mods_directory
        .clone()
        .unwrap_or_else(|| store.data.join("mods"));
    Ok([
        absolute(store.data.join("sdcard/atmosphere"))?,
        absolute(mods)?,
    ])
}

/// The folders of the titles that have one under each mod root.
pub(super) struct TitleFolders([HashMap<String, PathBuf>; 2]);
impl TitleFolders {
    pub(super) fn read(roots: &[PathBuf; 2]) -> Self {
        Self(roots.each_ref().map(|root| {
            let contents = root.join("contents");
            if !contents.is_dir() {
                return HashMap::new();
            }
            directories(&contents)
                .into_iter()
                .map(|path| (file_name(&path).to_ascii_lowercase(), path))
                .collect()
        }))
    }
    /// The folders of `title`, in the order of the roots.
    fn of(&self, title: u64) -> impl Iterator<Item = &PathBuf> {
        let name = format!("{title:016x}");
        self.0.iter().filter_map(move |titles| titles.get(&name))
    }
    /// The folder of `title` in the mods directory.
    pub(super) fn in_mods_directory(&self, title: u64) -> Option<&PathBuf> {
        self.0[1].get(&format!("{title:016x}"))
    }
}

/// The saved choices a search applies to the mods and cheats it finds.
pub(super) struct Choices<'a> {
    /// The entries of the game's `mods.json`, in its order.
    pub(super) mods: &'a [ModSelection],
    /// The keys in the game's `enabled.txt`.
    pub(super) cheats: &'a BTreeSet<String>,
    /// The first eight bytes of the game's build id in hex, which cheat files are named by.
    pub(super) build: Option<&'a str>,
    /// The mods the running game started without.
    pub(super) not_running: Option<&'a BTreeSet<String>>,
}

/// The mods and cheats of a game, in the order of its folders.
#[derive(Default)]
pub(super) struct Found {
    /// None is marked deletable.
    pub(super) mods: Vec<GameMod>,
    pub(super) cheats: Vec<CheatGroup>,
}

impl Choices<'_> {
    /// Finds the mods of `title` and of its DLC `dlc`, and the cheats of `title`.
    pub(super) fn search(&self, folders: &TitleFolders, title: u64, dlc: &[u64]) -> Result<Found> {
        let mut enabled_mods = HashMap::new();
        for item in self.mods {
            enabled_mods
                .entry(item.path.as_str())
                .or_insert(item.enabled);
        }
        let mut found = Found::default();
        for folder in folders.of(title) {
            self.containers(folder, &mut found);
            self.walk(
                folder,
                &mut BTreeSet::new(),
                true,
                &enabled_mods,
                &mut found,
            )?;
        }
        for &add_on in dlc {
            for folder in folders.of(add_on) {
                self.containers(folder, &mut found);
                self.walk(
                    folder,
                    &mut BTreeSet::new(),
                    false,
                    &enabled_mods,
                    &mut found,
                )?;
            }
        }
        Ok(found)
    }

    fn containers(&self, directory: &Path, found: &mut Found) {
        for (file, kind) in [(ROMFS_CONTAINER, "RomFs"), (EXEFS_CONTAINER, "ExeFs")] {
            let path = directory.join(file);
            if path.is_file() {
                let key = path.to_string_lossy().into_owned();
                // Container matching is substring-based in launch; metadata order matters.
                let enabled = self
                    .mods
                    .iter()
                    .find(|item| key.contains(&item.path))
                    .is_none_or(|item| item.enabled);
                found.mods.push(GameMod {
                    name: format!("<{} {kind}>", file_name(directory)),
                    enabled,
                    deletable: false,
                    key,
                });
            }
        }
    }

    fn walk(
        &self,
        directory: &Path,
        ancestors: &mut BTreeSet<PathBuf>,
        include_cheats: bool,
        enabled_mods: &HashMap<&str, bool>,
        found: &mut Found,
    ) -> Result<()> {
        if ancestors.len() > MAX_DEPTH {
            log::warn!(target: "Application", "Mod folder depth exceeds {MAX_DEPTH} at {}", directory.display());
            return Ok(());
        }
        let canonical = match directory.canonicalize() {
            Ok(path) => path,
            Err(error) => {
                log::warn!(target: "Application", "Couldn't resolve mod folder {}: {error}", directory.display());
                return Ok(());
            }
        };
        let is_title = ancestors.is_empty();
        if !ancestors.insert(canonical.clone()) {
            log::warn!(target: "Application", "Mod folder cycle at {}", directory.display());
            return Ok(());
        }
        let children = directories(directory);
        let content = |name: &str| {
            children
                .iter()
                .find(|path| file_name(path).eq_ignore_ascii_case(name))
        };
        let key = directory.to_string_lossy().into_owned();
        let mod_enabled = enabled_mods.get(key.as_str()).copied().unwrap_or(true);
        let running = self
            .not_running
            .is_none_or(|disabled| !disabled.contains(&key));
        // Cheats in the title directory are the title's own, not a mod's.
        let has_mod_content = CONTENT_FOLDERS.iter().any(|name| {
            content(name).is_some()
                && (!name.eq_ignore_ascii_case(CHEAT_DIR) || (include_cheats && !is_title))
        });
        if has_mod_content {
            found.mods.push(GameMod {
                name: file_name(directory),
                enabled: mod_enabled,
                deletable: false,
                key,
            });
        }
        if include_cheats && let Some(path) = content(CHEAT_DIR) {
            let mut files = self.cheat_files(path)?;
            files.sort_by_key(|file| file.name.to_lowercase());
            if !files.is_empty() {
                found.cheats.push(CheatGroup {
                    name: if is_title {
                        String::new()
                    } else {
                        file_name(directory)
                    },
                    mod_enabled: is_title || mod_enabled && running,
                    files,
                });
            }
        }
        for path in children.iter().filter(|path| {
            !CONTENT_FOLDERS
                .iter()
                .any(|name| file_name(path).eq_ignore_ascii_case(name))
        }) {
            self.walk(path, ancestors, include_cheats, enabled_mods, found)?;
        }
        ancestors.remove(&canonical);
        Ok(())
    }

    fn cheat_files(&self, directory: &Path) -> Result<Vec<CheatFile>> {
        let entries = match fs::read_dir(directory) {
            Ok(entries) => entries,
            Err(error) => {
                log::warn!(target: "Application", "Couldn't list cheat folder {}: {error}", directory.display());
                return Ok(Vec::new());
            }
        };
        let mut result = Vec::new();
        for entry in entries {
            let path = entry.map_err(|error| error.to_string())?.path();
            if !path.is_file() {
                continue;
            }
            let stem = path
                .file_stem()
                .unwrap_or_default()
                .to_string_lossy()
                .to_uppercase();
            if !path
                .extension()
                .is_some_and(|extension| extension.to_string_lossy().eq_ignore_ascii_case("txt"))
                || stem.len() != 16
                || !stem.trim().chars().all(|c| c.is_ascii_hexdigit())
            {
                continue;
            }
            let parsed = jinnxd_mods::read_cheat_file(&path);
            let state = match &parsed {
                Err(_) => CheatFileState::Unreadable,
                Ok(file) if file.malformed => CheatFileState::Unreadable,
                Ok(file) if file.cheats.is_empty() => continue,
                Ok(_) if self.build == Some(&stem) => CheatFileState::Current,
                Ok(_) => CheatFileState::OtherVersion,
            };
            let cheats = if state == CheatFileState::Unreadable {
                Vec::new()
            } else {
                parsed
                    .map_err(|error| error.to_string())?
                    .cheats
                    .into_iter()
                    .map(|cheat| {
                        let key = format!("{stem}-<{} Cheat>", cheat.name);
                        GameCheat {
                            enabled: self.cheats.contains(&key),
                            name: cheat.name,
                            key,
                        }
                    })
                    .collect()
            };
            result.push(CheatFile {
                name: file_name(&path),
                state,
                cheats,
            });
        }
        Ok(result)
    }
}

/// The file in the title folder `title` that lists the keys of the enabled cheats.
pub(super) fn enabled_cheats_path(title: &Path) -> PathBuf {
    title.join(CHEAT_DIR).join("enabled.txt")
}
/// The keys in the enabled cheats file `path`, none without the file.
pub(super) fn read_enabled_cheats(path: &Path) -> Result<Vec<String>> {
    match fs::read_to_string(path) {
        Ok(text) => Ok(text.lines().map(str::to_owned).collect()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(error) => Err(error.to_string()),
    }
}

/// The enabled mods and cheats of a game.
#[derive(Default)]
pub(in crate::frontend_services) struct EnabledMods {
    pub(in crate::frontend_services) names: Vec<String>,
    /// The enabled cheats, each counted once however many game versions it has a file for.
    pub(in crate::frontend_services) cheats: usize,
}

/// Reads the enabled mods of many games without preparing them.
pub(in crate::frontend_services) struct EnabledModsReader<'a> {
    folders: TitleFolders,
    applications: &'a ApplicationStore,
    data: &'a Path,
    /// The `mods.repository` setting.
    repository: Option<String>,
    /// The kept index of that repository, read for the first game with an installed mod.
    index: OnceCell<Option<Index>>,
}
impl<'a> EnabledModsReader<'a> {
    pub(in crate::frontend_services) fn new(
        store: &'a ConfigStore,
        applications: &'a ApplicationStore,
    ) -> Result<Self> {
        let config = store.effective()?;
        Ok(Self {
            folders: TitleFolders::read(&mod_roots(store, &config)?),
            applications,
            data: &store.data,
            repository: config.mods.repository,
            index: OnceCell::new(),
        })
    }

    /// The enabled mods of `title` and its DLC `dlc`; none when its choices or folders cannot
    /// be read.
    pub(in crate::frontend_services) fn read(&self, title: u64, dlc: &[u64]) -> EnabledMods {
        self.enabled(title, dlc).unwrap_or_else(|error| {
            log::warn!(target: "Application", "Couldn't list the mods of {title:016x}: {error}");
            EnabledMods::default()
        })
    }

    fn enabled(&self, title: u64, dlc: &[u64]) -> Result<EnabledMods> {
        if std::iter::once(title)
            .chain(dlc.iter().copied())
            .all(|title| self.folders.of(title).next().is_none())
        {
            return Ok(EnabledMods::default());
        }
        let mods = self
            .applications
            .mod_entries(title)
            .map_err(|error| error.to_string())?;
        let own_folder = self.folders.in_mods_directory(title);
        let cheats = own_folder
            .map(|folder| read_enabled_cheats(&enabled_cheats_path(folder)))
            .transpose()?
            .unwrap_or_default()
            .into_iter()
            .collect();
        let choices = Choices {
            mods: &mods,
            cheats: &cheats,
            build: None,
            not_running: None,
        };
        let found = choices.search(&self.folders, title, dlc)?;
        let installed = own_folder
            .map(|folder| installed_folders(folder, title))
            .unwrap_or_default();
        let mut names: Vec<String> = found
            .mods
            .into_iter()
            .filter(|item| item.enabled)
            .map(|item| {
                installed
                    .iter()
                    .find(|folder| folder.key() == item.key)
                    .and_then(|folder| self.repository_name(title, &folder.installed.mod_id))
                    .unwrap_or(item.name)
            })
            .collect();
        let mut seen = BTreeSet::new();
        names.retain(|name| seen.insert(name.clone()));
        let cheats = found
            .cheats
            .iter()
            .filter(|group| group.mod_enabled)
            .flat_map(|group| &group.files)
            .flat_map(|file| &file.cheats)
            .filter(|cheat| cheat.enabled)
            .map(|cheat| cheat.name.as_str())
            .collect::<BTreeSet<_>>()
            .len();
        Ok(EnabledMods { names, cheats })
    }

    /// The name the mod repository gives its mod `id` of `title`.
    fn repository_name(&self, title: u64, id: &str) -> Option<String> {
        let index = self
            .index
            .get_or_init(|| kept_index(self.data, self.repository.as_deref()?))
            .as_ref()?;
        index
            .mods
            .iter()
            .find(|entry| {
                entry.id == id && entry.application().map(base_title) == Some(base_title(title))
            })
            .map(|entry| entry.name.clone())
    }
}

pub(super) fn directories(path: &Path) -> Vec<PathBuf> {
    match fs::read_dir(path) {
        Ok(entries) => entries
            .filter_map(|entry| match entry {
                Ok(entry) => Some(entry),
                Err(error) => {
                    log::warn!(target: "Application", "Couldn't read folder entry: {error}");
                    None
                }
            })
            .map(|entry| entry.path())
            .filter(|path| path.is_dir())
            .collect(),
        Err(error) => {
            log::warn!(target: "Application", "Couldn't list folder {}: {error}", path.display());
            Vec::new()
        }
    }
}
