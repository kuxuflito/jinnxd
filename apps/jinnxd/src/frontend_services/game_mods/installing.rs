//! Installing, updating and removing repository mods. An installed repository mod is one folder
//! per variant (or one folder) in the game's folder under `<mods directory>/contents`, each with
//! a `repository.json` that names the mod; the mod loader ignores the file.
use super::{
    GameMods, file_name,
    importing::{safe_path, sweep_leftovers, temporary_folder},
    repository::{Destination, Fetch, Location, Mod, folder_name},
};
use crate::frontend_services::store::Result;
use jinnxd_catalog::ModSelection;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
};

/// The file that marks a mod folder as installed from a repository.
pub(super) const MARKER: &str = "repository.json";
const RUNNING: &str = "Close the game to install, update or remove its mods.";

/// What `repository.json` holds.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub(super) struct Installed {
    pub(super) application_id: String,
    pub(super) mod_id: String,
    pub(super) variant: Option<String>,
    pub(super) version: String,
}

/// An installed repository mod folder.
#[derive(Clone, Debug)]
pub(super) struct InstalledFolder {
    pub(super) path: PathBuf,
    pub(super) installed: Installed,
}
impl InstalledFolder {
    /// The folder's key in `mods.json` and in the menu.
    pub(super) fn key(&self) -> String {
        self.path.to_string_lossy().into_owned()
    }
}

/// The repository mod folders in `title`, the game's folder in the mods directory: the folders
/// whose `repository.json` names the game and a mod and variant whose folder has the folder's
/// name, so a folder renamed by hand is not one.
pub(super) fn installed_folders(title: &Path, application: u64) -> Vec<InstalledFolder> {
    let Ok(entries) = fs::read_dir(title) else {
        return Vec::new();
    };
    let mut folders: Vec<_> = entries
        .filter_map(|entry| {
            let path = entry.ok()?.path();
            let bytes = fs::read(path.join(MARKER)).ok()?;
            let installed: Installed = serde_json::from_slice(&bytes).ok()?;
            let ours = u64::from_str_radix(&installed.application_id, 16) == Ok(application)
                && path.file_name().is_some_and(|name| {
                    *name == *folder_name(&installed.mod_id, installed.variant.as_deref())
                });
            ours.then_some(InstalledFolder { path, installed })
        })
        .collect();
    folders.sort_by(|a, b| a.path.cmp(&b.path));
    folders
}

impl GameMods {
    /// Installs the repository mod `id`, every variant of it, with each folder disabled; an
    /// installed mod is replaced by the repository's version.
    pub(in crate::frontend_services) fn install(&mut self, id: &str, running: bool) -> Result<()> {
        self.install_mod(id, running)?.map_err(|missing| missing.0)
    }

    /// Installs the repository mod `id` as `install` does; the inner error says the mod's folders
    /// are installed but some of its SD card files are not.
    pub(super) fn install_mod(
        &mut self,
        id: &str,
        running: bool,
    ) -> Result<std::result::Result<(), SdCardFilesMissing>> {
        if running {
            return Err(RUNNING.into());
        }
        self.refresh()?;
        let listing = self.listing()?;
        let entry = listing
            .index
            .mods
            .iter()
            .find(|entry| entry.id == id && self.fits(entry))
            .ok_or("Couldn't install the mod. The repository has no such mod for this game.")?
            .clone();
        let placed = self.place(&entry, &listing.location);
        self.refresh()?;
        placed
    }

    /// Removes the repository mod `id`: its folders and their `mods.json` entries.
    pub(in crate::frontend_services) fn remove(&mut self, id: &str, running: bool) -> Result<()> {
        if running {
            return Err(RUNNING.into());
        }
        const FAILED: &str = "Couldn't remove the mod.";
        self.refresh()?;
        let folders: Vec<_> = self
            .installed
            .iter()
            .filter(|folder| folder.installed.mod_id == id)
            .cloned()
            .collect();
        if folders.is_empty() {
            return Err(FAILED.into());
        }
        let mut result = Ok(());
        for folder in &folders {
            if let Err(error) = fs::remove_dir_all(&folder.path) {
                log::warn!(target: "Application", "Couldn't remove mod folder {}: {error}", folder.path.display());
                result = Err(FAILED.to_owned());
            }
        }
        let keys: Vec<String> = folders.iter().map(InstalledFolder::key).collect();
        let forgotten = self.forget_keys(&keys);
        self.refresh()?;
        result.and(forgotten)
    }

    /// Downloads and places every folder of `entry` and the SD card files it lacks. Nothing is
    /// placed until every file has its listed size and SHA-256, and the new folders have
    /// disabled `mods.json` entries first. An update moves the installed folders of the mod
    /// aside, those of variants the new version dropped included, and deletes them once the new
    /// ones are in place.
    fn place(
        &mut self,
        entry: &Mod,
        location: &Location,
    ) -> Result<std::result::Result<(), SdCardFilesMissing>> {
        let title = self.repository_title();
        let contents = title.parent().ok_or(INSTALL_FAILED)?.to_owned();
        let folders = entry.folders();
        for (_, folder) in &folders {
            let path = title.join(folder);
            if path.exists()
                && !self
                    .installed
                    .iter()
                    .any(|installed| installed.path == path)
            {
                return Err(format!(
                    "Couldn't install {}. A mod folder named {folder} exists.",
                    entry.name
                ));
            }
        }
        let stale: Vec<PathBuf> = self
            .installed
            .iter()
            .filter(|installed| {
                installed.installed.mod_id == entry.id
                    && !folders
                        .iter()
                        .any(|(_, folder)| installed.path.ends_with(folder))
            })
            .map(|installed| installed.path.clone())
            .collect();
        fs::create_dir_all(&contents).map_err(|error| install_failed(&contents, &error))?;
        sweep_leftovers(&contents);
        let temporary =
            temporary_folder(&contents).map_err(|error| install_failed(&contents, &error))?;
        let new: Vec<String> = folders
            .iter()
            .map(|(_, folder)| title.join(folder).to_string_lossy().into_owned())
            .collect();
        let mut added = Vec::new();
        let mut keep_temporary = false;
        let result = self.fill(entry, location, &temporary).and_then(|()| {
            added = self.record_new_folders(&new)?;
            fs::create_dir_all(&title).map_err(|error| install_failed(&title, &error))?;
            swap_in(entry, &title, &temporary, &stale).map_err(|failure| {
                keep_temporary = matches!(failure, SwapFailure::Incomplete);
                INSTALL_FAILED.to_owned()
            })?;
            Ok(self.place_sd_card_files(&temporary))
        });
        if keep_temporary {
            log::warn!(target: "Application", "Leaving temporary mod folder {} for the next sweep: a folder could not be restored", temporary.display());
        } else if let Err(error) = fs::remove_dir_all(&temporary) {
            log::warn!(target: "Application", "Couldn't clean temporary mod folder {}: {error}", temporary.display());
        }
        let sd_card_written = match result {
            Ok(written) => written,
            Err(error) => {
                if let Err(forget_error) = self.forget_keys(&added) {
                    log::warn!(target: "Application", "Couldn't drop the mod choices of a failed install: {forget_error}");
                }
                return Err(error);
            }
        };
        let stale_keys: Vec<String> = stale
            .iter()
            .map(|path| path.to_string_lossy().into_owned())
            .collect();
        self.forget_keys(&stale_keys)?;
        if !sd_card_written {
            return Ok(Err(SdCardFilesMissing(format!(
                "Installed {}, but couldn't write its SD card files.",
                entry.name
            ))));
        }
        Ok(Ok(()))
    }

    /// Downloads `entry`'s files into `temporary`: each mod folder by its final name, SD card
    /// files under `.sdcard`, and each folder's `repository.json`.
    fn fill(&self, entry: &Mod, location: &Location, temporary: &Path) -> Result<()> {
        for file in &entry.files {
            let folder = match file.destination {
                Destination::Mod => entry.folder(file.variant.as_deref()),
                Destination::Sdcard => SD_CARD_FOLDER.to_owned(),
            };
            let path = temporary.join(folder).join(safe_path(&file.path)?);
            let parent = path.parent().ok_or(INSTALL_FAILED)?;
            fs::create_dir_all(parent).map_err(|error| install_failed(parent, &error))?;
            let (size, hash) =
                download(location, &file.source, file.size, &path).map_err(|error| {
                    log::warn!(target: "Application", "Couldn't download {}: {error}", file.source);
                    format!("Couldn't download {}.", entry.name)
                })?;
            if size != file.size || hash != file.sha256.to_ascii_lowercase() {
                log::warn!(target: "Application", "{} does not have the size and SHA-256 the mod repository lists", file.source);
                return Err(format!(
                    "Couldn't install {}. A downloaded file doesn't match the repository.",
                    entry.name
                ));
            }
        }
        for (variant, folder) in entry.folders() {
            let installed = Installed {
                application_id: entry.application_id.clone(),
                mod_id: entry.id.clone(),
                variant: variant.map(str::to_owned),
                version: entry.version.clone(),
            };
            let bytes = serde_json::to_vec_pretty(&installed).map_err(|error| error.to_string())?;
            let folder = temporary.join(folder);
            let marker = folder.join(MARKER);
            fs::create_dir_all(&folder)
                .and_then(|()| fs::write(&marker, bytes))
                .map_err(|error| install_failed(&marker, &error))?;
        }
        Ok(())
    }

    /// Copies the SD card files in `temporary` to the SD card root where no file is; whether
    /// every copy was written.
    fn place_sd_card_files(&self, temporary: &Path) -> bool {
        let staged = temporary.join(SD_CARD_FOLDER);
        let mut pending = vec![staged.clone()];
        let mut written = true;
        while let Some(folder) = pending.pop() {
            let Ok(entries) = fs::read_dir(&folder) else {
                continue;
            };
            for path in entries.filter_map(|entry| Some(entry.ok()?.path())) {
                if path.is_dir() {
                    pending.push(path);
                    continue;
                }
                let Ok(relative) = path.strip_prefix(&staged) else {
                    continue;
                };
                let destination = self.sd_card.join(relative);
                if destination.exists() {
                    continue;
                }
                let copied = destination
                    .parent()
                    .map_or(Ok(()), fs::create_dir_all)
                    .and_then(|()| {
                        let mut output = fs::OpenOptions::new()
                            .write(true)
                            .create_new(true)
                            .open(&destination)?;
                        std::io::copy(&mut fs::File::open(&path)?, &mut output).map(drop)
                    });
                if let Err(error) = copied {
                    log::warn!(target: "Application", "Couldn't write the mod's SD card file {}: {error}", destination.display());
                    written = false;
                }
            }
        }
        written
    }

    /// Adds a disabled `mods.json` entry for each of `keys` that has none; the keys it added.
    fn record_new_folders(&mut self, keys: &[String]) -> Result<Vec<String>> {
        let mut entries = self.mod_selections()?;
        let mut added = Vec::new();
        for key in keys {
            if !entries.iter().any(|entry| &entry.path == key) {
                entries.push(ModSelection {
                    name: Some(file_name(Path::new(key))),
                    path: key.clone(),
                    enabled: false,
                });
                added.push(key.clone());
            }
        }
        self.save_selections(&entries)?;
        Ok(added)
    }

    /// Drops the `mods.json` entries of `keys`.
    fn forget_keys(&mut self, keys: &[String]) -> Result<()> {
        let mut entries = self.mod_selections()?;
        entries.retain(|entry| !keys.contains(&entry.path));
        self.save_selections(&entries)
    }
}

const INSTALL_FAILED: &str = "Couldn't install the mod.";

/// An install that placed the mod's folders but not every SD card file, with the message that
/// says so.
pub(super) struct SdCardFilesMissing(pub(super) String);

/// How a failed `swap_in` left the folders.
enum SwapFailure {
    /// Every move was undone.
    Undone,
    /// A folder could not be moved back; the temporary folder holds it.
    Incomplete,
}
/// The folder of the temporary folder that holds the SD card files; mod ids cannot start with a
/// dot.
const SD_CARD_FOLDER: &str = ".sdcard";
/// The folder of the temporary folder that installed folders are moved aside into.
const PREVIOUS_FOLDER: &str = ".previous";

/// Logs the failure of a file operation of an install on `path`.
fn install_failed(path: &Path, error: &std::io::Error) -> String {
    log::warn!(target: "Application", "Couldn't install a mod at {}: {error}", path.display());
    INSTALL_FAILED.to_owned()
}

/// Copies the repository file `source` to `path`, stopping one byte past `size`: the bytes
/// written and their SHA-256 in hex.
fn download(
    location: &Location,
    source: &str,
    size: u64,
    path: &Path,
) -> std::result::Result<(u64, String), String> {
    let mut reader = location
        .open(source, Fetch::File)?
        .take(size.saturating_add(1));
    let mut output =
        fs::File::create(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0; DOWNLOAD_CHUNK];
    let mut written = 0u64;
    loop {
        let read = match reader.read(&mut buffer) {
            Ok(0) => break,
            Ok(read) => read,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error.to_string()),
        };
        hasher.update(&buffer[..read]);
        output
            .write_all(&buffer[..read])
            .map_err(|error| format!("{}: {error}", path.display()))?;
        written += read as u64;
    }
    let hash = hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    Ok((written, hash))
}

/// The bytes a download reads at a time.
const DOWNLOAD_CHUNK: usize = 64 << 10;

/// Moves `entry`'s folders from `temporary` into `title`. The installed folders of the mod, and
/// the `stale` ones of variants the new version dropped, are first moved aside into
/// `temporary`, which its caller deletes; when a move fails, every move is undone by moving the
/// folders back, so the old version stays whole.
fn swap_in(
    entry: &Mod,
    title: &Path,
    temporary: &Path,
    stale: &[PathBuf],
) -> std::result::Result<(), SwapFailure> {
    let aside = temporary.join(PREVIOUS_FOLDER);
    fs::create_dir_all(&aside).map_err(|error| {
        install_failed(&aside, &error);
        SwapFailure::Undone
    })?;
    let folders = entry.folders();
    let mut moved_aside: Vec<(PathBuf, PathBuf)> = Vec::new();
    let mut placed: Vec<PathBuf> = Vec::new();
    let moved = (|| {
        let installed = folders
            .iter()
            .map(|(_, folder)| title.join(folder))
            .filter(|path| path.exists());
        for path in stale.iter().cloned().chain(installed) {
            let old = aside.join(file_name(&path));
            rename(&path, &old)?;
            moved_aside.push((path, old));
        }
        for (_, folder) in &folders {
            let target = title.join(folder);
            rename(&temporary.join(folder), &target)?;
            placed.push(target);
        }
        Ok::<_, std::io::Error>(())
    })();
    if moved.is_err() {
        // Every folder is moved back, also after one fails; `rename` logs each
        // failure.
        let left_placed = placed
            .iter()
            .rev()
            .filter(|target| rename(target, &temporary.join(file_name(target))).is_err())
            .count();
        let left_aside = moved_aside
            .iter()
            .rev()
            .filter(|(path, old)| rename(old, path).is_err())
            .count();
        return Err(if left_placed == 0 && left_aside == 0 {
            SwapFailure::Undone
        } else {
            SwapFailure::Incomplete
        });
    }
    Ok(())
}

/// Renames `from` to `to`, logging a failure.
fn rename(from: &Path, to: &Path) -> std::io::Result<()> {
    fs::rename(from, to).inspect_err(|error| {
        log::warn!(target: "Application", "Couldn't move mod folder {} to {}: {error}", from.display(), to.display());
    })
}
