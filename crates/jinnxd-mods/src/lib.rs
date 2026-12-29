//! The mod loader: finds mods for an application, layers RomFS mods over its
//! RomFS, replaces or patches its executables, and installs its cheats into the
//! tamper machine.
//!
//! Directory layout under every search directory (the mods
//! directory and the SD card's `atmosphere` directory):
//!
//! - `contents/<application id>/` with `romfs.bin`, `exefs.nsp` and mod
//!   directories at any depth holding `romfs/`, `romfs_patches/` (byte patches
//!   to RomFS files, `romfs_patches/<path>.toml`), `exefs/`, `cheats/` or
//!   `shaders/` (program replacements, [`ProgramReplacements`]);
//! - `exefs_patches/<mod>/` and `nro_patches/<mod>/` with `.ips` and `.pchtxt`
//!   patches for every application.
//!
//! The configuration supplies [`ModSettings`] and the search directories; the
//! loader keeps no configuration of its own. Log records use the `log` facade
//! under the target `"ModLoader"`, each message prefixed with the step that
//! logs it.

mod cheats;
mod discovery;
mod exefs;
mod replacements;
mod romfs;
mod romfs_patches;

pub use cheats::ProcessTamperInfo;
pub use discovery::{
    CHEAT_DIR, CONTENT_FOLDERS, EXEFS_CONTAINER, ParsedCheat, ParsedCheatFile, ROMFS_CONTAINER,
    read_cheat_file,
};
pub use replacements::{
    DispatchReplacement, Encoding, Handle, ProgramReplacements, Replacement, RuleImages,
};

use std::fmt;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

/// The log target of every record.
const LOG_TARGET: &str = "ModLoader";

/// Reads the `mods.json` entries of an application
/// (`games/<application id>/mods.json`): no entries when the file is absent, or
/// `Err(path of the file)` when it fails to load, which logs a warning.
pub type ModMetadataSource = Arc<dyn Fn(u64) -> Result<Vec<ModEntry>, String> + Send + Sync>;

/// The configuration the loader reads.
#[derive(Clone)]
pub struct ModSettings {
    /// `<data>/mods` or the configured mods path. [`ModLoader::enable_cheats`]
    /// reads `contents/<application id>/cheats/enabled.txt` here.
    pub mods_dir: PathBuf,
    /// Called each time an application's mod directory is searched, so edits
    /// to the file apply at the next search.
    pub mod_metadata: ModMetadataSource,
}

impl Default for ModSettings {
    fn default() -> Self {
        Self {
            mods_dir: PathBuf::new(),
            mod_metadata: Arc::new(|_| Ok(Vec::new())),
        }
    }
}

/// One entry of `mods.json`: a mod's path as the user interface stored it and
/// whether it is enabled. Mods without an entry are enabled.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModEntry {
    pub path: String,
    pub enabled: bool,
}

/// A failure that stops the operation; the caller's launch or service call
/// fails.
#[derive(Debug)]
pub enum ModError {
    Io(io::Error),
    Patch(jinnxd_patches::PatchError),
    RomFs(jinnxd_content::romfs::RomFsError),
    Partition(jinnxd_content::partition::PartitionError),
    Executable(jinnxd_content::ContentError),
    Npdm(jinnxd_content::npdm::NpdmError),
    Catalog(jinnxd_catalog::CatalogError),
    Fs(jinnxd_filesystem::FsError),
    /// A mod layout or request the loader rejects, with its message.
    Rejected(String),
}

impl fmt::Display for ModError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "mod I/O: {error}"),
            Self::Patch(error) => error.fmt(f),
            Self::RomFs(error) => error.fmt(f),
            Self::Partition(error) => error.fmt(f),
            Self::Executable(error) => error.fmt(f),
            Self::Npdm(error) => error.fmt(f),
            Self::Catalog(error) => error.fmt(f),
            Self::Fs(error) => error.fmt(f),
            Self::Rejected(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for ModError {}

macro_rules! from_error {
    ($($variant:ident($type:ty)),*) => {$(
        impl From<$type> for ModError {
            fn from(error: $type) -> Self {
                Self::$variant(error)
            }
        }
    )*};
}
from_error!(
    Io(io::Error),
    Patch(jinnxd_patches::PatchError),
    RomFs(jinnxd_content::romfs::RomFsError),
    Partition(jinnxd_content::partition::PartitionError),
    Executable(jinnxd_content::ContentError),
    Npdm(jinnxd_content::npdm::NpdmError),
    Catalog(jinnxd_catalog::CatalogError),
    Fs(jinnxd_filesystem::FsError)
);

/// A mod directory or container file.
#[derive(Clone, Debug)]
struct Mod {
    name: String,
    path: PathBuf,
    enabled: bool,
}

/// One section of a cheat file.
#[derive(Clone, Debug)]
struct Cheat {
    name: String,
    /// The cheat file; its name is the build id.
    path: PathBuf,
    instructions: Vec<String>,
}

/// Mods of one application.
#[derive(Default)]
struct ModCache {
    romfs_containers: Vec<Mod>,
    exefs_containers: Vec<Mod>,
    romfs_dirs: Vec<Mod>,
    romfs_patch_dirs: Vec<Mod>,
    exefs_dirs: Vec<Mod>,
    shader_dirs: Vec<Mod>,
    cheats: Vec<Cheat>,
    disabled_mod_paths: std::collections::BTreeSet<String>,
    program_replacements: ProgramReplacements,
}

/// Patches for every application. KIP patches are found but never applied.
#[derive(Default)]
struct PatchCache {
    nso: Vec<Mod>,
    nro: Vec<Mod>,
    kip: Vec<Mod>,
    initialized: bool,
}

/// The mod loader. The runtime keeps one for the emulator's lifetime and shares
/// it with the `ro` and filesystem services; `collect_mods` runs at each launch.
pub struct ModLoader {
    settings: ModSettings,
    /// In insertion order.
    app_mods: Vec<(u64, ModCache)>,
    patches: PatchCache,
}

impl ModLoader {
    /// The disabled owners from the metadata used during launch discovery.
    pub fn disabled_mod_paths(&self, application_id: u64) -> std::collections::BTreeSet<String> {
        self.mods(application_id)
            .map(|mods| mods.disabled_mod_paths.clone())
            .unwrap_or_default()
    }
    pub fn new(settings: ModSettings) -> Self {
        Self {
            settings,
            app_mods: Vec::new(),
            patches: PatchCache::default(),
        }
    }

    pub fn settings(&self) -> &ModSettings {
        &self.settings
    }

    /// The program replacements of the enabled mods of `application_id`, as the last
    /// [`Self::collect_mods`] read them.
    pub fn program_replacements(&self, application_id: u64) -> ProgramReplacements {
        self.mods(application_id)
            .map(|mods| mods.program_replacements.clone())
            .unwrap_or_default()
    }

    fn mods(&self, application_id: u64) -> Option<&ModCache> {
        self.app_mods
            .iter()
            .find(|(id, _)| *id == application_id)
            .map(|(_, mods)| mods)
    }
}

/// Creates `contents`, `exefs_patches` and `nro_patches` under a mods base
/// directory and returns its full path. A package launch calls it for both
/// search directories.
pub fn ensure_base_dir_structure(mods_base: &Path) -> io::Result<PathBuf> {
    let base = full_path(mods_base)?;
    for name in ["contents", "exefs_patches", "nro_patches"] {
        std::fs::create_dir_all(base.join(name))?;
    }
    Ok(base)
}

/// The application's directory under
/// `<mods base>/contents`, matched without case and created when missing.
pub fn application_dir(mods_base: &Path, application_id: &str) -> io::Result<PathBuf> {
    let contents = full_path(mods_base)?.join("contents");
    if let Some(dir) = discovery::find_application_dir(&contents, application_id)? {
        return Ok(dir);
    }
    log::info!(
        target: LOG_TARGET,
        "GetApplicationDir: Creating mods directory for Application {}",
        application_id.to_uppercase()
    );
    let dir = contents.join(application_id);
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

/// Case-insensitive equality: characters compared after simple upper-case
/// mapping.
fn eq_ignore_case(a: &str, b: &str) -> bool {
    fn upper(c: char) -> char {
        let mut upper = c.to_uppercase();
        match (upper.next(), upper.next()) {
            (Some(single), None) => single,
            _ => c,
        }
    }
    a.chars().count() == b.chars().count()
        && a.chars().zip(b.chars()).all(|(x, y)| upper(x) == upper(y))
}

/// The last path component, or empty when there is none.
fn name_of(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// The absolute path with `.` and `..` resolved lexically (links are not
/// followed).
fn full_path(path: &Path) -> io::Result<PathBuf> {
    let mut result = PathBuf::new();
    for component in std::path::absolute(path)?.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                if !matches!(
                    result.components().next_back(),
                    Some(Component::RootDir | Component::Prefix(_)) | None
                ) {
                    result.pop();
                }
            }
            other => result.push(other),
        }
    }
    Ok(result)
}

/// The path as text, with non-UTF-8 parts replaced.
fn full_name(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

/// Splits a file name into stem and extension (with its dot) at the last dot;
/// a trailing dot is no extension.
fn split_extension(name: &str) -> (&str, &str) {
    match name.rfind('.') {
        Some(dot) if dot + 1 < name.len() => (&name[..dot], &name[dot..]),
        Some(dot) => (&name[..dot], ""),
        None => (name, ""),
    }
}

/// Subdirectories in enumeration order, following links.
fn directories(path: &Path) -> io::Result<Vec<PathBuf>> {
    entries(path, true)
}

/// Files (every other entry) in enumeration order.
fn files(path: &Path) -> io::Result<Vec<PathBuf>> {
    entries(path, false)
}

fn entries(path: &Path, directories: bool) -> io::Result<Vec<PathBuf>> {
    let mut result = Vec::new();
    for entry in std::fs::read_dir(path)? {
        let path = entry?.path();
        if path.is_dir() == directories {
            result.push(path);
        }
    }
    Ok(result)
}

#[cfg(test)]
mod test_support;
