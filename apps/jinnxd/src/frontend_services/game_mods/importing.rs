use super::{
    CONTENT_FOLDERS, EXEFS_CONTAINER, GameMods, ROMFS_CONTAINER, SAVE_FAILED, file_name,
    find_title, folders::MAX_DEPTH,
};
use crate::frontend_services::store::Result;
use std::{
    collections::BTreeSet,
    fs,
    io::{Read, Write},
    path::{Component, Path, PathBuf},
    sync::{
        Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, SystemTime},
};

const MAX_BYTES: u64 = 8 << 30;
const MAX_ENTRIES: usize = 200_000;
const READ_FAILED: &str = "Couldn't read file.";
const DELETE_FAILED: &str = "Couldn't delete mod.";
static SERIAL: AtomicU64 = AtomicU64::new(0);
static SWEPT: Mutex<BTreeSet<PathBuf>> = Mutex::new(BTreeSet::new());
const LEFTOVER_AGE: Duration = Duration::from_secs(60 * 60);

struct Item {
    path: PathBuf,
    directory: bool,
    length: u64,
    source: Source,
}
enum Source {
    Folder(PathBuf),
    Zip(usize),
}

impl GameMods {
    pub(in crate::frontend_services) fn add(&mut self, source: &Path) -> Result<()> {
        if self.live {
            return Err(READ_FAILED.into());
        }
        sweep_leftovers(&self.roots[0].join("contents"));
        let source = source.canonicalize().map_err(|_| READ_FAILED.to_owned())?;
        let mut zip = if source.is_dir() {
            None
        } else {
            Some(
                zip::ZipArchive::new(fs::File::open(&source).map_err(|_| READ_FAILED.to_owned())?)
                    .map_err(|_| READ_FAILED.to_owned())?,
            )
        };
        let items = if let Some(zip) = &mut zip {
            list_zip(zip)?
        } else {
            list_folder(&source)?
        };
        let source_name = if source.is_dir() {
            file_name(&source)
        } else {
            source
                .file_stem()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned()
        };
        let (name, items) = layout(source_name, items)?;
        if !valid_name(&name) {
            return Err(READ_FAILED.into());
        }
        self.ensure_name_available(&name)?;
        let contents = self.roots[0].join("contents");
        fs::create_dir_all(&contents).map_err(|_| READ_FAILED.to_owned())?;
        let temporary = temporary_folder(&contents).map_err(|_| READ_FAILED.to_owned())?;
        let title = find_title(&self.roots[0], self.title)?
            .unwrap_or_else(|| contents.join(format!("{:016x}", self.title)));
        let created_title = !title.exists();
        let destination = title.join(name);
        let result: Result<()> = (|| {
            write_items(&temporary, &items, zip.as_mut())?;
            self.ensure_name_available(&file_name(&destination))?;
            fs::create_dir_all(&title).map_err(|_| READ_FAILED.to_owned())?;
            fs::rename(&temporary, &destination).map_err(|_| READ_FAILED.to_owned())?;
            Ok(())
        })();
        if result.is_err() {
            if let Err(error) = fs::remove_dir_all(&temporary) {
                log::warn!(target: "Application", "Couldn't clean temporary mod folder {}: {error}", temporary.display());
            }
            if created_title
                && title.is_dir()
                && let Err(error) = fs::remove_dir(&title)
            {
                log::warn!(target: "Application", "Couldn't clean empty title folder {}: {error}", title.display());
            }
        }
        result?;
        if let Err(error) = self.forget(&destination) {
            log::warn!(target: "Application", "Added mod at {}, but couldn't drop old mod choices: {error}", destination.display());
        }
        self.refresh()?;
        Ok(())
    }

    pub(in crate::frontend_services) fn delete(&mut self, key: &str) -> Result<()> {
        if self.live {
            return Err(DELETE_FAILED.into());
        }
        self.refresh()?;
        let path = Path::new(key);
        if !self
            .document
            .mods
            .iter()
            .any(|item| item.key == key && item.deletable)
            || !self.deletable(path)
        {
            return Err(DELETE_FAILED.into());
        }
        let metadata = fs::symlink_metadata(path).map_err(|_| DELETE_FAILED.to_owned())?;
        let removed = if metadata.is_dir() && !metadata.file_type().is_symlink() {
            fs::remove_dir_all(path)
        } else {
            remove_leaf(path, &metadata)
        };
        if removed.is_err() {
            self.refresh()?;
            return Err(DELETE_FAILED.into());
        }
        let forgotten = self.forget(path);
        self.refresh()?;
        forgotten
    }

    fn forget(&self, path: &Path) -> Result<()> {
        let mut entries = match self.applications.mod_entries(self.title) {
            Ok(entries) => entries,
            Err(jinnxd_catalog::CatalogError::Json(_)) => return Ok(()),
            Err(_) => return Err(SAVE_FAILED.into()),
        };
        entries.retain(|entry| !Path::new(&entry.path).starts_with(path));
        self.applications
            .save_mod_entries(self.title, &entries)
            .map_err(|_| SAVE_FAILED.to_owned())
    }

    fn ensure_name_available(&self, name: &str) -> Result<()> {
        let exists = || Err("Couldn't add mod. A mod with that name exists.".into());
        if CONTENT_FOLDERS
            .iter()
            .chain(&[ROMFS_CONTAINER, EXEFS_CONTAINER])
            .any(|reserved| name.eq_ignore_ascii_case(reserved))
        {
            return exists();
        }
        for root in &self.roots {
            if let Some(title) = find_title(root, self.title)? {
                let entries = fs::read_dir(title).map_err(|_| READ_FAILED.to_owned())?;
                for entry in entries {
                    if file_name(&entry.map_err(|_| READ_FAILED.to_owned())?.path())
                        .eq_ignore_ascii_case(name)
                    {
                        return exists();
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn deletable(&self, path: &Path) -> bool {
        if !path.is_absolute()
            || path
                .components()
                .any(|part| matches!(part, Component::ParentDir | Component::CurDir))
        {
            return false;
        }
        for root in &self.roots {
            let Ok(Some(title)) = find_title(root, self.title) else {
                continue;
            };
            let Ok(relative) = path.strip_prefix(&title) else {
                continue;
            };
            let parts = relative.components().collect::<Vec<_>>();
            if parts.is_empty()
                || (parts.len() == 1
                    && CONTENT_FOLDERS
                        .iter()
                        .any(|name| file_name(path).eq_ignore_ascii_case(name)))
            {
                continue;
            }
            let mut ancestor = title;
            let mut safe = true;
            for part in parts.iter().take(parts.len() - 1) {
                ancestor.push(part.as_os_str());
                if !fs::symlink_metadata(&ancestor)
                    .is_ok_and(|metadata| metadata.is_dir() && !metadata.file_type().is_symlink())
                {
                    safe = false;
                    break;
                }
            }
            if safe && fs::symlink_metadata(path).is_ok() {
                return true;
            }
        }
        false
    }
}

/// A new folder in `contents` for a mod being written, which [`sweep_leftovers`] removes when a
/// crash leaves it.
pub(super) fn temporary_folder(contents: &Path) -> std::io::Result<PathBuf> {
    loop {
        let path = contents.join(format!(
            ".import-{}-{}",
            std::process::id(),
            SERIAL.fetch_add(1, Ordering::Relaxed)
        ));
        match fs::create_dir(&path) {
            Ok(()) => return Ok(path),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error),
        }
    }
}

pub(super) fn sweep_leftovers(contents: &Path) {
    if !SWEPT.lock().unwrap().insert(contents.to_owned()) {
        return;
    }
    let entries = match fs::read_dir(contents) {
        Ok(entries) => entries,
        Err(error) => {
            if error.kind() != std::io::ErrorKind::NotFound {
                log::warn!(target: "Application", "Couldn't look for unfinished mod imports in {}: {error}", contents.display());
            }
            return;
        }
    };
    for entry in entries {
        let leftover = match entry {
            Ok(entry) => entry.path(),
            Err(error) => {
                log::warn!(target: "Application", "Couldn't read unfinished mod import entry: {error}");
                continue;
            }
        };
        if !file_name(&leftover).starts_with(".import-") {
            continue;
        }
        let stale = fs::metadata(&leftover).is_ok_and(|metadata| {
            metadata.is_dir()
                && metadata.modified().is_ok_and(|modified| {
                    SystemTime::now()
                        .duration_since(modified)
                        .is_ok_and(|age| age >= LEFTOVER_AGE)
                })
        });
        if !stale {
            continue;
        }
        match fs::remove_dir_all(&leftover) {
            Ok(()) => {
                log::info!(target: "Application", "Removed an unfinished mod import at {}", leftover.display())
            }
            Err(error) => {
                log::warn!(target: "Application", "Couldn't remove an unfinished mod import at {}: {error}", leftover.display())
            }
        }
    }
}

fn remove_leaf(path: &Path, metadata: &fs::Metadata) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileTypeExt;
        if metadata.file_type().is_symlink_dir() {
            return fs::remove_dir(path);
        }
    }
    let _ = metadata;
    fs::remove_file(path)
}
fn valid_name(name: &str) -> bool {
    !name.trim().is_empty()
        && name != "."
        && name != ".."
        && !name.chars().any(|c| {
            matches!(c, '\0' | '/' | '\\')
                || cfg!(windows)
                    && (c <= '\u{1f}' || matches!(c, ':' | '<' | '>' | '"' | '|' | '?' | '*'))
        })
}
pub(super) fn safe_path(name: &str) -> Result<PathBuf> {
    let bytes = name.as_bytes();
    let drive = bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':';
    if name.starts_with(['/', '\\']) || Path::new(name).has_root() || drive {
        return Err(READ_FAILED.into());
    }
    let mut path = PathBuf::new();
    for part in name.split(['/', '\\']) {
        if part.is_empty() || part == "." {
            continue;
        }
        if part == ".." || part.contains('\0') || cfg!(windows) && part.contains(':') {
            return Err(READ_FAILED.into());
        }
        path.push(part);
    }
    if path.components().count() > MAX_DEPTH {
        return Err(READ_FAILED.into());
    }
    Ok(path)
}
fn list_folder(root: &Path) -> Result<Vec<Item>> {
    let mut items = Vec::new();
    let mut total = 0u64;
    let mut pending = vec![root.to_owned()];
    while let Some(directory) = pending.pop() {
        if directory.components().count() > root.components().count() + MAX_DEPTH {
            return Err(READ_FAILED.into());
        }
        for entry in fs::read_dir(directory).map_err(|_| READ_FAILED.to_owned())? {
            let path = entry.map_err(|_| READ_FAILED.to_owned())?.path();
            let relative = path
                .strip_prefix(root)
                .map_err(|_| READ_FAILED.to_owned())?
                .to_owned();
            let metadata = fs::metadata(&path).map_err(|_| READ_FAILED.to_owned())?;
            if !metadata.is_file() && !metadata.is_dir() {
                return Err(READ_FAILED.into());
            }
            let directory = metadata.is_dir();
            let length = if directory { 0 } else { metadata.len() };
            total = total.checked_add(length).ok_or(READ_FAILED)?;
            if total > MAX_BYTES || items.len() >= MAX_ENTRIES {
                return Err(READ_FAILED.into());
            }
            if directory {
                pending.push(path.clone());
            }
            items.push(Item {
                path: relative,
                directory,
                length,
                source: Source::Folder(path),
            });
        }
    }
    Ok(items)
}
fn list_zip(zip: &mut zip::ZipArchive<fs::File>) -> Result<Vec<Item>> {
    if zip.len() > MAX_ENTRIES {
        return Err(READ_FAILED.into());
    }
    let mut items = Vec::with_capacity(zip.len());
    let mut total = 0u64;
    let mut paths = BTreeSet::new();
    for index in 0..zip.len() {
        let entry = zip.by_index(index).map_err(|_| READ_FAILED.to_owned())?;
        let name = entry.name().map_err(|_| READ_FAILED.to_owned())?;
        let path = safe_path(&name)?;
        if path.as_os_str().is_empty() {
            continue;
        }
        if !paths.insert(path.clone())
            || entry
                .unix_mode()
                .is_some_and(|mode| mode & 0o170000 == 0o120000)
        {
            return Err(READ_FAILED.into());
        }
        total = total.checked_add(entry.size()).ok_or(READ_FAILED)?;
        if total > MAX_BYTES {
            return Err(READ_FAILED.into());
        }
        items.push(Item {
            path,
            directory: entry.is_dir(),
            length: entry.size(),
            source: Source::Zip(index),
        });
    }
    Ok(items)
}
fn layout(source_name: String, mut items: Vec<Item>) -> Result<(String, Vec<Item>)> {
    let is_content = |item: &Item, depth| {
        item.path.components().nth(depth).is_some_and(|part| {
            CONTENT_FOLDERS.iter().any(|name| {
                part.as_os_str()
                    .to_string_lossy()
                    .eq_ignore_ascii_case(name)
            })
        }) && (item.directory || item.path.components().count() > depth + 1)
    };
    if items.iter().any(|item| is_content(item, 0)) {
        return Ok((source_name, items));
    }
    let inner = items
        .iter()
        .filter(|item| is_content(item, 1))
        .filter_map(|item| {
            item.path
                .components()
                .next()
                .map(|part| part.as_os_str().to_owned())
        })
        .collect::<BTreeSet<_>>();
    if inner.is_empty() {
        return Err(format!(
            "Couldn't add mod. It has none of the folders {}.",
            CONTENT_FOLDERS.join(", ")
        ));
    }
    if inner.len() > 1 {
        return Ok((source_name, items));
    }
    let name = inner.first().unwrap();
    items.retain(|item| {
        item.path.starts_with(Path::new(name)) && item.path.components().count() > 1
    });
    for item in &mut items {
        item.path = item.path.components().skip(1).collect();
    }
    Ok((name.to_string_lossy().into_owned(), items))
}
fn write_items(
    temporary: &Path,
    items: &[Item],
    mut zip: Option<&mut zip::ZipArchive<fs::File>>,
) -> Result<()> {
    let mut total = 0u64;
    let mut buffer = vec![0u8; 64 << 10];
    for item in items {
        let destination = temporary.join(&item.path);
        if item.directory {
            fs::create_dir_all(destination).map_err(|_| READ_FAILED.to_owned())?;
            continue;
        }
        fs::create_dir_all(destination.parent().ok_or(READ_FAILED)?)
            .map_err(|_| READ_FAILED.to_owned())?;
        let mut output = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(destination)
            .map_err(|_| READ_FAILED.to_owned())?;
        let mut input: Box<dyn Read + '_> = match &item.source {
            Source::Folder(path) => {
                Box::new(fs::File::open(path).map_err(|_| READ_FAILED.to_owned())?)
            }
            Source::Zip(index) => Box::new(
                zip.as_mut()
                    .ok_or(READ_FAILED)?
                    .by_index(*index)
                    .map_err(|_| READ_FAILED.to_owned())?,
            ),
        };
        let mut written = 0u64;
        loop {
            let length = input
                .read(&mut buffer)
                .map_err(|_| READ_FAILED.to_owned())?;
            if length == 0 {
                break;
            }
            written += length as u64;
            total = total.checked_add(length as u64).ok_or(READ_FAILED)?;
            if total > MAX_BYTES || written > item.length {
                return Err(READ_FAILED.into());
            }
            output
                .write_all(&buffer[..length])
                .map_err(|_| READ_FAILED.to_owned())?;
        }
        if written != item.length {
            return Err(READ_FAILED.into());
        }
    }
    Ok(())
}
