//! A save's files read from a folder or a zip, at paths relative to the save's
//! root: a backup or an export, a save folder copied out of the NAND, or a raw
//! save. Entries that leave their folder refuse the whole zip; the limits are
//! checked before anything is written.
use super::{Fault, backup::MANIFEST, backup::SAVE_FOLDER};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::Read,
    path::{Path, PathBuf},
    time::SystemTime,
};

/// Uncompressed bytes of a whole source: far above any game's save and small
/// enough to stop a zip bomb or a wrong folder before it fills the disk.
pub(super) const MAX_TOTAL_BYTES: u64 = 4 << 30;
/// Files and folders of a whole source.
const MAX_ENTRIES: usize = 100_000;
const MAX_FOLDER_DEPTH: usize = 64;
const MAX_MANIFEST_BYTES: u64 = 16 << 20;
/// The committed folder of a save copied out of the NAND, and the files beside it.
const NAND_COMMITTED: &str = "0";
const NAND_MARKERS: [&str; 3] = ["ExtraData0", "ExtraData1", ".lock"];

#[derive(Clone)]
enum Origin {
    Folder,
    File(PathBuf),
    /// The index of a zip entry.
    Entry(usize),
}

#[derive(Clone)]
pub(super) struct Item {
    pub(super) segments: Vec<String>,
    pub(super) length: u64,
    /// The CRC-32 a zip declares for the entry.
    pub(super) crc: Option<u32>,
    origin: Origin,
}
impl Item {
    pub(super) fn folder(&self) -> bool {
        matches!(self.origin, Origin::Folder)
    }
    pub(super) fn path(&self) -> String {
        self.segments.join("/")
    }
}

/// What a backup's `manifest.json` says.
pub(super) struct Manifest {
    pub(super) title: Option<u64>,
    pub(super) kind: Option<super::SaveArchiveKind>,
    pub(super) created: Option<SystemTime>,
}

pub(super) struct SaveSource {
    zip: Option<zip::ZipArchive<File>>,
    pub(super) items: Vec<Item>,
    pub(super) manifest: Option<Manifest>,
}
impl SaveSource {
    /// Opens a folder or a zip. `None` when it leaves its folder or holds no
    /// save. Recognised at the top and one folder down:
    /// - an export or a backup: `manifest.json` beside a `save` folder; the save
    ///   is that folder. A manifest that can't be read or names no game refuses
    ///   the source;
    /// - a save folder copied out of this emulator's NAND: the committed files
    ///   in `0`, beside `ExtraData0`, `ExtraData1` or `.lock`;
    /// - anything else is a raw save: the files at the top, or in the only
    ///   folder at the top.
    pub(super) fn open(path: &Path) -> Result<Option<Self>, Fault> {
        if !path.is_absolute() {
            return Ok(None);
        }
        if path.is_dir() {
            let items = list_folder(path)?;
            return resolve(Self {
                zip: None,
                items,
                manifest: None,
            });
        }
        let mut zip = zip::ZipArchive::new(File::open(path)?)?;
        let Some(items) = list_zip(&mut zip)? else {
            return Ok(None);
        };
        resolve(Self {
            zip: Some(zip),
            items,
            manifest: None,
        })
    }

    /// A source without files, which empties a save.
    pub(super) fn empty() -> Self {
        Self {
            zip: None,
            items: Vec::new(),
            manifest: None,
        }
    }

    /// The manifest of a backup zip; `None` when it has none or can't be read.
    pub(super) fn read_manifest(path: &Path) -> Option<Manifest> {
        let mut zip = zip::ZipArchive::new(File::open(path).ok()?).ok()?;
        let entry = zip.by_name(MANIFEST).ok()?;
        parse_manifest(entry)
    }

    pub(super) fn total_bytes(&self) -> u64 {
        self.items.iter().map(|item| item.length).sum()
    }

    pub(super) fn has_backup_directory(&self) -> bool {
        self.zip
            .as_ref()
            .is_some_and(|zip| zip.index_for_name("save/").is_some())
    }

    pub(super) fn has_portable_tree(&self) -> bool {
        let mut paths = BTreeMap::new();
        for item in &self.items {
            let mut path = String::new();
            for (index, segment) in item.segments.iter().enumerate() {
                if !portable_segment(segment) {
                    return false;
                }
                path.push('/');
                path.push_str(segment);
                let directory = index + 1 < item.segments.len() || item.folder();
                match paths.entry(path.to_lowercase()) {
                    std::collections::btree_map::Entry::Occupied(existing) => {
                        let (known_path, known_directory) = existing.get();
                        if !directory || !known_directory || known_path != &path {
                            return false;
                        }
                    }
                    std::collections::btree_map::Entry::Vacant(entry) => {
                        entry.insert((path.clone(), directory));
                    }
                }
            }
        }
        true
    }

    /// The content of a file item.
    pub(super) fn open_item(&mut self, item: &Item) -> Result<Box<dyn Read + '_>, Fault> {
        match &item.origin {
            Origin::Folder => Err(Fault::Invalid("a folder has no content".into())),
            Origin::File(path) => Ok(Box::new(File::open(path)?)),
            Origin::Entry(index) => {
                let zip = self.zip.as_mut().expect("zip entries come from a zip");
                Ok(Box::new(zip.by_index(*index)?))
            }
        }
    }
}

fn portable_segment(segment: &str) -> bool {
    let stem = segment.split_once('.').map_or(segment, |(stem, _)| stem);
    let stem = stem.to_ascii_uppercase();
    let device_number = |prefix| {
        stem.strip_prefix(prefix).is_some_and(|number| {
            matches!(
                number,
                "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" | "¹" | "²" | "³"
            )
        })
    };
    !segment.ends_with([' ', '.'])
        && !segment
            .chars()
            .any(|character| character.is_control() || "<>:\"|?*".contains(character))
        && !matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        && !device_number("COM")
        && !device_number("LPT")
}

fn resolve(mut source: SaveSource) -> Result<Option<SaveSource>, Fault> {
    for depth in 0..2 {
        let manifest_item = source
            .items
            .iter()
            .find(|item| !item.folder() && item.segments == [MANIFEST])
            .cloned();
        let manifest = manifest_item
            .as_ref()
            .filter(|item| item.length <= MAX_MANIFEST_BYTES)
            .and_then(|item| source.open_item(item).ok().and_then(parse_manifest));
        if let Some(manifest) = manifest.filter(|manifest| manifest.title.is_some()) {
            source.items = under(&source.items, SAVE_FOLDER);
            source.manifest = Some(manifest);
            return Ok(Some(source));
        }
        // An export whose manifest can't be read or names no game is never
        // read as a raw save.
        let save_folder = source.items.iter().any(|item| {
            item.segments[0] == SAVE_FOLDER && (item.folder() || item.segments.len() > 1)
        });
        if manifest_item.is_some() && save_folder {
            return Ok(None);
        }
        if is_nand_save_folder(&source.items) {
            source.items = under(&source.items, NAND_COMMITTED);
            return Ok(holds_a_file(source));
        }
        let mut top_folders = source
            .items
            .iter()
            .filter(|item| item.folder() || item.segments.len() > 1)
            .map(|item| item.segments[0].as_str())
            .collect::<Vec<_>>();
        top_folders.sort_unstable();
        top_folders.dedup();
        let top_files = source
            .items
            .iter()
            .any(|item| !item.folder() && item.segments.len() == 1);
        if depth == 0 && !top_files && top_folders.len() == 1 {
            let folder = top_folders[0].to_owned();
            source.items = under(&source.items, &folder);
            continue;
        }
        break;
    }
    Ok(holds_a_file(source))
}

/// A raw source needs a file to be a save; a backup may hold an empty save.
fn holds_a_file(source: SaveSource) -> Option<SaveSource> {
    source
        .items
        .iter()
        .any(|item| !item.folder())
        .then_some(source)
}

fn is_nand_save_folder(items: &[Item]) -> bool {
    items.iter().any(|item| {
        item.segments[0] == NAND_COMMITTED && (item.folder() || item.segments.len() > 1)
    }) && items.iter().any(|item| {
        !item.folder()
            && item.segments.len() == 1
            && NAND_MARKERS.contains(&item.segments[0].as_str())
    })
}

fn under(items: &[Item], folder: &str) -> Vec<Item> {
    items
        .iter()
        .filter(|item| item.segments.len() > 1 && item.segments[0] == folder)
        .map(|item| Item {
            segments: item.segments[1..].to_vec(),
            ..item.clone()
        })
        .collect()
}

fn parse_manifest(reader: impl Read) -> Option<Manifest> {
    let root: serde_json::Value = serde_json::from_reader(reader.take(MAX_MANIFEST_BYTES)).ok()?;
    let title = root.as_object()?.get("titleId")?.as_str()?;
    let created = root
        .get("created")
        .and_then(serde_json::Value::as_str)
        .and_then(|text| chrono::DateTime::parse_from_rfc3339(text).ok())
        .map(SystemTime::from);
    Some(Manifest {
        title: u64::from_str_radix(title, 16).ok(),
        kind: match root.get("kind").and_then(serde_json::Value::as_str) {
            Some("User") => Some(super::SaveArchiveKind::User),
            Some("Device") => Some(super::SaveArchiveKind::Device),
            _ => None,
        },
        created,
    })
}

/// Every file and folder under `root`, within the limits. Symbolic links are
/// followed.
fn list_folder(root: &Path) -> Result<Vec<Item>, Fault> {
    let mut items = Vec::new();
    let mut total = 0;
    let mut pending = vec![(root.to_owned(), Vec::<String>::new())];
    while let Some((folder, segments)) = pending.pop() {
        if segments.len() > MAX_FOLDER_DEPTH {
            return Err(Fault::Limit(format!(
                "folders nested deeper than {MAX_FOLDER_DEPTH}"
            )));
        }
        for entry in fs::read_dir(&folder)? {
            if items.len() >= MAX_ENTRIES {
                return Err(Fault::Limit(format!("more than {MAX_ENTRIES} entries")));
            }
            let entry = entry?;
            let name = entry
                .file_name()
                .into_string()
                .map_err(|_| Fault::Invalid("a file name is not UTF-8".into()))?;
            let mut path = segments.clone();
            path.push(name);
            let metadata = fs::metadata(entry.path())?;
            if metadata.is_dir() {
                pending.push((entry.path(), path.clone()));
                items.push(Item {
                    segments: path,
                    length: 0,
                    crc: None,
                    origin: Origin::Folder,
                });
                continue;
            }
            total += metadata.len();
            if total > MAX_TOTAL_BYTES {
                return Err(Fault::Limit(format!("more than {MAX_TOTAL_BYTES} bytes")));
            }
            items.push(Item {
                segments: path,
                length: metadata.len(),
                crc: None,
                origin: Origin::File(entry.path()),
            });
        }
    }
    Ok(items)
}

/// The zip's entries, within the limits; `None` when an entry's path would
/// leave its folder.
fn list_zip(zip: &mut zip::ZipArchive<File>) -> Result<Option<Vec<Item>>, Fault> {
    if zip.len() > MAX_ENTRIES {
        return Err(Fault::Limit(format!("more than {MAX_ENTRIES} entries")));
    }
    let mut items = Vec::new();
    let mut total = 0;
    for index in 0..zip.len() {
        let entry = zip.by_index_raw(index)?;
        let name = entry.name()?;
        let Some(segments) = safe_segments(&name) else {
            log::warn!(target: super::LOG, "Refused a zip: the entry \"{name}\" leaves its folder");
            return Ok(None);
        };
        if segments.is_empty() {
            continue;
        }
        let folder = name.ends_with('/') || name.ends_with('\\');
        total += entry.size();
        if total > MAX_TOTAL_BYTES {
            return Err(Fault::Limit(format!("more than {MAX_TOTAL_BYTES} bytes")));
        }
        items.push(Item {
            segments,
            length: if folder { 0 } else { entry.size() },
            crc: (!folder).then(|| entry.crc32()),
            origin: if folder {
                Origin::Folder
            } else {
                Origin::Entry(index)
            },
        });
    }
    Ok(Some(items))
}

/// A zip entry's path as segments, with `\` read as a separator and empty or
/// `.` segments dropped. `None` for a path that is absolute (a leading
/// separator or a drive), has a `..` segment, or has a segment no file can
/// have (NUL; `:` on Windows, an alternate data stream).
fn safe_segments(name: &str) -> Option<Vec<String>> {
    let name = name.replace('\\', "/");
    let bytes = name.as_bytes();
    if name.starts_with('/')
        || (bytes.len() >= 2 && bytes[1] == b':' && bytes[0].is_ascii_alphabetic())
    {
        return None;
    }
    let segments = name
        .split('/')
        .filter(|segment| !segment.is_empty() && *segment != ".")
        .map(str::to_owned)
        .collect::<Vec<_>>();
    let unsafe_segment = |segment: &String| {
        segment == ".." || segment.contains('\0') || (cfg!(windows) && segment.contains(':'))
    };
    (!segments.iter().any(unsafe_segment)).then_some(segments)
}
