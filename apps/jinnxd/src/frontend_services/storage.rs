//! The storage browser's file work: one page of a folder, and the places it
//! offers.
use jinnxd_host::frontend::services::{
    StorageEntry, StorageError, StorageLocation, StoragePage, StorageRequest,
};
use std::{
    cmp::Ordering,
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
};

/// Entries per page.
const PAGE_SIZE: usize = 50;

/// The page `request` asks for. The folder is read once without recursing,
/// and at most one page and one more entry are kept, so memory follows the
/// page size and not the folder.
pub(super) fn list(request: &StorageRequest) -> StoragePage {
    let mut page = StoragePage {
        sequence: request.sequence,
        folder: request.folder.clone(),
        parent: None,
        entries: Vec::new(),
        more: false,
        error: None,
    };
    if !request.folder.is_absolute() {
        page.error = Some(StorageError::NotAFolder);
        return page;
    }
    let folder = std::path::absolute(&request.folder).unwrap_or_else(|_| request.folder.clone());
    page.parent = folder.parent().map(Path::to_path_buf);
    page.folder = folder;
    match read(&page.folder, request) {
        Ok((entries, more)) => {
            page.entries = entries;
            page.more = more;
        }
        Err(_) => page.error = Some(StorageError::CouldNotOpen),
    }
    page
}

fn read(folder: &Path, request: &StorageRequest) -> std::io::Result<(Vec<StorageEntry>, bool)> {
    let query = request.query.to_lowercase();
    let after = request.after.clone().map(Ordered);
    let mut kept = BTreeSet::new();
    for item in fs::read_dir(folder)? {
        let item = item?;
        let name = item.file_name().to_string_lossy().into_owned();
        if !request.show_hidden && hidden(&name, &item) {
            continue;
        }
        if !name.to_lowercase().contains(&query) {
            continue;
        }
        let path = item.path();
        let is_folder = path.is_dir();
        let selectable =
            is_folder || request.select.takes_files() && listed(&name, &request.extensions);
        if !selectable {
            continue;
        }
        let entry = Ordered(StorageEntry {
            name,
            path,
            folder: is_folder,
        });
        if after.as_ref().is_some_and(|after| entry <= *after) {
            continue;
        }
        kept.insert(entry);
        if kept.len() > PAGE_SIZE + 1 {
            kept.pop_last();
        }
    }
    let more = kept.len() > PAGE_SIZE;
    if more {
        kept.pop_last();
    }
    Ok((kept.into_iter().map(|entry| entry.0).collect(), more))
}

/// A name beginning with a dot, or a file Windows marks hidden.
fn hidden(name: &str, item: &fs::DirEntry) -> bool {
    name.starts_with('.') || marked_hidden(item)
}
#[cfg(windows)]
fn marked_hidden(item: &fs::DirEntry) -> bool {
    use std::os::windows::fs::MetadataExt;
    const FILE_ATTRIBUTE_HIDDEN: u32 = 2;
    item.metadata()
        .is_ok_and(|metadata| metadata.file_attributes() & FILE_ATTRIBUTE_HIDDEN != 0)
}
#[cfg(not(windows))]
fn marked_hidden(_: &fs::DirEntry) -> bool {
    false
}

/// The file's extension is one of `extensions`, ignoring case; every file is
/// listed when there are none. The extension is the name from its last dot,
/// so a file named only `.keys` has the extension `.keys`.
fn listed(name: &str, extensions: &[String]) -> bool {
    if extensions.is_empty() {
        return true;
    }
    let Some(extension) = name.rfind('.').map(|dot| &name[dot..]) else {
        return false;
    };
    extensions
        .iter()
        .any(|listed| listed.eq_ignore_ascii_case(extension))
}

/// The page order: folders first, then names ignoring case, then names
/// exactly, then paths.
#[derive(PartialEq, Eq)]
struct Ordered(StorageEntry);
impl Ord for Ordered {
    fn cmp(&self, other: &Self) -> Ordering {
        let (left, right) = (&self.0, &other.0);
        right
            .folder
            .cmp(&left.folder)
            .then_with(|| left.name.to_uppercase().cmp(&right.name.to_uppercase()))
            .then_with(|| left.name.cmp(&right.name))
            .then_with(|| left.path.cmp(&right.path))
    }
}
impl PartialOrd for Ordered {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// The user's home folder, else the root of the current folder.
fn home() -> PathBuf {
    std::env::home_dir()
        .or_else(|| {
            let current = std::env::current_dir().ok()?;
            current.ancestors().last().map(Path::to_path_buf)
        })
        .unwrap_or_default()
}

/// Where the content pickers start: the first game folder that exists, else
/// home.
pub(super) fn content_start(folders: &[PathBuf]) -> PathBuf {
    folders
        .iter()
        .find(|folder| folder.is_dir())
        .cloned()
        .unwrap_or_else(home)
}

/// The content pickers' places: the game folders that exist, named by their
/// last component, then home and the file system roots.
pub(super) fn content_locations(folders: &[PathBuf]) -> Vec<StorageLocation> {
    let mut locations: Vec<_> = folders
        .iter()
        .filter(|folder| folder.is_dir())
        .map(|folder| StorageLocation {
            label: folder.file_name().map_or_else(
                || folder.display().to_string(),
                |name| name.to_string_lossy().into_owned(),
            ),
            path: folder.clone(),
        })
        .collect();
    locations.push(home_location());
    locations.extend(roots());
    locations
}

/// The game folder picker's places: home, the file system roots, then each
/// game folder not among them, named by its path.
pub(super) fn folder_locations(folders: &[PathBuf]) -> Vec<StorageLocation> {
    let mut locations = vec![home_location()];
    locations.extend(roots());
    for folder in folders {
        if !locations
            .iter()
            .any(|location| same_folder(&location.path, folder))
        {
            locations.push(StorageLocation {
                label: folder.display().to_string(),
                path: folder.clone(),
            });
        }
    }
    locations
}

/// The pictures folder when it exists.
fn pictures() -> Option<PathBuf> {
    jinnxd_common::host_storage::pictures_folder().filter(|folder| folder.is_dir())
}

/// Where the picture picker starts: the pictures folder, else home.
pub(super) fn image_start() -> PathBuf {
    pictures().unwrap_or_else(home)
}

/// The picture picker's places: home, the pictures folder when it is not
/// home, then the file system roots.
pub(super) fn image_locations() -> Vec<StorageLocation> {
    let home = home_location();
    let mut locations: Vec<_> = pictures()
        .filter(|pictures| *pictures != home.path)
        .map(|path| StorageLocation {
            label: "Pictures".into(),
            path,
        })
        .into_iter()
        .collect();
    locations.insert(0, home);
    locations.extend(roots());
    locations
}

fn home_location() -> StorageLocation {
    StorageLocation {
        label: "Home".into(),
        path: home(),
    }
}

/// The file system roots that exist: the drives on Windows; elsewhere `/` and
/// the usual mount folders, with the user's removable media folder when the
/// account has a name.
fn roots() -> Vec<StorageLocation> {
    #[cfg(windows)]
    let roots = jinnxd_common::host_storage::logical_drives();
    #[cfg(not(windows))]
    let roots = {
        let mut roots = vec![PathBuf::from("/"), "/mnt".into(), "/media".into()];
        roots.extend(
            jinnxd_common::host_storage::account_name()
                .map(|user| Path::new("/run/media").join(user)),
        );
        roots
    };
    roots
        .into_iter()
        .filter(|root| root.is_dir())
        .map(|root| StorageLocation {
            label: if root == Path::new("/") {
                "Filesystem".into()
            } else {
                root.display().to_string()
            },
            path: root,
        })
        .collect()
}

/// The two paths name the same folder: equal once made absolute and, on
/// Windows, ignoring case.
pub(super) fn same_folder(left: &Path, right: &Path) -> bool {
    let absolute = |path: &Path| std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let (left, right) = (absolute(left), absolute(right));
    if cfg!(windows) {
        left.as_os_str().eq_ignore_ascii_case(right.as_os_str())
    } else {
        left == right
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jinnxd_host::frontend::services::StorageSelect;

    fn request(folder: &Path) -> StorageRequest {
        StorageRequest {
            sequence: 4,
            folder: folder.into(),
            select: StorageSelect::FolderOrFile,
            extensions: vec![".keys".into()],
            query: String::new(),
            show_hidden: false,
            after: None,
        }
    }
    fn names(page: &StoragePage) -> Vec<&str> {
        page.entries
            .iter()
            .map(|entry| entry.name.as_str())
            .collect()
    }

    #[test]
    fn storage_pages_filter_sort_and_continue_after_the_last_entry() {
        let root = std::env::temp_dir().join(format!("storage-list-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        for folder in ["b", "A", ".hidden"] {
            fs::create_dir_all(root.join(folder)).unwrap();
        }
        for file in ["prod.KEYS", "title.keys", "notes.txt", ".dot.keys", ".keys"] {
            fs::write(root.join(file), b"").unwrap();
        }
        for index in 0..PAGE_SIZE {
            fs::write(root.join(format!("many-{index:02}.keys")), b"").unwrap();
        }
        let first = list(&request(&root));
        assert_eq!(first.sequence, 4);
        assert_eq!(first.parent.as_deref(), root.parent());
        assert_eq!(names(&first)[..2], ["A", "b"]);
        assert_eq!(first.entries.len(), PAGE_SIZE);
        assert!(first.more);
        assert!(!names(&first).iter().any(|name| name.starts_with('.')));
        assert!(!names(&first).contains(&"notes.txt"));
        let next = list(&StorageRequest {
            after: first.entries.last().cloned(),
            ..request(&root)
        });
        assert!(!next.more);
        assert_eq!(
            names(&next),
            ["many-48.keys", "many-49.keys", "prod.KEYS", "title.keys"]
        );

        let hidden = list(&StorageRequest {
            show_hidden: true,
            query: "DOT".into(),
            ..request(&root)
        });
        assert_eq!(names(&hidden), [".dot.keys"]);
        let bare = list(&StorageRequest {
            show_hidden: true,
            query: "KEYS".into(),
            ..request(&root)
        });
        assert_eq!(names(&bare)[..2], [".dot.keys", ".keys"]);
        let folders = list(&StorageRequest {
            select: StorageSelect::Folder,
            ..request(&root)
        });
        assert_eq!(names(&folders), ["A", "b"]);
        let missing = list(&request(&root.join("gone")));
        assert_eq!(missing.error, Some(StorageError::CouldNotOpen));
        assert_eq!(missing.parent.as_deref(), Some(root.as_path()));
        fs::remove_dir_all(root).unwrap();
    }
}
