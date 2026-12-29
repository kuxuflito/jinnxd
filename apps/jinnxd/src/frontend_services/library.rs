use super::{
    collation::Collation,
    lease::base_title,
    store::{Result, durable_json, read_json},
};
mod artwork;
mod facts;
pub(super) use artwork::{ArtworkJobs, ArtworkRequest};
pub(super) use facts::FactReader;
use jinnxd_catalog::{ApplicationStore, ContentFormat, ContentLoader, LaunchOptions};
use jinnxd_host::ui::{Entry, Library, LibraryProblem, LibraryQuery, sort_name};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::OsString,
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
    time::SystemTime,
};

const INDEX_VERSION: u32 = 4;

const MAX_INDEX_BYTES: u64 = 64 << 20;

#[derive(Clone, Deserialize, Serialize, PartialEq, Eq)]
struct Stamp {
    modified: SystemTime,
    length: u64,
}

impl Stamp {
    fn read(path: &Path) -> Option<Self> {
        let metadata = fs::metadata(path).ok()?;
        Some(Self {
            modified: metadata.modified().ok()?,
            length: metadata.len(),
        })
    }
}

#[derive(Clone, Default, Deserialize, Serialize)]
pub(super) struct Sources {
    stamps: BTreeMap<PathBuf, Option<Stamp>>,
    packages: super::content::Packages,
}

impl Sources {
    fn record(&mut self, path: &Path) {
        if !self.stamps.contains_key(path) {
            self.stamps.insert(path.to_owned(), Stamp::read(path));
        }
    }

    fn matches(&self, previous: &Self, path: &Path) -> bool {
        self.stamps
            .get(path)
            .zip(previous.stamps.get(path))
            .is_some_and(|(current, known)| current.is_some() && current == known)
    }

    pub(super) fn changed(&self) -> bool {
        self.stamps
            .iter()
            .any(|(path, stamp)| Stamp::read(path) != *stamp)
    }
}

#[derive(Deserialize, Serialize)]
pub(super) struct Index {
    version: u32,
    folders: Vec<OsString>,
    session_folders: Vec<OsString>,
    language: usize,
    pub(super) entries: Vec<Entry>,
    pub(super) problems: Vec<LibraryProblem>,
    pub(super) sources: Sources,
}

#[derive(Deserialize)]
struct IndexVersion {
    version: u32,
}

impl Index {
    pub(super) fn read(
        data: &Path,
        folders: &[PathBuf],
        session_folders: &[PathBuf],
        language: usize,
    ) -> Result<Option<Self>> {
        let file = match fs::File::open(Self::path(data)) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error.to_string()),
        };
        if file.metadata().map_err(|error| error.to_string())?.len() > MAX_INDEX_BYTES {
            return Err("Library index is too large.".into());
        }
        let bytes = std::io::read_to_string(file).map_err(|error| error.to_string())?;
        // Entries of another version may not parse; its version alone decides
        // that the index is rebuilt.
        let IndexVersion { version } =
            serde_json::from_str(&bytes).map_err(|error| error.to_string())?;
        if version != INDEX_VERSION {
            return Ok(None);
        }
        let index: Self = serde_json::from_str(&bytes).map_err(|error| error.to_string())?;
        Ok((index.language == language
            && index
                .folders
                .iter()
                .map(OsString::as_os_str)
                .eq(folders.iter().map(|folder| folder.as_os_str()))
            && index
                .session_folders
                .iter()
                .map(OsString::as_os_str)
                .eq(session_folders.iter().map(|folder| folder.as_os_str())))
        .then_some(index))
    }

    pub(super) fn write(
        data: &Path,
        folders: &[PathBuf],
        session_folders: &[PathBuf],
        language: usize,
        entries: Vec<Entry>,
        problems: &[LibraryProblem],
        sources: Sources,
    ) -> Result<()> {
        let index = Self {
            version: INDEX_VERSION,
            folders: folders
                .iter()
                .map(|folder| folder.as_os_str().to_owned())
                .collect(),
            session_folders: session_folders
                .iter()
                .map(|folder| folder.as_os_str().to_owned())
                .collect(),
            language,
            entries,
            problems: problems.to_vec(),
            sources,
        };
        let bytes = serde_json::to_vec(&index).map_err(|error| error.to_string())?;
        jinnxd_catalog::write_file_atomically(&Self::path(data), &bytes)
            .map_err(|error| error.to_string())
    }

    fn path(data: &Path) -> PathBuf {
        data.join("library-index.json")
    }
}

pub(super) struct Scanned {
    pub(super) entries: Vec<Entry>,
    pub(super) problems: Vec<LibraryProblem>,
    pub(super) content: super::content::Discovery,
    pub(super) sources: Sources,
}

struct LibraryFiles {
    candidates: BTreeSet<PathBuf>,
    problems: Vec<LibraryProblem>,
    away: Vec<PathBuf>,
    sources: Sources,
}

fn walk_folders(
    folders: &[PathBuf],
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(ScanCount),
) -> Result<LibraryFiles> {
    let mut pending = folders.to_vec();
    let mut visited = BTreeSet::new();
    let mut candidates = BTreeSet::new();
    let mut problems = Vec::new();
    let mut away = Vec::new();
    let mut sources = Sources::default();
    while let Some(folder) = pending.pop() {
        if cancel.load(Ordering::Acquire) {
            return Err("Scan cancelled.".into());
        }
        sources.record(&folder);
        let canonical = match folder.canonicalize() {
            Ok(path) => path,
            Err(error) => {
                problems.push(problem(&folder, error));
                away.push(folder);
                continue;
            }
        };
        if !visited.insert(canonical.clone()) {
            continue;
        }
        sources.record(&canonical);
        let rows = match fs::read_dir(&canonical) {
            Ok(rows) => rows,
            Err(error) => {
                problems.push(problem(&canonical, error));
                away.push(folder);
                continue;
            }
        };
        for row in rows {
            let path = row
                .map_err(|error| format!("{}: {error}", canonical.display()))?
                .path();
            if path.is_dir() {
                pending.push(path);
            } else if supported(&path) {
                candidates.insert(path);
            }
        }
        let found = candidates.len() as u64;
        progress(ScanCount { loaded: 0, found });
    }
    Ok(LibraryFiles {
        candidates,
        problems,
        away,
        sources,
    })
}

pub(super) fn scan(
    loader: &mut ContentLoader,
    options: LaunchOptions,
    folders: &[PathBuf],
    previous: &[Entry],
    previous_sources: Option<&Sources>,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(ScanCount),
) -> Result<Scanned> {
    let LibraryFiles {
        candidates,
        mut problems,
        away,
        mut sources,
    } = walk_folders(folders, cancel, progress)?;
    let mut entries = previous
        .iter()
        .filter(|entry| away.iter().any(|folder| entry.path.starts_with(folder)))
        .cloned()
        .collect::<Vec<_>>();
    let found = candidates.len() as u64;
    let candidates: Vec<_> = candidates.into_iter().collect();
    let mut unchanged = BTreeSet::new();
    let mut cached = BTreeMap::<&Path, Vec<&Entry>>::new();
    if previous_sources.is_some() {
        for entry in previous {
            cached.entry(&entry.path).or_default().push(entry);
        }
    }
    for (index, path) in candidates.iter().enumerate() {
        if cancel.load(Ordering::Acquire) {
            return Err("Scan cancelled.".into());
        }
        sources.record(path);
        let reuse = previous_sources
            .is_some_and(|previous_sources| sources.matches(previous_sources, path));
        if reuse {
            unchanged.insert(path.clone());
        }
        let retained = cached.remove(path.as_path()).filter(|entries| {
            reuse
                && previous_sources.is_some_and(|previous| {
                    entries
                        .iter()
                        .all(|entry| unchanged_selection(loader, &mut sources, previous, entry))
                })
        });
        match retained {
            Some(retained) => entries.extend(retained.into_iter().cloned()),
            None => match loader.inspect_library(path, options) {
                Ok(found) => entries.extend(found.into_iter().map(|entry| Entry {
                    path: entry.path,
                    application_id: entry.application_id,
                    name: entry.name,
                    publisher: entry.publisher,
                    display_version: entry.display_version,
                    file_size: entry.file_size,
                    own_update: entry.own_update,
                    target: entry.target,
                    facts: Default::default(),
                })),
                Err(error) => problems.push(problem(path, error)),
            },
        }
        let loaded = index as u64 + 1;
        progress(ScanCount { loaded, found });
    }
    if cancel.load(Ordering::Acquire) {
        return Err("Scan cancelled.".into());
    }
    let mut seen = BTreeSet::new();
    entries.retain(|entry| seen.insert((entry.path.clone(), entry.application_id)));
    for entry in &entries {
        record_selection(loader, &mut sources, entry);
    }
    let empty = super::content::Packages::default();
    let mut content = super::content::scan(
        loader,
        options,
        &candidates,
        &entries,
        &unchanged,
        previous_sources.map_or(&empty, |previous| &previous.packages),
        cancel,
    )?;
    problems.retain(|problem| !content.recognized.contains(&problem.location));
    sources.packages = std::mem::take(&mut content.packages);
    Ok(Scanned {
        entries,
        problems,
        content,
        sources,
    })
}

fn unchanged_selection(
    loader: &ContentLoader,
    current: &mut Sources,
    previous: &Sources,
    entry: &Entry,
) -> bool {
    let title = base_title(entry.application_id);
    let selection = loader.selections().updates_path(title);
    current.record(&selection);
    let matches = current
        .stamps
        .get(&selection)
        .zip(previous.stamps.get(&selection))
        .is_some_and(|(current, previous)| current == previous);
    if !matches {
        return false;
    }
    let Ok(update) = loader.selections().saved_update(title, &entry.path) else {
        return false;
    };
    let Some(path) = update.filter(|path| !path.as_os_str().is_empty()) else {
        return true;
    };
    current.record(&path);
    current.matches(previous, &path)
}

fn record_selection(loader: &ContentLoader, sources: &mut Sources, entry: &Entry) {
    let title = base_title(entry.application_id);
    sources.record(&loader.selections().updates_path(title));
    if let Ok(Some(path)) = loader.selections().saved_update(title, &entry.path)
        && !path.as_os_str().is_empty()
    {
        sources.record(&path);
    }
}
fn problem(location: &Path, reason: impl std::fmt::Display) -> LibraryProblem {
    LibraryProblem {
        location: location.display().to_string(),
        reason: reason.to_string(),
    }
}
/// `loaded` of the `found` game files are read.
#[derive(Clone, Copy)]
pub(super) struct ScanCount {
    pub loaded: u64,
    pub found: u64,
}
/// The artwork of a game file that has none of its own: a cartridge
/// labelled with its file type.
pub(super) fn cartridge_art(path: &Path) -> &'static [u8] {
    const NCA: &[u8] = include_bytes!("../../../../assets/ui/cartridges/nca.png");
    if path.is_dir() {
        return NCA;
    }
    match ContentFormat::of(path) {
        Some(ContentFormat::Package(format)) if format.is_card() => {
            include_bytes!("../../../../assets/ui/cartridges/xci.png")
        }
        Some(ContentFormat::Package(_)) => {
            include_bytes!("../../../../assets/ui/cartridges/nsp.png")
        }
        Some(ContentFormat::Nup) => include_bytes!("../../../../assets/ui/cartridges/nup.png"),
        Some(ContentFormat::Nso) => include_bytes!("../../../../assets/ui/cartridges/nso.png"),
        Some(ContentFormat::Nro) => include_bytes!("../../../../assets/ui/cartridges/nro.png"),
        Some(ContentFormat::Nca) | None => NCA,
    }
}
fn supported(path: &Path) -> bool {
    ContentFormat::of(path).is_some()
}
pub(super) fn set_favorite(store: &ApplicationStore, title: u64, favorite: bool) -> Result<()> {
    let path = store.application_directory(title).join("gui/metadata.json");
    let mut document = read_json(&path)?.unwrap_or_else(|| serde_json::json!({}));
    // Display tolerates malformed metadata, but an edit must preserve it until
    // the user repairs the file. Keep unrelated and future fields intact.
    serde_json::from_value::<jinnxd_catalog::ApplicationMetadata>(document.clone())
        .map_err(|e| format!("Cannot change favorite; metadata file preserved: {e}"))?;
    let object = document
        .as_object_mut()
        .ok_or("Metadata must be an object; file preserved.")?;
    object.insert("favorite".into(), favorite.into());
    Ok(durable_json(&path, &document)?)
}
/// The games `query` shows of the catalog `games`, by name.
pub(super) fn query_games(
    games: Vec<Entry>,
    problems: &[LibraryProblem],
    query: &LibraryQuery,
    collation: &Collation,
) -> Library {
    let count = games.len();
    Library::queried(
        apply(games, query, collation),
        problems.to_vec(),
        count,
        query.clone(),
    )
}
/// Whether a game file of `files` needs console keys: every format but NUP is
/// encrypted.
pub(super) fn needs_keys(files: impl IntoIterator<Item = impl AsRef<Path>>) -> bool {
    files
        .into_iter()
        .any(|file| ContentFormat::of(file.as_ref()) != Some(ContentFormat::Nup))
}
/// The query on catalog games. The trimmed text is in the name or the
/// publisher as the user's culture compares, ignoring case, or in the title
/// id. Name ties break by title id.
fn apply(mut games: Vec<Entry>, query: &LibraryQuery, collation: &Collation) -> Vec<Entry> {
    let text = query.text.trim();
    let id_text = text.to_ascii_lowercase();
    games.retain(|entry| {
        query.target.is_none_or(|target| target == entry.target)
            && (collation.contains(&entry.name, text)
                || collation.contains(&entry.publisher, text)
                || format!("{:016x}", entry.application_id).contains(&id_text))
    });
    games.sort_by(|a, b| {
        collation
            .compare(sort_name(&a.name), sort_name(&b.name))
            .then(a.application_id.cmp(&b.application_id))
    });
    games
}

#[cfg(test)]
mod tests {
    use super::*;
    use jinnxd_catalog::SelectionStore;
    #[test]
    fn query_matches_text_and_console_and_orders_by_name() {
        let game = |id: u64, name: &str, publisher: &str, target| Entry {
            path: format!("{id}.nsp").into(),
            application_id: id,
            name: name.into(),
            publisher: publisher.into(),
            display_version: String::new(),
            file_size: 0,
            own_update: false,
            target,
            facts: Default::default(),
        };
        use jinnxd_content::GuestTarget::{Nx1, Nx2};
        let ids = |query: LibraryQuery| -> Vec<u64> {
            let catalog = vec![
                game(3, "beta", "Pub", Nx1),
                game(1, "Atlas", "", Nx2),
                game(2, "atlas", "", Nx1),
                game(4, "The Alps", "", Nx1),
            ];
            apply(catalog, &query, &Collation::for_user())
                .iter()
                .map(|entry| entry.application_id)
                .collect()
        };
        let text = |text: &str| LibraryQuery {
            text: text.into(),
            target: None,
        };
        assert_eq!(ids(text("")), [4, 1, 2, 3]);
        assert_eq!(ids(text(" 0004 ")), [4], "the title id matches");
        assert_eq!(ids(text("pUB")), [3], "the publisher matches");
        assert_eq!(ids(text("ATLAS")), [1, 2]);
        let console = |target| LibraryQuery {
            text: String::new(),
            target: Some(target),
        };
        assert_eq!(ids(console(Nx1)), [4, 2, 3]);
        assert_eq!(ids(console(Nx2)), [1]);
    }
    #[test]
    fn cancelled_and_unavailable_scans_keep_state() {
        let root = std::env::temp_dir().join(format!("library-scan-{}", std::process::id()));
        let missing = root.join("unmounted");
        let old = Entry {
            path: missing.join("game.nro"),
            application_id: 9,
            name: "Game".into(),
            publisher: String::new(),
            display_version: String::new(),
            file_size: 0,
            own_update: false,
            target: jinnxd_content::GuestTarget::Nx1,
            facts: Default::default(),
        };
        let mut loader = ContentLoader::new(
            Default::default(),
            jinnxd_catalog::SelectionStore::new(root.join("games")),
        );
        assert!(
            scan(
                &mut loader,
                Default::default(),
                std::slice::from_ref(&missing),
                std::slice::from_ref(&old),
                None,
                &AtomicBool::new(true),
                &mut |_| {}
            )
            .is_err()
        );
        let Scanned {
            entries, problems, ..
        } = scan(
            &mut loader,
            Default::default(),
            &[missing],
            &[old],
            None,
            &AtomicBool::new(false),
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(entries[0].application_id, 9);
        assert_eq!(problems.len(), 1);
    }
    #[test]
    fn package_and_nup_of_a_title_each_apply_their_own_update() {
        use crate::frontend_services::content::Content;
        let root = std::env::temp_dir().join(format!("library-kinds-{}", std::process::id()));
        let folder = root.join("library");
        fs::create_dir_all(&folder).unwrap();
        let folder = folder.canonicalize().unwrap();
        let package = folder.join("base.nsp");
        let update = folder.join("bundle.nsp");
        // Its bundled update is newer than the package update.
        let nup = folder.join("bundle.nup");
        fs::write(&package, include_bytes!("content/fixtures/base.nsp")).unwrap();
        fs::write(&update, include_bytes!("content/fixtures/bundle.nsp")).unwrap();
        fs::write(
            &nup,
            include_bytes!("../../../../crates/jinnxd-content/tests/data/nup-bundle.nup"),
        )
        .unwrap();
        let mut keys = jinnxd_content::keys::KeySet::default();
        keys.insert("header_key", &[0x41; 32]).unwrap();
        let mut loader = ContentLoader::new(keys, SelectionStore::new(root.join("games")));
        let scan_library = |loader: &mut ContentLoader| {
            let scanned = scan(
                loader,
                Default::default(),
                std::slice::from_ref(&folder),
                &[],
                None,
                &AtomicBool::new(false),
                &mut |_| {},
            )
            .unwrap();
            scanned.content.register(loader).unwrap();
            scanned.entries
        };
        scan_library(&mut loader);
        let entries = scan_library(&mut loader);
        let entry = |path: &Path| entries.iter().find(|entry| entry.path == path).unwrap();
        assert_eq!(entry(&package).display_version, "2.0");
        assert_eq!(entry(&nup).display_version, "131072");
        for (game, update) in [(&package, &update), (&nup, &nup)] {
            let mut content = Content::load(&mut loader, entry(game), Default::default()).unwrap();
            let view = content.view();
            let update = update.to_str().unwrap();
            assert_eq!(view.updates.len(), 1);
            assert_eq!(view.updates[0].key, update);
            assert_eq!(view.active.as_deref(), Some(update));
            content
                .select(&mut loader, None, Default::default())
                .unwrap();
        }
        let entries = scan_library(&mut loader);
        assert!(entries.iter().all(|entry| {
            Content::load(&mut loader, entry, Default::default())
                .unwrap()
                .view()
                .active
                .is_none()
        }));
        fs::remove_dir_all(root).unwrap();
    }
}
