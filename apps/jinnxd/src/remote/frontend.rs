use super::{CatalogError, Pairing, ReleaseError, cache, local_matches, local_matches::Matches};
use crate::frontend_services::{Pending, Resources, store::ConfigStore};
use jinnxd_content::GuestTarget;
use jinnxd_host::{
    frontend::services::{Artwork, SaveResolution, ServerAddress},
    ui::{Entry, ReleaseSync},
};
use jinnxd_local::{Library, Object, ObjectId, Release};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs, io,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

const CATALOG_INTERVAL: Duration = Duration::from_secs(60);
const MATCH_RETRY_INTERVAL: Duration = Duration::from_secs(60);
const MAX_SERVER_THUMBNAIL_BYTES: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

#[derive(Debug, thiserror::Error)]
#[error(transparent)]
pub(crate) struct Error(#[from] Failure);

#[derive(Debug, thiserror::Error)]
enum Failure {
    #[error("The server release is no longer in the Library.")]
    MissingRelease,
    #[error("{}", super::pairing::REVOKED_MESSAGE)]
    Revoked,
    #[error("Couldn't start the download. {0}")]
    DownloadStart(#[source] io::Error),
    #[error("The download stopped. Try again.")]
    DownloadStopped,
    #[error(transparent)]
    Release(#[from] ReleaseError),
    #[error(transparent)]
    Sync(#[from] super::sync::Error),
    #[error(transparent)]
    Pairing(#[from] super::pairing::Error),
}

pub(crate) enum Change {
    Catalog,
    Downloaded(String),
    DownloadFailed(Error),
    SyncChanged,
    Servers,
    Artwork {
        generation: u64,
        entries: Vec<Artwork>,
    },
}

struct ArtworkRequest {
    generation: u64,
    entries: Vec<(PathBuf, u64, Object)>,
}

pub(crate) struct RemoteLibrary {
    directory: PathBuf,
    releases: BTreeMap<PathBuf, Release>,
    installed: BTreeSet<ObjectId>,
    damaged: BTreeSet<ObjectId>,
    refreshing: Option<Pending<Result<Library, CatalogError>>>,
    awaiting_catalog: bool,
    next_refresh: Instant,
    downloading: Option<Pending<Result<Release, ReleaseError>>>,
    artwork: Option<Pending<Change>>,
    queued_artwork: Option<ArtworkRequest>,
    sync: super::sync::Queue,
    sync_changed: bool,
    servers: super::pairing::Servers,
    local: Vec<Entry>,
    local_paths: BTreeMap<PathBuf, BTreeSet<u64>>,
    matches: Matches,
    matching: Option<Pending<Result<Matches, local_matches::Error>>>,
    next_match: Option<Instant>,
}

impl RemoteLibrary {
    pub(crate) fn new(data: &Path) -> Self {
        let directory = data.join("remote");
        let servers = super::pairing::Servers::open(&directory);
        let mut library = Self {
            sync: super::sync::Queue::open(&directory),
            sync_changed: false,
            servers,
            matches: Matches::read(&directory),
            directory,
            releases: BTreeMap::new(),
            installed: BTreeSet::new(),
            damaged: BTreeSet::new(),
            refreshing: None,
            awaiting_catalog: false,
            next_refresh: Instant::now(),
            downloading: None,
            artwork: None,
            queued_artwork: None,
            local: Vec::new(),
            local_paths: BTreeMap::new(),
            matching: None,
            next_match: None,
        };
        if let Some(pairing) = library.servers.retained_pairing() {
            match super::retained_catalog(&library.directory, pairing) {
                Ok(Some(catalog)) => {
                    library.set_catalog(catalog.library);
                }
                Ok(None) => {}
                Err(error) => {
                    log::warn!(target: "Library", "Couldn't read the server catalog: {error}")
                }
            }
        }
        library
    }

    pub(crate) fn refresh(&mut self) {
        if self.refreshing.is_some() || !self.servers.paired() {
            return;
        }
        self.next_refresh = Instant::now() + CATALOG_INTERVAL;
        let directory = self.directory.clone();
        match Pending::spawn("Library.Server", move || super::refresh_library(&directory)) {
            Ok(pending) => self.refreshing = Some(pending),
            Err(error) => {
                log::warn!(target: "Library", "Couldn't refresh the server catalog: {error}")
            }
        }
    }

    pub(crate) fn download(&mut self, path: &Path) -> Result<(), Error> {
        self.check_revoked()?;
        let release = self.releases.get(path).ok_or(Failure::MissingRelease)?;
        if self.downloading.is_some() || self.installed.contains(&release.id) {
            return Ok(());
        }
        self.sync
            .enqueue(release.id.clone())
            .map_err(Failure::from)?;
        let directory = self.directory.clone();
        let id = release.id.clone();
        self.downloading = Some(
            Pending::spawn("Library.Download", move || {
                super::download_release(&directory, &id)
            })
            .map_err(Failure::DownloadStart)?,
        );
        Ok(())
    }

    pub(crate) fn poll(
        &mut self,
        store: &ConfigStore,
        resources: &Arc<Resources>,
        idle: bool,
    ) -> Option<Change> {
        if Instant::now() >= self.next_refresh {
            self.next_refresh = Instant::now() + CATALOG_INTERVAL;
            self.refresh();
        }
        if let Some(change) = self.servers.poll() {
            match change {
                super::pairing::Change::Connected => {
                    self.sync.cancel_active();
                    self.awaiting_catalog = true;
                    self.refreshing = None;
                    self.refresh();
                }
                super::pairing::Change::Revoked => self.mark_revoked(),
                super::pairing::Change::Nearby => {}
            }
            return Some(Change::Servers);
        }
        if let Some(change) = self.poll_catalog() {
            return Some(change);
        }
        let sync = self.sync.poll();
        self.sync_changed |= sync.library;
        if sync.revoked && !self.servers.revoked() {
            self.mark_revoked();
            return Some(Change::Servers);
        }
        if std::mem::take(&mut self.sync_changed) {
            return Some(Change::SyncChanged);
        }
        if self.poll_matches(store, resources, idle) {
            return Some(Change::Catalog);
        }
        if idle
            && self.servers.paired()
            && !self.servers.pairing_in_progress()
            && !self.awaiting_catalog
        {
            self.start_sync(store, resources);
        }
        let artwork = Pending::poll(&mut self.artwork);
        self.start_artwork();
        artwork.or_else(|| self.poll_download())
    }

    fn poll_catalog(&mut self) -> Option<Change> {
        match Pending::poll(&mut self.refreshing)? {
            Ok(catalog) => {
                self.awaiting_catalog = false;
                self.set_catalog(catalog).then_some(Change::Catalog)
            }
            Err(error) if error.is_revoked() => {
                self.mark_revoked();
                Some(Change::Servers)
            }
            Err(error) => {
                log::warn!(target: "Library", "Couldn't refresh the server catalog: {error}");
                None
            }
        }
    }

    fn mark_revoked(&mut self) {
        self.servers.mark_revoked();
        self.refreshing = None;
        self.sync.cancel_active();
    }

    fn check_revoked(&self) -> Result<(), Error> {
        if self.servers.revoked() {
            return Err(Failure::Revoked.into());
        }
        Ok(())
    }

    fn start_sync(&mut self, store: &ConfigStore, resources: &Arc<Resources>) {
        let Some((id, title)) = self.sync.next(|id| {
            let path = super::manifest_path(&self.directory, id);
            self.releases
                .get(&path)
                .map(|release| release.application_id)
        }) else {
            return;
        };
        let available = self
            .releases
            .get(&super::manifest_path(&self.directory, &id))
            .filter(|release| {
                if self.alias(&id, title).is_some() {
                    cache::local_seeded(&store.data, release)
                } else {
                    self.installed.contains(&id)
                }
            })
            .cloned();
        let target = self
            .releases
            .get(&super::manifest_path(&self.directory, &id))
            .map_or(GuestTarget::Nx1, |release| self.release_target(release));
        self.sync.start(
            id,
            title,
            target,
            store.clone(),
            resources.clone(),
            available,
        );
    }

    fn poll_download(&mut self) -> Option<Change> {
        self.downloading.as_ref()?;
        let result = Pending::poll(&mut self.downloading);
        if self.downloading.is_some() {
            return None;
        }
        Some(match result {
            Some(Ok(release)) => {
                self.damaged.remove(&release.id);
                self.installed.insert(release.id.clone());
                if let Err(error) = self.sync.enqueue(release.id.clone()) {
                    log::warn!(target: "Library", "Couldn't queue sync after downloading {}: {error}", release.name);
                }
                Change::Downloaded(release.name)
            }
            Some(Err(error)) => Change::DownloadFailed(Failure::from(error).into()),
            None => Change::DownloadFailed(Failure::DownloadStopped.into()),
        })
    }

    pub(crate) fn contains(&self, path: &Path) -> bool {
        self.releases.contains_key(path)
    }

    pub(crate) fn pair_server(
        &mut self,
        address: ServerAddress,
        fingerprint: &str,
        user: Option<jinnxd_services::application::UserId>,
    ) -> Result<(), Error> {
        Ok(self
            .servers
            .pair(address, fingerprint, user)
            .map_err(Failure::from)?)
    }

    pub(crate) fn servers(&self) -> jinnxd_host::frontend::services::LocalServers {
        self.servers.view()
    }

    pub(crate) fn request_artwork(&mut self, generation: u64, entries: Vec<(PathBuf, u64)>) {
        let entries = entries
            .into_iter()
            .filter_map(|(path, title)| {
                let thumbnail = self.releases.get(&path)?.thumbnail.clone()?;
                (thumbnail.length <= MAX_SERVER_THUMBNAIL_BYTES).then_some((path, title, thumbnail))
            })
            .collect::<Vec<_>>();
        if entries.is_empty() {
            return;
        }
        self.queued_artwork = Some(ArtworkRequest {
            generation,
            entries,
        });
        self.start_artwork();
    }

    fn start_artwork(&mut self) {
        if self.artwork.is_some() {
            return;
        }
        let Some(request) = self.queued_artwork.take() else {
            return;
        };
        let directory = self.directory.join("artwork");
        let pairing = self.servers.connection().cloned();
        match Pending::spawn("Library.ServerArtwork", move || {
            request.load(&directory, pairing)
        }) {
            Ok(pending) => self.artwork = Some(pending),
            Err(error) => log::warn!(target: "Library", "Couldn't load server artwork: {error}"),
        }
    }

    fn set_catalog(&mut self, library: Library) -> bool {
        let installed = library
            .releases
            .iter()
            .filter(|release| {
                !self.damaged.contains(&release.id)
                    && super::manifest_path(&self.directory, &release.id).is_file()
            })
            .map(|release| release.id.clone())
            .collect();
        let releases = library
            .releases
            .into_iter()
            .map(|release| (super::manifest_path(&self.directory, &release.id), release))
            .collect();
        if self.installed == installed && self.releases == releases {
            return false;
        }
        self.installed = installed;
        self.releases = releases;
        self.next_match = Some(Instant::now());
        true
    }

    pub(crate) fn entries(&self) -> impl Iterator<Item = Entry> + '_ {
        let mut versions = BTreeMap::<_, Vec<_>>::new();
        for (path, release) in &self.releases {
            if self.alias(&release.id, release.application_id).is_none() {
                versions
                    .entry((
                        release.application_id,
                        &release.name,
                        release_version(release),
                    ))
                    .or_default()
                    .push((path, release));
            }
        }
        let library = self;
        versions
            .into_iter()
            .flat_map(move |((_, _, version), releases)| {
                let distinguish = releases.len() > 1;
                releases.into_iter().map(move |(path, release)| {
                    let display_version = if distinguish {
                        let base = &release.content.base;
                        let format = base.format.extension().to_ascii_uppercase();
                        let bytes = base.object.length as f64;
                        let separator = if version.is_empty() { "" } else { " · " };
                        format!(
                            "{version}{separator}{format} · {:.2} GiB",
                            bytes / GIB as f64
                        )
                    } else {
                        version.clone()
                    };
                    Entry {
                        path: path.clone(),
                        application_id: release.application_id,
                        name: release.name.clone(),
                        publisher: release.publisher.clone(),
                        display_version,
                        file_size: release.content.base.object.length,
                        own_update: release.content.update.package(&release.content.base)
                            == Some(&release.content.base),
                        target: library.release_target(release),
                        facts: Default::default(),
                    }
                })
            })
    }

    /// The file name of each release's base game, which tells its format.
    pub(crate) fn release_files(&self) -> impl Iterator<Item = String> + '_ {
        self.releases
            .values()
            .map(|release| release.content.base.filename())
    }

    pub(crate) fn server_only(&self) -> BTreeSet<PathBuf> {
        self.releases
            .iter()
            .filter(|(_, release)| {
                !self.installed.contains(&release.id)
                    && self.alias(&release.id, release.application_id).is_none()
            })
            .map(|(path, _)| path.clone())
            .collect()
    }

    pub(crate) fn queue_sync(&mut self, path: &Path, title: u64) -> Result<bool, Error> {
        self.check_revoked()?;
        let release = self
            .release_at(path, title)
            .ok_or(Failure::MissingRelease)?
            .id
            .clone();
        Ok(self.sync.enqueue(release).map_err(Failure::from)?)
    }

    pub(crate) fn resolve_save(
        &mut self,
        path: &Path,
        title: u64,
        resolution: SaveResolution,
    ) -> Result<bool, Error> {
        self.check_revoked()?;
        let release = self
            .release_at(path, title)
            .ok_or(Failure::MissingRelease)?;
        let (id, application) = (release.id.clone(), release.application_id);
        Ok(self
            .sync
            .resolve(id, application, resolution)
            .map_err(Failure::from)?)
    }

    pub(crate) fn queue_played(&mut self, path: &Path, title: u64) -> Result<(), Error> {
        let release = self.release_at(path, title).or_else(|| {
            self.releases
                .values()
                .find(|release| title != 0 && release.application_id == title)
        });
        if let Some(id) = release.map(|release| release.id.clone()) {
            self.sync_changed |= self.sync.enqueue(id).map_err(Failure::from)?;
        }
        Ok(())
    }

    pub(crate) fn queue_cache_diagnostics(&mut self, release: ObjectId) {
        match self.sync.enqueue(release) {
            Ok(changed) => self.sync_changed |= changed,
            Err(error) => {
                log::warn!(target: "Library", "Couldn't queue cache diagnostics: {error}");
            }
        }
    }

    pub(crate) fn library_sync(&self) -> BTreeMap<PathBuf, BTreeMap<u64, ReleaseSync>> {
        let mut sync = BTreeMap::<PathBuf, BTreeMap<u64, ReleaseSync>>::new();
        for (path, release) in &self.releases {
            let state = ReleaseSync {
                pending: self.sync.contains(&release.id),
                conflict: self.sync.conflicted(&release.id),
            };
            let path = self
                .alias(&release.id, release.application_id)
                .unwrap_or(path);
            sync.entry(path.to_owned())
                .or_default()
                .insert(release.application_id, state);
        }
        sync
    }

    pub(crate) fn configure_launch(
        &mut self,
        config: &mut crate::config::Config,
        path: &Path,
    ) -> Result<(), Error> {
        if let Some(release) = self.releases.get(path) {
            let result = super::installed_release(&self.directory, &release.id)
                .and_then(|installed| super::configure_release(config, &self.directory, installed));
            if let Err(error) = result {
                self.damaged.insert(release.id.clone());
                self.sync_changed |= self.installed.remove(&release.id);
                return Err(Failure::from(error).into());
            }
        } else if let Some(release) = self.release_at(path, config.launch.application_id)
            && let Some(entry) = self
                .local
                .iter()
                .find(|entry| entry.path == path && entry.application_id == release.application_id)
            && let Some(data) = self.directory.parent()
            && cache::local_seeded(data, release)
            && self.matches.is_current(entry, release, config, data)
        {
            config.launch.server_release = Some(release.id.clone());
        }
        Ok(())
    }

    pub(crate) fn local_entries(&mut self, entries: &[Entry]) {
        self.local = entries.to_vec();
        self.local_paths.clear();
        for entry in entries {
            self.local_paths
                .entry(entry.path.clone())
                .or_default()
                .insert(entry.application_id);
        }
        self.next_match = Some(Instant::now());
    }

    pub(crate) fn equivalent_paths(&self) -> BTreeMap<PathBuf, (PathBuf, u64)> {
        self.releases
            .iter()
            .filter_map(|(remote, release)| {
                Some((
                    remote.clone(),
                    (
                        self.alias(&release.id, release.application_id)?.to_owned(),
                        release.application_id,
                    ),
                ))
            })
            .collect()
    }

    /// The console the release's game is made for: as the server read it,
    /// else as the matching local game reads; a release of a server that
    /// records no console and has no local copy counts as a Switch game.
    fn release_target(&self, release: &Release) -> GuestTarget {
        release
            .target
            .or_else(|| {
                let path = self.alias(&release.id, release.application_id)?;
                self.local
                    .iter()
                    .find(|entry| {
                        entry.path == path && entry.application_id == release.application_id
                    })
                    .map(|entry| entry.target)
            })
            .unwrap_or(GuestTarget::Nx1)
    }

    fn alias(&self, id: &ObjectId, title: u64) -> Option<&Path> {
        let path = self.matches.paths.get(id)?;
        self.local_paths.get(path)?.contains(&title).then_some(path)
    }

    fn release_at(&self, path: &Path, title: u64) -> Option<&Release> {
        self.releases
            .get(path)
            .filter(|release| release.application_id == title)
            .or_else(|| {
                self.matches
                    .paths
                    .iter()
                    .filter(|(_, local)| local.as_path() == path)
                    .find_map(|(id, _)| {
                        self.releases
                            .get(&super::manifest_path(&self.directory, id))
                            .filter(|release| release.application_id == title)
                    })
            })
    }

    pub(crate) fn cache_roots(&self, data: &Path) -> BTreeMap<(PathBuf, u64), (u64, PathBuf)> {
        self.releases
            .iter()
            .filter_map(|(path, release)| {
                let title = release.application_id;
                let entry = self.alias(&release.id, title).or_else(|| {
                    self.installed
                        .contains(&release.id)
                        .then_some(path.as_path())
                })?;
                let program = cache::release_program_id(release);
                Some((
                    (entry.to_owned(), title),
                    (program, cache::cache_root_for_release(data, release)),
                ))
            })
            .collect()
    }

    fn poll_matches(
        &mut self,
        store: &ConfigStore,
        resources: &Arc<Resources>,
        idle: bool,
    ) -> bool {
        if self.matching.is_some() {
            match Pending::poll(&mut self.matching) {
                Some(Ok(matches)) if self.next_match.is_none() => {
                    self.matches = matches;
                    return true;
                }
                Some(Err(local_matches::Error::Cancelled(_))) => {
                    self.next_match = Some(Instant::now());
                }
                Some(Err(error)) => {
                    log::warn!(target: "Library", "Couldn't compare releases: {error}");
                    self.retry_match();
                }
                None if self.matching.is_none() => self.retry_match(),
                _ => {}
            }
        }
        if !idle
            || self.matching.is_some()
            || self.local.is_empty()
            || self.releases.is_empty()
            || self.next_match.is_none_or(|due| Instant::now() < due)
        {
            return false;
        }
        let Some(background) = resources.start_background() else {
            return false;
        };
        self.next_match = None;
        let store = store.clone();
        let directory = self.directory.clone();
        let local = self.local.clone();
        let releases = self.releases.values().cloned().collect::<Vec<_>>();
        match Pending::spawn("Library.VerifyLocal", move || {
            Matches::read(&directory).update(
                &directory,
                &store,
                &local,
                &releases,
                background.cancellation(),
            )
        }) {
            Ok(pending) => self.matching = Some(pending),
            Err(error) => {
                log::warn!(target: "Library", "Couldn't compare releases: {error}");
                self.retry_match();
            }
        }
        false
    }

    fn retry_match(&mut self) {
        if self.next_match.is_none() {
            self.next_match = Some(Instant::now() + MATCH_RETRY_INTERVAL);
        }
    }
}

fn release_version(release: &Release) -> String {
    let mut version = release.version.clone();
    if matches!(release.content.update, jinnxd_local::Update::BaseOnly) {
        if !version.is_empty() {
            version.push_str(" · ");
        }
        version.push_str("Base");
    }
    let mut dlc = release
        .content
        .add_ons
        .iter()
        .flat_map(|group| &group.contents)
        .map(|entry| entry.title_id & 0xfff)
        .collect::<Vec<_>>();
    if !dlc.is_empty() {
        dlc.sort_unstable();
        if !version.is_empty() {
            version.push_str(" · ");
        }
        version.push_str("DLC ");
        for (index, number) in dlc.iter().enumerate() {
            use std::fmt::Write as _;
            if index > 0 {
                version.push_str(", ");
            }
            write!(version, "{number}").expect("String formatting");
        }
    }
    version
}

impl ArtworkRequest {
    fn load(self, directory: &Path, pairing: Option<Pairing>) -> Change {
        let client = pairing.and_then(|pairing| match pairing.client() {
            Ok(client) => Some(client),
            Err(error) => {
                log::warn!(target: "Library", "Couldn't connect for server artwork: {error}");
                None
            }
        });
        let entries = self.entries.into_iter().filter_map(|(path, title, thumbnail)| {
            let object = directory.join(thumbnail.id.to_string());
            let verified = fs::metadata(&object).is_ok_and(|metadata| {
                metadata.is_file() && metadata.len() == thumbnail.length
            }) && thumbnail.verify_file(&object).is_ok();
            if !verified
                && let Err(error) = client.as_ref()?.fetch_thumbnail(&thumbnail, &object)
            {
                log::warn!(target: "Library", "Couldn't download artwork for {title:016x}: {error}");
                return None;
            }
            let bytes = match fs::read(&object) {
                Ok(bytes) => bytes,
                Err(error) => {
                    log::warn!(target: "Library", "Couldn't read artwork for {title:016x}: {error}");
                    return None;
                }
            };
            Artwork::decode(crate::frontend_services::id(), path, title, &bytes)
        }).collect();
        Change::Artwork {
            generation: self.generation,
            entries,
        }
    }
}
