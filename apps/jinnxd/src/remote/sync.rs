use super::{
    Cancellation, Cancelled, Pairing, PairingFileError, ReleaseError, cache, diagnostics, learned,
    remove_if_present,
    saves::{self, Outcome},
};
use crate::{
    config::Config,
    frontend_services::{Pending, Resources, store::ConfigStore},
};
use jinnxd_content::GuestTarget;
use jinnxd_host::frontend::services::{SaveResolution, SettingsScope};
use jinnxd_local::{CacheTarget, Client, ClientError, ObjectId, Release};
use jinnxd_runtime::{DeviceSettings, ShaderValidation};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs, io,
    path::{Path, PathBuf},
    sync::{
        Arc,
        mpsc::{self, Receiver, Sender},
    },
    time::{Duration, Instant},
};

const RETRY_DELAY: Duration = Duration::from_secs(60);
const PROBE_INTERVAL: Duration = Duration::from_secs(120);
const PROBE_SPACING: Duration = Duration::from_secs(5);

#[derive(Debug, thiserror::Error)]
pub(super) enum Error {
    #[error("{0}")]
    Config(String),
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Client(#[from] ClientError),
    #[error(transparent)]
    Pairing(#[from] PairingFileError),
    #[error(transparent)]
    Release(#[from] ReleaseError),
    #[error(transparent)]
    Save(#[from] saves::Error),
    #[error(transparent)]
    Cache(#[from] cache::Error),
    #[error(transparent)]
    Contribution(#[from] learned::Error),
    #[error(transparent)]
    Diagnostics(#[from] diagnostics::Error),
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
    #[error("The sync worker exited.")]
    WorkerExited,
    #[error("The local and server saves differ. Choose which save to keep active.")]
    Conflict,
}

impl Error {
    fn status(&self) -> Option<u16> {
        match self {
            Self::Client(error)
            | Self::Save(saves::Error::Client(error))
            | Self::Cache(cache::Error::Client(error))
            | Self::Contribution(learned::Error::Client(error))
            | Self::Diagnostics(diagnostics::Error::Client(error)) => match error {
                ClientError::Status(status) => Some(*status),
                _ => None,
            },
            _ => None,
        }
    }

    fn revoked(&self) -> bool {
        self.status() == Some(401) || matches!(self, Self::Client(ClientError::Status(403)))
    }

    fn busy(&self) -> bool {
        match self {
            Self::Cache(cache::Error::Lock { source, .. })
            | Self::Contribution(learned::Error::Lock { source, .. }) => {
                source.kind() == io::ErrorKind::WouldBlock
            }
            Self::Save(
                saves::Error::Hold(_)
                | saves::Error::Ownership(jinnxd_filesystem::SaveAccessError::StopTheGameFirst)
                | saves::Error::Save(jinnxd_diagnostics::saves::SaveError::StopTheGameFirst),
            ) => true,
            _ => false,
        }
    }
}

#[derive(Default)]
pub(super) struct Changes {
    pub(super) library: bool,
    pub(super) revoked: bool,
}

pub(super) struct Queue {
    directory: PathBuf,
    pending: BTreeMap<ObjectId, Instant>,
    watched: BTreeMap<ObjectId, Instant>,
    next_probe: Instant,
    conflicts: BTreeSet<ObjectId>,
    active: Option<Active>,
    rerun: bool,
    shader_targets: ShaderTargetsByDevice,
}

struct Active {
    id: ObjectId,
    save: Receiver<Outcome>,
    result: Option<Pending<Completion>>,
    cancel: Cancellation,
    client: Arc<Client>,
    stopped: bool,
}

struct Completion {
    result: Result<bool, Error>,
    shader_targets: ShaderTargetsByDevice,
}

impl Queue {
    pub(super) fn open(directory: &Path) -> Self {
        let mut pending = markers(&directory.join("sync"));
        if let Ok(pairing) = super::Pairing::open(directory) {
            match diagnostics::pending(directory, &pairing) {
                Ok(releases) => pending.extend(releases),
                Err(error) => {
                    log::warn!(target: "Library", "Couldn't read pending cache diagnostics: {error}");
                }
            }
        }
        let pending = pending.into_iter().map(|id| (id, Instant::now())).collect();
        let watched = markers(&directory.join("sync-enabled"))
            .into_iter()
            .map(|id| (id, Instant::now()))
            .collect();
        Self {
            directory: directory.to_owned(),
            pending,
            watched,
            next_probe: Instant::now(),
            conflicts: markers(&directory.join("save-conflicts")),
            active: None,
            rerun: false,
            shader_targets: ShaderTargetsByDevice::default(),
        }
    }

    pub(super) fn enqueue(&mut self, id: ObjectId) -> Result<bool, Error> {
        if !self.watched.contains_key(&id) {
            let path = self.directory.join("sync-enabled").join(id.to_string());
            jinnxd_catalog::write_file_atomically(&path, &[])?;
            self.watched.insert(id.clone(), Instant::now());
        }
        let new = !self.pending.contains_key(&id);
        if new {
            jinnxd_catalog::write_file_atomically(&self.marker(&id), &[])?;
        }
        if self.active.as_ref().is_some_and(|active| active.id == id) {
            self.rerun = true;
        }
        self.pending.insert(id, Instant::now());
        Ok(new)
    }

    pub(super) fn contains(&self, id: &ObjectId) -> bool {
        self.pending.contains_key(id)
    }

    pub(super) fn conflicted(&self, id: &ObjectId) -> bool {
        self.conflicts.contains(id)
    }

    pub(super) fn resolve(
        &mut self,
        id: ObjectId,
        title: u64,
        choice: SaveResolution,
    ) -> Result<bool, Error> {
        let marker = self.marker(&id);
        let resolution = saves::resolution(&self.directory, title, choice)?;
        let bytes = serde_json::to_vec(&resolution)?;
        let new = self.enqueue(id)?;
        jinnxd_catalog::write_file_atomically(&marker, &bytes)?;
        Ok(new)
    }

    pub(super) fn next(
        &mut self,
        title: impl Fn(&ObjectId) -> Option<u64>,
    ) -> Option<(ObjectId, u64)> {
        if self.active.is_some() {
            return None;
        }
        let now = Instant::now();
        self.pending
            .iter()
            .filter(|(_, retry)| **retry <= now)
            .find_map(|(id, _)| title(id).map(|title| (id.clone(), title)))
            .or_else(|| {
                if now < self.next_probe {
                    return None;
                }
                self.next_probe = now + PROBE_SPACING;
                self.watched
                    .iter()
                    .filter(|(id, due)| {
                        **due <= now
                            && !self.pending.contains_key(*id)
                            && !self.conflicts.contains(*id)
                    })
                    .filter_map(|(id, due)| title(id).map(|title| (id, due, title)))
                    .min_by_key(|(_, due, _)| **due)
                    .map(|(id, _, title)| (id.clone(), title))
            })
    }

    pub(super) fn start(
        &mut self,
        id: ObjectId,
        title: u64,
        target: GuestTarget,
        store: ConfigStore,
        resources: Arc<Resources>,
        available: Option<Release>,
    ) {
        let Some(background) = resources.start_background() else {
            return;
        };
        self.next_probe = Instant::now() + PROBE_SPACING;
        if let Some(due) = self.watched.get_mut(&id) {
            *due = Instant::now() + PROBE_INTERVAL;
        }
        let (pairing, client) = match connect(&self.directory) {
            Ok(connection) => connection,
            Err(error) => {
                self.retry(&id, &error);
                return;
            }
        };
        let transfer = client.clone();
        let cancel = background.cancellation().clone();
        let job = SyncJob {
            directory: self.directory.clone(),
            marker: self.marker(&id),
            id: id.clone(),
            title,
            target,
            store,
            available,
        };
        let mut shader_targets = self.shader_targets.clone();
        let (sender, save) = mpsc::channel();
        match Pending::spawn("Library.Sync", move || {
            let result = job.run(
                &resources,
                &pairing,
                &transfer,
                background.cancellation(),
                &sender,
                &mut shader_targets,
            );
            // A contribution can be forbidden while the pairing remains valid.
            let result = result.map_err(|error| {
                if error.status() == Some(403)
                    && !background.cancellation().is_cancelled()
                    && let Err(denied @ ClientError::Status(401 | 403)) = transfer.save_access()
                {
                    return Error::Client(denied);
                }
                error
            });
            // Retain the queue marker if a launch interrupted this pass.
            let result = match result {
                Err(error) if error.revoked() => Err(error),
                _ if background.cancellation().is_cancelled() => Err(Cancelled.into()),
                result => result,
            };
            Completion {
                result,
                shader_targets,
            }
        }) {
            Ok(result) => {
                self.active = Some(Active {
                    id,
                    save,
                    result: Some(result),
                    cancel,
                    client,
                    stopped: false,
                });
            }
            Err(error) => self.retry(&id, &error.into()),
        }
    }

    pub(super) fn poll(&mut self) -> Changes {
        let mut changes = Changes::default();
        let Some(active) = &mut self.active else {
            return changes;
        };
        let completed = Pending::poll(&mut active.result);
        let save = active.save.try_recv().ok();
        let finished = active.result.is_none();
        let id = active.id.clone();
        let stopped = active.stopped;
        if let Some(outcome) = save
            && !stopped
        {
            match self.record_save_outcome(&id, outcome) {
                Ok(changed) => changes.library |= changed,
                Err(error) => {
                    self.retry(&id, &error);
                    self.rerun = true;
                }
            }
        }
        if !finished {
            return changes;
        }
        self.active = None;
        let rerun = std::mem::take(&mut self.rerun);
        let result = match completed {
            Some(completed) => {
                self.shader_targets = completed.shader_targets;
                completed.result
            }
            None => Err(Error::WorkerExited),
        };
        if stopped {
            return changes;
        }
        match result.and_then(|installed| {
            if !rerun {
                remove_if_present(&self.marker(&id))?;
            }
            Ok(installed)
        }) {
            Ok(installed) => {
                let removed = !rerun && self.pending.remove(&id).is_some();
                changes.library |= installed || removed;
            }
            Err(Error::Cancelled(_)) => {
                if let Some(due) = self.watched.get_mut(&id) {
                    *due = Instant::now();
                }
            }
            Err(error) if error.revoked() => changes.revoked = true,
            Err(error) => self.retry(&id, &error),
        }
        changes
    }

    pub(super) fn cancel_active(&mut self) {
        if let Some(active) = &mut self.active {
            active.stopped = true;
            active.cancel.cancel();
            active.client.shutdown();
        }
    }

    fn record_save_outcome(&mut self, id: &ObjectId, outcome: Outcome) -> Result<bool, Error> {
        let conflict = self.directory.join("save-conflicts").join(id.to_string());
        if outcome == Outcome::Conflict {
            jinnxd_catalog::write_file_atomically(&conflict, &[])?;
            Ok(self.conflicts.insert(id.clone()))
        } else {
            remove_if_present(&conflict)?;
            Ok(self.conflicts.remove(id))
        }
    }

    fn retry(&mut self, id: &ObjectId, error: &Error) {
        if !error.busy() {
            log::warn!(target: "Library", "Couldn't sync {id}: {error}");
        }
        if let Some(next) = self.pending.get_mut(id) {
            *next = Instant::now() + RETRY_DELAY;
        }
    }

    fn marker(&self, id: &ObjectId) -> PathBuf {
        self.directory.join("sync").join(id.to_string())
    }
}

fn markers(directory: &Path) -> BTreeSet<ObjectId> {
    match fs::read_dir(directory) {
        Ok(entries) => entries
            .filter_map(|entry| match entry {
                Ok(entry) => entry.file_name().to_str()?.parse().ok(),
                Err(error) => {
                    log::warn!(target: "Library", "Couldn't read a sync marker: {error}");
                    None
                }
            })
            .collect(),
        Err(error) if error.kind() == io::ErrorKind::NotFound => BTreeSet::new(),
        Err(error) => {
            log::warn!(target: "Library", "Couldn't read sync markers: {error}");
            BTreeSet::new()
        }
    }
}

fn read_resolution(path: &Path) -> Result<Option<saves::Resolution>, Error> {
    match fs::read(path) {
        Ok(choice) if choice.is_empty() => Ok(None),
        Ok(choice) => Ok(Some(serde_json::from_slice(&choice)?)),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error.into()),
    }
}

impl Drop for Queue {
    fn drop(&mut self) {
        self.cancel_active();
    }
}

fn connect(directory: &Path) -> Result<(Pairing, Arc<Client>), Error> {
    let pairing = Pairing::open(directory)?;
    let client = Arc::new(pairing.client()?);
    Ok((pairing, client))
}

struct SyncJob {
    directory: PathBuf,
    marker: PathBuf,
    id: ObjectId,
    title: u64,
    /// The console the release's game is made for.
    target: GuestTarget,
    store: ConfigStore,
    available: Option<Release>,
}

impl SyncJob {
    fn run(
        self,
        resources: &Resources,
        pairing: &Pairing,
        client: &Client,
        cancel: &Cancellation,
        save: &Sender<Outcome>,
        shader_targets: &mut ShaderTargetsByDevice,
    ) -> Result<bool, Error> {
        cancel.check()?;
        let resolution = read_resolution(&self.marker)?;
        let saves = saves::run(
            &self.directory,
            &self.store.data,
            self.title,
            resources,
            cancel,
            resolution,
            (pairing, client),
        );
        if let Ok(outcome) = &saves
            && save.send(*outcome).is_err()
        {
            return Err(Cancelled.into());
        }
        cancel.check()?;
        let diagnostics = match diagnostics::upload(&self.directory, pairing, &self.id, client)
            .map_err(Error::from)
        {
            Err(error) if error.revoked() => return Err(error),
            result => result,
        };
        saves?;
        let installed = if let Some(release) = self.available {
            let config = self
                .store
                .effective_scope(SettingsScope::Game {
                    title: self.title,
                    target: self.target,
                })
                .map_err(Error::Config)?;
            sync_caches(
                &self.directory,
                &release,
                &config,
                client,
                cancel,
                shader_targets,
            )?
        } else {
            false
        };
        diagnostics?;
        Ok(installed)
    }
}

pub(super) fn foreground(directory: &Path, config: &Config, id: &ObjectId) -> Result<(), Error> {
    let pairing = Pairing::open(directory)?;
    let client = pairing.client()?;
    let release = client.release(id)?;
    let data = config
        .runtime_options()
        .map_err(Error::Config)?
        .data_directory;
    let cancel = Cancellation::default();
    let outcome = saves::run(
        directory,
        &data,
        release.application_id,
        &Resources::default(),
        &cancel,
        None,
        (&pairing, &client),
    );
    let diagnostics = diagnostics::upload(directory, &pairing, id, &client);
    let outcome = outcome?;
    if super::manifest_path(directory, id).is_file() {
        let installed = super::installed_release(directory, id)?;
        sync_caches(
            directory,
            &installed,
            config,
            &client,
            &cancel,
            &mut ShaderTargetsByDevice::default(),
        )?;
    }
    match outcome {
        Outcome::Synchronized => Ok(diagnostics?),
        Outcome::Conflict => Err(Error::Conflict),
    }
}

#[derive(Clone, Default)]
struct ShaderTargetsByDevice {
    by_settings: Vec<(DeviceSettings, [CacheTarget; 2])>,
}

impl ShaderTargetsByDevice {
    fn for_config(&mut self, config: &Config) -> Result<Option<&[CacheTarget; 2]>, Error> {
        if !config.graphics.shader_cache {
            return Ok(None);
        }
        let settings = config.runtime_options().map_err(Error::Config)?.gpu.device;
        if let Some(index) = self
            .by_settings
            .iter()
            .position(|(known, _)| *known == settings)
        {
            return Ok(Some(&self.by_settings[index].1));
        }
        match cache::shader_targets_for(settings.clone(), None, ShaderValidation::Disabled) {
            Ok(targets) => {
                let index = self.by_settings.len();
                self.by_settings.push((settings, targets));
                Ok(Some(&self.by_settings[index].1))
            }
            Err(error) => {
                log::debug!(target: "Library", "Couldn't select a Vulkan sync target: {error}");
                Ok(None)
            }
        }
    }
}

fn sync_caches(
    directory: &Path,
    release: &Release,
    config: &Config,
    client: &Client,
    cancel: &Cancellation,
    shader_targets: &mut ShaderTargetsByDevice,
) -> Result<bool, Error> {
    let cpu = cache::target(config, "cpu")?;
    let mut installed = cache::install(config, release, cpu, client, cancel)?.unwrap_or(0);
    let profile = cache::profile_target();
    learned::publish(directory, config, release, client, &profile, cancel)?;
    installed += cache::install(config, release, profile, client, cancel)?.unwrap_or(0);
    let captures = CacheTarget::ShaderCapture {
        format: jinnxd_runtime::prepared_files::SHADER_CAPTURE_FORMAT,
    };
    learned::publish(directory, config, release, client, &captures, cancel)?;
    installed +=
        cache::install(config, release, cache::shader_scan(), client, cancel)?.unwrap_or(0);
    cancel.check()?;
    if let Some(targets) = shader_targets.for_config(config)? {
        for target in targets {
            learned::publish(directory, config, release, client, target, cancel)?;
            installed +=
                cache::install(config, release, target.clone(), client, cancel)?.unwrap_or(0);
        }
    }
    Ok(installed != 0)
}
