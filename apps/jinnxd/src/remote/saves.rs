use super::{Cancellation, Cancelled, Pairing, PairingFileError, remove_if_present};
use crate::frontend_services::{Resources, SaveHoldError};
use jinnxd_diagnostics::saves::{
    Job, SaveArchiveKind, SaveError, SaveKey, SaveManager, save_archive_fingerprint,
};
use jinnxd_filesystem::{FsError, SaveAccess, SaveAccessError};
use jinnxd_host::frontend::services::SaveResolution;
use jinnxd_local::{Client, ClientError, ObjectId, SaveOwner};
use jinnxd_services::application::UserId;
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs, io,
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
};

type Fingerprint = [u8; 32];

#[derive(Debug, thiserror::Error)]
pub(crate) enum Error {
    #[error(transparent)]
    Client(#[from] ClientError),
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error("Couldn't write the save journal at {}. {source}", path.display())]
    Journal { path: PathBuf, source: io::Error },
    #[error(transparent)]
    Snapshot(#[from] tempfile::PersistError),
    #[error(transparent)]
    Pairing(#[from] PairingFileError),
    #[error(transparent)]
    Filesystem(#[from] FsError),
    #[error(transparent)]
    Save(#[from] SaveError),
    #[error(transparent)]
    Ownership(#[from] SaveAccessError),
    #[error(transparent)]
    Hold(#[from] SaveHoldError),
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
    #[error("There is no save conflict to resolve.")]
    NoConflict,
    #[error("The server save head has no revision.")]
    MissingHead,
}

#[derive(Default, Deserialize, Serialize)]
struct State {
    parent: Option<ObjectId>,
    local: Option<Fingerprint>,
    incoming: Option<Incoming>,
    outgoing: Option<Fingerprint>,
    #[serde(default)]
    conflict: Option<Version>,
}

#[derive(Deserialize, Serialize)]
struct Incoming {
    revision: ObjectId,
    fingerprint: Fingerprint,
    previous: Option<Fingerprint>,
    user: Option<[u64; 2]>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Outcome {
    Synchronized,
    Conflict,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq, Serialize)]
struct Version {
    server: Option<ObjectId>,
    local: Option<Fingerprint>,
}

#[derive(Debug, Deserialize, Serialize)]
pub(super) struct Resolution {
    choice: SaveResolution,
    versions: BTreeMap<String, Version>,
}

struct Sync<'a> {
    client: &'a Client,
    resources: &'a Resources,
    stopping: &'a Cancellation,
    data: &'a Path,
    directory: PathBuf,
    resolution: Option<Resolution>,
}

pub(super) fn run(
    directory: &Path,
    data: &Path,
    title: u64,
    resources: &Resources,
    stopping: &Cancellation,
    resolution: Option<Resolution>,
    connection: (&Pairing, &Client),
) -> Result<Outcome, Error> {
    let (pairing, client) = connection;
    let grants = client.save_access()?;
    let sync = Sync {
        client,
        resources,
        stopping,
        data,
        resolution,
        directory: title_directory(directory, pairing, title),
    };
    let mut result = Outcome::Synchronized;
    if let (Some(profile), Some(user)) = (grants.profile, pairing.local_user) {
        result = sync.run(
            SaveKey {
                title,
                user: Some(UserId(user)),
            },
            &SaveOwner::Profile(profile),
        )?;
    }
    if grants.device_saves
        && sync.run(SaveKey { title, user: None }, &SaveOwner::Device)? == Outcome::Conflict
    {
        result = Outcome::Conflict;
    }
    Ok(result)
}

pub(super) fn resolution(
    directory: &Path,
    title: u64,
    choice: SaveResolution,
) -> Result<Resolution, Error> {
    let pairing = Pairing::open(directory)?;
    let mut versions = BTreeMap::new();
    for owner in fs::read_dir(title_directory(directory, &pairing, title))? {
        let owner = owner?;
        let Some(name) = owner
            .file_name()
            .into_string()
            .ok()
            .filter(|name| name.parse::<SaveOwner>().is_ok())
        else {
            continue;
        };
        if let Some(version) = open(&owner.path().join("state.json"))?.conflict {
            versions.insert(name, version);
        }
    }
    if versions.is_empty() {
        return Err(Error::NoConflict);
    }
    Ok(Resolution { choice, versions })
}

fn title_directory(directory: &Path, pairing: &Pairing, title: u64) -> PathBuf {
    directory
        .join("saves")
        .join(pairing.identity().to_string())
        .join(format!("{title:016x}"))
}

/// Reconciles pending imports before the guest opens its saves.
pub(crate) fn recover_before_launch(
    data: &Path,
    title: u64,
    access: &SaveAccess,
) -> Result<(), Error> {
    let Some(devices) = read_directory(&data.join("remote/saves"))? else {
        return Ok(());
    };
    for device in devices {
        let path = device?.path();
        let Some(owners) = read_directory(&path.join(format!("{title:016x}")))? else {
            continue;
        };
        for owner in owners {
            let directory = owner?.path();
            let path = directory.join("state.json");
            if open(&path)?.incoming.is_none() {
                continue;
            }
            let _lock = lock_owner(&directory)?;
            let mut state = open(&path)?;
            if let Some(incoming) = &state.incoming {
                let manager = SaveManager::open(data)?;
                let key = SaveKey {
                    title,
                    user: incoming.user.map(UserId),
                };
                let local = manager.fingerprint_with_access(
                    key,
                    &mut Job::new(&AtomicBool::new(false), &mut |_| {}),
                    access,
                )?;
                reconcile(&path, &mut state, local)?;
            }
        }
    }
    Ok(())
}

fn read_directory(path: &Path) -> io::Result<Option<fs::ReadDir>> {
    match fs::read_dir(path) {
        Ok(entries) => Ok(Some(entries)),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error),
    }
}

fn lock_owner(directory: &Path) -> io::Result<fs::File> {
    let lock = fs::File::options()
        .read(true)
        .write(true)
        .truncate(false)
        .create(true)
        .open(directory.join(".lock"))?;
    lock.try_lock().map_err(io::Error::from)?;
    Ok(lock)
}

fn reconcile(path: &Path, state: &mut State, local: Option<Fingerprint>) -> Result<(), Error> {
    let Some(incoming) = state.incoming.take() else {
        return Ok(());
    };
    if local == Some(incoming.fingerprint) {
        state.parent = Some(incoming.revision);
        state.local = local;
        state.conflict = None;
    } else if local != incoming.previous {
        state.conflict = Some(Version {
            server: Some(incoming.revision),
            local,
        });
    }
    write(path, state)
}

impl Sync<'_> {
    fn run(&self, key: SaveKey, owner: &SaveOwner) -> Result<Outcome, Error> {
        self.stopping.check()?;
        let directory = self.directory.join(owner.to_string());
        fs::create_dir_all(&directory)?;
        let path = directory.join("state.json");
        let (owner_lock, mut state, local) = self.with_save(key, |manager, job| {
            let access = SaveAccess::acquire(self.data, key.title)?;
            let owner_lock = lock_owner(&directory)?;
            let mut state = open(&path)?;
            let local = manager.fingerprint_with_access(key, job, &access)?;
            reconcile(&path, &mut state, local)?;
            Ok((owner_lock, state, local))
        })?;

        if let Some(snapshot) = state.outgoing {
            let outcome = self.publish(key, owner, &path, state, snapshot)?;
            if outcome == Outcome::Synchronized || self.resolution.is_none() {
                return Ok(outcome);
            }
            state = open(&path)?;
        }

        let history = self.client.save_history(key.title, owner)?;
        if history.current == state.parent && local == state.local {
            if state.conflict.take().is_some() {
                write(&path, &state)?;
            }
            return Ok(Outcome::Synchronized);
        }
        let version = Version {
            server: history.current.clone(),
            local,
        };
        let choice = if let Some(resolution) = &self.resolution
            && let Some(offered) = resolution.versions.get(&owner.to_string())
        {
            if offered != &version {
                return conflict(&path, state, version);
            }
            Some(resolution.choice)
        } else {
            None
        };
        if let Some(head) = history.current {
            let use_server = choice == Some(SaveResolution::UseServer)
                && (state.parent.as_ref() != Some(&head) || local.is_none());
            let revision = history
                .revisions
                .iter()
                .find(|revision| revision.id == head && revision.committed)
                .ok_or(Error::MissingHead)?;
            let fetchable =
                local == state.local || state.parent.is_none() || local.is_none() || use_server;
            if fetchable {
                let received = tempfile::tempdir_in(&directory)?;
                let archive = received.path().join("save.zip");
                self.client
                    .fetch_save(key.title, owner, revision, &archive)?;
                let fingerprint = save_archive_fingerprint(
                    &archive,
                    key.title,
                    archive_kind(key),
                    &Job::new(self.stopping.flag(), &mut |_| {}),
                )?;
                if local == Some(fingerprint) {
                    state.parent = Some(head);
                    state.local = local;
                    state.conflict = None;
                    write(&path, &state)?;
                    return Ok(Outcome::Synchronized);
                }
                if local == state.local || use_server {
                    state.incoming = Some(Incoming {
                        revision: head.clone(),
                        fingerprint,
                        previous: local,
                        user: key.user.map(|user| user.0),
                    });
                    let intent = serde_json::to_vec(&state)?;
                    state.parent = Some(head);
                    state.local = Some(fingerprint);
                    state.incoming = None;
                    state.conflict = None;
                    self.with_save(key, |manager, job| {
                        let access = SaveAccess::acquire(self.data, key.title)?;
                        // Release the journal before a launch can recover the import.
                        let _owner_lock = owner_lock;
                        manager.import_if_unchanged(
                            key,
                            &archive,
                            local,
                            job,
                            &access,
                            (|| write_journal(&path, &intent), || write(&path, &state)),
                        )
                    })?;
                    return Ok(Outcome::Synchronized);
                }
                if choice != Some(SaveResolution::KeepLocal) {
                    return conflict(&path, state, version);
                }
            }
        }

        self.snapshot_and_publish(key, owner, &path, state, version, choice)
    }

    fn snapshot_and_publish(
        &self,
        key: SaveKey,
        owner: &SaveOwner,
        path: &Path,
        mut state: State,
        version: Version,
        choice: Option<SaveResolution>,
    ) -> Result<Outcome, Error> {
        let directory = path.parent().expect("save journal directory");
        if version.local.is_none() {
            return conflict(path, state, version);
        }
        let snapshot = self.with_save(key, |manager, job| {
            Ok(manager.snapshot(key, directory, job)?)
        })?;
        let fingerprint = save_archive_fingerprint(
            snapshot.path(),
            key.title,
            archive_kind(key),
            &Job::new(self.stopping.flag(), &mut |_| {}),
        )?;
        if choice == Some(SaveResolution::KeepLocal) && version.local != Some(fingerprint) {
            return conflict(
                path,
                state,
                Version {
                    local: Some(fingerprint),
                    ..version
                },
            );
        }
        snapshot.persist(directory.join("outgoing.zip"))?;
        if choice == Some(SaveResolution::KeepLocal) && version.server.is_some() {
            state.parent = version.server;
        }
        state.outgoing = Some(fingerprint);
        write(path, &state)?;
        self.publish(key, owner, path, state, fingerprint)
    }

    fn publish(
        &self,
        key: SaveKey,
        owner: &SaveOwner,
        path: &Path,
        mut state: State,
        fingerprint: Fingerprint,
    ) -> Result<Outcome, Error> {
        self.stopping.check()?;
        let archive = path.with_file_name("outgoing.zip");
        let revision =
            self.client
                .upload_save(key.title, owner, &archive, state.parent.as_ref())?;
        state.outgoing = None;
        if revision.committed {
            state.parent = Some(revision.id);
            state.local = Some(fingerprint);
            state.conflict = None;
        } else {
            let history = self.client.save_history(key.title, owner)?;
            state.conflict = Some(Version {
                server: history.current,
                local: Some(fingerprint),
            });
        }
        write(path, &state)?;
        remove_if_present(&archive)?;
        Ok(if revision.committed {
            Outcome::Synchronized
        } else {
            Outcome::Conflict
        })
    }

    fn with_save<T>(
        &self,
        key: SaveKey,
        work: impl FnOnce(&mut SaveManager, &mut Job<'_>) -> Result<T, Error>,
    ) -> Result<T, Error> {
        self.stopping.check()?;
        self.resources.holding_background_save(key.title, || {
            self.stopping.check()?;
            let mut manager = SaveManager::open(self.data)?;
            work(
                &mut manager,
                &mut Job::new(self.stopping.flag(), &mut |_| {}),
            )
        })?
    }
}

fn archive_kind(key: SaveKey) -> SaveArchiveKind {
    if key.user.is_some() {
        SaveArchiveKind::User
    } else {
        SaveArchiveKind::Device
    }
}

fn conflict(path: &Path, mut state: State, version: Version) -> Result<Outcome, Error> {
    state.conflict = Some(version);
    write(path, &state)?;
    Ok(Outcome::Conflict)
}

fn open(path: &Path) -> Result<State, Error> {
    match fs::File::open(path) {
        Ok(file) => Ok(serde_json::from_reader(file)?),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(State::default()),
        Err(error) => Err(error.into()),
    }
}

fn write(path: &Path, state: &State) -> Result<(), Error> {
    write_journal(path, &serde_json::to_vec(state)?)
}

fn write_journal(path: &Path, bytes: &[u8]) -> Result<(), Error> {
    jinnxd_catalog::write_file_atomically(path, bytes).map_err(|source| Error::Journal {
        path: path.to_owned(),
        source,
    })
}

#[cfg(test)]
mod tests;
