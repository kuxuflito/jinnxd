use jinnxd_local::{
    CatalogRevision, Client, ClientError, Discovery, DiscoveryError, DiscoveryEvent, Library,
    ObjectId, ParseObjectId, Release, SaveOwner, Update,
};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    ffi::OsString,
    fs, io,
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

mod cache;
pub(crate) mod diagnostics;
pub(crate) mod frontend;
mod learned;
mod local_matches;
mod pairing;
mod saves;
mod sync;

pub(crate) use cache::{release_cache_root, uses_release_cache};
pub(crate) use saves::recover_before_launch;

const USAGE: &str = "Usage: jinnxd remote pair ENDPOINT [--fingerprint SHA256] [options]\n\
    jinnxd remote discover\n\
    jinnxd remote library [options]\n\
    jinnxd remote fetch RELEASE [options]\n\
    jinnxd remote upload-game PACKAGE [options]\n\
    jinnxd remote play RELEASE [launch options]\n\
    jinnxd remote sync RELEASE [options]\n\
    jinnxd remote fetch-cache RELEASE cpu|cpu-profile|shader|shader-translation|shader-scan [options]\n\
    jinnxd remote shader-devices [options]\n\
    jinnxd remote cache-target cpu|cpu-profile|shader|shader-translation|shader-scan [--prewarm-shaders-on DEVICE] [options]\n\
    jinnxd remote sync-save TITLE [--keep-local | --use-server] [options]\n\
    jinnxd remote saves TITLE OWNER [options]\n\
    jinnxd remote publish-save TITLE OWNER BASE ARCHIVE [options]\n\
    jinnxd remote fetch-save TITLE OWNER REVISION ARCHIVE [options]\n\
    Pair reads a library token from standard input. Options include --data-directory PATH.";

#[derive(Clone, Default)]
pub(crate) struct Cancellation(Arc<AtomicBool>);

#[derive(Debug, thiserror::Error)]
#[error("Sync cancelled.")]
pub(crate) struct Cancelled;

impl Cancellation {
    pub(crate) fn cancel(&self) {
        self.0.store(true, Ordering::Release);
    }

    pub(crate) fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }

    pub(crate) fn check(&self) -> Result<(), Cancelled> {
        if self.is_cancelled() {
            Err(Cancelled)
        } else {
            Ok(())
        }
    }

    pub(crate) fn flag(&self) -> &AtomicBool {
        &self.0
    }
}

fn remove_if_present(path: &Path) -> io::Result<()> {
    match fs::remove_file(path) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        result => result,
    }
}

#[derive(Clone, Serialize, Deserialize)]
struct Pairing {
    endpoint: String,
    token: ObjectId,
    #[serde(default)]
    instance: Option<String>,
    #[serde(default)]
    addresses: Vec<SocketAddr>,
    #[serde(default)]
    local_user: Option<[u64; 2]>,
    #[serde(default)]
    fingerprint: Option<ObjectId>,
}

#[derive(Serialize, Deserialize)]
struct SavedCatalog {
    endpoint: String,
    #[serde(default)]
    fingerprint: Option<ObjectId>,
    revision: CatalogRevision,
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum PairingFileError {
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Persist(#[from] tempfile::PersistError),
}

impl PairingFileError {
    fn is_missing(&self) -> bool {
        matches!(self, Self::Io(error) if error.kind() == io::ErrorKind::NotFound)
    }
}

impl Pairing {
    fn open(directory: &Path) -> Result<Self, PairingFileError> {
        Self::read(&directory.join("pairing.json"))
    }

    fn read(path: &Path) -> Result<Self, PairingFileError> {
        Ok(serde_json::from_reader(fs::File::open(path)?)?)
    }

    fn save(&self, directory: &Path) -> Result<(), PairingFileError> {
        self.save_as(directory, "pairing.json")
    }

    fn save_as(&self, directory: &Path, name: &str) -> Result<(), PairingFileError> {
        fs::create_dir_all(directory)?;
        let mut file = tempfile::NamedTempFile::new_in(directory)?;
        serde_json::to_writer(&mut file, self)?;
        file.as_file().sync_all()?;
        file.persist(directory.join(name))?;
        Ok(())
    }

    fn client(&self) -> Result<Client, ClientError> {
        if let Some(fingerprint) = &self.fingerprint {
            Client::with_server_identity(
                &self.endpoint,
                &self.token,
                &self.addresses,
                fingerprint.clone(),
            )
        } else if self.addresses.is_empty() {
            Client::new(&self.endpoint, &self.token)
        } else {
            Client::with_addresses(&self.endpoint, &self.token, &self.addresses)
        }
    }

    fn identity(&self) -> ObjectId {
        ObjectId::digest(self.token.to_string().as_bytes())
    }
}

#[derive(Debug, thiserror::Error)]
enum CommandError {
    #[error("{}", USAGE)]
    Usage,
    #[error("{0}")]
    Launch(String),
    #[error("--prewarm-shaders-on requires cache-target shader")]
    ShaderDevice,
    #[error("The server retained save conflict {0}.")]
    PublishedConflict(ObjectId),
    #[error("Save revision {0} was not found.")]
    MissingRevision(ObjectId),
    #[error("The local and server saves differ. Choose which save to keep active.")]
    SaveConflict,
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Client(#[from] ClientError),
    #[error(transparent)]
    ObjectId(#[from] ParseObjectId),
    #[error(transparent)]
    Title(#[from] std::num::ParseIntError),
    #[error(transparent)]
    Discovery(#[from] DiscoveryError),
    #[error("Couldn't read or save the server pairing. {0}")]
    Pairing(#[from] PairingFileError),
    #[error(transparent)]
    Catalog(#[from] CatalogError),
    #[error(transparent)]
    Release(#[from] ReleaseError),
    #[error(transparent)]
    Cache(#[from] cache::Error),
    #[error(transparent)]
    Sync(#[from] sync::Error),
    #[error(transparent)]
    Saves(#[from] saves::Error),
    #[error(transparent)]
    Diagnostics(#[from] diagnostics::Error),
}

pub(crate) fn run(args: &[OsString]) -> Result<(), impl std::error::Error> {
    let operation = args.first().and_then(|arg| arg.to_str());
    match operation {
        None | Some("-h" | "--help") => println!("{USAGE}"),
        Some("discover") if args.len() == 1 => discover()?,
        Some("pair") => pair(args)?,
        Some("library") => {
            let directory = directory(&launch_options(&args[1..])?);
            let library = refresh_library(&directory)?;
            for release in library.releases {
                println!("{}  {}  {}", release.id, release.name, release.version);
            }
        }
        Some("fetch") => {
            let id = release_id(args)?;
            let directory = directory(&launch_options(&args[2..])?);
            let release = download_release(&directory, &id)?;
            println!("{}", release.name);
        }
        Some("upload-game") => {
            let package = PathBuf::from(args.get(1).ok_or(CommandError::Usage)?);
            let client = connected(&args[2..])?;
            println!("{}", client.upload_game(&package)?);
        }
        Some("play") => {
            let id = release_id(args)?;
            let command = launch_options(&args[2..])?;
            play(command, &id)?;
        }
        Some("shader-devices") => {
            let command = launch_options(&args[1..])?;
            let devices = cache::shader_devices(&command)?;
            println!("{}", serde_json::to_string(&devices)?);
        }
        Some("cache-target") => print_cache_target(args)?,
        Some("fetch-cache") => {
            let id = release_id(args)?;
            let kind = argument(args, 2)?;
            let command = launch_options(&args[3..])?;
            cache::fetch(&command, &id, kind)?;
        }
        Some("sync") => {
            let id = release_id(args)?;
            let command = launch_options(&args[2..])?;
            sync::foreground(&directory(&command), &command.config, &id)?;
        }
        Some(operation @ ("sync-save" | "saves" | "publish-save" | "fetch-save")) => {
            save_command(operation, args)?
        }
        Some(_) => return Err(CommandError::Usage),
    }
    Ok(())
}

fn pair(args: &[OsString]) -> Result<(), CommandError> {
    let endpoint = argument(args, 1)?;
    let fingerprint = if args.get(2).is_some_and(|arg| arg == "--fingerprint") {
        Some(argument(args, 3)?.parse()?)
    } else {
        None
    };
    let options = &args[2 + 2 * usize::from(fingerprint.is_some())..];
    let mut token = String::new();
    io::stdin().read_line(&mut token)?;
    let mut pairing = Pairing {
        endpoint: endpoint.to_owned(),
        token: token.trim().parse()?,
        instance: None,
        addresses: Vec::new(),
        local_user: None,
        fingerprint,
    };
    let command = launch_options(options)?;
    let client = pairing.client()?;
    client.refresh_library(None)?;
    if client.save_access()?.profile.is_some() {
        let options = command
            .config
            .runtime_options()
            .map_err(CommandError::Launch)?;
        let accounts = jinnxd_services::application::AccountStore::open(
            &options.data_directory,
            options.profile_name.as_deref(),
        )?;
        pairing.local_user = accounts.last_opened_user().map(|user| user.0);
    }
    pairing.save(&directory(&command))?;
    Ok(())
}

fn print_cache_target(args: &[OsString]) -> Result<(), CommandError> {
    let kind = argument(args, 1)?;
    let command = launch_options(&args[2..])?;
    if command.shader_device.is_some() && kind != "shader" {
        return Err(CommandError::ShaderDevice);
    }
    let value = if kind == "shader" {
        let [translations, binaries] = cache::shader_targets_on(
            &command.config,
            command.shader_device.as_deref(),
            command.shader_validation(),
        )?;
        serde_json::to_string(&[cache::shader_scan(), translations, binaries])?
    } else {
        serde_json::to_string(&cache::target(&command.config, kind)?)?
    };
    println!("{value}");
    Ok(())
}

fn save_command(operation: &str, args: &[OsString]) -> Result<(), CommandError> {
    match operation {
        "sync-save" => sync_save(args)?,
        "saves" => {
            let (title, owner) = save_address(args)?;
            let client = connected(&args[3..])?;
            let history = client.save_history(title, &owner)?;
            for revision in history.revisions {
                let status = if history.current.as_ref() == Some(&revision.id) {
                    "Current"
                } else if revision.committed {
                    "Earlier revision"
                } else {
                    "Conflict"
                };
                println!("{}  {status}", revision.id);
            }
        }
        "publish-save" => {
            let (title, owner) = save_address(args)?;
            let parent = match argument(args, 3)? {
                "none" => None,
                id => Some(id.parse::<ObjectId>()?),
            };
            let path = PathBuf::from(args.get(4).ok_or(CommandError::Usage)?);
            let client = connected(&args[5..])?;
            let revision = client.upload_save(title, &owner, &path, parent.as_ref())?;
            if !revision.committed {
                return Err(CommandError::PublishedConflict(revision.id));
            }
            println!("{}", revision.id);
        }
        "fetch-save" => {
            let (title, owner) = save_address(args)?;
            let id = argument(args, 3)?.parse::<ObjectId>()?;
            let path = PathBuf::from(args.get(4).ok_or(CommandError::Usage)?);
            let client = connected(&args[5..])?;
            let history = client.save_history(title, &owner)?;
            let revision = history
                .revisions
                .iter()
                .find(|item| item.id == id)
                .ok_or(CommandError::MissingRevision(id))?;
            client.fetch_save(title, &owner, revision, &path)?;
        }
        _ => return Err(CommandError::Usage),
    }
    Ok(())
}

fn sync_save(args: &[OsString]) -> Result<(), CommandError> {
    use jinnxd_host::frontend::services::SaveResolution;

    let title = u64::from_str_radix(argument(args, 1)?, 16)?;
    let resolution = match args.get(2).and_then(|arg| arg.to_str()) {
        Some("--keep-local") => Some(SaveResolution::KeepLocal),
        Some("--use-server") => Some(SaveResolution::UseServer),
        _ => None,
    };
    let command = launch_options(&args[2 + usize::from(resolution.is_some())..])?;
    let directory = directory(&command);
    let runtime = command
        .config
        .runtime_options()
        .map_err(CommandError::Launch)?;
    let resolution = resolution
        .map(|choice| saves::resolution(&directory, title, choice))
        .transpose()?;
    let pairing = Pairing::open(&directory)?;
    let client = pairing.client()?;
    match saves::run(
        &directory,
        &runtime.data_directory,
        title,
        &crate::frontend_services::Resources::default(),
        &Cancellation::default(),
        resolution,
        (&pairing, &client),
    )? {
        saves::Outcome::Synchronized => Ok(()),
        saves::Outcome::Conflict => Err(CommandError::SaveConflict),
    }
}

fn download_release(directory: &Path, id: &ObjectId) -> Result<Release, ReleaseError> {
    let client = Pairing::open(directory)?.client()?;
    let release = client.release(id)?;
    for package in release.content.packages() {
        client.fetch(package, &directory.join("objects"))?;
    }
    let bytes = serde_json::to_vec(&release)?;
    jinnxd_catalog::write_file_atomically(&manifest_path(directory, id), &bytes)?;
    Ok(release)
}

#[derive(Debug, thiserror::Error)]
enum CatalogError {
    #[error("No server catalog is available.")]
    Missing,
    #[error(transparent)]
    Pairing(#[from] PairingFileError),
    #[error(transparent)]
    Client(#[from] ClientError),
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
}

impl CatalogError {
    fn is_revoked(&self) -> bool {
        matches!(self, Self::Client(ClientError::Status(401 | 403)))
    }
}

fn refresh_library(directory: &Path) -> Result<Library, CatalogError> {
    let pairing = Pairing::open(directory)?;
    let path = directory.join("catalog.json");
    let retained = match retained_catalog(directory, &pairing) {
        Ok(retained) => retained,
        Err(error) => {
            log::warn!(target: "Library", "Couldn't read the server catalog: {error}");
            None
        }
    };
    let etag = retained.as_ref().and_then(|cached| cached.etag.as_deref());
    match pairing.client()?.refresh_library(etag) {
        Ok(Some(revision)) => {
            let catalog = SavedCatalog {
                endpoint: pairing.endpoint,
                fingerprint: pairing.fingerprint,
                revision,
            };
            let bytes = serde_json::to_vec(&catalog)?;
            jinnxd_catalog::write_file_atomically(&path, &bytes)?;
            Ok(catalog.revision.library)
        }
        Ok(None) => retained
            .map(|revision| revision.library)
            .ok_or(CatalogError::Missing),
        Err(error @ ClientError::Status(401 | 403)) => Err(error.into()),
        Err(error) => {
            let Some(revision) = retained else {
                return Err(error.into());
            };
            log::warn!(target: "Library", "Couldn't refresh the server catalog: {error}");
            Ok(revision.library)
        }
    }
}

fn retained_catalog(
    directory: &Path,
    pairing: &Pairing,
) -> Result<Option<CatalogRevision>, CatalogError> {
    match fs::File::open(directory.join("catalog.json")) {
        Ok(file) => {
            let catalog: SavedCatalog = serde_json::from_reader(io::BufReader::new(file))?;
            let same_server = if let Some(fingerprint) = catalog.fingerprint {
                pairing.fingerprint.as_ref() == Some(&fingerprint)
            } else {
                catalog.endpoint == pairing.endpoint
            };
            Ok(same_server.then_some(catalog.revision))
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error.into()),
    }
}

fn save_address(args: &[OsString]) -> Result<(u64, SaveOwner), CommandError> {
    let title = u64::from_str_radix(argument(args, 1)?, 16)?;
    let owner = argument(args, 2)?.parse::<SaveOwner>()?;
    Ok((title, owner))
}

fn connected(options: &[OsString]) -> Result<Client, CommandError> {
    Ok(Pairing::open(&directory(&launch_options(options)?))?.client()?)
}

fn discover() -> Result<(), DiscoveryError> {
    let discovery = Discovery::start()?;
    let end = Instant::now() + Duration::from_secs(2);
    let mut servers = BTreeMap::new();
    while Instant::now() < end {
        match discovery.receive(end.saturating_duration_since(Instant::now())) {
            Some(DiscoveryEvent::Available(server)) => {
                servers.insert(server.instance.clone(), server);
            }
            Some(DiscoveryEvent::Removed(instance)) => {
                servers.remove(&instance);
            }
            None => break,
        }
    }
    for server in servers.values() {
        println!("{}  {}", server.name, server.endpoint);
    }
    Ok(())
}

fn argument(args: &[OsString], position: usize) -> Result<&str, CommandError> {
    args.get(position)
        .and_then(|arg| arg.to_str())
        .ok_or(CommandError::Usage)
}

fn release_id(args: &[OsString]) -> Result<ObjectId, CommandError> {
    Ok(argument(args, 1)?.parse()?)
}

fn launch_options(args: &[OsString]) -> Result<crate::cli::LaunchCommand, CommandError> {
    crate::cli::launch(args).map_err(CommandError::Launch)
}

fn directory(command: &crate::cli::LaunchCommand) -> PathBuf {
    command
        .config
        .paths
        .data_directory
        .clone()
        .unwrap_or_else(jinnxd_runtime::default_data_directory)
        .join("remote")
}

fn manifest_path(directory: &Path, id: &ObjectId) -> PathBuf {
    directory.join("installed").join(format!("{id}.json"))
}

fn play(mut command: crate::cli::LaunchCommand, id: &ObjectId) -> Result<(), CommandError> {
    let directory = directory(&command);
    let installed = installed_release(&directory, id)?;
    configure_release(&mut command.config, &directory, installed)?;
    let playing = command.mode == jinnxd_runtime::LaunchMode::Run;
    if playing {
        sync::Queue::open(&directory).enqueue(id.clone())?;
    }
    let result = crate::runtime_launch::run(command, None).map_err(CommandError::Launch);
    let log_result = if playing {
        let upload = || -> Result<(), CommandError> {
            let pairing = Pairing::open(&directory)?;
            diagnostics::upload(&directory, &pairing, id, &pairing.client()?)?;
            Ok(())
        };
        upload().or_else(|error| {
            let mut logs = jinnxd_diagnostics::logging::Logger::stderr()?;
            let bridge = logs.install_host_bridge()?;
            log::warn!(target: "Library", "Cache diagnostics are pending. {error}");
            drop(bridge);
            Ok(logs.shutdown()?)
        })
    } else {
        Ok(())
    };
    result.and(log_result)
}

#[derive(Debug, thiserror::Error)]
enum ReleaseError {
    #[error("Couldn't open installed release {id}. {source}")]
    Open { id: ObjectId, source: io::Error },
    #[error("Couldn't read installed release {id}. {source}")]
    Manifest {
        id: ObjectId,
        source: serde_json::Error,
    },
    #[error("Installed release {0} has an inconsistent manifest.")]
    ManifestIdentity(ObjectId),
    #[error("Package {} needs to be downloaded again.", .0.display())]
    MissingPackage(PathBuf),
    #[error("Couldn't check package {}. {source}", path.display())]
    Package { path: PathBuf, source: io::Error },
    #[error(transparent)]
    Pairing(#[from] PairingFileError),
    #[error(transparent)]
    Client(#[from] ClientError),
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
}

fn configure_release(
    config: &mut crate::config::Config,
    directory: &Path,
    installed: Release,
) -> Result<(), ReleaseError> {
    let objects = directory.join("objects");
    for package in installed.content.packages() {
        let file = objects.join(package.filename());
        match fs::metadata(&file) {
            Ok(metadata) if metadata.is_file() && metadata.len() == package.object.length => {}
            Ok(_) => return Err(ReleaseError::MissingPackage(file)),
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                return Err(ReleaseError::MissingPackage(file));
            }
            Err(source) => return Err(ReleaseError::Package { path: file, source }),
        }
    }
    let base = objects.join(installed.content.base.filename());
    let launch = &mut config.launch;
    launch.application_id = installed.application_id;
    launch.program_index = installed.program_index;
    launch.server_release = Some(installed.id);
    launch.path = Some(base.clone());
    launch.use_saved_update = !matches!(installed.content.update, Update::BaseOnly);
    launch.update = installed
        .content
        .update
        .package(&installed.content.base)
        .map(|package| objects.join(package.filename()));
    launch.update_version = installed.content.update.version();
    launch.dlc = Some(
        installed
            .content
            .add_ons
            .iter()
            .flat_map(|add_ons| {
                let container = objects.join(add_ons.package.filename());
                add_ons
                    .contents
                    .iter()
                    .map(move |entry| crate::config::Dlc {
                        container: container.clone(),
                        path: entry.path.clone(),
                        title_id: entry.title_id,
                        enabled: true,
                    })
            })
            .collect(),
    );
    Ok(())
}

fn installed_release(directory: &Path, id: &ObjectId) -> Result<Release, ReleaseError> {
    let file =
        fs::File::open(manifest_path(directory, id)).map_err(|source| ReleaseError::Open {
            id: id.clone(),
            source,
        })?;
    let installed: Release =
        serde_json::from_reader(file).map_err(|source| ReleaseError::Manifest {
            id: id.clone(),
            source,
        })?;
    let content_id = Release::content_id(
        installed.application_id,
        installed.program_index,
        &installed.content,
    )?;
    if &content_id != id || &installed.id != id {
        return Err(ReleaseError::ManifestIdentity(id.clone()));
    }
    Ok(installed)
}
