use super::{
    LaunchLease, LaunchSnapshot, Pending,
    collation::Collation,
    lease::{LaunchPurpose, Resources, Target, base_title},
    library::{self, FactReader},
    precompile::{self, Precompile},
    saves::{self, Saves},
    store::{ConfigStore, Result},
    users::{PlayingLook, Users},
    worker::{Output, ServiceOptions},
};
use crate::remote::frontend::{Change as RemoteChange, RemoteLibrary};
use jinnxd_catalog::{
    ApplicationStore, ContentLoader, KeyDiscovery, LaunchOptions, SelectionStore,
};
use jinnxd_content::keys::KeySet;
use jinnxd_host::{
    frontend::services::*,
    ui::{Entry, LibraryProblem, LibraryQuery},
};
use jinnxd_services::application::AccountStore;
use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};
mod folders;
mod game_content;
mod picks;
mod settings;
mod setup;
mod users;
use picks::Purpose;
static IDS: AtomicU64 = AtomicU64::new(1);
const INDEX_CHECK_INTERVAL: Duration = Duration::from_secs(60);
pub(crate) fn id() -> u64 {
    IDS.fetch_add(1, Ordering::Relaxed)
}
pub(super) struct Backend {
    amiibo: Option<super::amiibo::Service>,
    pub store: ConfigStore,
    resources: Arc<Resources>,
    users: Users,
    applications: ApplicationStore,
    loader: ContentLoader,
    options: LaunchOptions,
    /// The settings document's game folders, kept in step with each change
    /// saved here.
    folders: Vec<PathBuf>,
    /// Folders scanned this session only: the command line's, and folders an
    /// earlier version kept that could not be moved to the settings yet.
    session_folders: Vec<PathBuf>,
    query: LibraryQuery,
    /// A game was launched since the catalog was published.
    played: bool,
    collation: Collation,
    /// How the playing user looked when last sent; `None` before the first send.
    sent_user: Option<PlayingLook>,
    /// A playing user event a full queue held back, with the look it carries.
    unsent_user: Option<(PlayingLook, Event)>,
    /// The look of the users view last sent; `None` before the first.
    sent_users: Option<super::users::ViewLook>,
    entries: Vec<Entry>,
    remote: RemoteLibrary,
    local_artwork: library::ArtworkJobs,
    scan: Option<Scan>,
    index_check: Option<Pending<bool>>,
    index_sources: Option<Arc<library::Sources>>,
    next_index_check: Instant,
    initial_refresh_due: bool,
    /// The last scan's problems.
    problems: Vec<LibraryProblem>,
    /// The open page; `None` before the first and after setup closes its
    /// user page.
    game_tools: super::game_tools::GameTools,
    game_content: Option<game_content::GamePage>,
    /// The mod repository's last index read, which Mods menus share.
    repository_reads: super::game_mods::RepositoryReads,
    /// The Settings screen's draft, while it is open.
    settings: Option<super::settings::Session>,
    controllers: Option<Services>,
    pending_external: Option<Event>,
    pending_controller: Option<Command>,
    catalog_generation: u64,
    /// What the open storage browser picks for.
    picking: Option<Purpose>,
    /// The folder of the last save export or import in this session, where
    /// the storage browser starts for the next one.
    save_folder: Option<PathBuf>,
    /// The folder of the last file added to Updates and DLC in this session,
    /// where the next Add file starts.
    file_folder: Option<PathBuf>,
    /// The folder of the last picture picked in this session, where the
    /// next picture pick starts.
    image_folder: Option<PathBuf>,
    saves: Saves,
    precompile: Precompile,
    /// A library scan has succeeded. Until then the precompile queue is
    /// held, because it would find none of its games: a failed or cancelled
    /// scan keeps it held, and a later refresh that succeeds releases it.
    scanned: bool,
    setup: setup::Setup,
}

struct Scan {
    job: u64,
    folders: Vec<PathBuf>,
    cancel: Arc<AtomicBool>,
    result: Option<Pending<Result<library::Scanned>>>,
}

impl Backend {
    pub fn new(
        store: ConfigStore,
        accounts: Arc<AccountStore>,
        resources: Arc<Resources>,
        options: ServiceOptions,
    ) -> Result<Self> {
        let mut keys = KeySet::default();
        let loaded = if let Some(path) = options.config.paths.keys_file.as_deref() {
            jinnxd_catalog::load_keys_file(path, &store.data.join("system"), &mut keys)
        } else {
            KeyDiscovery::new(None, store.data.join("system")).reload(&mut keys)
        };
        if let Err(error) = loaded {
            log::error!(target: "Application", "Couldn't load the keys: {error}");
        }
        let mut session_folders = options.directories;
        let mut folders = options.config.game_dirs.clone();
        match folders::earlier_folders(&store.data) {
            Ok(None) => {}
            Ok(Some(earlier)) => match earlier.move_to_settings(&store) {
                Ok(saved) => folders = saved,
                Err((error, kept)) => {
                    log::error!(target: "Configuration", "Couldn't move the game folders to the settings: {error}");
                    session_folders.extend(kept);
                }
            },
            Err(error) => {
                log::error!(target: "Configuration", "Couldn't read the earlier game folders: {error}")
            }
        }
        let users = Users::new(accounts, &store.data)?;
        let saves = Saves::new(store.data.clone());
        let precompile = Precompile::new(&store);
        let applications = ApplicationStore::new(store.data.join("games"));
        let loader = ContentLoader::new(keys, SelectionStore::new(store.data.join("games")));
        let runtime = options.config.runtime_options()?;
        let catalog_options = LaunchOptions {
            language: [
                2, 0, 3, 4, 7, 6, 14, 12, 8, 10, 11, 13, 1, 9, 5, 14, 13, 15, 16, 17,
            ][runtime.system.language_index as usize],
            integrity: runtime.system.integrity,
            ..Default::default()
        };
        let game_tools =
            super::game_tools::GameTools::new(store.data.join("games"), resources.clone());
        let remote = RemoteLibrary::new(&store.data);
        Ok(Self {
            amiibo: None,
            store,
            resources,
            users,
            applications,
            loader,
            options: catalog_options,
            folders,
            session_folders,
            query: LibraryQuery::default(),
            played: false,
            collation: Collation::for_user(),
            sent_user: None,
            unsent_user: None,
            sent_users: None,
            entries: Vec::new(),
            remote,
            local_artwork: library::ArtworkJobs::default(),
            scan: None,
            index_check: None,
            index_sources: None,
            next_index_check: Instant::now(),
            initial_refresh_due: false,
            problems: Vec::new(),
            game_tools,
            game_content: None,
            repository_reads: Default::default(),
            settings: None,
            controllers: options.controllers,
            pending_external: None,
            pending_controller: None,
            catalog_generation: 0,
            picking: None,
            save_folder: None,
            file_folder: None,
            image_folder: None,
            saves,
            precompile,
            scanned: false,
            setup: setup::Setup::default(),
        })
    }
    pub fn set_controllers(&mut self, port: Services) {
        self.controllers = Some(port);
    }
    pub fn initial_refresh(&mut self, output: &Output) -> Result<()> {
        self.remote.refresh();
        match library::Index::read(
            &self.store.data,
            &self.folders,
            &self.session_folders,
            self.options.language,
        ) {
            Ok(Some(index)) => {
                self.entries = index.entries;
                self.remote.local_entries(&self.entries);
                self.problems = index.problems;
                self.scanned = true;
                self.index_sources = Some(Arc::new(index.sources));
                self.check_index();
                self.publish_entries(output);
                Ok(())
            }
            Ok(None) => self.cold_refresh(output),
            Err(error) => {
                log::warn!(target: "Application", "Couldn't read the Library index: {error}");
                self.cold_refresh(output)
            }
        }
    }

    fn cold_refresh(&mut self, output: &Output) -> Result<()> {
        if self.remote.entries().next().is_some() {
            self.publish_entries(output);
        }
        self.refresh(output)
    }

    pub(super) fn queue_cache_diagnostics(&mut self, release: jinnxd_local::ObjectId) {
        self.remote.queue_cache_diagnostics(release);
    }

    pub(super) fn poll_remote(&mut self, output: &Output) {
        if let Some((generation, entries)) = self.local_artwork.poll()
            && generation == self.catalog_generation
        {
            output.emit(Event::Artwork {
                generation,
                entries,
            });
        }
        let idle = self.resources.ensure_idle(None).is_ok();
        let Some(change) = self.remote.poll(&self.store, &self.resources, idle) else {
            return;
        };
        match change {
            RemoteChange::Artwork {
                generation,
                entries,
            } => {
                if generation == self.catalog_generation {
                    output.emit(Event::Artwork {
                        generation,
                        entries,
                    });
                }
                return;
            }
            RemoteChange::DownloadFailed(error) => {
                output.emit(Event::Error {
                    message: error.to_string(),
                });
                return;
            }
            RemoteChange::Downloaded(title) => {
                log::info!(target: "Library", "Downloaded {title}.");
                self.precompile
                    .cache_roots(self.remote.cache_roots(&self.store.data));
                self.publish_release_status(output);
                return;
            }
            RemoteChange::Servers => {
                output.emit(Event::LocalServers(self.remote.servers()));
                return;
            }
            RemoteChange::SyncChanged => {
                self.precompile.invalidate();
                self.publish_release_status(output);
                return;
            }
            RemoteChange::Catalog => self.precompile.invalidate(),
        }
        self.publish_entries(output);
    }

    fn publish_release_status(&self, output: &Output) {
        output.emit(Event::ReleaseStatus {
            server_only: self.remote.server_only(),
            sync: self.remote.library_sync(),
        });
    }

    pub(super) fn poll_initial_refresh(&mut self, output: &Output) -> Result<()> {
        self.poll_scan(output);
        if self.index_check.is_some() {
            let changed = Pending::poll(&mut self.index_check);
            if self.index_check.is_none() {
                self.initial_refresh_due = changed.unwrap_or(true);
            }
        }
        if self.scan.is_none()
            && self.index_check.is_none()
            && !self.initial_refresh_due
            && self.next_index_check <= Instant::now()
        {
            self.check_index();
        }
        if self.initial_refresh_due
            && !self.precompile.busy()
            && self.resources.ensure_idle(None).is_ok()
        {
            self.refresh_reusing(output, self.index_sources.clone())?;
        }
        Ok(())
    }

    fn check_index(&mut self) {
        self.next_index_check = Instant::now() + INDEX_CHECK_INTERVAL;
        let Some(sources) = self.index_sources.clone() else {
            return;
        };
        match Pending::spawn("Library.Index", move || sources.changed()) {
            Ok(pending) => self.index_check = Some(pending),
            Err(error) => {
                log::warn!(target: "Application", "Couldn't check the Library index: {error}");
                self.initial_refresh_due = true;
            }
        }
    }
    /// Tells the frontend when the playing user changed. Only a change
    /// copies the picture into an event.
    pub(super) fn publish_playing_user(&mut self, output: &Output) {
        let look = self.users.playing_look();
        if self.sent_user == Some(look) {
            self.unsent_user = None;
            return;
        }
        if self
            .unsent_user
            .as_ref()
            .is_none_or(|(held, _)| *held != look)
        {
            self.unsent_user = Some((look, Event::PlayingUser(self.users.playing())));
        }
        self.send_playing_user(output);
    }
    /// Sends a playing user change that backpressure held back.
    pub(super) fn send_playing_user(&mut self, output: &Output) {
        let Some((look, event)) = self.unsent_user.take() else {
            return;
        };
        match output.try_emit(event) {
            Ok(()) => self.sent_user = Some(look),
            Err(event) => self.unsent_user = Some((look, event)),
        }
    }
    pub fn poll_external(&mut self, output: &Output) {
        let Some(port) = self.controllers.clone() else {
            return;
        };
        for _ in 0..32 {
            let event = match self.pending_external.take().or_else(|| port.poll()) {
                Some(event) => event,
                None => break,
            };
            if let Err(event) = output.try_emit(event) {
                self.pending_external = Some(event);
                break;
            }
        }
    }
    // The worker does not dequeue another command while this bounded slot is
    // occupied. Owner acknowledgements must reach the controller even when its
    // ordinary command queue is full.
    fn forward_controller_critical(&mut self, command: Command) -> Result<()> {
        if self.pending_controller.is_some() {
            return Err("A controller completion is still waiting for delivery.".into());
        }
        let port = self
            .controllers
            .as_ref()
            .ok_or("Controller settings are unavailable.")?;
        match port.try_send(command.clone()) {
            Ok(()) => Ok(()),
            Err(SendError::Full) => {
                self.pending_controller = Some(command);
                Ok(())
            }
            Err(error) => Err(format!("Controller completion: {error:?}")),
        }
    }
    pub fn retry_controller(&mut self, output: &Output) -> bool {
        if let Some(command) = self.pending_controller.take()
            && let Err(message) = self.forward_controller_critical(command)
        {
            output.emit(Event::Error { message });
        }
        self.pending_controller.is_some()
    }
    /// Publishes the catalog again after a game ended, with its new time played.
    pub(super) fn publish_played(&mut self, output: &Output) {
        if !self.played || self.resources.ensure_idle(None).is_err() {
            return;
        }
        self.played = false;
        self.publish_entries(output);
    }
    /// The game released its resources: the user chosen while it ran takes
    /// effect and the library shows it.
    pub(super) fn apply_released_user(&mut self, output: &Output) {
        if self.users.pending.is_none() || self.resources.ensure_idle(None).is_err() {
            return;
        }
        if let Err(message) = self.users.apply_pending(&self.resources) {
            output.emit(Event::Error { message });
        }
        self.publish_playing_user(output);
    }
    pub(super) fn launch(
        &mut self,
        entry: Entry,
        lease: LaunchLease,
        application_id: Option<u64>,
    ) -> Result<LaunchSnapshot> {
        let path = entry.path.clone();
        let title = entry.application_id;
        let mut snapshot = launch_snapshot(&mut self.users, &self.store, entry, lease)?;
        self.played = true;
        self.remote
            .configure_launch(&mut snapshot.config, &path)
            .map_err(|error| error.to_string())?;
        if let Some(application_id) = application_id {
            snapshot.config.launch.application_id = application_id;
        }
        if snapshot.lease.is_guest()
            && let Err(error) = self.remote.queue_played(&path, title)
        {
            log::warn!(target: "Library", "Couldn't queue save sync for {title:016x}: {error}");
        }
        Ok(snapshot)
    }
    /// Whether a launch is answered now, once the running precompile job
    /// has ended, or refused.
    pub(super) fn launch_now(&mut self, shaders: Option<u64>) -> precompile::Launch {
        self.precompile.launch(shaders)
    }
    /// The services close: the running job goes back to the front of the
    /// queue, as a pause puts it.
    pub(super) fn close_precompile(&mut self) {
        self.precompile.close();
    }
    /// A precompile job runs or is stopping.
    pub(super) fn precompiling(&self) -> bool {
        self.precompile.busy()
    }
    /// Advances the precompile queue and publishes its state, once the
    /// library has been scanned.
    pub(super) fn poll_precompile(&mut self, output: &Output) {
        if !self.scanned {
            return;
        }
        let (users, store, resources) = (&mut self.users, &self.store, &self.resources);
        self.precompile.poll(
            &self.entries,
            resources,
            self.loader.keys(),
            &mut |entry| {
                let lease = resources.acquire(
                    Target::new(entry.application_id, &entry.path)?,
                    LaunchPurpose::Precompile,
                )?;
                launch_snapshot(users, store, entry, lease)
            },
            output,
        );
    }
    pub(super) fn poll_game_tools(&mut self, output: &Output) {
        let changed = self
            .game_tools
            .poll(&mut self.precompile, &self.entries, output);
        if changed.is_empty() {
            return;
        }
        for entry in &mut self.entries {
            if changed.contains(&entry.path) {
                match std::fs::metadata(&entry.path) {
                    Ok(metadata) => entry.file_size = metadata.len(),
                    Err(error) => {
                        log::warn!(target: "Application", "Couldn't refresh {}: {error}", entry.path.display())
                    }
                }
            }
        }
        self.publish_entries(output);
    }
    /// The application at `path` selected by the launch settings, without
    /// requiring the metadata a library scan displays.
    fn start_entry(&mut self, path: &std::path::Path) -> Result<(Entry, u64)> {
        let config = self.store.effective()?;
        let options = LaunchOptions {
            application_id: config.launch.application_id,
            program_index: config.launch.program_index,
            ..self.options
        };
        self.loader
            .set_selection_overrides(config.selection_overrides());
        let found = self.loader.inspect_launch(path, options);
        self.loader.set_selection_overrides(Default::default());
        let info = found.map_err(|error| format!("{}: {error}", path.display()))?;
        Ok((
            Entry {
                path: info.path,
                application_id: info.application_id,
                name: info.name,
                publisher: info.publisher,
                display_version: info.display_version,
                file_size: info.file_size,
                own_update: info.own_update,
                target: info.target,
                facts: Default::default(),
            },
            config.launch.application_id,
        ))
    }
    /// Answers the game jinnxd starts with [`Event::Start`]; the error says
    /// why the file holds no game.
    pub(super) fn start(&mut self, path: &std::path::Path, output: &Output) -> Result<()> {
        let (entry, application_id) = self.start_entry(path)?;
        output.deliver(Event::Start {
            entry,
            application_id,
        });
        Ok(())
    }
    pub fn command(&mut self, command: Command, output: &Output) -> Result<()> {
        if let Command::GameTools {
            visit,
            request,
            operation,
        } = command
        {
            if let Err(error) =
                self.game_tools
                    .command(visit, request, operation, &self.entries, output)
            {
                output.deliver(Event::GameTools(GameToolsEvent {
                    visit,
                    request: Some(request),
                    result: Err(error),
                }));
            }
            return Ok(());
        }
        if let Command::GameContent { request, operation } = command {
            return self.game_content_command(request, operation, output);
        }
        if let Command::Amiibo { visit, operation } = command {
            if matches!(operation, AmiiboCommand::Close)
                && matches!(self.picking, Some(Purpose::Amiibo(own)) if own == visit)
            {
                self.picking = None;
                output.deliver(Event::Storage(StorageEvent::Close));
            }
            if self.amiibo.is_none() {
                self.amiibo = Some(super::amiibo::Service::new(
                    self.store.clone(),
                    output.clone(),
                )?);
            }
            return if matches!(operation, AmiiboCommand::File) {
                self.browse(Purpose::Amiibo(visit), output).map(drop)
            } else {
                self.amiibo
                    .as_ref()
                    .expect("Amiibo worker")
                    .command(visit, operation)
            };
        }
        if let Command::Open(screen) = command {
            self.game_content = None;
            let Screen::Settings { title } = screen;
            return self.open_settings(title, output);
        }
        if let Command::LoadArtwork {
            generation,
            entries,
        } = command
        {
            return self.artwork(generation, entries);
        }
        if let Command::ChooseFile(choice) = command {
            return self.browse(Purpose::Choice(choice), output).map(drop);
        }
        if let Command::Storage(command) = command {
            return match command {
                StorageCommand::List(request) => {
                    let page = super::storage::list(&request);
                    output.deliver(Event::Storage(StorageEvent::Page(page)));
                    Ok(())
                }
                StorageCommand::Chosen(path) => self.chosen(path, output),
            };
        }
        if let Command::Folders { request, operation } = command {
            return self.folders_command(request, operation, output);
        }
        if let Command::Settings { request, operation } = command {
            return self.settings_command(request, operation, output);
        }
        if let Command::UseEmulatedGpu { entry } = command {
            return self.use_emulated_gpu(entry, output);
        }
        if let Command::SaveStatusBar(choice) = command {
            return self.save_status_bar(choice, output);
        }
        if let Command::Saves(command) = command {
            let context = saves::Context {
                resources: &self.resources,
                accounts: &self.users.accounts,
                entries: &self.entries,
                loader: &mut self.loader,
                options: self.options,
            };
            // The failure answers the Saves screen's request, so no other
            // error is taken for it.
            return match self.saves.command(command, context, output) {
                Err(message) => output
                    .try_emit(Event::Saves(SavesEvent::Failed(message)))
                    .map_err(|_| "Busy. Try again.".into()),
                ok => ok,
            };
        }
        if let Command::Precompile(command) = command {
            self.precompile
                .command(command, &self.entries, &self.resources);
            return Ok(());
        }
        if let Command::SetFavorite { title, favorite } = command {
            let result = library::set_favorite(&self.applications, title, favorite)
                .map_err(|error| {
                    log::error!(target: "Application", "Couldn't save the favorite of {title:016x}: {error}");
                    "Couldn't save favorite.".to_owned()
                })
                .map(|()| {
                    self.publish_entries(output);
                    favorite
                });
            return output
                .try_emit(Event::FavoriteSet { title, result })
                .map_err(|_| "Busy. Try again.".into());
        }
        if let Command::ControllerOrder { request, .. } = command {
            let sent = self
                .controllers
                .as_ref()
                .ok_or("Controller settings are unavailable.".to_owned())
                .and_then(|port| {
                    port.try_send(command)
                        .map_err(|e| format!("Controller settings: {e:?}"))
                });
            if let Err(error) = sent {
                output.emit(Event::ControllerOrderApplied {
                    request,
                    result: Err(error),
                });
            }
            return Ok(());
        }
        if let Command::Controllers { request, .. } = command {
            let sent = self
                .controllers
                .as_ref()
                .ok_or("Controller settings are unavailable.".to_owned())
                .and_then(|port| {
                    port.try_send(command)
                        .map_err(|e| format!("Controller settings: {e:?}"))
                });
            if let Err(error) = sent {
                output.emit(Event::Controllers(ControllersEvent::Done {
                    request,
                    result: Err(error),
                }));
            }
            return Ok(());
        }
        if let Command::SaveControllers(_) = command {
            if let Err(error) = self
                .controllers
                .as_ref()
                .ok_or("Controller settings are unavailable.".to_owned())
                .and_then(|port| {
                    port.try_send(command)
                        .map_err(|e| format!("Controller settings: {e:?}"))
                })
            {
                log::error!(target: "Configuration", "Couldn't save the controller settings: {error}");
            }
            return Ok(());
        }
        if let Command::Setup(command) = command {
            return self.setup_command(command, output);
        }
        if let Command::SystemFiles(command) = command {
            return self.system_files_command(command, output);
        }
        if let Command::Users { request, operation } = command {
            return self.users_command(request, operation, output);
        }
        if let Command::LibraryQuery(query) = command {
            self.query = query;
            self.publish_entries(output);
            return Ok(());
        }
        if let Command::RefreshLibrary = command {
            // A precompile job holds the library until it ends.
            if self.precompile.busy() {
                return Ok(());
            }
            self.remote.refresh();
            self.refresh(output)?;
            return Ok(());
        }
        if let Command::DownloadRelease(path) = command {
            self.remote
                .download(&path)
                .map_err(|error| error.to_string())?;
            self.publish_release_status(output);
            return Ok(());
        }
        if let Command::SyncRelease(path, title) = command {
            if self
                .remote
                .queue_sync(&path, title)
                .map_err(|error| error.to_string())?
            {
                self.publish_release_status(output);
            }
            return Ok(());
        }
        if let Command::ResolveSave(path, title, resolution) = command {
            if self
                .remote
                .resolve_save(&path, title, resolution)
                .map_err(|error| error.to_string())?
            {
                self.publish_release_status(output);
            }
            return Ok(());
        }
        if let Command::PairServer {
            address,
            fingerprint,
        } = command
        {
            return self
                .remote
                .pair_server(
                    address,
                    &fingerprint,
                    self.users.playing().map(|user| user.id),
                )
                .map_err(|error| error.to_string());
        }
        if let Command::InputCompleted { .. } = command {
            return self.forward_controller_critical(command);
        }
        match command {
            Command::InputCompleted { .. } => {
                unreachable!("forwarded above")
            }
            // The data folder was checked before this backend opened.
            Command::GameTools { .. }
            | Command::GameContent { .. }
            | Command::CancelJob(_)
            | Command::Amiibo { .. }
            | Command::Open(_)
            | Command::DownloadRelease(_)
            | Command::SyncRelease(..)
            | Command::ResolveSave(..)
            | Command::PairServer { .. }
            | Command::LoadArtwork { .. }
            | Command::Saves(_)
            | Command::ControllerOrder { .. }
            | Command::SaveControllers(_)
            | Command::Controllers { .. }
            | Command::ChooseFile(_)
            | Command::SetFavorite { .. }
            | Command::UseEmulatedGpu { .. }
            | Command::SaveStatusBar(_)
            | Command::Precompile(_)
            | Command::Storage(_)
            | Command::Folders { .. }
            | Command::Settings { .. }
            | Command::Users { .. }
            | Command::RefreshLibrary
            | Command::LibraryQuery(_)
            | Command::DataFolder(_)
            | Command::Setup(_)
            | Command::SystemFiles(_) => Ok(()),
        }
    }
    /// Publishes the games the query shows, with their facts read again.
    pub(super) fn publish_entries(&mut self, output: &Output) {
        let entries = self.entries.iter().cloned().chain(self.remote.entries());
        let games = self.fact_reader().with_readable_facts(entries);
        let library = library::query_games(games, &self.problems, &self.query, &self.collation);
        self.publish_catalog(library, output);
    }
    fn fact_reader(&self) -> FactReader<'_> {
        FactReader::new(&self.applications, self.loader.selections(), &self.store)
    }
    /// Publishes the catalog's shown games.
    fn publish_catalog(&mut self, mut library: jinnxd_host::ui::Library, output: &Output) {
        self.precompile
            .cache_roots(self.remote.cache_roots(&self.store.data));
        library.mark_needs_keys(
            library::needs_keys(self.entries.iter().map(|entry| &entry.path))
                || library::needs_keys(self.remote.release_files()),
        );
        library.mark_server_only(self.remote.server_only());
        library.mark_sync(self.remote.library_sync());
        library.mark_equivalent_paths(self.remote.equivalent_paths());
        self.catalog_generation = id();
        output.emit(Event::Catalog {
            generation: self.catalog_generation,
            library: Box::new(library),
        });
    }
    fn artwork(&mut self, generation: u64, entries: Vec<(PathBuf, u64)>) -> Result<()> {
        if generation != self.catalog_generation || entries.len() > 24 {
            return Err("Artwork request is stale or too large.".into());
        }
        let mut local = Vec::new();
        let mut remote = Vec::new();
        for (path, title) in entries {
            if self.remote.contains(&path) {
                remote.push((path, title));
                continue;
            }
            if !self
                .entries
                .iter()
                .any(|entry| entry.path == path && entry.application_id == title)
            {
                return Err("Artwork is not in the current Library.".into());
            }
            local.push((path, title));
        }
        self.local_artwork.request(library::ArtworkRequest {
            generation,
            entries: local,
            loader: ContentLoader::new(
                self.loader.keys().clone(),
                self.loader.selections().clone(),
            ),
            options: self.options,
            cache: self.store.data.join("library-artwork"),
        });
        self.remote.request_artwork(generation, remote);
        Ok(())
    }
    /// Reads the name, publisher and version of the open page's game again.
    fn refresh_entry(&mut self) -> Result<()> {
        let Some(page) = &self.game_content else {
            return Ok(());
        };
        let entry = page.entry.clone();
        let entries = self
            .loader
            .inspect_library(&entry.path, self.options)
            .map_err(|error| format!("{}: {error}", entry.path.display()))?;
        for source in entries {
            if let Some(entry) = self
                .entries
                .iter_mut()
                .find(|e| e.path == source.path && e.application_id == source.application_id)
            {
                entry.name = source.name;
                entry.publisher = source.publisher;
                entry.display_version = source.display_version;
            }
        }
        Ok(())
    }
    /// Scans the game folders as a job. Its progress and its failure show on
    /// the library; an error here means the scan could not start.
    fn refresh(&mut self, output: &Output) -> Result<()> {
        self.refresh_reusing(output, None)
    }

    fn refresh_reusing(
        &mut self,
        output: &Output,
        sources: Option<Arc<library::Sources>>,
    ) -> Result<()> {
        if self.scan.is_some() {
            return Ok(());
        }
        let job = id();
        let cancel = output.job(job, true)?;
        self.index_check = None;
        self.initial_refresh_due = false;
        let progress_output = output.clone();
        let mut progress = move |count: library::ScanCount| {
            progress_output.emit(Event::LibraryScan(LibraryScan {
                job,
                loaded: count.loaded,
                found: count.found,
            }))
        };
        progress(library::ScanCount {
            loaded: 0,
            found: 0,
        });
        let folders = self.library_folders();
        let roots = folders.clone();
        let cancellation = cancel.clone();
        let mut loader =
            ContentLoader::new(self.loader.keys().clone(), self.loader.selections().clone());
        let options = self.options;
        let previous = self.entries.clone();
        let started = Pending::spawn("Library.Scan", move || {
            library::scan(
                &mut loader,
                options,
                &roots,
                &previous,
                sources.as_deref(),
                &cancellation,
                &mut progress,
            )
        });
        match started {
            Ok(result) => {
                self.scan = Some(Scan {
                    job,
                    folders,
                    cancel,
                    result: Some(result),
                })
            }
            Err(error) => output.finish(
                job,
                Err(format!("Couldn't start the Library scan. {error}")),
            ),
        }
        Ok(())
    }

    pub(super) fn poll_scan(&mut self, output: &Output) {
        let Some(scan) = &mut self.scan else {
            return;
        };
        let result = Pending::poll(&mut scan.result);
        if scan.result.is_some() {
            return;
        }
        let result = result.unwrap_or_else(|| Err("The Library scan worker exited.".into()));
        let Scan {
            job,
            folders,
            cancel,
            ..
        } = self.scan.take().expect("active Library scan");
        let result = result.and_then(|scanned| {
            if cancel.load(Ordering::Acquire) {
                return Err("Scan cancelled.".into());
            }
            if folders != self.library_folders() {
                self.initial_refresh_due = true;
                return Err("The Library folders changed during the scan.".into());
            }
            self.publish_scan(scanned, output)
        });
        let result = result.map_err(|error| {
            let paths = folders
                .iter()
                .map(|path| path.display().to_string())
                .collect::<Vec<_>>();
            format!("{}: {error}", paths.join(", "))
        });
        output.finish(job, result);
    }

    fn publish_scan(&mut self, scanned: library::Scanned, output: &Output) -> Result<String> {
        let library::Scanned {
            mut entries,
            problems,
            content,
            sources,
        } = scanned;
        let (found, changed) = content.register(&self.loader)?;
        for entry in entries
            .iter_mut()
            .filter(|entry| changed.contains(&base_title(entry.application_id)))
        {
            if let Ok(inspected) = self.loader.inspect_library(&entry.path, self.options)
                && let Some(updated) = inspected
                    .into_iter()
                    .find(|item| item.application_id == entry.application_id)
            {
                entry.display_version = updated.display_version;
                entry.name = updated.name;
                entry.publisher = updated.publisher;
            }
        }
        let mut games = self.fact_reader().with_facts(entries.iter().cloned())?;
        if let Err(error) = library::Index::write(
            &self.store.data,
            &self.folders,
            &self.session_folders,
            self.options.language,
            entries.clone(),
            &problems,
            sources.clone(),
        ) {
            log::warn!(target: "Application", "Couldn't save the Library index: {error}");
        }
        self.remote.local_entries(&entries);
        games.extend(self.fact_reader().with_facts(self.remote.entries())?);
        let library = library::query_games(games, &problems, &self.query, &self.collation);
        self.entries = entries;
        self.problems = problems;
        self.index_sources = Some(Arc::new(sources));
        self.next_index_check = Instant::now() + INDEX_CHECK_INTERVAL;
        self.scanned = true;
        self.precompile.invalidate();
        self.publish_catalog(library, output);
        output.deliver(Event::ContentFound {
            updates: found.updates,
            dlc: found.dlc,
        });
        Ok(format!("Found {} games.", self.entries.len()))
    }
}
/// The settings and accounts a launch of `entry` starts with, holding its
/// launch lease. The user chosen while a game ran takes effect first.
fn launch_snapshot(
    users: &mut Users,
    store: &ConfigStore,
    entry: Entry,
    mut lease: LaunchLease,
) -> Result<LaunchSnapshot> {
    users.apply_pending(lease.resources())?;
    let mut config = store.effective_scope(SettingsScope::of_game(&entry))?;
    if config.runtime_options()?.data_directory != store.data {
        return Err("The data folder changed. Restart jinnxd.".into());
    }
    // The UI's selected catalog entry always supplies launch identity.
    config.launch.path = Some(entry.path);
    config.launch.application_id = entry.application_id;
    config.validate_launch_paths()?;
    lease.prepared();
    Ok(LaunchSnapshot {
        config,
        accounts: users.accounts.clone(),
        lease,
    })
}
