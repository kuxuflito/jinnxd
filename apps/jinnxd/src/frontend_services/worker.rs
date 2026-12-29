use super::{
    LaunchLease, LaunchSnapshot,
    data_folder::Gate,
    lease::{LaunchPurpose, Resources, Target},
    recovery::Recovery,
    store::{ConfigStore, Result},
};
use crate::{config::Config, remote::diagnostics::PendingReport};
use jinnxd_host::{frontend::services::*, ui::Entry};
use jinnxd_services::application::AccountStore;
use std::{
    collections::{BTreeMap, VecDeque},
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, Sender, SyncSender, TrySendError},
    },
    thread::{self, JoinHandle},
    time::Duration,
};

pub(crate) struct ServiceOptions {
    pub config: Config,
    pub config_path: Option<PathBuf>,
    pub overrides: Vec<(String, serde_json::Value)>,
    pub directories: Vec<PathBuf>,
    /// An optional controller service; SDL remains on the host event owner.
    pub controllers: Option<Services>,
    /// The game jinnxd starts with, answered with [`Event::Start`]. The
    /// library scan then waits for the frontend's [`Command::RefreshLibrary`],
    /// so the start does not wait behind the scan and the scan does not
    /// compete with the game.
    pub start: Option<PathBuf>,
}
pub(super) enum Work {
    Command(Command),
    Controllers(Services),
    /// A game's launch; `shaders` is the job token of a precompile job's
    /// shader part. An application selector belongs only to its startup request.
    Launch {
        entry: Entry,
        shaders: Option<u64>,
        application_id: Option<u64>,
        lease: LaunchLease,
        reply: SyncSender<Result<LaunchSnapshot>>,
    },
}
type Waker = Arc<dyn Fn() + Send + Sync>;
type Cancellation = Arc<Mutex<BTreeMap<JobId, Arc<AtomicBool>>>>;
struct Port {
    waker: Arc<Mutex<Option<Waker>>>,
    commands: SyncSender<Work>,
    events: Arc<Mutex<EventBuffer>>,
    cancel: Cancellation,
    closed: Arc<AtomicBool>,
}
impl ServicePort for Port {
    fn try_send(&self, command: Command) -> std::result::Result<(), SendError> {
        if self.closed.load(Ordering::Acquire) {
            return Err(SendError::Closed);
        }
        if let Command::CancelJob(id) = command {
            if let Some(cancel) = self.cancel.lock().unwrap().get(&id) {
                cancel.store(true, Ordering::Release);
                return Ok(());
            }
            return Err(SendError::Invalid);
        }
        if let Command::LoadArtwork { ref entries, .. } = command
            && (entries.len() > 24
                || entries
                    .iter()
                    .any(|(path, _)| path.as_os_str().len() > 4096))
        {
            return Err(SendError::Invalid);
        }
        if let Command::Saves(ref saves) = command
            && !super::saves::accepts(saves)
        {
            return Err(SendError::Invalid);
        }
        self.commands
            .try_send(Work::Command(command))
            .map_err(|e| match e {
                TrySendError::Full(_) => SendError::Full,
                TrySendError::Disconnected(_) => SendError::Closed,
            })
    }
    fn set_waker(&self, waker: Option<Waker>) {
        *self.waker.lock().unwrap() = waker.clone();
        let pending = !self.events.lock().unwrap().queued.is_empty();
        if pending && let Some(waker) = waker {
            waker();
        }
    }
    fn poll(&self) -> Option<Event> {
        self.events.lock().unwrap().queued.pop_front()
    }
}
/// App owner. Drop/join outside both native owners after stopping their work.
/// `prepare_launch` may block behind file jobs; call it from preparation workers.
#[derive(Clone)]
pub(crate) struct LaunchHandle {
    commands: SyncSender<Work>,
    closed: Arc<AtomicBool>,
    resources: Arc<Resources>,
    diagnostics: Sender<PendingReport>,
}
impl LaunchHandle {
    pub(crate) fn diagnostics_worker(&self) -> Sender<PendingReport> {
        self.diagnostics.clone()
    }
    /// Cancels background work and waits for any background hold on the game's
    /// saves to be released.
    pub(crate) fn prepare_launch(&self, entry: Entry) -> Result<LaunchSnapshot> {
        self.request(entry, None, None)
    }
    /// The initial startup request keeps its application selector separate
    /// from the inspected entry's identity, including automatic selection.
    pub(crate) fn prepare_start(
        &self,
        entry: Entry,
        application_id: u64,
    ) -> Result<LaunchSnapshot> {
        self.request(entry, None, Some(application_id))
    }
    /// The launch of precompile job `job`'s shader part; refused when the job
    /// no longer waits for it.
    pub(crate) fn prepare_shader_launch(&self, entry: Entry, job: u64) -> Result<LaunchSnapshot> {
        self.request(entry, Some(job), None)
    }
    fn request(
        &self,
        entry: Entry,
        shaders: Option<u64>,
        application_id: Option<u64>,
    ) -> Result<LaunchSnapshot> {
        if self.closed.load(Ordering::Acquire) {
            return Err("Frontend services are closed.".into());
        }
        let lease = self.resources.acquire(
            Target::new(entry.application_id, &entry.path)?,
            if shaders.is_some() {
                LaunchPurpose::Precompile
            } else {
                LaunchPurpose::Guest
            },
        )?;
        let (send, receive) = mpsc::sync_channel(1);
        self.commands
            .send(Work::Launch {
                entry,
                shaders,
                application_id,
                lease,
                reply: send,
            })
            .map_err(|_| "Frontend services are closed.")?;
        receive
            .recv()
            .map_err(|_| "Frontend services stopped during preparation.")?
    }
}
pub(crate) struct ServiceHost {
    store: ConfigStore,
    resources: Arc<Resources>,
    port: Arc<Port>,
    diagnostics: Sender<PendingReport>,
    worker: Option<JoinHandle<()>>,
}
/// What the worker needs to open its backend once the data folder can be
/// written: everything here writes there.
struct Opening {
    store: ConfigStore,
    recovery: Recovery,
    resources: Arc<Resources>,
    options: ServiceOptions,
}
/// A backend that opened, the startup notice it shows first, whether setup
/// shows, and the game it starts.
struct Opened {
    backend: super::panels::Backend,
    notice: Option<SettingsNotice>,
    first_run: bool,
    start: Option<PathBuf>,
}
impl Opening {
    fn open(mut self) -> Result<Opened> {
        let start = self.options.start.take();
        let first_run = self.recovery.first_run();
        let notice = self.recovery.persist(&self.store);
        let data = &self.store.data;
        let accounts = Arc::new(
            AccountStore::open(
                &data.join("system"),
                self.options.config.launch.profile.as_deref(),
            )
            .map_err(|e| e.to_string())?,
        );
        let backend =
            super::panels::Backend::new(self.store, accounts, self.resources, self.options)?;
        Ok(Opened {
            backend,
            notice,
            first_run,
            start,
        })
    }
}
impl ServiceHost {
    /// Starts the worker. When the data folder can be written the backend
    /// opens here, so its failures end the start; otherwise the worker shows
    /// the data-folder message and opens the backend once a Retry passes.
    pub(crate) fn start(mut options: ServiceOptions) -> Result<Self> {
        let data = options.config.runtime_options()?.data_directory;
        let path = options
            .config_path
            .clone()
            .unwrap_or_else(|| data.join("settings.json"));
        let store = ConfigStore::new(path, data.clone(), options.overrides.clone());
        let recovery = Recovery::read(&store);
        let effective = store.effective()?;
        if effective.runtime_options()?.data_directory != data {
            return Err("The saved data folder differs from this frontend's data folder. Restart with the selected data directory.".into());
        }
        options.config = effective;
        let resources = Arc::new(Resources::default());
        let (send, receive) = mpsc::sync_channel(32);
        // A retired launch hands off its report without waiting for disk.
        let (diagnostics, reports) = mpsc::channel();
        let port = Arc::new(Port {
            waker: Arc::new(Mutex::new(None)),
            commands: send,
            events: Arc::new(Mutex::new(EventBuffer::default())),
            cancel: Arc::new(Mutex::new(BTreeMap::new())),
            closed: Arc::new(AtomicBool::new(false)),
        });
        let output = Output {
            waker: port.waker.clone(),
            events: port.events.clone(),
            cancel: port.cancel.clone(),
            closed: port.closed.clone(),
        };
        let opening = Opening {
            store: store.clone(),
            recovery,
            resources: resources.clone(),
            options,
        };
        let starting = opening.options.start.is_some();
        let worker = thread::Builder::new().name("frontend-services".into());
        let worker = if super::data_folder::writable(&data) {
            let opened = opening.open()?;
            worker.spawn(move || run(opened, receive, output, reports))
        } else {
            worker.spawn(move || {
                let Gate::Passed(controllers) = super::data_folder::hold(data, &receive, &output)
                else {
                    return;
                };
                match opening.open() {
                    Ok(mut opened) => {
                        if let Some(port) = controllers {
                            opened.backend.set_controllers(port);
                        }
                        run(opened, receive, output, reports);
                    }
                    // A frontend awaiting its start leaves that page only
                    // on the start's answer.
                    Err(message) if starting => output.deliver(Event::StartFailed(message)),
                    Err(message) => output.deliver(Event::Error { message }),
                }
            })
        }
        .map_err(|e| e.to_string())?;
        Ok(Self {
            store,
            resources,
            port,
            diagnostics,
            worker: Some(worker),
        })
    }
    pub(crate) fn install_controllers(&self, controllers: Services) -> Result<()> {
        self.port
            .commands
            .send(Work::Controllers(controllers))
            .map_err(|_| "Frontend services are closed.".into())
    }
    pub(crate) fn config_store(&self) -> ConfigStore {
        self.store.clone()
    }
    pub(crate) fn port(&self) -> Services {
        self.port.clone()
    }
    pub(crate) fn launcher(&self) -> LaunchHandle {
        LaunchHandle {
            commands: self.port.commands.clone(),
            closed: self.port.closed.clone(),
            resources: self.resources.clone(),
            diagnostics: self.diagnostics.clone(),
        }
    }
}
impl Drop for ServiceHost {
    fn drop(&mut self) {
        self.port.closed.store(true, Ordering::Release);
        for cancel in self.port.cancel.lock().unwrap().values() {
            cancel.store(true, Ordering::Release);
        }
        if let Some(worker) = self.worker.take() {
            // A worker panic has been reported by the panic hook already.
            drop(worker.join());
        }
    }
}
#[derive(Clone)]
pub(super) struct Output {
    waker: Arc<Mutex<Option<Waker>>>,
    events: Arc<Mutex<EventBuffer>>,
    cancel: Cancellation,
    closed: Arc<AtomicBool>,
}
const EVENT_LIMIT: usize = 128;
#[derive(Default)]
struct EventBuffer {
    queued: VecDeque<Event>,
    terminal_reservation: Option<JobId>,
}
fn replaceable(event: &Event) -> bool {
    matches!(
        event,
        Event::GameTools(GameToolsEvent { request: None, .. })
            | Event::Progress(_)
            | Event::Error { .. }
            | Event::Catalog { .. }
            | Event::LocalServers(_)
            | Event::ReleaseStatus { .. }
            | Event::LibraryScan(_)
            | Event::Artwork { .. }
            | Event::Preparation(_)
    )
}
impl EventBuffer {
    fn make_room(&mut self, limit: usize) -> bool {
        if self.queued.len() < limit {
            return true;
        }
        if let Some(index) = self.queued.iter().position(replaceable) {
            self.queued.remove(index);
            return true;
        }
        false
    }
    #[expect(
        clippy::result_large_err,
        reason = "a full buffer returns the owned event for retry without allocating"
    )]
    fn enqueue(&mut self, event: Event) -> std::result::Result<(), Event> {
        match &event {
            Event::Progress(progress) => self
                .queued
                .retain(|event| !matches!(event,Event::Progress(old)if old.job==progress.job)),
            Event::GameTools(GameToolsEvent { visit, request: None, .. }) => self.queued.retain(|event| !matches!(event, Event::GameTools(GameToolsEvent { visit: old, request: None, .. }) if old == visit)),
            Event::Catalog { .. } => self
                .queued
                .retain(|event| !matches!(event, Event::Catalog { .. } | Event::Artwork { .. })),
            Event::LocalServers(_) => self
                .queued
                .retain(|event| !matches!(event, Event::LocalServers(_))),
            Event::ReleaseStatus { .. } => self
                .queued
                .retain(|event| !matches!(event, Event::ReleaseStatus { .. })),
            Event::LibraryScan(_) => self
                .queued
                .retain(|event| !matches!(event, Event::LibraryScan(_))),
            Event::PlayingUser(_) => self
                .queued
                .retain(|event| !matches!(event, Event::PlayingUser(_))),
            // A newer users view supersedes one not yet taken.
            Event::Users(UsersEvent::Users(_)) => self
                .queued
                .retain(|event| !matches!(event, Event::Users(UsersEvent::Users(_)))),
            Event::Preparation(_) => self
                .queued
                .retain(|event| !matches!(event, Event::Preparation(_))),
            Event::DataFolder(_) => self
                .queued
                .retain(|event| !matches!(event, Event::DataFolder(_))),
            Event::Setup(_) => self
                .queued
                .retain(|event| !matches!(event, Event::Setup(_))),
            Event::SystemFiles(_) => self
                .queued
                .retain(|event| !matches!(event, Event::SystemFiles(_))),
            Event::SystemFilesPage(_) => self
                .queued
                .retain(|event| !matches!(event, Event::SystemFilesPage(_))),
            Event::Saves(SavesEvent::Listing(_)) => self
                .queued
                .retain(|event| !matches!(event, Event::Saves(SavesEvent::Listing(_)))),
            Event::Saves(SavesEvent::Backups { .. }) => self
                .queued
                .retain(|event| !matches!(event, Event::Saves(SavesEvent::Backups { .. }))),
            _ => {}
        }
        let limit = EVENT_LIMIT - usize::from(self.terminal_reservation.is_some());
        if !self.make_room(limit) {
            return Err(event);
        }
        self.queued.push_back(event);
        Ok(())
    }
    fn reserve_terminal(&mut self, job: JobId) -> Result<()> {
        if self.terminal_reservation.is_some() {
            return Err("Another file operation is still running.".into());
        }
        if !self.make_room(EVENT_LIMIT) {
            return Err("Busy. Try again.".into());
        }
        self.terminal_reservation = Some(job);
        Ok(())
    }
    fn finish(&mut self, job: JobId, result: Result<String>) {
        assert_eq!(
            self.terminal_reservation.take(),
            Some(job),
            "job completion must own its reserved slot"
        );
        // Every enqueue respected the reservation, so completion always fits.
        self.queued.push_back(Event::JobFinished { job, result });
        debug_assert!(self.queued.len() <= EVENT_LIMIT);
    }
}
impl Output {
    /// Cosmetic updates may be superseded. Native operations and terminal events
    /// must use try_emit/finish so the producer can retain them under backpressure.
    pub(super) fn emit(&self, event: Event) {
        debug_assert!(replaceable(&event));
        // A full buffer drops the update: a later one supersedes it.
        drop(self.try_emit(event));
    }
    #[expect(
        clippy::result_large_err,
        reason = "backpressure returns the owned event so its producer can retry delivery"
    )]
    pub(super) fn try_emit(&self, event: Event) -> std::result::Result<(), Event> {
        let result = self.events.lock().unwrap().enqueue(event);
        if result.is_ok() {
            self.wake();
        }
        result
    }
    fn wake(&self) {
        let waker = self.waker.lock().unwrap().clone();
        if let Some(waker) = waker {
            waker();
        }
    }
    /// Enqueues an event that must not be dropped, waiting for room while
    /// the frontend is open.
    pub(super) fn deliver(&self, mut event: Event) {
        while let Err(held) = self.try_emit(event) {
            if self.closed() {
                return;
            }
            event = held;
            thread::sleep(Duration::from_millis(20));
        }
    }
    pub(super) fn closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }
    pub(super) fn job(&self, id: JobId, cancellable: bool) -> Result<Arc<AtomicBool>> {
        self.events.lock().unwrap().reserve_terminal(id)?;
        let flag = Arc::new(AtomicBool::new(false));
        if cancellable {
            self.cancel.lock().unwrap().insert(id, flag.clone());
        }
        Ok(flag)
    }
    pub(super) fn register_stop(&self, id: JobId) -> Arc<AtomicBool> {
        let flag = Arc::new(AtomicBool::new(false));
        self.cancel.lock().unwrap().insert(id, flag.clone());
        flag
    }
    pub(super) fn unregister_stop(&self, id: JobId) {
        self.cancel.lock().unwrap().remove(&id);
    }
    pub(super) fn finish(&self, id: JobId, result: Result<String>) {
        self.unregister_stop(id);
        self.events.lock().unwrap().finish(id, result);
        self.wake();
    }
}

fn run(
    opened: Opened,
    receive: Receiver<Work>,
    output: Output,
    diagnostics: Receiver<PendingReport>,
) {
    let Opened {
        mut backend,
        notice,
        first_run,
        start,
    } = opened;
    if let Some(notice) = notice {
        output.deliver(Event::SettingsNotice(notice));
    }
    output.deliver(Event::Switch2Supported(jinnxd_runtime::host_supports(
        jinnxd_content::GuestTarget::Nx2,
    )));
    backend.start_setup(first_run, &output);
    // A game that starts leaves the scan to the frontend; one that cannot
    // start leaves the library on screen, which scans now.
    let started = start.is_some_and(|path| match backend.start(&path, &output) {
        Ok(()) => true,
        Err(message) => {
            output.deliver(Event::StartFailed(message));
            false
        }
    });
    if !started && let Err(message) = backend.initial_refresh(&output) {
        output.emit(Event::Error { message });
    }
    backend.publish_playing_user(&output);
    backend.publish_users(&output);
    // Launches that wait for the running precompile job to end.
    let mut held = Vec::new();
    while !output.closed.load(Ordering::Acquire) {
        retain_diagnostics(&mut backend, &diagnostics);
        backend.poll_external(&output);
        backend.poll_remote(&output);
        backend.poll_scan(&output);
        backend.poll_precompile(&output);
        backend.poll_game_tools(&output);
        if !backend.precompiling() {
            for (entry, lease, application_id, reply) in held.drain(..) {
                answer_launch(&mut backend, entry, lease, application_id, reply);
            }
        }
        if backend.retry_controller(&output) {
            thread::sleep(Duration::from_millis(20));
            continue;
        }
        match receive.recv_timeout(Duration::from_millis(20)) {
            Ok(Work::Command(command)) => {
                if let Err(message) = backend.command(command, &output) {
                    output.emit(Event::Error { message });
                }
            }
            Ok(Work::Controllers(port)) => backend.set_controllers(port),
            Ok(Work::Launch {
                entry,
                shaders,
                application_id,
                lease,
                reply,
            }) => match backend.launch_now(shaders) {
                super::precompile::Launch::Now => {
                    answer_launch(&mut backend, entry, lease, application_id, reply)
                }
                super::precompile::Launch::Held => held.push((entry, lease, application_id, reply)),
                // A requester that stopped waiting no longer needs the answer.
                super::precompile::Launch::Refused(error) => drop(reply.send(Err(error.into()))),
            },
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                backend.apply_released_user(&output);
                backend.publish_played(&output);
                backend.send_playing_user(&output);
                backend.publish_users(&output);
                if let Err(message) = backend.poll_initial_refresh(&output) {
                    output.emit(Event::Error { message });
                }
                continue;
            }
        }
        // The user in effect changes only through Users commands, the launch
        // and the game's release that apply a pending choice, all on this
        // worker. The users view also follows a game that starts or stops.
        backend.publish_playing_user(&output);
        backend.publish_users(&output);
    }
    retain_diagnostics(&mut backend, &diagnostics);
    backend.close_precompile();
    for (_, _, _, reply) in held {
        // A requester that stopped waiting no longer needs the answer.
        drop(reply.send(Err("Frontend services are closed.".into())));
    }
    while let Ok(work) = receive.try_recv() {
        if let Work::Launch { reply, .. } = work {
            // A requester that stopped waiting no longer needs the answer.
            drop(reply.send(Err("Frontend services are closed.".into())));
        }
    }
}

fn retain_diagnostics(backend: &mut super::panels::Backend, reports: &Receiver<PendingReport>) {
    for report in reports.try_iter() {
        match report.persist() {
            Ok(release) => backend.queue_cache_diagnostics(release),
            Err(error) => {
                log::warn!(target: "Library", "Couldn't save cache diagnostics: {error}");
            }
        }
    }
}

fn answer_launch(
    backend: &mut super::panels::Backend,
    entry: Entry,
    lease: LaunchLease,
    application_id: Option<u64>,
    reply: SyncSender<Result<LaunchSnapshot>>,
) {
    // A requester that stopped waiting no longer needs the snapshot.
    drop(reply.send(backend.launch(entry, lease, application_id)));
}

#[cfg(test)]
mod tests {
    use super::*;
    use jinnxd_content::GuestTarget;
    use jinnxd_host::frontend::services::SettingsScope;
    use serde_json::json;
    use std::{path::Path, time::Instant};
    static TEST_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    fn host() -> (ServiceHost, PathBuf) {
        let root = std::env::temp_dir().join(format!(
            "service-host-{}-{}",
            std::process::id(),
            TEST_ID.fetch_add(1, Ordering::Relaxed)
        ));
        (ServiceHost::start(options(&root)).unwrap(), root)
    }
    /// Services on the data folder `root`.
    fn options(root: &Path) -> ServiceOptions {
        let mut config = Config::default();
        config.paths.data_directory = Some(root.into());
        ServiceOptions {
            config,
            config_path: Some(root.join("settings.json")),
            overrides: vec![("paths.data_directory".into(), json!(root))],
            directories: vec![],
            controllers: None,
            start: None,
        }
    }

    /// The next event `matches` accepts, skipping the others.
    fn next_event(port: &Services, matches: impl Fn(&Event) -> bool) -> Event {
        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            if let Some(event) = port.poll().filter(&matches) {
                return event;
            }
            assert!(Instant::now() < deadline, "service event timed out");
            thread::sleep(Duration::from_millis(5));
        }
    }
    #[cfg(unix)]
    #[test]
    fn unwritable_data_folder_holds_start_until_retry_succeeds() {
        use std::os::unix::fs::PermissionsExt;
        let root = std::env::temp_dir().join(format!(
            "service-host-locked-{}-{}",
            std::process::id(),
            TEST_ID.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&root).unwrap();
        let mut config = Config::default();
        config.paths.data_directory = Some(root.clone());
        let options = || ServiceOptions {
            config: config.clone(),
            config_path: None,
            overrides: vec![("paths.data_directory".into(), json!(root))],
            directories: vec![],
            controllers: None,
            start: None,
        };
        let message = |event: &Event| matches!(event, Event::DataFolder(_));
        let lock = |mode| std::fs::set_permissions(&root, std::fs::Permissions::from_mode(mode));
        lock(0o500).unwrap();
        let host = ServiceHost::start(options()).unwrap();
        let port = host.port();
        let Event::DataFolder(Some(shown)) = next_event(&port, message) else {
            panic!("the message shows first")
        };
        assert!(!shown.retry_failed);
        port.try_send(Command::DataFolder(DataFolderAnswer::Retry))
            .unwrap();
        let Event::DataFolder(Some(again)) = next_event(&port, message) else {
            panic!("a failed Retry shows the message again")
        };
        assert!(again.retry_failed);
        assert!(!root.join("system").exists(), "nothing wrote to the folder");
        lock(0o700).unwrap();
        port.try_send(Command::DataFolder(DataFolderAnswer::Retry))
            .unwrap();
        assert!(matches!(
            next_event(&port, message),
            Event::DataFolder(None)
        ));
        next_event(&port, |event| matches!(event, Event::Catalog { .. }));
        drop(host);
        lock(0o500).unwrap();
        let host = ServiceHost::start(options()).unwrap();
        let port = host.port();
        next_event(&port, message);
        port.try_send(Command::DataFolder(DataFolderAnswer::Quit))
            .unwrap();
        next_event(&port, |event| matches!(event, Event::Quit));
        drop(host);
        lock(0o700).unwrap();
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn setup_steps_run_once_and_cancelled_fix_picks_close() {
        let (host, root) = host();
        let port = host.port();
        let step = |command: Option<SetupCommand>| {
            if let Some(command) = command {
                port.try_send(Command::Setup(command)).unwrap();
            }
            let Event::Setup(view) = next_event(&port, |event| matches!(event, Event::Setup(_)))
            else {
                unreachable!()
            };
            view.map(|view| (view.step, view.first_run, view.line))
        };
        assert_eq!(step(None), Some((SetupStep::Keys, true, None)));
        assert_eq!(
            step(Some(SetupCommand::Back)),
            Some((SetupStep::Keys, true, None)),
            "the first step has none before it"
        );
        assert_eq!(
            step(Some(SetupCommand::Next)),
            Some((SetupStep::Firmware, true, Some(SetupLine::KeysFirst)))
        );
        assert_eq!(
            step(Some(SetupCommand::InstallFirmware)),
            Some((
                SetupStep::Firmware,
                true,
                Some(SetupLine::Failed(SystemFilesFailure::KeysNeeded, None))
            )),
            "firmware waits for keys"
        );
        assert_eq!(
            step(Some(SetupCommand::Next)),
            Some((SetupStep::GamesFolder, true, None))
        );
        assert_eq!(
            step(Some(SetupCommand::Back)),
            Some((SetupStep::Firmware, true, Some(SetupLine::KeysFirst))),
            "a step left again drops its failure"
        );
        step(Some(SetupCommand::Next));
        assert_eq!(
            step(Some(SetupCommand::Next)),
            Some((SetupStep::NameAndAvatar, true, None))
        );
        assert_eq!(step(Some(SetupCommand::Next)), None, "Done closes setup");
        assert!(!super::super::recovery::Recovery::read(&host.config_store()).first_run());

        let entry = Entry {
            path: root.join("game.nsp"),
            application_id: 0x0100_a5a0_e000_0000,
            name: "Game".into(),
            publisher: String::new(),
            display_version: String::new(),
            file_size: 7,
            own_update: false,
            target: jinnxd_content::GuestTarget::Nx1,
            facts: Default::default(),
        };
        port.try_send(Command::Setup(SetupCommand::FixKeys { entry }))
            .unwrap();
        next_event(&port, |event| {
            matches!(event, Event::Storage(StorageEvent::Open(_)))
        });
        port.try_send(Command::Storage(StorageCommand::Chosen(None)))
            .unwrap();
        assert_eq!(
            step(None),
            None,
            "nothing was asked of the step the fix opened"
        );
        drop(host);
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn game_folder_addition_persists_once_and_can_be_removed() {
        let (host, root) = host();
        let games = root.join("games");
        std::fs::create_dir_all(&games).unwrap();
        let answer = |port: &Services, request| {
            let Event::Folders(FoldersEvent {
                request: answered,
                result,
            }) = next_event(port, |event| matches!(event, Event::Folders(_)))
            else {
                unreachable!()
            };
            assert_eq!(answered, request);
            result.unwrap()
        };
        let port = host.port();
        let add = |request| {
            port.try_send(Command::Folders {
                request,
                operation: FoldersOperation::Add,
            })
            .unwrap();
            let Event::Storage(StorageEvent::Open(options)) = next_event(&port, |event| {
                matches!(event, Event::Storage(StorageEvent::Open(_)))
            }) else {
                unreachable!()
            };
            assert_eq!(options.select, StorageSelect::Folder);
            port.try_send(Command::Storage(StorageCommand::Chosen(Some(
                games.clone(),
            ))))
            .unwrap();
            answer(&port, request)
        };
        let added = add(1);
        assert_eq!(added.notice, Some(FoldersNotice::Added));
        assert_eq!(
            added.folders,
            [GameFolder {
                path: games.clone(),
                available: true
            }]
        );
        assert_eq!(add(2).notice, Some(FoldersNotice::AlreadyThere));
        assert_eq!(
            host.config_store().effective().unwrap().game_dirs,
            std::slice::from_ref(&games),
            "the list is the settings document's game_dirs"
        );
        drop(host);
        let host = ServiceHost::start(options(&root)).unwrap();
        let port = host.port();
        port.try_send(Command::Folders {
            request: 3,
            operation: FoldersOperation::Remove(games),
        })
        .unwrap();
        let removed = answer(&port, 3);
        assert_eq!(removed.notice, Some(FoldersNotice::Removed));
        assert!(
            removed.folders.is_empty(),
            "the folder was kept until removed"
        );
        drop(host);
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn game_folders_of_an_earlier_version_move_to_the_settings_once() {
        let root = std::env::temp_dir().join(format!(
            "service-host-{}-{}",
            std::process::id(),
            TEST_ID.fetch_add(1, Ordering::Relaxed)
        ));
        let games = root.join("games");
        std::fs::create_dir_all(&games).unwrap();
        let earlier = root.join("frontend.json");
        std::fs::write(
            &earlier,
            json!({"version": 1, "folders": [&games, &games]}).to_string(),
        )
        .unwrap();
        for _ in 0..2 {
            let host = ServiceHost::start(options(&root)).unwrap();
            assert_eq!(
                host.config_store().effective().unwrap().game_dirs,
                std::slice::from_ref(&games)
            );
            drop(host);
            let document: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&earlier).unwrap()).unwrap();
            assert_eq!(document, json!({"version": 1}));
        }
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn save_picks_are_exclusive_and_reuse_the_import_location() {
        let (host, root) = host();
        let port = host.port();
        let opened = || {
            port.try_send(Command::ChooseFile(FileChoice::SaveImport))
                .unwrap();
            let Event::Storage(StorageEvent::Open(options)) = next_event(&port, |event| {
                matches!(event, Event::Storage(StorageEvent::Open(_)))
            }) else {
                unreachable!()
            };
            options
        };
        let first = opened();
        assert_eq!(first.select, StorageSelect::FolderOrFile);
        assert_eq!(first.extensions, [".zip"]);
        // A second pick while one is open is answered as cancelled, without
        // a browser of its own.
        port.try_send(Command::ChooseFile(FileChoice::SaveExport))
            .unwrap();
        let refused = next_event(&port, |event| {
            matches!(
                event,
                Event::FileChosen(_) | Event::Storage(StorageEvent::Open(_))
            )
        });
        assert!(matches!(refused, Event::FileChosen(None)));
        let source = root.join("exports/save.zip");
        port.try_send(Command::Storage(StorageCommand::Chosen(Some(
            source.clone(),
        ))))
        .unwrap();
        let Event::FileChosen(chosen) =
            next_event(&port, |event| matches!(event, Event::FileChosen(_)))
        else {
            unreachable!()
        };
        assert_eq!(chosen, Some(source));
        assert_eq!(opened().start, root.join("exports"));
        drop(host);
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn system_file_picks_report_failure_and_reuse_the_last_location() {
        let (host, root) = host();
        let port = host.port();
        let keys = root.join("dumps/prod.keys");
        std::fs::create_dir_all(keys.parent().unwrap()).unwrap();
        // The page's view once no dialog covers it.
        let page = |command| {
            port.try_send(Command::SystemFiles(command)).unwrap();
            let Event::SystemFilesPage(view) = next_event(
                &port,
                |event| matches!(event, Event::SystemFilesPage(view) if view.dialog.is_none()),
            ) else {
                unreachable!()
            };
            view
        };
        let opened = || {
            let Event::Storage(StorageEvent::Open(options)) = next_event(&port, |event| {
                matches!(event, Event::Storage(StorageEvent::Open(_)))
            }) else {
                unreachable!()
            };
            options
        };
        assert_eq!(page(SystemFilesCommand::Open).result, None);
        assert_eq!(
            page(SystemFilesCommand::InstallFirmware).result,
            Some(SystemFilesResult::Failed(
                SystemFilesFailure::KeysNeeded,
                None
            )),
            "firmware waits for keys"
        );
        assert_eq!(page(SystemFilesCommand::InstallKeys).result, None);
        assert_ne!(opened().start, root.join("dumps"));
        port.try_send(Command::Storage(StorageCommand::Chosen(Some(keys.clone()))))
            .unwrap();
        let Event::SystemFilesPage(failed) = next_event(
            &port,
            |event| matches!(event, Event::SystemFilesPage(view) if view.result.is_some()),
        ) else {
            unreachable!()
        };
        assert_eq!(
            failed.result,
            Some(SystemFilesResult::Failed(
                SystemFilesFailure::CouldNotReadKeys,
                Some(keys)
            ))
        );
        assert!(!failed.status.keys);
        page(SystemFilesCommand::InstallKeys);
        assert_eq!(opened().start, root.join("dumps"));
        port.try_send(Command::Storage(StorageCommand::Chosen(None)))
            .unwrap();
        assert_eq!(page(SystemFilesCommand::Open).result, None);
        drop(host);
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn picture_picks_reuse_the_last_location_without_game_folders() {
        let (host, root) = host();
        let port = host.port();
        let games = root.join("games");
        let picture = root.join("pictures/me.jpg");
        std::fs::create_dir_all(&games).unwrap();
        std::fs::create_dir_all(picture.parent().unwrap()).unwrap();
        let open = || {
            let Event::Storage(StorageEvent::Open(options)) = next_event(&port, |event| {
                matches!(event, Event::Storage(StorageEvent::Open(_)))
            }) else {
                unreachable!()
            };
            options
        };
        port.try_send(Command::Folders {
            request: 1,
            operation: FoldersOperation::Add,
        })
        .unwrap();
        open();
        port.try_send(Command::Storage(StorageCommand::Chosen(Some(games))))
            .unwrap();
        next_event(&port, |event| matches!(event, Event::Folders(_)));
        let pick = || {
            port.try_send(Command::ChooseFile(FileChoice::AvatarImage))
                .unwrap();
            open()
        };
        let first = pick();
        assert_eq!(first.locations[0].label, "Home");
        assert!(
            first
                .locations
                .iter()
                .all(|location| !location.path.starts_with(&root))
        );
        assert!(!first.start.starts_with(&root));
        port.try_send(Command::Storage(StorageCommand::Chosen(Some(
            picture.clone(),
        ))))
        .unwrap();
        let chosen = next_event(&port, |event| matches!(event, Event::FileChosen(_)));
        assert!(matches!(chosen, Event::FileChosen(Some(path)) if path == picture));
        assert_eq!(pick().start, root.join("pictures"));
        drop(host);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn save_jobs_and_launches_refuse_each_other() {
        let (host, root) = host();
        let entry = Entry {
            path: root.join("game.nro"),
            application_id: 0x0100_a5a0_e000_0000,
            name: "Game".into(),
            publisher: String::new(),
            display_version: String::new(),
            file_size: 7,
            own_update: false,
            target: jinnxd_content::GuestTarget::Nx1,
            facts: Default::default(),
        };
        std::fs::write(&entry.path, b"fixture").unwrap();
        let save = jinnxd_diagnostics::saves::SaveKey {
            title: entry.application_id,
            user: None,
        };
        // A launch is refused while a save job holds the game's files.
        let refused = host
            .resources
            .holding_saves(entry.application_id, || {
                host.launcher().prepare_launch(entry.clone())
            })
            .unwrap();
        assert!(refused.is_err());

        // A save job is refused while the game holds its launch lease: the
        // job ends with the refusal instead of touching the save.
        let port = host.port();
        let snapshot = host.launcher().prepare_launch(entry).unwrap();
        port.try_send(Command::Saves(SavesCommand::Delete(save)))
            .unwrap();
        let refusal = jinnxd_diagnostics::saves::SaveError::StopTheGameFirst.to_string();
        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            match port.poll() {
                Some(Event::JobFinished {
                    result: Err(error), ..
                }) => {
                    assert_eq!(error, refusal);
                    break;
                }
                Some(Event::Error { .. }) => panic!("refusal came outside the job"),
                _ => {}
            }
            assert!(Instant::now() < deadline, "refusal timed out");
            thread::sleep(Duration::from_millis(5));
        }
        drop(snapshot);
        drop(host);
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn launch_snapshot_refreshes_settings_and_guards_retirement() {
        let (host, root) = host();
        let store = host.config_store();
        let mut draft = store
            .begin_scope(SettingsScope::Game {
                title: 0x10000,
                target: GuestTarget::Nx1,
            })
            .unwrap();
        store.edit(&mut draft, "audio.volume", json!(0.25)).unwrap();
        store.commit(&draft).unwrap();
        let path = root.join("game.nro");
        std::fs::write(&path, b"fixture").unwrap();
        let snapshot = host
            .launcher()
            .prepare_launch(Entry {
                path,
                application_id: 0x10000,
                name: "Game".into(),
                publisher: String::new(),
                display_version: String::new(),
                file_size: 7,
                own_update: false,
                target: jinnxd_content::GuestTarget::Nx1,
                facts: Default::default(),
            })
            .unwrap();
        assert_eq!(snapshot.config.audio.volume, 0.25);
        snapshot
            .accounts
            .set_name(jinnxd_services::application::UserId::DEFAULT, "Shared")
            .unwrap();
        let port = host.port();
        port.try_send(Command::Users {
            request: 1,
            operation: UsersOperation::Open,
        })
        .unwrap();
        // The snapshot shares the worker's accounts.
        next_event(
            &port,
            |event| matches!(event, Event::Users(UsersEvent::Users(view)) if view.users[0].name == "Shared"),
        );
        drop(snapshot);
        drop(host);
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn selected_user_changes_after_guest_resources_are_released() {
        use jinnxd_services::application::UserId;
        let (host, root) = host();
        let port = host.port();
        let second = UserId([7, 7]);
        let path = root.join("game.nro");
        std::fs::write(&path, b"fixture").unwrap();
        let snapshot = host
            .launcher()
            .prepare_launch(Entry {
                path,
                application_id: 0x10000,
                name: "Game".into(),
                publisher: String::new(),
                display_version: String::new(),
                file_size: 7,
                own_update: false,
                target: jinnxd_content::GuestTarget::Nx1,
                facts: Default::default(),
            })
            .unwrap();
        let accounts = snapshot.accounts.clone();
        accounts.add_user(second, "Second", vec![1]).unwrap();
        port.try_send(Command::Users {
            request: 1,
            operation: UsersOperation::Play(second),
        })
        .unwrap();
        next_event(&port, |event| {
            matches!(
                event,
                Event::Users(UsersEvent::Done {
                    request: 1,
                    result: Ok(_)
                })
            )
        });
        assert_ne!(accounts.last_opened_user(), Some(second));
        drop(snapshot);
        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            if let Some(Event::PlayingUser(Some(user))) = port.poll()
                && *user.picture == [1]
            {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "the chosen user was not published"
            );
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(accounts.last_opened_user(), Some(second));
        drop(host);
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn favorite_rejects_bad_metadata_and_keeps_unknown_fields() {
        let (host, root) = host();
        let path = root.join("games/0000000000010000/gui/metadata.json");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let malformed = br#"{"favorite":false,"unrelated":7,"#;
        std::fs::write(&path, malformed).unwrap();
        let port = host.port();
        let answer = |port: &Services| {
            let deadline = Instant::now() + Duration::from_secs(3);
            loop {
                if let Some(Event::FavoriteSet { title, result }) = port.poll() {
                    assert_eq!(title, 0x10000);
                    return result;
                }
                assert!(Instant::now() < deadline, "favorite answer timed out");
                thread::sleep(Duration::from_millis(5));
            }
        };
        let set = Command::SetFavorite {
            title: 0x10000,
            favorite: true,
        };
        port.try_send(set.clone()).unwrap();
        assert!(answer(&port).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), malformed);
        std::fs::write(&path, br#"{"favorite":false,"unrelated":7}"#).unwrap();
        port.try_send(set).unwrap();
        assert_eq!(answer(&port), Ok(true));
        let saved: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(saved["favorite"], true);
        assert_eq!(saved["unrelated"], 7);
        drop(host);
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn cancellation_does_not_wait_for_worker_queue() {
        let events = Arc::new(Mutex::new(EventBuffer::default()));
        let (cancel_send, _receive) = mpsc::sync_channel(1);
        let flag = Arc::new(AtomicBool::new(false));
        let port = Port {
            commands: cancel_send,
            events,
            cancel: Arc::new(Mutex::new([(7, flag.clone())].into())),
            closed: Arc::new(AtomicBool::new(false)),
            waker: Arc::new(Mutex::new(None)),
        };
        port.try_send(Command::RefreshLibrary).unwrap();
        port.try_send(Command::CancelJob(7)).unwrap();
        assert!(flag.load(Ordering::Acquire));
        assert_eq!(
            port.try_send(Command::CancelJob(8)),
            Err(SendError::Invalid)
        );
    }
}

#[cfg(test)]
mod integration_contract_tests {
    use super::super::store::durable_json;
    use super::*;
    use serde_json::json;
    use std::time::Instant;
    #[test]
    fn saved_profile_precedes_backend_and_account_initialization() {
        let root =
            std::env::temp_dir().join(format!("frontend-persisted-profile-{}", std::process::id()));
        let accounts = AccountStore::open(&root.join("system"), None).unwrap();
        accounts
            .add_user(
                Default::default(),
                "Saved user",
                accounts.users()[0].image.clone().unwrap(),
            )
            .unwrap();
        let saved = accounts
            .users()
            .into_iter()
            .find(|p| p.name.as_deref() == Some("Saved user"))
            .unwrap()
            .user_id;
        accounts
            .open_user(jinnxd_services::application::UserId::DEFAULT)
            .unwrap();
        drop(accounts);
        durable_json(
            &root.join("settings.json"),
            &json!({"version":2,"launch":{"profile":"Saved user"}}),
        )
        .unwrap();
        let mut config = Config::default();
        config.paths.data_directory = Some(root.clone());
        let options = ServiceOptions {
            config,
            config_path: None,
            overrides: vec![("paths.data_directory".into(), json!(root))],
            directories: vec![],
            controllers: None,
            start: None,
        };
        let host = ServiceHost::start(options).unwrap();
        drop(host);
        assert_eq!(
            AccountStore::open(&root.join("system"), None)
                .unwrap()
                .last_opened_user(),
            Some(saved)
        );
        std::fs::remove_dir_all(root).unwrap();
    }
    struct Recorder(Arc<Mutex<Vec<Command>>>);
    impl ServicePort for Recorder {
        fn try_send(&self, command: Command) -> std::result::Result<(), SendError> {
            self.0.lock().unwrap().push(command);
            Ok(())
        }
        fn poll(&self) -> Option<Event> {
            None
        }
    }
    struct CongestedController {
        attempted: Mutex<std::collections::BTreeSet<u64>>,
        delivered: Mutex<Vec<Command>>,
    }
    impl ServicePort for CongestedController {
        fn try_send(&self, command: Command) -> std::result::Result<(), SendError> {
            let identity = match &command {
                Command::InputCompleted { request, .. } => Some(*request),
                _ => None,
            };
            if let Some(identity) = identity
                && self.attempted.lock().unwrap().insert(identity)
            {
                return Err(SendError::Full);
            }
            self.delivered.lock().unwrap().push(command);
            Ok(())
        }
        fn poll(&self) -> Option<Event> {
            None
        }
    }
    #[test]
    fn accepted_native_replies_retry_the_controller_hop_in_order() {
        let root =
            std::env::temp_dir().join(format!("frontend-controller-retry-{}", std::process::id()));
        let mut config = Config::default();
        config.paths.data_directory = Some(root.clone());
        let controller = Arc::new(CongestedController {
            attempted: Mutex::new(Default::default()),
            delivered: Mutex::new(Vec::new()),
        });
        let host = ServiceHost::start(ServiceOptions {
            config,
            config_path: None,
            overrides: vec![("paths.data_directory".into(), json!(root))],
            directories: vec![],
            controllers: Some(controller.clone()),
            start: None,
        })
        .unwrap();
        let port = host.port();
        port.try_send(screen_request()).unwrap();
        port.try_send(Command::InputCompleted {
            request: 7,
            result: Ok(jinnxd_host::native_input::InputOperationResult::ControllersReset),
        })
        .unwrap();
        port.try_send(Command::SystemFiles(SystemFilesCommand::Open))
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            match port.poll() {
                Some(Event::SystemFilesPage(_)) => break,
                Some(Event::Error { message, .. }) => panic!("critical delivery failed: {message}"),
                _ => {}
            }
            assert!(
                Instant::now() < deadline,
                "controller retry stalled the service worker"
            );
            thread::sleep(Duration::from_millis(5));
        }
        let delivered = controller.delivered.lock().unwrap();
        assert!(matches!(
            delivered.as_slice(),
            [
                Command::Controllers { .. },
                Command::InputCompleted { request: 7, .. },
            ]
        ));
        assert_eq!(controller.attempted.lock().unwrap().len(), 1);
        drop(delivered);
        while let Some(event) = port.poll() {
            assert!(
                !matches!(event, Event::Error { .. }),
                "Full must retain a critical command, not emit a cosmetic error"
            );
        }
        drop(host);
        std::fs::remove_dir_all(root).unwrap();
    }
    /// A Controllers screen's request, which the controller service answers.
    fn screen_request() -> Command {
        Command::Controllers {
            request: 1,
            operation: jinnxd_host::frontend::services::ControllersOperation::Reset,
        }
    }
    #[test]
    fn controller_page_receives_native_completion() {
        let root =
            std::env::temp_dir().join(format!("frontend-late-controller-{}", std::process::id()));
        let mut config = Config::default();
        config.paths.data_directory = Some(root.clone());
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let options = ServiceOptions {
            config,
            config_path: None,
            overrides: vec![("paths.data_directory".into(), json!(root))],
            directories: vec![],
            controllers: Some(Arc::new(Recorder(recorded.clone()))),
            start: None,
        };
        let host = ServiceHost::start(options).unwrap();
        let port = host.port();
        port.try_send(screen_request()).unwrap();
        port.try_send(Command::GameTools {
            visit: 1,
            request: 1,
            operation: GameToolsCommand::Open(Entry {
                path: root.join("game.nro"),
                application_id: 0x10000,
                name: "Game".into(),
                publisher: String::new(),
                display_version: String::new(),
                file_size: 7,
                own_update: false,
                target: jinnxd_content::GuestTarget::Nx1,
                facts: Default::default(),
            }),
        })
        .unwrap();
        port.try_send(Command::InputCompleted {
            request: 7,
            result: Ok(jinnxd_host::native_input::InputOperationResult::ControllersReset),
        })
        .unwrap();
        let deadline = Instant::now() + Duration::from_secs(3);
        while recorded.lock().unwrap().len() < 2 {
            assert!(Instant::now() < deadline);
            thread::sleep(Duration::from_millis(5));
        }
        assert!(matches!(
            recorded.lock().unwrap()[1],
            Command::InputCompleted { request: 7, .. }
        ));
        drop(host);
        std::fs::remove_dir_all(root).unwrap();
    }
}

#[cfg(test)]
mod event_queue_tests {
    use super::*;

    pub(super) fn wait_for_scan(
        backend: &mut crate::frontend_services::panels::Backend,
        output: &Output,
    ) {
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while output.events.lock().unwrap().terminal_reservation.is_some() {
            backend.poll_scan(output);
            assert!(
                std::time::Instant::now() < deadline,
                "Library scan timed out"
            );
            thread::sleep(Duration::from_millis(5));
        }
    }

    use jinnxd_host::native_input::InputOperation;
    fn operation(request: u64) -> Event {
        Event::InputOperation {
            request,
            operation: InputOperation::Setup("keyboard".into()),
        }
    }
    #[test]
    fn failed_catalog_filter_releases_job_and_allows_refresh_retry() {
        let root =
            std::env::temp_dir().join(format!("frontend-refresh-metadata-{}", std::process::id()));
        let folder = root.join("library");
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(folder.join("game.nso"), b"catalog metadata fixture").unwrap();
        let metadata = root.join("games/0000000000000000/gui/metadata.json");
        std::fs::create_dir_all(&metadata).unwrap();
        let mut config = Config::default();
        config.paths.data_directory = Some(root.clone());
        let options = ServiceOptions {
            config,
            config_path: None,
            overrides: vec![],
            directories: vec![folder],
            controllers: None,
            start: None,
        };
        let store = ConfigStore::new(root.join("settings.json"), root.clone(), vec![]);
        let accounts = Arc::new(AccountStore::open(&root.join("system"), None).unwrap());
        let mut backend = super::super::panels::Backend::new(
            store,
            accounts,
            Arc::new(Resources::default()),
            options,
        )
        .unwrap();
        let events = Arc::new(Mutex::new(EventBuffer::default()));
        let output = Output {
            events: events.clone(),
            waker: Arc::new(Mutex::new(None)),
            cancel: Arc::new(Mutex::new(BTreeMap::new())),
            closed: Arc::new(AtomicBool::new(false)),
        };
        // The scan's failure is its job's result, not a service error.
        backend.initial_refresh(&output).unwrap();
        wait_for_scan(&mut backend, &output);
        assert!(output.cancel.lock().unwrap().is_empty());
        {
            let mut events = events.lock().unwrap();
            assert!(events.terminal_reservation.is_none());
            assert_eq!(
                events
                    .queued
                    .iter()
                    .filter(|e| matches!(e, Event::JobFinished { result: Err(_), .. }))
                    .count(),
                1
            );
            assert!(
                !events
                    .queued
                    .iter()
                    .any(|e| matches!(e, Event::Catalog { .. }))
            );
            events.queued.clear();
        }
        std::fs::remove_dir(&metadata).unwrap();
        backend.initial_refresh(&output).unwrap();
        wait_for_scan(&mut backend, &output);
        let events = events.lock().unwrap();
        assert!(events.terminal_reservation.is_none());
        assert!(output.cancel.lock().unwrap().is_empty());
        assert_eq!(
            events
                .queued
                .iter()
                .filter(|e| matches!(e, Event::JobFinished { result: Ok(_), .. }))
                .count(),
            1
        );
        assert!(
            events.queued.iter().any(
                |e| matches!(e, Event::Catalog { library, .. } if library.entries().len() == 1)
            )
        );
        drop(events);
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn cosmetic_flood_preserves_owner_operations_and_job_terminal() {
        let mut events = EventBuffer::default();
        events.reserve_terminal(7).unwrap();
        events.enqueue(operation(10)).unwrap();
        events.enqueue(operation(11)).unwrap();
        for job in 0..2048 {
            let _ = events.enqueue(Event::Progress(Progress {
                job,
                label: "Working".into(),
                current: job,
                total: None,
                cancellable: true,
            }));
            let _ = events.enqueue(Event::Error {
                message: "Notice".into(),
            });
            assert!(events.queued.len() < EVENT_LIMIT);
        }
        events.finish(7, Ok("Done".into()));
        assert_eq!(events.queued.len(), EVENT_LIMIT);
        assert!(
            events
                .queued
                .iter()
                .any(|event| matches!(event, Event::InputOperation { request: 10, .. }))
        );
        assert!(
            events
                .queued
                .iter()
                .any(|event| matches!(event, Event::InputOperation { request: 11, .. }))
        );
        assert!(events.queued.iter().any(|event| matches!(
            event,
            Event::JobFinished {
                job: 7,
                result: Ok(_)
            }
        )));
    }
    #[test]
    fn critical_backlog_returns_event_and_refuses_new_work() {
        let mut events = EventBuffer::default();
        for request in 0..EVENT_LIMIT as u64 {
            events.enqueue(operation(request)).unwrap();
        }
        let pending = events.enqueue(operation(128)).unwrap_err();
        assert!(events.reserve_terminal(9).is_err());
        assert!(events.terminal_reservation.is_none());
        let first = events.queued.pop_front().unwrap();
        assert!(matches!(first, Event::InputOperation { request: 0, .. }));
        events.enqueue(pending).unwrap();
        let requests = events
            .queued
            .into_iter()
            .map(|event| match event {
                Event::InputOperation { request, .. } => request,
                _ => panic!("unexpected event"),
            })
            .collect::<Vec<_>>();
        assert_eq!(requests, (1..=128).collect::<Vec<_>>());
    }
    struct Source(Arc<Mutex<VecDeque<Event>>>);
    impl ServicePort for Source {
        fn try_send(&self, _: Command) -> std::result::Result<(), SendError> {
            Ok(())
        }
        fn poll(&self) -> Option<Event> {
            self.0.lock().unwrap().pop_front()
        }
    }
    #[test]
    fn producer_waits_for_space_and_keeps_accepted_operations() {
        let root =
            std::env::temp_dir().join(format!("frontend-event-flood-{}", std::process::id()));
        let mut config = Config::default();
        config.paths.data_directory = Some(root.clone());
        let source = Arc::new(Mutex::new(VecDeque::from([
            operation(1000),
            operation(1001),
        ])));
        let options = ServiceOptions {
            config,
            config_path: None,
            overrides: vec![],
            directories: vec![],
            controllers: Some(Arc::new(Source(source.clone()))),
            start: None,
        };
        let store = ConfigStore::new(root.join("settings.json"), root.clone(), vec![]);
        let accounts = Arc::new(AccountStore::open(&root.join("system"), None).unwrap());
        let mut backend = super::super::panels::Backend::new(
            store,
            accounts,
            Arc::new(Resources::default()),
            options,
        )
        .unwrap();
        let events = Arc::new(Mutex::new(EventBuffer::default()));
        let output = Output {
            events: events.clone(),
            waker: Arc::new(Mutex::new(None)),
            cancel: Arc::new(Mutex::new(BTreeMap::new())),
            closed: Arc::new(AtomicBool::new(false)),
        };
        for request in 0..EVENT_LIMIT as u64 {
            output.try_emit(operation(request)).unwrap();
        }
        backend.poll_external(&output);
        assert_eq!(source.lock().unwrap().len(), 1);
        for _ in 0..8 {
            backend.poll_external(&output);
        }
        assert_eq!(source.lock().unwrap().len(), 1);
        // Render polling frees bounded space; the retained operation is retried
        // before the service polls another producer event.
        events.lock().unwrap().queued.pop_front();
        backend.poll_external(&output);
        assert!(
            events
                .lock()
                .unwrap()
                .queued
                .iter()
                .any(|event| matches!(event, Event::InputOperation { request: 1000, .. }))
        );
        events.lock().unwrap().queued.pop_front();
        backend.poll_external(&output);
        assert!(
            events
                .lock()
                .unwrap()
                .queued
                .iter()
                .any(|event| matches!(event, Event::InputOperation { request: 1001, .. }))
        );
        assert!(source.lock().unwrap().is_empty());
        assert_eq!(events.lock().unwrap().queued.len(), EVENT_LIMIT);
        drop(backend);
        std::fs::remove_dir_all(root).unwrap();
    }
}

#[cfg(test)]
#[path = "worker/game_tools_tests.rs"]
mod game_tools_tests;

#[cfg(test)]
#[path = "worker/load_logging_tests.rs"]
mod load_logging_tests;
