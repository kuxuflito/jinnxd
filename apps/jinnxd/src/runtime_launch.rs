use crate::cli::LaunchCommand;
use jinnxd_diagnostics::{
    capture::ScreenshotWriter,
    logging::{Level, Logger},
};
use jinnxd_runtime::{ApplicationState, RuntimeProviders, Session, SessionEvent};
use std::{
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

#[derive(Default)]
struct CaptureStatus {
    submitted: AtomicBool,
    error: Mutex<Option<String>>,
}
struct CaptureAttachment(jinnxd_host::GuestControl);
impl Drop for CaptureAttachment {
    fn drop(&mut self) {
        self.0.set_owned_capture_sink(None);
    }
}

struct LaunchApplication {
    state: Arc<ApplicationState>,
    diagnostics: Option<crate::remote::diagnostics::Recorder>,
}

fn application_state(
    config: &crate::config::Config,
    initial: &jinnxd_runtime::RuntimeOptions,
    diagnostics_worker: Option<std::sync::mpsc::Sender<crate::remote::diagnostics::PendingReport>>,
) -> LaunchApplication {
    let mut state_options = jinnxd_runtime::application_state_options(initial);
    state_options.release_cache_root =
        crate::remote::release_cache_root(config, &initial.data_directory);
    let diagnostics = state_options
        .release_cache_root
        .as_ref()
        .and_then(|(program, _)| {
            crate::remote::diagnostics::recorder(
                config,
                &initial.data_directory,
                *program,
                diagnostics_worker,
            )
        });
    if let Some(directory) = &config.paths.mods_directory {
        state_options.mods_directory = directory.clone();
    }
    state_options.mod_selections = config.launch.mods.as_ref().map(|mods| {
        mods.iter()
            .map(|entry| jinnxd_catalog::ModSelection {
                name: None,
                path: entry.path.to_string_lossy().into_owned(),
                enabled: entry.enabled,
            })
            .collect()
    });
    state_options.enabled_cheats = config.launch.enabled_cheats.clone();
    LaunchApplication {
        state: Arc::new(ApplicationState::new(state_options)),
        diagnostics,
    }
}

/// Runs the game in a window of its own. `missing_frontend_asset` names the
/// frontend file whose absence made an interactive game launch fall back to
/// this window; the run logs it so the missing library and menus have a cause.
pub(crate) fn run(
    command: LaunchCommand,
    missing_frontend_asset: Option<&Path>,
) -> Result<(), String> {
    with_frame_events(|events| run_with_frame_events(command, missing_frontend_asset, events))
}

fn with_frame_events(
    run: impl FnOnce(Option<jinnxd_host::frame_events::FrameEventSink>) -> Result<(), String>,
) -> Result<(), String> {
    use jinnxd_host::frame_events::{Completion, FrameEventWriter};
    let mut events = std::env::var_os("JINNXD_FRAME_EVENTS")
        .map(|path| FrameEventWriter::open(Path::new(&path)))
        .transpose()
        .map_err(|error| format!("frame events: {error}"))?;
    let result = run(events.as_ref().map(FrameEventWriter::sink));
    let completion = if result.is_ok() {
        Completion::Clean
    } else {
        Completion::Incomplete
    };
    let finished = events
        .as_mut()
        .map_or(Ok(()), |events| events.finish(completion))
        .map_err(|error| format!("frame events: {error}"));
    match (result, finished) {
        (Err(run), Err(writer)) => Err(format!("{run}; {writer}")),
        (Err(error), _) | (_, Err(error)) => Err(error),
        (Ok(()), Ok(())) => Ok(()),
    }
}

fn run_with_frame_events(
    mut command: LaunchCommand,
    missing_frontend_asset: Option<&Path>,
    frame_events: Option<jinnxd_host::frame_events::FrameEventSink>,
) -> Result<(), String> {
    command.config.validate_launch_paths()?;
    // A game whose console cannot be read runs with the settings of all
    // games; its launch then fails reading the same content and says why.
    let target = command.launch_target();
    if let Ok(target) = target {
        command.apply_console_defaults(target)?;
    }
    let initial = command.config.runtime_options()?;
    let mut logger = jinnxd_diagnostics::logging::Logger::new(command.config.logging.clone())
        .map_err(|error| format!("logging: {error}"))?;
    let host_logs = logger
        .install_host_bridge()
        .map_err(|error| format!("logging: {error}"))?;
    let state = application_state(&command.config, &initial, None);
    jinnxd_diagnostics::startup::log_startup(
        &logger.handle(),
        jinnxd_diagnostics::startup::StartupOptions {
            application_name: "jinnxd",
            version: env!("CARGO_PKG_VERSION"),
            data_directory: &initial.data_directory,
            custom_data_directory: command.config.paths.data_directory.is_some(),
        },
    );
    log_excluded_processors();
    jinnxd_diagnostics::startup::check_launch_state(&logger.handle());
    if let Err(error) = target {
        log::warn!(target: "Application", "Couldn't read the game's console; using the settings of all games: {error}");
    }
    if let Some(path) = missing_frontend_asset {
        log::warn!(
            target: "Application",
            "UI asset missing: {}; the game runs in a window of its own, without the frontend or the status bar; install assets/ui beside the executable",
            path.display()
        );
    }
    let mut window_options = command.config.host_options();
    window_options.device = initial.gpu.device.clone();
    window_options.frames = command.frames;
    window_options.frame_events = frame_events;
    window_options.renderdoc = command.renderdoc.clone();
    window_options.validation |= command.validation;
    // A CPU precompile opens no window.
    let status_bar = command.config.window.status_bar_choice();
    window_options.status_bar = status_bar;
    if (status_bar.window || status_bar.fullscreen)
        && command.mode != jinnxd_runtime::LaunchMode::PrecompileCpu
        && missing_frontend_asset.is_none()
    {
        window_options.status_bar_assets = status_bar_assets();
    }
    let capture_status = Arc::new(CaptureStatus::default());
    let capture_error = capture_status.clone();
    let capture_log = logger.handle();
    let mut screenshots = if command.mode == jinnxd_runtime::LaunchMode::Run {
        Some(
            ScreenshotWriter::new(Arc::new(move |path, error| {
                let message = format!("{}: {error}", path.display());
                *capture_error.error.lock().unwrap() = Some(message.clone());
                capture_log.log(Level::Error, "Application", "Screenshot", &message);
            }))
            .map_err(|error| format!("screenshots: {error}"))?,
        )
    } else {
        None
    };
    let result = run_sessions(
        &command,
        state,
        &logger,
        screenshots.as_ref(),
        capture_status.clone(),
        &initial.data_directory,
        &window_options,
    );
    let capture_shutdown = screenshots
        .as_mut()
        .map_or(Ok(()), |writer| writer.shutdown())
        .map_err(|error| format!("screenshots: {error}"));
    drop(screenshots);
    drop(host_logs);
    let log_shutdown = logger
        .shutdown()
        .map_err(|error| format!("logging: {error}"));
    result.and(capture_shutdown).and(log_shutdown)?;
    if command.capture.is_some() {
        if let Some(error) = capture_status.error.lock().unwrap().take() {
            return Err(format!("screenshot: {error}"));
        }
        if !capture_status.submitted.load(Ordering::Acquire) {
            return Err("no guest frame was available for capture".into());
        }
    }
    Ok(())
}

/// The UI assets the game window draws its status bar with, when they are
/// installed beside the executable.
/// Names the processors start-up left out, if any.
fn log_excluded_processors() {
    let excluded = jinnxd_common::processor_placement::excluded_processors();
    if excluded.is_empty() {
        return;
    }
    let numbers: Vec<String> = excluded.iter().map(u32::to_string).collect();
    log::info!(
        target: "Application",
        "Not running on processors {}: they share no cache with faster processors and are all of the slowest kind",
        numbers.join(", ")
    );
}

fn status_bar_assets() -> Option<std::path::PathBuf> {
    let assets = match crate::ui::installed_assets() {
        Ok(assets) => assets,
        Err(error) => {
            log::warn!(target: "Application", "The window shows no status bar: {error}");
            return None;
        }
    };
    if let Some(path) = jinnxd_host::ui::missing_asset(&assets) {
        log::warn!(
            target: "Application",
            "UI asset missing: {}; the window shows no status bar; install assets/ui beside the executable",
            path.display()
        );
        return None;
    }
    Some(assets)
}

fn runtime_providers(
    config: &crate::config::Config,
    application: &LaunchApplication,
    log: &jinnxd_diagnostics::logging::LogHandle,
) -> RuntimeProviders {
    let events = log.clone();
    let state = &application.state;
    RuntimeProviders {
        application: Some(state.clone()),
        romfs_mods: Some(state.romfs_mods()),
        nro_patches: Some(state.nro_patches()),
        selection_overrides: Some(config.selection_overrides()),
        guest_log: Some(log.guest_sink()),
        fs_access_log: Some(log.access_log_sink()),
        play_report: Some(log.play_report_sink()),
        fatal_log: Some(log.fatal_sink()),
        event_sink: Some(Arc::new(move |event| log_session_event(&events, &event))),
        cache_activity: application
            .diagnostics
            .as_ref()
            .map(|recorder| recorder.sink()),
        save_recovery: Some(Arc::new(|data, title, access| {
            crate::remote::recover_before_launch(data, title, access)
                .map_err(|error| jinnxd_runtime::Error::new("save recovery", error))
        })),
        ..Default::default()
    }
}

fn run_sessions(
    command: &LaunchCommand,
    application: LaunchApplication,
    logger: &Logger,
    screenshots: Option<&ScreenshotWriter>,
    capture_status: Arc<CaptureStatus>,
    data_directory: &Path,
    window_options: &jinnxd_host::Options,
) -> Result<(), String> {
    let mut request = command.config.launch_request()?;
    request.mode = command.mode;
    if command.mode == jinnxd_runtime::LaunchMode::Run {
        crate::startup::initialize_gui_save_data(data_directory, &logger.handle())?;
    }
    let accounts = Arc::new(
        jinnxd_services::application::AccountStore::open(
            data_directory,
            command.config.launch.profile.as_deref(),
        )
        .map_err(|error| format!("profiles: {error}"))?,
    );
    let mut window: Option<jinnxd_host::WindowSession> = None;
    loop {
        let log = logger.handle();
        let mut providers = runtime_providers(&command.config, &application, &log);
        providers.accounts = Some(accounts.clone());
        let mut session = Session::prepare(
            command.config.runtime_options()?,
            request.clone(),
            providers,
        )
        .map_err(|error| error.to_string())?;
        if command.mode != jinnxd_runtime::LaunchMode::Run {
            let interrupt = Arc::new(AtomicBool::new(false));
            let pressed = interrupt.clone();
            let _ctrl_c =
                jinnxd_host::CtrlC::attach(move || pressed.store(true, Ordering::Release))
                    .map_err(|error| error.to_string())?;
            if command.mode == jinnxd_runtime::LaunchMode::PrecompileCpu {
                session
                    .precompile_cpu(&interrupt)
                    .map_err(|error| error.to_string())?;
            } else {
                let summary = session
                    .prewarm_shaders(
                        command.shader_validation(),
                        command.shader_device.as_deref(),
                        &interrupt,
                    )
                    .map_err(|error| error.to_string())?;
                log::info!("{summary}");
            }
            break;
        }
        let control = session.control();
        let _capture_attachment = if let Some(writer) = screenshots {
            let screenshot_log = log.clone();
            let screenshot_name = session.launch_content().program_name.clone();
            let screenshot_directory = data_directory.join("screenshots");
            let screenshot_override = command.capture.clone();
            let sink = writer.sink();
            let status = capture_status.clone();
            control
                .guest_control()
                .set_owned_capture_sink(Some(Arc::new(move |capture, _| {
                    let path = screenshot_override.clone().unwrap_or_else(|| {
                        jinnxd_diagnostics::capture::screenshot_path(
                            &screenshot_directory,
                            &screenshot_name,
                        )
                    });
                    match sink.submit(path.clone(), capture, Box::new(drop)) {
                        Ok(()) => status.submitted.store(true, Ordering::Release),
                        Err(error) => {
                            let message = format!("{}: {error}", path.display());
                            *status.error.lock().unwrap() = Some(message.clone());
                            screenshot_log.log(Level::Error, "Application", "Screenshot", &message);
                        }
                    }
                })));
            Some(CaptureAttachment(control.guest_control()))
        } else {
            None
        };
        if command.capture.is_some() {
            control.capture();
        }
        let input = session.open_input().map_err(|error| error.to_string())?;
        let mut options = window_options.clone();
        options.actions = Some(control.action_sink());
        let pause_control = control.clone();
        options.pause_state = Some(Arc::new(move || pause_control.is_paused()));
        let mute_control = control.clone();
        options.mute_state = Some(Arc::new(move || mute_control.volume() == 0.0));
        if window.is_none() {
            window = Some(jinnxd_host::WindowSession::new().map_err(|error| error.to_string())?);
        }
        let result = window
            .as_mut()
            .expect("native window owner")
            .run_guest_with_delivery(
                options,
                control.guest_control(),
                input,
                move |native| session.attach(native),
                |_, _| {},
            )
            .map_err(|error| session_failure_text(&error));
        if let Some(recorder) = &application.diagnostics {
            recorder.flush();
        }
        result?;
        logger
            .flush()
            .map_err(|error| format!("logging: {error}"))?;
        // Ctrl-C ends the launch, not only its current program.
        if jinnxd_host::ctrl_c_pressed() {
            break;
        }
        if let Some(transition) = control.take_program_request() {
            request = request
                .transition(transition)
                .map_err(|error| error.to_string())?;
        } else {
            break;
        }
    }
    Ok(())
}

/// A session's failure; a host-driver failure also names the setting that runs the game on the
/// emulated GPU, unless mapped memory ran out, which the emulated GPU needs as well.
fn session_failure_text(error: &(dyn std::error::Error + 'static)) -> String {
    let suggest_emulated = jinnxd_runtime::host_driver_cause(error).is_some()
        && jinnxd_runtime::carried_shortfall(error).is_none();
    match suggest_emulated {
        true => format!(
            "{error}\nThe host driver failed. To run the game on the emulated GPU, set \
             graphics.gpu_path to emulated (--set graphics.gpu_path emulated)."
        ),
        false => error.to_string(),
    }
}

fn log_session_event(events: &jinnxd_diagnostics::logging::LogHandle, event: &SessionEvent) {
    match event {
        SessionEvent::Failed(error) => events.log(
            jinnxd_diagnostics::logging::Level::Error,
            "Application",
            "Session",
            &error.to_string(),
        ),
        SessionEvent::DebugOutput(text) => events.log(
            jinnxd_diagnostics::logging::Level::Warning,
            "KernelSvc",
            "OutputDebugString",
            text,
        ),
        _ => {}
    }
}

#[cfg(test)]
#[path = "session_event_log_tests.rs"]
mod session_event_log_tests;

#[cfg(test)]
#[path = "legacy_save_startup_tests.rs"]
mod legacy_save_startup_tests;

/// Shows a launch's decompression as its load stage, and stops it when the
/// user cancels the launch.
struct DecompressionStatus(Arc<jinnxd_host::frontend::PreparationStatus>);
impl jinnxd_catalog::DecompressionMonitor for DecompressionStatus {
    fn progress(&self, done: u64, total: u64) {
        self.0
            .set_load_stage(jinnxd_host::LoadStage::Decompressing { done, total });
    }
    fn cancelled(&self) -> bool {
        self.0.cancelled()
    }
    fn finished(&self) {
        self.0.clear_load_stage();
    }
}

struct FrontendContext {
    launcher: crate::frontend_services::LaunchHandle,
    applets: Arc<jinnxd_host::frontend::applets::InteractiveApplets>,
    log: jinnxd_diagnostics::logging::LogHandle,
    screenshots: jinnxd_diagnostics::capture::ScreenshotSink,
    capture_status: Arc<CaptureStatus>,
    capture_path: Option<std::path::PathBuf>,
}

impl FrontendContext {
    fn shader_job(
        self: &Arc<Self>,
        part: jinnxd_host::frontend::services::ShaderPart,
    ) -> jinnxd_host::frontend::GuestPreparation {
        let context = self.clone();
        let guest = self.applets.guest();
        Box::new(move |status| {
            let mut request = jinnxd_runtime::LaunchRequest::new(part.entry.path.clone());
            request.mode = jinnxd_runtime::LaunchMode::PrewarmShaders;
            context.prepare(
                part.entry,
                Some(request),
                guest,
                Some(part.job),
                None,
                status,
            )
        })
    }
    fn job(
        self: &Arc<Self>,
        entry: jinnxd_host::ui::Entry,
        request: Option<jinnxd_runtime::LaunchRequest>,
        application_id: Option<u64>,
    ) -> jinnxd_host::frontend::GuestPreparation {
        let context = self.clone();
        let guest = self.applets.guest();
        Box::new(move |status| context.prepare(entry, request, guest, None, application_id, status))
    }
    fn prepare(
        self: Arc<Self>,
        entry: jinnxd_host::ui::Entry,
        request: Option<jinnxd_runtime::LaunchRequest>,
        guest: jinnxd_host::frontend::applets::GuestApplets,
        shader_job: Option<u64>,
        application_id: Option<u64>,
        status: Arc<jinnxd_host::frontend::PreparationStatus>,
    ) -> Result<jinnxd_host::frontend::PreparedGuest, jinnxd_host::frontend::LaunchError> {
        let snapshot = match shader_job {
            Some(job) => self.launcher.prepare_shader_launch(entry.clone(), job)?,
            None => match application_id {
                Some(application_id) => {
                    self.launcher.prepare_start(entry.clone(), application_id)?
                }
                None => self.launcher.prepare_launch(entry.clone())?,
            },
        };
        let mut lease: crate::frontend_services::LaunchLease = snapshot.lease;
        let config = snapshot.config;
        // The game logs with its own logging settings, from its start until
        // the next game starts.
        if let Err(error) = self.log.reconfigure(config.logging.clone()) {
            self.log.log(
                Level::Warning,
                "Application",
                "Launch",
                &format!("Couldn't apply the game's logging settings: {error}"),
            );
        }
        let initial = config.runtime_options()?;
        let application =
            application_state(&config, &initial, Some(self.launcher.diagnostics_worker()));
        let request = match request {
            Some(request) if request.mode == jinnxd_runtime::LaunchMode::PrewarmShaders => {
                let mut request = config.launch_request()?;
                request.mode = jinnxd_runtime::LaunchMode::PrewarmShaders;
                request
            }
            Some(request) => request,
            None => config.launch_request()?,
        };
        let turbo_percent = initial.system.tick_scalar;
        let mut providers = runtime_providers(&config, &application, &self.log);
        providers.applets = Some(guest.provider());
        providers.accounts = Some(snapshot.accounts);
        providers.decompression = Some(Arc::new(DecompressionStatus(status)));
        use jinnxd_host::frontend::LaunchError;
        use jinnxd_runtime::ErrorKind;
        let session = Session::prepare(initial, request.clone(), providers).map_err(|error| {
            match error.kind {
                ErrorKind::MissingKey => LaunchError::MissingKey(error.to_string()),
                ErrorKind::StopTheGameFirst => LaunchError::StopTheGameFirst,
                _ => error.to_string().into(),
            }
        })?;
        let presentation = config.host_options();
        let control = session.control();
        if request.mode == jinnxd_runtime::LaunchMode::Run {
            lease.bind_running_game(
                jinnxd_host::frontend::services::SettingsScope::of_game(&entry),
                control.clone(),
                serde_json::to_value(&config).map_err(|error| error.to_string())?,
            );
        }
        let title = session.launch_content().program_name.clone();
        let screenshot_override = self.capture_path.clone();
        let screenshot_directory = config.runtime_options()?.data_directory.join("screenshots");
        let screenshot_name = title.clone();
        let sink = self.screenshots.clone();
        let status = self.capture_status.clone();
        let log = self.log.clone();
        control
            .guest_control()
            .set_owned_capture_sink(Some(Arc::new(move |capture, saved| {
                let path = screenshot_override.clone().unwrap_or_else(|| {
                    jinnxd_diagnostics::capture::screenshot_path(
                        &screenshot_directory,
                        &screenshot_name,
                    )
                });
                let file = path.clone();
                let written = Box::new(move |written: bool| saved(written.then_some(file)));
                match sink.submit(path.clone(), capture, written) {
                    Ok(()) => status.submitted.store(true, Ordering::Release),
                    Err(error) => {
                        let message = format!("{}: {error}", path.display());
                        *status.error.lock().unwrap() = Some(message.clone());
                        log.log(Level::Error, "Application", "Screenshot", &message);
                    }
                }
            })));
        if self.capture_path.is_some() {
            control.capture();
        }
        let input = session
            .input_endpoint()
            .map_err(|error| error.to_string())?;
        let shell_control = session.shell_control();
        let actions = control.action_sink();
        let pause_control = control.clone();
        let mute_control = control.clone();
        let native_control = control.guest_control();
        let next_entry = entry.clone();
        Ok(jinnxd_host::frontend::PreparedGuest {
            entry,
            title,
            input,
            control: shell_control,
            native_control,
            actions,
            turbo_percent,
            pause_state: Arc::new(move || pause_control.is_paused()),
            mute_state: Arc::new(move || mute_control.volume() == 0.0),
            presentation: Some(jinnxd_host::frontend::GuestPresentation {
                postprocessing: presentation.presentation,
                vsync: presentation.vsync,
                color_space_passthrough: presentation.color_space_passthrough,
                status_bar: config.window.status_bar_choice(),
            }),
            attach: Box::new(move |native| session.attach(native)),
            next_launch: Box::new(move || {
                let _lifetime = (application.diagnostics, guest, lease);
                self.log
                    .flush()
                    .map_err(|error| format!("logging: {error}"))?;
                match control.take_program_request() {
                    Some(transition) => {
                        let request = request
                            .transition(transition)
                            .map_err(|error| error.to_string())?;
                        Ok(Some(self.job(next_entry, Some(request), None)))
                    }
                    None => Ok(None),
                }
            }),
        })
    }
}

/// Whether the frontend opens with the boot intro: a person starting it sees
/// the intro unless Skip intro is on; frame-count and capture runs never do.
fn opens_with_intro(config: &crate::config::Config, command: &LaunchCommand) -> bool {
    !config.window.skip_intro && command.frames.is_none() && command.capture.is_none()
}

/// Runs the frontend over the game folders and `directories`; `start` is a
/// game it starts at once.
pub(crate) fn run_frontend(
    command: LaunchCommand,
    assets: std::path::PathBuf,
    directories: Vec<std::path::PathBuf>,
    start: Option<std::path::PathBuf>,
) -> Result<(), String> {
    with_frame_events(|events| {
        run_frontend_with_frame_events(command, assets, directories, start, events)
    })
}

fn run_frontend_with_frame_events(
    command: LaunchCommand,
    assets: std::path::PathBuf,
    directories: Vec<std::path::PathBuf>,
    start: Option<std::path::PathBuf>,
    frame_events: Option<jinnxd_host::frame_events::FrameEventSink>,
) -> Result<(), String> {
    let starting = start.is_some();
    let services =
        crate::frontend_services::ServiceHost::start(crate::frontend_services::ServiceOptions {
            config: command.config.clone(),
            config_path: command.config_path.clone(),
            overrides: command.overrides.clone(),
            directories,
            controllers: None,
            start,
        })?;
    let controllers = crate::frontend_services::ControllerService::new(services.config_store())?;
    services.install_controllers(controllers.port())?;
    let effective = services.config_store().effective()?;
    let initial = effective.runtime_options()?;
    let applets = jinnxd_host::frontend::applets::InteractiveApplets::new();
    let mut logger =
        Logger::new(effective.logging.clone()).map_err(|error| format!("logging: {error}"))?;
    let host_logs = logger
        .install_host_bridge()
        .map_err(|error| format!("logging: {error}"))?;
    jinnxd_diagnostics::startup::log_startup(
        &logger.handle(),
        jinnxd_diagnostics::startup::StartupOptions {
            application_name: "jinnxd",
            version: env!("CARGO_PKG_VERSION"),
            data_directory: &initial.data_directory,
            custom_data_directory: command.config.paths.data_directory.is_some(),
        },
    );
    log_excluded_processors();
    let capture_status = Arc::new(CaptureStatus::default());
    let capture_error = capture_status.clone();
    let capture_log = logger.handle();
    let mut screenshots = ScreenshotWriter::new(Arc::new(move |path, error| {
        let message = format!("{}: {error}", path.display());
        *capture_error.error.lock().unwrap() = Some(message.clone());
        capture_log.log(Level::Error, "Application", "Screenshot", &message);
    }))
    .map_err(|error| format!("screenshots: {error}"))?;
    let mut options = effective.host_options();
    options.device = initial.gpu.device.clone();
    options.intro = opens_with_intro(&effective, &command);
    options.frame_events = frame_events;
    options.frames = command.frames;
    options.validation |= command.validation;
    options.renderdoc = command.renderdoc;
    let capture_requested = command.capture.is_some();
    let context = Arc::new(FrontendContext {
        launcher: services.launcher(),
        applets: applets.clone(),
        log: logger.handle(),
        screenshots: screenshots.sink(),
        capture_status: capture_status.clone(),
        capture_path: command.capture,
    });
    let shader_context = context.clone();
    let history =
        jinnxd_runtime::load_launch_history(&initial.data_directory).unwrap_or_else(|error| {
            log::warn!(target: "Library", "Couldn't read launch history: {error}");
            jinnxd_host::LaunchHistory::default()
        });
    let result = jinnxd_host::run_frontend(
        options,
        jinnxd_host::frontend::Frontend {
            starting,
            assets,
            library: jinnxd_host::ui::Library::new(vec![], vec![]).with_launch_history(history),
            input: initial.input,
            services: Some(services.port()),
            applets: Some(applets),
            launch: Arc::new(move |entry, application_id| context.job(entry, None, application_id)),
            prepare_shaders: Some(Arc::new(move |part| shader_context.shader_job(part))),
        },
    )
    .map_err(|error| error.to_string());
    drop(services);
    drop(controllers);
    let capture_shutdown = screenshots
        .shutdown()
        .map_err(|error| format!("screenshots: {error}"));
    drop(screenshots);
    drop(host_logs);
    let log_shutdown = logger
        .shutdown()
        .map_err(|error| format!("logging: {error}"));
    result.and(capture_shutdown).and(log_shutdown)?;
    if capture_requested {
        if let Some(error) = capture_status.error.lock().unwrap().take() {
            return Err(format!("screenshot: {error}"));
        }
        if !capture_status.submitted.load(Ordering::Acquire) {
            return Err("no guest frame was available for capture".into());
        }
    }
    Ok(())
}

#[cfg(all(test, feature = "test-support"))]
mod frontend_tests {
    use super::*;
    use jinnxd_content::GuestTarget;
    use jinnxd_host::{
        frontend::Frontend,
        test_support::{self, Notice},
        ui::{Entry, Library},
    };
    use std::{sync::mpsc::Receiver, time::Duration};

    /// The NRO's last instruction, at its entry.
    const EXIT_PROCESS: u32 = 0xd40000e1;
    /// `b .`: the guest runs until it is stopped.
    const SPIN: u32 = 0x14000000;

    /// Writes a minimal NRO whose code branches to `last`. Its module ID is
    /// `last` too, so caches keyed by it tell the programs apart.
    fn write_minimal_nro(path: &Path, last: u32) {
        let mut bytes = vec![0; 0x3000];
        bytes[0x10..0x14].copy_from_slice(b"NRO0");
        for (offset, value) in [
            (0, 0x14000020u32),
            (0x18, 0x3000),
            (0x20, 0),
            (0x24, 0x1000),
            (0x28, 0x1000),
            (0x2c, 0x1000),
            (0x30, 0x2000),
            (0x34, 0x1000),
            (0x40, last),
            (0x80, last),
        ] {
            bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }
        std::fs::write(path, bytes).unwrap();
    }

    #[test]
    fn saved_ui_settings_reach_shell_and_next_guest() {
        use crate::frontend_services::{ServiceHost, ServiceOptions};
        use serde_json::json;
        let root = std::env::temp_dir().join(format!("jinnxd-ui-reopen-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let mut config = crate::config::Config::default();
        config.paths.data_directory = Some(root.join("data"));
        let options = || ServiceOptions {
            config: config.clone(),
            config_path: None,
            overrides: vec![("paths.data_directory".into(), json!(root.join("data")))],
            directories: Vec::new(),
            controllers: None,
            start: None,
        };
        let services = ServiceHost::start(options()).unwrap();
        let store = services.config_store();
        let mut draft = store.begin().unwrap();
        store.edit(&mut draft, "window.width", json!(960)).unwrap();
        store
            .edit(&mut draft, "input.enable_mouse", json!(true))
            .unwrap();
        store
            .edit(&mut draft, "presentation.vsync", json!(false))
            .unwrap();
        store
            .edit(&mut draft, "audio.backend", json!("dummy"))
            .unwrap();
        store.commit(&draft).unwrap();
        drop(services);
        let services = ServiceHost::start(options()).unwrap();
        let effective = services.config_store().effective().unwrap();
        assert_eq!(effective.host_options().width, 960);
        assert!(!effective.host_options().vsync);
        assert!(effective.runtime_options().unwrap().input.enable_mouse);
        let path = root.join("minimal.nro");
        write_minimal_nro(&path, EXIT_PROCESS);
        let mut logger = Logger::new(effective.logging.clone()).unwrap();
        let mut screenshots = ScreenshotWriter::new(Arc::new(|_, _| {})).unwrap();
        let context = Arc::new(FrontendContext {
            launcher: services.launcher(),
            applets: jinnxd_host::frontend::applets::InteractiveApplets::new(),
            log: logger.handle(),
            screenshots: screenshots.sink(),
            capture_status: Arc::default(),
            capture_path: None,
        });
        let entry = Entry {
            path,
            application_id: 0,
            name: "Minimal fixture".into(),
            publisher: String::new(),
            display_version: String::new(),
            file_size: 0x3000,
            own_update: false,
            target: GuestTarget::Nx1,
            facts: Default::default(),
        };
        let prepared = context.job(entry.clone(), None, None)(Arc::default()).unwrap();
        assert!(prepared.input.config.enable_mouse);
        assert!(!prepared.presentation.as_ref().unwrap().vsync);
        drop(prepared);
        let mut draft = services.config_store().begin().unwrap();
        services
            .config_store()
            .edit(&mut draft, "presentation.vsync", json!(true))
            .unwrap();
        services.config_store().commit(&draft).unwrap();
        let prepared = context.job(entry, None, None)(Arc::default()).unwrap();
        assert!(prepared.presentation.as_ref().unwrap().vsync);
        drop(prepared);
        drop(context);
        drop(services);
        screenshots.shutdown().unwrap();
        logger.shutdown().unwrap();
        std::fs::remove_dir_all(root).unwrap();
    }

    /// Runs the frontend with the real services, runtime and renderer on a
    /// library of the one game `entry`, with its data directory at
    /// `root/data` and the dummy audio backend. `check` gets the controls
    /// once the library shows and the window has focus; the frontend closes
    /// when it returns.
    pub(super) fn run_real_frontend(
        root: &Path,
        entry: Entry,
        check: impl FnOnce(&test_support::Control, &Receiver<Notice>) + Send + 'static,
    ) {
        let mut config = crate::config::Config::default();
        config.paths.data_directory = Some(root.join("data"));
        config.audio.backend = crate::config::AudioBackend::Dummy;
        let initial = config.runtime_options().unwrap();
        let mut logger = Logger::new(config.logging.clone()).unwrap();
        let mut screenshots = ScreenshotWriter::new(Arc::new(|path, error| {
            panic!("{}: {error}", path.display())
        }))
        .unwrap();
        let services = crate::frontend_services::ServiceHost::start(
            crate::frontend_services::ServiceOptions {
                config: config.clone(),
                config_path: None,
                overrides: vec![(
                    "paths.data_directory".into(),
                    serde_json::json!(root.join("data")),
                )],
                directories: Vec::new(),
                controllers: None,
                start: None,
            },
        )
        .unwrap();
        let applets = jinnxd_host::frontend::applets::InteractiveApplets::new();
        let context = Arc::new(FrontendContext {
            launcher: services.launcher(),
            applets: applets.clone(),
            log: logger.handle(),
            screenshots: screenshots.sink(),
            capture_status: Arc::default(),
            capture_path: None,
        });
        let assets = std::env::var_os("JINNXD_UI_TEST_ASSETS")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../assets/ui")
            });
        jinnxd_host::test_support::run_frontend(
            jinnxd_host::Options {
                width: 640,
                height: 360,
                validation: std::env::var_os("JINNXD_UI_TEST_VALIDATION")
                    .is_none_or(|value| value != "0"),
                ..Default::default()
            },
            Frontend {
                starting: false,
                assets,
                input: initial.input,
                library: Library::new(vec![entry], vec![]),
                services: None,
                applets: Some(applets),
                launch: Arc::new(move |entry, application_id| {
                    context.job(entry, None, application_id)
                }),
                prepare_shaders: None,
            },
            move |control, notices| {
                let deadline = std::time::Instant::now() + Duration::from_secs(30);
                loop {
                    let left = deadline.saturating_duration_since(std::time::Instant::now());
                    match notices.recv_timeout(left) {
                        Ok(Notice::FrontendPhase {
                            phase: "library", ..
                        }) => break,
                        Ok(_) => {}
                        Err(_) => panic!("real runtime frontend watchdog: no library"),
                    }
                }
                control.focus(true);
                check(&control, &notices);
                control.stop();
            },
        )
        .unwrap();
        screenshots.shutdown().unwrap();
        logger.shutdown().unwrap();
    }

    /// Launches end on the frontend's one renderer however they end: the
    /// game exits, or B stops it while it prepares, just after it attached or
    /// while it runs. Each session's threads end with it.
    #[test]
    #[ignore = "requires native WSI, shader objects, native UI assets and validation layers"]
    fn frontend_start_stop_cycles_end_cleanly() {
        const CYCLES: usize = 16;
        let root = std::env::temp_dir().join(format!("jinnxd-ui-runtime-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("minimal.nro");
        let guest = path.clone();
        let entry = Entry {
            path,
            application_id: 0,
            name: "Actual minimal guest".into(),
            publisher: String::new(),
            display_version: "1".into(),
            file_size: 0x3000,
            own_update: false,
            target: GuestTarget::Nx1,
            facts: Default::default(),
        };
        run_real_frontend(&root, entry, move |control, notices| {
            // Adds the phases that come to `seen` until `done` holds, or
            // `limit` passes: whether `done` holds.
            let until =
                |seen: &mut Vec<&'static str>, limit: Duration, done: &dyn Fn(&[&str]) -> bool| {
                    let deadline = std::time::Instant::now() + limit;
                    while !done(seen) {
                        if std::time::Instant::now() >= deadline {
                            return false;
                        }
                        if let Ok(Notice::FrontendPhase { phase, .. }) =
                            notices.recv_timeout(Duration::from_millis(100))
                        {
                            seen.push(phase);
                        }
                    }
                    true
                };
            let watchdog = Duration::from_secs(30);
            let expect = |seen: &mut Vec<&'static str>, done: &dyn Fn(&[&str]) -> bool| {
                assert!(
                    until(seen, watchdog, done),
                    "real runtime frontend watchdog; phases {seen:?}"
                );
            };
            // A launch B cancelled before it attached ends with its
            // preparation; any other with its session too.
            let ended = |seen: &[&str]| {
                let has = |phase| seen.contains(&phase);
                has("preparation_cleaned") && (has("cancelled") || has("retired") && has("library"))
            };
            for cycle in 0..CYCLES {
                let mut seen = Vec::new();
                let exits = cycle % 4 == 0;
                write_minimal_nro(&guest, if exits { EXIT_PROCESS } else { SPIN });
                control.frontend_confirm();
                match cycle % 4 {
                    0 => {}
                    // While it prepares, or as it attaches.
                    1 => expect(&mut seen, &|seen| seen.contains(&"preparing")),
                    2 => expect(&mut seen, &|seen| seen.contains(&"attached")),
                    _ => {
                        expect(&mut seen, &|seen| seen.contains(&"attached"));
                        std::thread::sleep(Duration::from_millis(300));
                    }
                }
                // The menu drops a press that comes as a screen changes,
                // so B repeats while the spinning game shows no stop. B
                // over the library would close the frontend.
                if !exits {
                    let stopping =
                        |seen: &[&str]| seen.contains(&"cancelled") || seen.contains(&"retired");
                    for _ in 0..10 {
                        control.frontend_back();
                        if until(&mut seen, Duration::from_secs(3), &stopping) {
                            break;
                        }
                    }
                }
                expect(&mut seen, &ended);
                let threads: Vec<String> = std::fs::read_dir("/proc/self/task")
                    .unwrap()
                    .filter_map(|task| {
                        std::fs::read_to_string(task.unwrap().path().join("comm")).ok()
                    })
                    .collect();
                for name in ["Preparation", "MainLoop", "GPU.MainThread"] {
                    assert!(
                        !threads.iter().any(|thread| thread.trim_end() == name),
                        "cycle {cycle}: {name} outlived its session"
                    );
                }
            }
        });
        std::fs::remove_dir_all(root).unwrap();
    }
}

#[cfg(all(test, feature = "test-support"))]
#[path = "runtime_launch/frontend_native.rs"]
mod frontend_native;

#[cfg(all(test, feature = "test-support"))]
#[path = "runtime_launch/lifecycle_guest_tests.rs"]
mod lifecycle_guest_tests;

#[cfg(test)]
#[path = "runtime_launch/intro_setting_tests.rs"]
mod intro_setting_tests;
