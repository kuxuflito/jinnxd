use crate::{
    Error, Result, RuntimeOptions, RuntimeProviders, SessionControl, SessionEvent, SessionState,
    control::Request,
    cpu::GuestExecution,
    services::{Composition, compose},
};
use jinnxd_catalog::{
    ContentLoader, ExecutableModule, LaunchContent, LaunchOptions, SelectionStore,
};
use jinnxd_content::keys::KeySet;
use jinnxd_cpu::dispatch::load_state::PtcLoadingState;
use jinnxd_gpu::NativeEngineExecutor;
use jinnxd_host::{
    ActiveGpuPath, AttachFailure, AttachResult, GuestLifecycle, GuestNative, GuestRuntime,
    LaunchedGame, LoadStage,
    frontend::{GuestInput, ShellGuestControl},
    native_input::NativeInput,
};
use jinnxd_kernel::{
    PreparationLimits, PreparationOptions, ProcessConfig, ProcessMemoryInput, ProcessRegistry,
};
use std::{
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
    path::PathBuf,
    sync::{
        Arc, Weak,
        atomic::{AtomicBool, Ordering},
    },
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LaunchMode {
    #[default]
    Run,
    PrecompileCpu,
    PrewarmShaders,
}

/// Whether the headless shader compiler enables Vulkan validation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShaderValidation {
    Enabled,
    Disabled,
}

#[derive(Clone)]
pub struct LaunchRequest {
    pub path: PathBuf,
    pub mode: LaunchMode,
    pub options: LaunchOptions,
    pub arguments: Option<String>,
    pub romfs: Option<PathBuf>,
    pub release_shader_scan: Option<PathBuf>,
    /// What the program that asked for this launch stored for it.
    opened_users: jinnxd_services::application::StoredOpenedUsers,
}
impl LaunchRequest {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            mode: LaunchMode::Run,
            options: LaunchOptions::default(),
            arguments: None,
            romfs: None,
            release_shader_scan: None,
            opened_users: Default::default(),
        }
    }
    pub fn transition(&self, transition: crate::ProgramRequest) -> Result<Self> {
        let mut request = self.clone();
        match transition.kind {
            0 => {
                request.options.program_index = transition.value as u8;
                request.release_shader_scan = None;
            }
            2 => {}
            _ => return Err(Error::new("program transition", "unsupported program kind")),
        }
        request.opened_users = transition.opened_users;
        Ok(request)
    }
}
/// A prepared session owns every guest subsystem before the host creates its
/// window. Attachment transfers that ownership to the presentation lifecycle.
pub struct Session {
    options: RuntimeOptions,
    providers: RuntimeProviders,
    request: LaunchRequest,
    composition: Option<Composition>,
    control: SessionControl,
    launch: Arc<LaunchContent>,
    pid: u64,
    gpu_path: ActiveGpuPath,
    awaiting_launch_confirmation: bool,
    cpu: Option<GuestExecution>,
    closed: bool,
    attached: bool,
    volume_before_mute: Option<f32>,
    debugger: Option<crate::debugger::RuntimeDebugger>,
    static_programs: Option<PathBuf>,
    cache_lock: Option<std::fs::File>,
    save_access: Option<jinnxd_filesystem::SaveAccess>,
    extra_save_access: Option<jinnxd_filesystem::SaveAccess>,
    /// The process's render scale, which the main loop's actions change.
    render_scale: Option<jinnxd_gpu::RenderScale>,
    /// The attached GPU's readiness, which guest code waits for before it runs.
    gpu_ready: Option<Arc<jinnxd_kernel::GpuReady>>,
    /// The GPU memory held for the title while it runs.
    title_memory: Option<jinnxd_vulkan::TitleMemory>,
    /// The prewarm's progress, which the main loop polls.
    shader_status: Option<jinnxd_gpu::shader_session::ShaderSessionStatus>,
    cache_activity: crate::cache_activity::SessionCacheActivity,
    /// Forwards the CPU code cache's startup progress to the frontend.
    load_progress: Option<jinnxd_cpu::dispatch::load_state::LoadSubscription>,
    pending_package_error: Option<Error>,
    /// The session's claim on the proof about the game's code.
    call_flags: jinnxd_cpu::dispatch::call_flags::ProofClaim,
    kernel: Weak<jinnxd_kernel::KernelRegistry>,
    /// Last, so that every other field has dropped its guest memory first.
    guest_memory: UnclaimedGuestMemory,
}
/// What gives the guest memory back. The teardown owner of an attached
/// session takes it; a session dropped with it releases the memory itself.
struct UnclaimedGuestMemory(Option<jinnxd_kernel::GuestMemoryRelease>);
impl Drop for UnclaimedGuestMemory {
    fn drop(&mut self) {
        if let Some(guest_memory) = self.0.take() {
            guest_memory.release();
        }
    }
}
enum ProcessLoad {
    Created { pid: u64 },
    Failed(Error),
}
struct ShellControl {
    control: SessionControl,
    nfc: Option<Arc<jinnxd_services::nfc::NfcState>>,
}
impl ShellGuestControl for ShellControl {
    fn amiibo(&self) -> Option<Arc<jinnxd_services::nfc::NfcState>> {
        self.nfc.clone()
    }
    fn request_pause(&self, paused: bool) -> jinnxd_vulkan::Result<()> {
        ShellGuestControl::request_pause(&self.control, paused)
    }
    fn request_stop(&self) {
        ShellGuestControl::request_stop(&self.control);
    }
    fn request_restart(&self) {
        ShellGuestControl::request_restart(&self.control);
    }
    fn turbo(&self) -> bool {
        ShellGuestControl::turbo(&self.control)
    }
}
impl Session {
    pub fn prepare(
        mut options: RuntimeOptions,
        mut request: LaunchRequest,
        mut providers: RuntimeProviders,
    ) -> Result<Self> {
        validate(&options)?;
        if providers.application.is_none() {
            let application = Arc::new(crate::ApplicationState::new(
                crate::application_state_options(&options),
            ));
            if providers.romfs_mods.is_none() {
                providers.romfs_mods = Some(application.romfs_mods());
            }
            if providers.nro_patches.is_none() {
                providers.nro_patches = Some(application.nro_patches());
            }
            providers.application = Some(application);
        }
        request.options.language = title_language(options.system.language_index);
        request.options.integrity = options.system.integrity;
        let keys = if let Some(keys) = providers.keys.take() {
            keys
        } else {
            load_keys(&options)?
        };
        let selections = providers
            .selections
            .take()
            .unwrap_or_else(|| SelectionStore::new(options.data_directory.join("games")));
        let mut loader = ContentLoader::new(keys, selections);
        if let Some(monitor) = providers.decompression.take() {
            loader.set_decompression_monitor(monitor);
        }
        if let Some(overrides) = providers.selection_overrides.take() {
            loader.set_selection_overrides(overrides);
        }
        let mut program_index_map = Vec::new();
        let mut prepared_saves = None;
        let mut save_access = None;
        let mut application_guard = ApplicationPreparation(providers.application.clone());
        let can_retry_exefs = !request.path.is_dir()
            && request.path.extension().is_some_and(|extension| {
                extension.eq_ignore_ascii_case("nsp") || extension.eq_ignore_ascii_case("pfs0")
            });
        let mut retried_exefs = false;
        let is_unpacked = request.path.is_dir();
        let mut pending_package_error = None;
        let content = if is_unpacked {
            let exefs = loader
                .open_unpacked(&request.path)
                .map_err(|e| Error::content(&e))?;
            require_supported_target(exefs.target())?;
            if let Some(hooks) = &providers.application {
                hooks.collect_mods(exefs.program_id(), loader.add_on_content(), false)?;
            }
            save_access = crate::save_data::prepare_save_access(
                &options,
                &providers,
                request.mode,
                exefs.program_id(),
            )?;
            prepared_saves = crate::save_data::ensure_unpacked_save_data(
                &options,
                &mut providers,
                exefs.program_id(),
                exefs.target(),
            )?;
            exefs.prepare(None, request.options)
        } else {
            loader.prepare_with_registration(&request.path, request.options, |package, keys| {
                program_index_map =
                    jinnxd_catalog::program_index_map(package, keys, request.options)?;
                Ok(())
            })
        };
        let mut launch = match content {
            Err(error) if can_retry_exefs && error.package_failure().is_some() => {
                if is_try_load_failure(&error) {
                    pending_package_error = Some(Error::content(&error));
                }
                retried_exefs = true;
                prepare_exefs_retry(&loader, &request, &providers).map_err(|error| {
                    pending_package_error
                        .take()
                        .filter(|original| original.kind == crate::ErrorKind::MissingKey)
                        .unwrap_or(error)
                })?
            }
            Err(error) => {
                let try_load_failure = is_try_load_failure(&error);
                let error = Error::content(&error);
                if try_load_failure {
                    log_try_load_failure(&error);
                }
                return Err(error);
            }
            Ok(launch) => launch,
        };
        require_supported_target(launch.target())?;
        // Kernel pools, SPL, process layout and limits all read this resolved size.
        options.system.memory = options.system.memory.for_target(launch.target());
        if jinnxd_catalog::ContentFormat::of(&request.path)
            == Some(jinnxd_catalog::ContentFormat::Nup)
        {
            program_index_map = vec![jinnxd_catalog::ProgramIndexMapEntry {
                program_id: launch.program_id,
                main_program_id: launch.application_id,
                program_index: launch.program_index,
            }];
            if launch.control.is_empty() {
                log::warn!(
                    target: "Loader",
                    "NUP {} has no control data; the application runs with empty control properties",
                    request.path.display()
                );
            }
        }
        if !retried_exefs && let Some(hooks) = &providers.application {
            if !request.path.is_dir() && !launch.homebrew {
                hooks.collect_mods(launch.program_id, &launch.add_on_content, true)?;
            }
            hooks.prepare(&mut launch, request.options)?;
        }
        // Applies before any process.
        let call_flags =
            jinnxd_cpu::dispatch::call_flags::session().configure(options.cpu.call_flag_elision);
        let platform = jinnxd_kernel::GuestPlatform::for_target(launch.target());
        let registry = ProcessRegistry::configured(options.system.memory, platform)
            .map_err(|e| Error::new("kernel startup", e))?;
        let kernel = Arc::downgrade(&registry.kernel);
        let guest_memory = registry.kernel.guest_memory_release();
        let registry = Arc::new(std::sync::Mutex::new(registry));
        let control = SessionControl::new(
            registry.clone(),
            providers.application.clone(),
            providers.event_sink.clone(),
            options.audio.volume,
            platform.counter_frequency(),
        );
        if !is_unpacked {
            save_access = crate::save_data::prepare_save_access(
                &options,
                &providers,
                request.mode,
                launch.application_id,
            )?;
        }
        let composition = match compose(
            &mut options,
            &mut providers,
            &control,
            &launch,
            loader.keys().clone(),
            request.options,
            prepared_saves,
        ) {
            Ok(composition) => composition,
            Err(error) => {
                control.fail(error.clone());
                return Err(error);
            }
        };
        // The composed services own the registry, so it ends with a session
        // that fails below.
        drop(registry);
        let cache_lock =
            crate::prepared_files::lock_cache_for_session(&options, launch.program_id)?;
        let mut session = Self {
            options,
            providers,
            request,
            composition: Some(composition),
            control,
            launch: Arc::new(launch),
            pid: 0,
            gpu_path: ActiveGpuPath::Emulated,
            awaiting_launch_confirmation: false,
            cpu: None,
            closed: false,
            attached: false,
            volume_before_mute: None,
            debugger: None,
            static_programs: None,
            cache_lock,
            save_access,
            extra_save_access: None,
            render_scale: None,
            gpu_ready: None,
            title_memory: None,
            shader_status: None,
            cache_activity: Default::default(),
            load_progress: None,
            pending_package_error,
            call_flags,
            kernel,
            guest_memory: UnclaimedGuestMemory(Some(guest_memory)),
        };
        application_guard.0 = None;
        session.register_program_index_map(&program_index_map);
        let launch = Arc::get_mut(&mut session.launch).expect("unshared prepared launch");
        let mut loaded = Self::try_create_process(
            &session.options,
            &session.request,
            &session.providers,
            &session.control,
            launch,
            session.composition.as_ref(),
        );
        log_nca_romfs_result(is_unpacked, &session.launch, &loaded);
        if can_retry_exefs && !retried_exefs && matches!(&loaded, Ok(ProcessLoad::Failed(_))) {
            let launch = prepare_exefs_retry(&loader, &session.request, &session.providers)?;
            if launch.application_id != session.launch.application_id {
                session.save_access = crate::save_data::prepare_save_access(
                    &session.options,
                    &session.providers,
                    session.request.mode,
                    launch.application_id,
                )?;
            }
            if launch.program_id != session.launch.program_id {
                session.cache_lock = crate::prepared_files::lock_cache_for_session(
                    &session.options,
                    launch.program_id,
                )?;
            }
            let composition = session.composition.as_ref().expect("composed services");
            composition
                .filesystem
                .initialize_application(&launch)
                .map_err(|e| Error::service("application filesystem", e))?;
            session.launch = Arc::new(launch);
            loaded = Self::try_create_process(
                &session.options,
                &session.request,
                &session.providers,
                &session.control,
                Arc::get_mut(&mut session.launch).expect("unshared retry launch"),
                Some(composition),
            );
        }
        let pid = match loaded {
            Ok(ProcessLoad::Created { pid }) => pid,
            Ok(ProcessLoad::Failed(mut error)) => {
                if let Some(original) = session.pending_package_error.take() {
                    log_try_load_failure(&original);
                    if original.kind == crate::ErrorKind::MissingKey {
                        error = original;
                    }
                }
                session.control.fail(error.clone());
                return Err(error);
            }
            Err(error) => {
                session.control.fail(error.clone());
                return Err(error);
            }
        };
        session.pid = pid;
        if let Err(error) = session.publish_process() {
            session.control.fail(error.clone());
            return Err(error);
        }
        if session.reports_cache_activity()
            && session.options.cpu.persistent_cache
            && let Some(engine) = session
                .control
                .registry()?
                .lock()
                .unwrap()
                .process(pid)
                .and_then(|process| process.cpu_engine())
            && !engine.debugging()
        {
            session.cache_activity.observe_cpu(engine);
        }
        session.static_programs = if !session.options.gpu.shader_cache {
            None
        } else {
            let path = || {
                session
                    .request
                    .release_shader_scan
                    .clone()
                    .unwrap_or_else(|| {
                        crate::preparation::static_program_path(
                            &session.launch,
                            &session.options.data_directory,
                        )
                    })
            };
            match session.request.mode {
                LaunchMode::PrewarmShaders => {
                    crate::preparation::scan_romfs(&session.launch, path())?
                }
                LaunchMode::Run => Some(path()).filter(|path| path.is_file()),
                LaunchMode::PrecompileCpu => None,
            }
        };
        if guest_debugger(&session.options, &session.request) {
            session.debugger = Some(
                crate::debugger::RuntimeDebugger::start(
                    session.control.clone(),
                    session.pid,
                    !session.launch.metadata.view().is_64_bit(),
                    &session.options.debugger,
                )
                .map_err(|error| Error::new("debugger startup", error))?,
            );
        }
        session.control.transition(SessionState::Prepared);
        Ok(session)
    }
    /// The precompile action without a window: the first guest thread
    /// runs the CPU precompile pass instead of the guest. Its Precompiled
    /// report ends the session as a window close does: the guest thread only
    /// reports it, and this thread stops the session. Setting `interrupt`
    /// stops the session as the report does.
    pub fn precompile_cpu(&mut self, interrupt: &AtomicBool) -> Result<()> {
        self.precompile_cpu_until(|_, _| {}, interrupt)
    }
    /// Prepares and flushes shader objects on a Vulkan device without a window.
    pub fn prewarm_shaders(
        &mut self,
        validation: ShaderValidation,
        required_device: Option<&str>,
        interrupt: &AtomicBool,
    ) -> Result<String> {
        if self.closed
            || self.attached
            || self.cpu.is_some()
            || self.request.mode != LaunchMode::PrewarmShaders
        {
            return Err(Error::new(
                "shader preparation",
                "a prepared shader prewarm launch is required",
            ));
        }
        let preparation = self.prewarm_shaders_on_device(validation, required_device, interrupt);
        let shutdown = self.shutdown();
        match preparation {
            Ok(summary) => shutdown.map(|()| summary),
            Err(error) => Err(error),
        }
    }

    fn prewarm_shaders_on_device(
        &self,
        validation: ShaderValidation,
        required_device: Option<&str>,
        interrupt: &AtomicBool,
    ) -> Result<String> {
        use jinnxd_gpu::shader_session::{PrewarmMode, ShaderSessionState};
        use jinnxd_vulkan::compute::{CompileLimits, ComputeCompiler};

        let error = |cause: jinnxd_vulkan::Error| Error::new("shader preparation", cause);
        if !self.options.gpu.shader_cache {
            return Err(Error::new(
                "shader preparation",
                "the shader cache is disabled",
            ));
        }
        let hooks = self.providers.application.as_ref().ok_or_else(|| {
            Error::new(
                "shader preparation",
                "no application shader cache is configured",
            )
        })?;
        let (device, _queue) = crate::prepared_files::open_shader_device(
            self.options.gpu.device.clone(),
            required_device,
            validation,
        )
        .map_err(error)?;
        let gpu_path = self.prepared_gpu_path(&device)?;
        let translation = self.translation_target(gpu_path, &device);
        let compiler =
            Arc::new(ComputeCompiler::new(device, CompileLimits::default()).map_err(error)?);
        let mut shaders = hooks
            .shader_session(
                &self.launch,
                compiler.clone(),
                self.static_programs.clone(),
                PrewarmMode::Prepare,
                translation,
            )?
            .ok_or_else(|| {
                Error::new(
                    "shader preparation",
                    "no application shader cache is configured",
                )
            })?;
        shaders.initialize(|| interrupt.load(Ordering::Acquire));
        compiler.shutdown_shared();
        shaders.shutdown().map_err(error)?;
        let progress = shaders.status().poll();
        if interrupt.load(Ordering::Acquire) || progress.state == ShaderSessionState::Cancelled {
            return Err(Error::new("shader preparation", "cancelled"));
        }
        if let Some(cause) = progress.last_error.as_deref() {
            return Err(Error::new("shader preparation", cause));
        }
        Ok(preparation_summary(&progress))
    }

    /// The GPU path a launch that plays would bind on `device`, for preparing shaders without a
    /// window, where nothing binds.
    fn prepared_gpu_path(&self, device: &Arc<jinnxd_vulkan::Device>) -> Result<ActiveGpuPath> {
        let process = self.control.registry()?.lock().unwrap().process(self.pid);
        let Some(process) = process else {
            return Ok(ActiveGpuPath::Emulated);
        };
        let requested = self.options.gpu.gpu_path;
        match jinnxd_nvn::selects(&process, requested, device) {
            Ok(true) => Ok(ActiveGpuPath::Host),
            Ok(false) => Ok(ActiveGpuPath::Emulated),
            Err(error) => refused_host_driver(error, self.launch.target(), requested)
                .map_err(|error| Error::new("shader preparation", error)),
        }
    }
    /// The translations shaders are prepared and served for on `gpu_path` and `device`.
    fn translation_target(
        &self,
        gpu_path: ActiveGpuPath,
        device: &jinnxd_vulkan::Device,
    ) -> jinnxd_gpu::shader_session::TranslationTarget {
        use jinnxd_gpu::shader_session::TranslationTarget;
        match gpu_path {
            ActiveGpuPath::Emulated => TranslationTarget::Emulated,
            ActiveGpuPath::Host => TranslationTarget::HostDriver(jinnxd_nvn::prepared_translation(
                device,
                jinnxd_gpu::forced_anisotropy(self.options.gpu.max_anisotropy),
                self.options.gpu.task_stage,
            )),
        }
    }

    /// As `precompile_cpu`, calling `progress` with the units done and the
    /// units found so far while the pass runs. The total grows as the pass
    /// finds more code.
    pub fn precompile_cpu_reporting(
        &mut self,
        progress: impl Fn(u64, u64) + Send + Sync + 'static,
    ) -> Result<()> {
        self.precompile_cpu_until(progress, &AtomicBool::new(false))
    }
    fn precompile_cpu_until(
        &mut self,
        progress: impl Fn(u64, u64) + Send + Sync + 'static,
        interrupt: &AtomicBool,
    ) -> Result<()> {
        /// How often the wait for the session's stop checks for the pass's
        /// end.
        const PRECOMPILED_POLL: std::time::Duration = std::time::Duration::from_millis(10);
        if self.closed
            || self.attached
            || self.cpu.is_some()
            || self.request.mode != LaunchMode::PrecompileCpu
        {
            return Err(Error::new(
                "CPU precompile",
                "a prepared CPU precompile launch is required",
            ));
        }
        let engine = self
            .control
            .registry()?
            .lock()
            .unwrap()
            .process(self.pid)
            .and_then(|process| process.cpu_engine())
            .ok_or_else(|| Error::new("CPU precompile", "no native process was prepared"))?;
        let (precompiled, ended) = std::sync::mpsc::channel();
        let _precompiled = engine
            .load_state()
            .subscribe(Arc::new(move |state, done, total| {
                if state == PtcLoadingState::Precompiling {
                    progress(done as u64, total as u64);
                }
                if state == PtcLoadingState::Precompiled {
                    // The receiver lives until the session has stopped.
                    let (Ok(()) | Err(_)) = precompiled.send(());
                }
            }));
        engine.request_precompile();
        drop(engine);
        self.start_guest()?;
        let mut completed = false;
        let failure = loop {
            completed |= ended.try_recv().is_ok();
            if completed || interrupt.load(Ordering::Acquire) {
                self.control.stop();
            }
            let state = self.control.shared.state.lock().unwrap();
            if state.stop {
                break state.failure.clone();
            }
            drop(
                self.control
                    .shared
                    .changed
                    .wait_timeout(state, PRECOMPILED_POLL)
                    .unwrap(),
            );
        };
        let shutdown = self.shutdown();
        if let Some(failure) = failure {
            return Err(failure);
        }
        shutdown?;
        if interrupt.load(Ordering::Acquire) {
            return Err(Error::new("CPU precompile", "cancelled"));
        }
        if !completed && ended.try_recv().is_err() {
            return Err(Error::new(
                "CPU precompile",
                "the guest stopped before preparation completed",
            ));
        }
        Ok(())
    }
    pub fn control(&self) -> SessionControl {
        self.control.clone()
    }
    pub fn process_id(&self) -> u64 {
        self.pid
    }
    pub fn launch_content(&self) -> &Arc<LaunchContent> {
        &self.launch
    }
    /// Opens host input; call it on the main thread, which SDL requires.
    pub fn open_input(&self) -> Result<NativeInput> {
        let hid = self
            .composition
            .as_ref()
            .ok_or_else(|| Error::new("input", "session is closed"))?
            .hid
            .clone();
        let sink = Arc::new(crate::input::InputOwner {
            hid,
            control: self.control.clone(),
            hooks: self.providers.application.clone(),
        });
        NativeInput::open(sink, self.options.input.clone())
            .map_err(|e| Error::new("input startup", e))
    }
    /// The guest's input sink and configuration, for a frontend that attaches
    /// them to its already open host input.
    pub fn input_endpoint(&self) -> Result<GuestInput> {
        let hid = self
            .composition
            .as_ref()
            .ok_or_else(|| Error::new("input", "session is closed"))?
            .hid
            .clone();
        Ok(GuestInput {
            sink: Arc::new(crate::input::InputOwner {
                hid,
                control: self.control.clone(),
                hooks: self.providers.application.clone(),
            }),
            config: self.options.input.clone(),
        })
    }
    pub fn shell_control(&self) -> Arc<dyn ShellGuestControl> {
        Arc::new(ShellControl {
            control: self.control.clone(),
            nfc: self
                .composition
                .as_ref()
                .map(|composition| composition.nfc.clone()),
        })
    }
    fn apply_action(&mut self, action: jinnxd_host::HostAction) -> Result<()> {
        use jinnxd_host::HostAction;
        match action {
            HostAction::Pause(paused) => self.control.request_pause(paused)?,
            HostAction::Mute(muted) => self.set_mute(muted)?,
            HostAction::ToggleMute => self.toggle_mute()?,
            HostAction::VolumeDelta(delta) => self.change_volume(delta)?,
            HostAction::ResolutionScaleDelta(delta) => {
                let old = self.options.gpu.resolution_scale;
                let scale = if delta > 0 {
                    old % 4.0 + 1.0
                } else if delta < 0 {
                    (4.0 + old - 2.0) % 4.0 + 1.0
                } else {
                    old
                };
                self.render_scale
                    .as_ref()
                    .ok_or_else(|| Error::new("resolution scale", "the session is not attached"))?
                    .set(scale)
                    .map_err(|error| Error::new("resolution scale", error))?;
                self.options.gpu.resolution_scale = scale;
            }
            HostAction::ToggleVsync => {
                use crate::VsyncMode;
                self.options.system.vsync_mode = match self.options.system.vsync_mode {
                    VsyncMode::Switch => VsyncMode::Unbounded,
                    VsyncMode::Unbounded if self.options.system.enable_custom_vsync_interval => {
                        VsyncMode::Custom
                    }
                    VsyncMode::Unbounded | VsyncMode::Custom => VsyncMode::Switch,
                };
                self.control
                    .guest_control()
                    .set_vsync(self.options.system.vsync_mode != VsyncMode::Unbounded);
                self.update_pacing()?;
            }
            HostAction::RefreshRateDelta(delta) => {
                self.options.system.custom_refresh_rate = self
                    .options
                    .system
                    .custom_refresh_rate
                    .checked_add_signed(delta)
                    .filter(|rate| *rate != 0)
                    .ok_or_else(|| {
                        Error::new("refresh rate", "custom rate is outside the supported range")
                    })?;
                self.update_pacing()?;
            }
            HostAction::Turbo(enabled) => {
                self.control.shared.clock.set_scalar(if enabled {
                    self.options.system.tick_scalar
                } else {
                    100
                });
                self.control
                    .shared
                    .turbo
                    .store(enabled, std::sync::atomic::Ordering::Release);
                self.update_pacing()?;
            }
            HostAction::Capture => self.control.capture(),
            HostAction::DockedMode(docked) => {
                self.composition
                    .as_ref()
                    .ok_or_else(|| Error::new("operation mode", "session has stopped"))?
                    .operation_mode
                    .set_docked(docked);
                self.options.system.docked = docked;
            }
        }
        self.publish_game_modes();
        Ok(())
    }
    /// Applies a saved setting to the running game.
    fn apply_setting(&mut self, change: crate::SettingChange) -> Result<()> {
        use crate::SettingChange;
        match change {
            SettingChange::Volume(volume) if self.muted() => {
                self.volume_before_mute = Some(volume);
            }
            SettingChange::Volume(volume) => self.control.set_volume(volume)?,
            SettingChange::ResolutionScale(scale) => {
                // An unattached session sets the scale when it attaches.
                if let Some(render_scale) = &self.render_scale {
                    render_scale
                        .set(scale)
                        .map_err(|error| Error::new("resolution scale", error))?;
                }
                self.options.gpu.resolution_scale = scale;
            }
            SettingChange::Vsync { mode, host_vsync } => {
                self.options.system.vsync_mode = mode;
                self.control.guest_control().set_vsync(host_vsync);
                self.update_pacing()?;
            }
            SettingChange::CustomRefreshRate(rate) => {
                self.options.system.custom_refresh_rate = rate;
                self.update_pacing()?;
            }
        }
        self.publish_game_modes();
        Ok(())
    }
    /// Tells the host the GPU path, console mode, pacing and resolution scale applied.
    fn publish_game_modes(&self) {
        let system = &self.options.system;
        self.control
            .guest_control()
            .set_game_modes(jinnxd_host::GameModes {
                gpu_path: self.gpu_path,
                docked: system.docked,
                pacing: match system.vsync_mode {
                    _ if self
                        .control
                        .shared
                        .turbo
                        .load(std::sync::atomic::Ordering::Acquire) =>
                    {
                        jinnxd_host::FramePacing::Turbo(system.tick_scalar)
                    }
                    crate::VsyncMode::Switch => jinnxd_host::FramePacing::Switch,
                    crate::VsyncMode::Unbounded => jinnxd_host::FramePacing::Unbounded,
                    crate::VsyncMode::Custom => {
                        jinnxd_host::FramePacing::Custom(system.custom_refresh_rate)
                    }
                },
                resolution_scale: match self.gpu_path {
                    ActiveGpuPath::Emulated => self.options.gpu.resolution_scale,
                    ActiveGpuPath::Host => 1.0,
                },
            });
    }
    fn set_mute(&mut self, muted: bool) -> Result<()> {
        if muted {
            self.volume_before_mute = Some(self.control.volume());
            self.control.set_volume(0.0)
        } else if let Some(volume) = self.volume_before_mute {
            self.control.set_volume(volume)
        } else {
            Ok(())
        }
    }
    fn toggle_mute(&mut self) -> Result<()> {
        self.set_mute(self.control.volume() != 0.0)
    }
    /// Silent with a volume that the mute toggle restores.
    fn muted(&self) -> bool {
        self.control.volume() == 0.0 && self.volume_before_mute.is_some()
    }
    fn change_volume(&self, delta: f32) -> Result<()> {
        self.control
            .set_volume(((self.control.volume() + delta) * 100.0).round_ties_even() / 100.0)
    }
    fn update_pacing(&self) -> Result<()> {
        let system = &self.options.system;
        let hz = match system.vsync_mode {
            crate::VsyncMode::Switch => 60,
            crate::VsyncMode::Custom => u64::from(system.custom_refresh_rate),
            crate::VsyncMode::Unbounded => 1,
        };
        self.composition
            .as_ref()
            .ok_or_else(|| Error::new("display pacing", "session has stopped"))?
            .services
            .display
            .as_ref()
            .expect("composed display")
            .configure_pacing(
                hz,
                self.control.shared.clock.scalar(),
                system.vsync_mode == crate::VsyncMode::Unbounded,
            )
            .map_err(|error| Error::service("display pacing", error))
    }
    /// Starts the session's GPU on the native owners supplied by the host.
    /// A failure ends the session.
    pub fn attach(mut self, native: GuestNative) -> AttachResult {
        match self.attach_gpu(native) {
            Ok(runtime) => Ok(GuestRuntime {
                lifecycle: Some(Box::new(self)),
                ..runtime
            }),
            Err(error) => {
                let guest_memory = self.take_guest_memory_release();
                drop(self);
                Err(Box::new(AttachFailure {
                    error,
                    guest_memory,
                }))
            }
        }
    }
    /// The runtime of the attached GPU, without the session as its
    /// lifecycle.
    fn attach_gpu(&mut self, native: GuestNative) -> jinnxd_vulkan::Result<GuestRuntime> {
        if self.request.mode == LaunchMode::PrecompileCpu {
            return Err(jinnxd_vulkan::Error::Unsupported(
                "CPU precompile does not use a native window",
            ));
        }
        let processes = self.control.registry().map_err(host_error)?;
        if !native.control.same_owner(&self.control.guest_control()) {
            return Err(jinnxd_vulkan::Error::Message(
                "runtime and host controls do not share an owner".into(),
            ));
        }
        let program_replacements = self
            .providers
            .application
            .as_ref()
            .map(|hooks| hooks.program_replacements())
            .unwrap_or_default();
        let replacement_outcomes = Arc::<jinnxd_vulkan::compute::ReplacementOutcomes>::default();
        self.bind_gpu_path(
            native.renderer.device(),
            &program_replacements,
            &replacement_outcomes,
        )?;
        self.publish_game_modes();
        if self.request.mode == LaunchMode::Run {
            self.expect_launch_confirmation();
        }
        let shader_device = (self.reports_cache_activity()
            && self.gpu_path == ActiveGpuPath::Emulated)
            .then(|| native.renderer.device().clone());
        let translation = self.translation_target(self.gpu_path, native.renderer.device());
        let mut executor = self.create_executor(native.renderer, native.compiler)?;
        let memory = processes
            .lock()
            .unwrap()
            .process(self.pid)
            .and_then(|p| p.memory())
            .map(|m| m.retained_owner())
            .ok_or(jinnxd_vulkan::Error::Unsupported(
                "application memory is missing",
            ))?;
        let render_scale = executor.render_scale(memory.clone()).map_err(host_error)?;
        render_scale
            .set(self.options.gpu.resolution_scale)
            .map_err(host_error)?;
        self.render_scale = Some(render_scale);
        self.gpu_ready = Some(executor.gpu_ready());
        if self.request.mode == LaunchMode::Run
            && let Some(engine) = processes
                .lock()
                .unwrap()
                .process(self.pid)
                .and_then(|process| process.cpu_engine())
        {
            let guest = self.control.guest_control();
            self.load_progress = Some(engine.load_state().subscribe(Arc::new(
                move |state, done, total| {
                    if let Some(stage) = code_load_stage(state, done, total) {
                        guest.set_load_stage(stage);
                    }
                },
            )));
        }
        self.register_shader_session(
            &mut executor,
            memory,
            translation,
            shader_device,
            jinnxd_vulkan::compute::StageModules {
                modules: program_replacements.stage_modules(),
                outcomes: replacement_outcomes,
            },
        )?;
        let composition = self
            .composition
            .as_ref()
            .ok_or(jinnxd_vulkan::Error::Unsupported("closed session"))?;
        let display = composition
            .services
            .display
            .as_ref()
            .expect("composed display");
        composition
            .accounts
            .set_stored_opened_users(std::mem::take(&mut self.request.opened_users));
        self.attached = true;
        Ok(GuestRuntime {
            executor,
            frames: Box::new(display.frame_source()),
            statistics: display.statistics(),
            control: self.control.guest_control(),
            firmware: composition.installed_firmware.clone(),
            lifecycle: None,
        })
    }
    /// Binds the host driver, before the process's first thread, if the
    /// settings and the device allow it.
    fn bind_gpu_path(
        &mut self,
        device: &Arc<jinnxd_vulkan::Device>,
        program_replacements: &jinnxd_mods::ProgramReplacements,
        replacement_outcomes: &Arc<jinnxd_vulkan::compute::ReplacementOutcomes>,
    ) -> jinnxd_vulkan::Result<()> {
        let process = self
            .control
            .registry()
            .map_err(host_error)?
            .lock()
            .unwrap()
            .process(self.pid);
        if let Some(composition) = &self.composition
            && let Some(process) = process
        {
            let host = jinnxd_nvn::Host {
                gpu: &composition.services.gpu,
                device,
                display: composition.services.display.clone(),
                nv: composition.services.nv.clone(),
                gsv: composition.services.gsv.clone(),
                process_id: self.pid,
                forced_anisotropy: jinnxd_gpu::forced_anisotropy(self.options.gpu.max_anisotropy),
                program_replacements: program_replacements.clone(),
                replacement_outcomes: replacement_outcomes.clone(),
                task_stage: self.options.gpu.task_stage,
                gpu_time: self.options.gpu.gpu_time,
                large_level_conversion: self.options.gpu.large_level_conversion,
            };
            self.gpu_path = bind_host_driver(
                &process,
                self.launch.target(),
                self.options.gpu.gpu_path,
                &host,
            )?;
        }
        Ok(())
    }
    /// The executor of the session's GPU queue on the host's renderer.
    fn create_executor(
        &mut self,
        renderer: jinnxd_vulkan::gal::GalProducer,
        compiler: Arc<jinnxd_vulkan::compute::ComputeCompiler>,
    ) -> jinnxd_vulkan::Result<NativeEngineExecutor> {
        let queue = self
            .composition
            .as_mut()
            .ok_or(jinnxd_vulkan::Error::Unsupported("closed session"))?
            .gpu_queue
            .take()
            .ok_or(jinnxd_vulkan::Error::Unsupported(
                "the GPU queue already has an executor",
            ))?;
        if self.request.mode == LaunchMode::Run
            && let Some(directory) = self
                .providers
                .application
                .as_ref()
                .and_then(|hooks| hooks.title_cache_directory(&self.launch))
        {
            self.title_memory = hold_title_memory(&renderer, &directory);
        }
        let mut engine = self.options.gpu.engine;
        engine.architecture = match self.launch.target() {
            jinnxd_content::GuestTarget::Nx1 => jinnxd_gpu::GpuArchitecture::Maxwell,
            jinnxd_content::GuestTarget::Nx2 => jinnxd_gpu::GpuArchitecture::Ampere,
        };
        // The texture cache is bounded by the emulated DRAM size.
        engine.cache_budgets.emulated_memory_bytes = self.options.system.memory.size.bytes();
        let mut executor =
            NativeEngineExecutor::new_with_settings(queue, renderer, compiler, engine)
                .map_err(host_error)?;
        executor
            .set_sampler_anisotropy(self.options.gpu.max_anisotropy)
            .map_err(host_error)?;
        Ok(executor)
    }
    /// Gives the process at `memory` the application's shader cache, if it
    /// has one.
    fn register_shader_session(
        &mut self,
        executor: &mut NativeEngineExecutor,
        memory: jinnxd_kernel::RetainedProcessMemory,
        translation: jinnxd_gpu::shader_session::TranslationTarget,
        shader_device: Option<Arc<jinnxd_vulkan::Device>>,
        stage_modules: jinnxd_vulkan::compute::StageModules,
    ) -> jinnxd_vulkan::Result<()> {
        if let Some(hooks) = &self.providers.application
            && let Some(mut shaders) = hooks
                .shader_session(
                    &self.launch,
                    executor.shared_compiler(),
                    self.static_programs.clone(),
                    if self.request.mode == LaunchMode::PrewarmShaders {
                        jinnxd_gpu::shader_session::PrewarmMode::Prepare
                    } else {
                        jinnxd_gpu::shader_session::PrewarmMode::Stored
                    },
                    translation,
                )
                .map_err(host_error)?
        {
            shaders.set_stage_modules(stage_modules);
            if self.request.mode == LaunchMode::Run {
                let guest = self.control.guest_control();
                shaders.add_progress_handler(Arc::new(move |state, done, total| {
                    if let Some(stage) = shader_load_stage(state, done, total) {
                        guest.set_load_stage(stage);
                    }
                }));
            }
            self.shader_status = Some(shaders.status());
            if let Some(device) = shader_device {
                self.cache_activity.observe_shaders(&device);
            }
            executor
                .register_shader_session(memory, shaders)
                .map_err(host_error)?;
        }
        Ok(())
    }
    /// A failed loader result permits NSP's ExeFS retry. Faults from hooks
    /// or host setup propagate instead of entering that fallback.
    fn try_create_process(
        options: &RuntimeOptions,
        request: &LaunchRequest,
        providers: &RuntimeProviders,
        control: &SessionControl,
        launch: &mut LaunchContent,
        composition: Option<&Composition>,
    ) -> Result<ProcessLoad> {
        let firmware_version =
            composition.and_then(|composition| composition.firmware_version.as_deref());
        let processes = control.registry()?;
        if launch.exefs.is_some() {
            for module in &launch.modules {
                log::info!(target: "Loader", "Load: Loading {}...", module.name);
            }
        }
        let modules = std::mem::take(&mut launch.modules);
        let (names, images): (Vec<_>, Vec<_>) = modules
            .into_iter()
            .map(|module| (module.name, module.image))
            .unzip();
        let input = ProcessMemoryInput::application(
            &images,
            &launch.metadata.view(),
            launch.program_name.as_bytes(),
            launch.program_id,
            PreparationLimits {
                max_modules: 32,
                max_code_bytes: 2 << 30,
                max_metadata_bytes: 1 << 20,
            },
            PreparationOptions {
                large_memory: options.system.memory.size == jinnxd_kernel::MemorySize::GiB12,
                extra_alias_region: false,
                arguments: request.arguments.as_deref().map(str::as_bytes),
                ..Default::default()
            },
        );
        launch.modules = names
            .into_iter()
            .zip(images)
            .map(|(name, image)| ExecutableModule { name, image })
            .collect();
        let input = match input {
            Ok(input) => input,
            Err(error) => {
                if let jinnxd_kernel::PreparationError::Kernel(result) = &error {
                    if (launch.metadata.view().acid_flags() >> 2) & 0xf > 3 {
                        log::error!(target: "Loader", "LoadNsos: Process initialization failed due to invalid ACID flags.");
                    } else {
                        log_process_initialization_error(*result);
                    }
                    return Ok(ProcessLoad::Failed(Error::new(
                        "process preparation",
                        error,
                    )));
                }
                return Err(Error::new("process preparation", error));
            }
        };
        let mut registry = processes.lock().unwrap();
        let pid = match registry.create_application(
            input,
            ProcessConfig {
                process_id: 0,
                main_thread_id: 0,
                memory_limit: options.system.memory.size.bytes(),
                thread_limit: 608,
                tls_page_limit: u32::MAX,
                check_kernel_version: true,
                // Every NSO-based load may create code memory for a guest JIT; KIPs may not.
                allow_code_memory_for_jit: true,
            },
        ) {
            Ok(pid) => pid,
            Err(error) => {
                if let jinnxd_kernel::ProcessError::Kernel(result) = &error {
                    log_process_initialization_error(*result);
                    return Ok(ProcessLoad::Failed(Error::new("process creation", error)));
                }
                return Err(Error::new("process creation", error));
            }
        };
        let process = registry.process(pid).expect("created process");
        drop(registry);
        if let Some(memory) = process.memory() {
            for (index, module) in memory.modules().iter().enumerate() {
                log::info!(target: "Loader", "LoadNsos: Loading image {index} at 0x{:016x}...", module.base_address);
            }
        }
        process
            .configure_cpu(effective_cpu_options(
                &options.cpu,
                guest_debugger(options, request),
                launch.target(),
            ))
            .map_err(|e| Error::new("CPU configuration", e))?;
        GuestExecution::configure_background(control, &process)?;
        if let Some(hooks) = &providers.application {
            hooks.process_created(&process, launch, firmware_version)?;
        }
        Ok(ProcessLoad::Created { pid })
    }
    /// Registers the program index map of a package launch before the program
    /// loads; an empty map leaves FS unchanged.
    fn register_program_index_map(&self, entries: &[jinnxd_catalog::ProgramIndexMapEntry]) {
        if entries.is_empty() {
            return;
        }
        self.composition
            .as_ref()
            .expect("composed services")
            .filesystem
            .program_index_map()
            .reset(entries);
    }
    fn ensure_save_data(&mut self) -> Result<()> {
        let Some(application_id) = crate::save_data::launch_application_id(&self.launch) else {
            return Ok(());
        };
        // Save creation follows the final NPDM. An ExeFS mod can change its
        // program ID while the guest's program registration keeps the loader ID.
        if application_id != self.launch.application_id {
            self.extra_save_access = crate::save_data::prepare_save_access(
                &self.options,
                &self.providers,
                self.request.mode,
                application_id,
            )?;
        }
        let composition = self.composition.as_ref().expect("composed services");
        crate::save_data::ensure_save_data(
            &composition
                .filesystem
                .application_save_data(self.launch.target()),
            &composition.accounts,
            application_id,
            &self.launch.control,
        )
    }
    fn publish_process(&mut self) -> Result<()> {
        let composition = self.composition.as_ref().expect("composed services");
        composition
            .arp
            .register_application(
                self.pid,
                self.launch.program_id,
                self.launch.program_index,
                self.launch.control.as_bytes(),
            )
            .map_err(|e| Error::service("ARP registration", e))?;
        if self.launch.exefs.is_some() {
            composition
                .bcat_application_id
                .store(self.launch.program_id, std::sync::atomic::Ordering::Release);
            if self.launch.homebrew {
                composition.filesystem.set_xc2_menu_fix(
                    self.options.system.xc2_menu_softlock_fix
                        && matches!(
                            self.launch.metadata.view().program_id(),
                            0x0100_f340_0332_c000 | 0x0100_e950_0403_8000
                        ),
                );
            }
        }
        if self.request.path.is_dir()
            && let Some(path) = &self.request.romfs
        {
            let storage = jinnxd_filesystem::open_romfs_storage(path)
                .map_err(|e| Error::new("content launch", e))?;
            Arc::get_mut(&mut self.launch)
                .expect("unshared unpacked launch")
                .romfs = Some(storage);
        }
        composition
            .programs
            .register(self.pid, self.launch.clone(), true);
        if let Some(romfs) = &self.launch.romfs {
            composition
                .romfs
                .set(
                    self.pid,
                    jinnxd_filesystem::StorageReader::new(romfs.clone()),
                )
                .map_err(|e| Error::new("RomFS registration", e))?;
        }
        if !self.launch.source.is_dir() {
            self.ensure_save_data()?;
        }
        Ok(())
    }
    /// Starts the application's guest threads and opens their admission. After
    /// a failure the caller shuts the session down or drops it.
    fn start_guest(&mut self) -> Result<()> {
        let processes = self.control.registry()?;
        if self.control.shared.state.lock().unwrap().stop {
            return Ok(());
        }
        let execution =
            match GuestExecution::prepare(self.control.clone(), self.pid, self.gpu_ready.clone()) {
                Ok(execution) => execution,
                Err(error) => return Err(self.fail_start(error)),
            };
        let start = {
            let registry = processes.lock().unwrap();
            let process = registry.process(self.pid).expect("prepared process");
            // Admission is closed until startup returns and Loaded is published.
            process.start()
        };
        if let Err(error) = start {
            return Err(self.fail_start(Error::new("process start", error)));
        }
        self.pending_package_error = None;
        self.cpu = Some(execution);
        let paused = self.control.shared.state.lock().unwrap().paused;
        self.control.transition(if paused {
            SessionState::Paused
        } else {
            SessionState::Running
        });
        {
            let state = self.control.shared.state.lock().unwrap();
            if state.stop {
                return state.failure.clone().map_or(Ok(()), Err);
            }
        }
        log::info!(target: "Loader", "{}", application_loaded_message(
            self.launch.program_id,
            &self.launch.program_name,
            &self.launch.display_version,
            self.launch.metadata.view().is_64_bit(),
            self.composition.as_ref().and_then(|composition| composition.firmware_version.as_deref()),
        ));
        self.control.emit(SessionEvent::ApplicationLoaded {
            process_id: self.pid,
            program_id: self.launch.program_id,
            name: self.launch.program_name.clone(),
        });
        {
            let state = self.control.shared.state.lock().unwrap();
            if state.stop {
                return state.failure.clone().map_or(Ok(()), Err);
            }
        }
        if let Err(error) = self.control.poll_pause() {
            self.control.fail(error.clone());
            return Err(error);
        }
        let stopped = self.control.shared.state.lock().unwrap().stop;
        if !stopped {
            self.cpu.as_ref().unwrap().open_admission();
        }
        Ok(())
    }
    fn fail_start(&mut self, error: Error) -> Error {
        if let Some(original) = self.pending_package_error.take() {
            log_try_load_failure(&original);
        }
        self.control.fail(error.clone());
        error
    }
    /// Ends the guest and the services and joins their threads. A panic is
    /// passed on after what a thread that was not stopped may use has been
    /// leaked.
    pub fn shutdown(&mut self) -> Result<()> {
        if self.closed {
            return Ok(());
        }
        self.closed = true;
        match catch_unwind(AssertUnwindSafe(|| self.end_guest_and_services())) {
            Ok(result) => result,
            Err(panic) => {
                self.leak_for_running_threads();
                resume_unwind(panic)
            }
        }
    }
    /// Keeps what guest and service threads use when the session drops.
    fn leak_for_running_threads(&mut self) {
        std::mem::forget((
            self.debugger.take(),
            self.cpu.take(),
            self.composition.take(),
            self.cache_lock.take(),
            self.save_access.take(),
            self.extra_save_access.take(),
        ));
        // The drop would close the kernel and release the guest memory.
        self.kernel = Weak::new();
        self.guest_memory.0 = None;
    }
    fn end_guest_and_services(&mut self) -> Result<()> {
        self.retain_confirmed_launch();
        let registry_owner = self.control.registry()?;
        let processes = registry_owner.clone();
        self.control.stop();
        // The audio driver's pause event is set before the processes terminate:
        // a paused audio renderer stops only once the event is set.
        self.control.unpause_audio_renderer();
        let debugger_failure = self
            .debugger
            .as_mut()
            .and_then(|debugger| debugger.shutdown().err());
        self.debugger = None;
        let mut failure = debugger_failure.map(|error| Error::new("debugger shutdown", error));
        // Teardown order: the application terminates first, then SurfaceFlinger
        // prepares for exit, the HLE services terminate and the NV devices close;
        // the GPU is last because the layers and devices still use it.
        if let Some(cpu) = &mut self.cpu
            && let Err(error) = cpu.shutdown()
        {
            failure.get_or_insert(error);
        }
        self.cpu = None;
        let detached = {
            let mut registry = processes.lock().unwrap();
            registry
                .kernel
                .process_ids()
                .into_iter()
                .filter_map(|pid| registry.remove(pid))
                .collect::<Vec<_>>()
        };
        for process in detached {
            if let Err(error) = process.shutdown() {
                // An execution halt already delivered to the session needs no cleanup report.
                let reported = matches!(&error, jinnxd_kernel::ProcessError::Termination(halt)
                    if self.control.reported_process_halt(halt));
                if !reported {
                    failure.get_or_insert_with(|| Error::new("process shutdown", error));
                }
            }
            if let Some(error) = process.cpu_persistence_error() {
                log::warn!("CPU cache shutdown: {error}");
            }
        }
        self.cache_activity.stop_cpu();
        if let Some(composition) = &self.composition {
            composition.services.prepare_for_exit();
        }
        if let Some(hooks) = &self.providers.application
            && let Err(error) = hooks.shutdown()
        {
            failure.get_or_insert(error);
        }
        if let Some(composition) = &mut self.composition {
            if let Err(error) = composition.services.shutdown() {
                failure.get_or_insert(error);
            }
            composition.romfs.remove(self.pid);
            composition.programs.unregister(self.pid);
        }
        let remaining = processes.lock().unwrap().detach_all();
        if let Err(error) = remaining.shutdown() {
            failure.get_or_insert_with(|| Error::new("registry shutdown", error));
        }
        drop(remaining);
        // The console gives the stored users to the program the game asked
        // to start next. Only an attached session's game can have stored
        // any; the accounts may serve another game while a preparation ends.
        if let Some(composition) = &self.composition
            && self.attached
        {
            let users = composition.accounts.take_stored_opened_users();
            self.control.pass_opened_users(users);
        }
        self.composition = None;
        // The engines have stopped and closed their caches, the last readers
        // of the proof about the game's code.
        jinnxd_cpu::dispatch::call_flags::session().end_session(self.call_flags);
        self.title_memory = None;
        self.cache_lock = None;
        self.extra_save_access = None;
        self.save_access = None;
        let result = if let Some(error) = failure {
            self.control.fail(error.clone());
            Err(error)
        } else {
            if self.control.state() != SessionState::Failed {
                self.control.transition(SessionState::Stopped);
            }
            Ok(())
        };
        self.control.close_event_sink();
        result
    }
}
impl GuestLifecycle for Session {
    /// Host actions, the pause settle and the prewarm's progress, then the
    /// checks that end the session (`poll`).
    fn update(&mut self) -> jinnxd_vulkan::Result<bool> {
        self.retain_confirmed_launch();
        let requests: Vec<_> = self
            .control
            .shared
            .requests
            .lock()
            .unwrap()
            .drain(..)
            .collect();
        for request in requests {
            match request {
                Request::Host(action) => self.apply_action(action),
                Request::Setting(change) => self.apply_setting(change),
            }
            .map_err(host_error)?;
        }
        if !self.control.shared.state.lock().unwrap().stop {
            self.control.poll_pause().map_err(host_error)?;
            if self.request.mode == LaunchMode::PrewarmShaders {
                let progress = self.shader_status.as_ref().map(|status| status.poll());
                // A frontend shows each sample, the last one included.
                let guest = self.control.guest_control();
                if let Some(progress) = &progress {
                    guest.set_preparation_progress(jinnxd_host::ShaderProgress {
                        done: progress.static_programs.translated_programs as u64,
                        total: progress.static_programs.total_programs as u64,
                    });
                }
                match progress {
                    Some(progress)
                        if progress.state
                            == jinnxd_gpu::shader_session::ShaderSessionState::Initializing => {}
                    Some(progress) => {
                        if let Some(error) = &progress.last_error {
                            log::warn!("Shader preparation: {error}");
                        }
                        let summary = preparation_summary(&progress);
                        log::info!("{summary}");
                        guest.set_preparation_result(Ok(summary));
                        self.control.stop();
                    }
                    None => {
                        guest.set_preparation_result(Err(
                            "Shader preparation is unavailable: no application shader cache is configured."
                                .into(),
                        ));
                        log::warn!(
                            "Shader preparation requires a configured application shader cache"
                        );
                        self.control.stop();
                    }
                }
            }
        }
        self.poll()
    }
    fn start(&mut self) -> jinnxd_vulkan::Result<()> {
        self.control.registry().map_err(host_error)?;
        if self.closed || self.cpu.is_some() || !self.attached {
            return Err(jinnxd_vulkan::Error::Unsupported(
                "session cannot be started",
            ));
        }
        if self.request.mode == LaunchMode::PrewarmShaders {
            return Ok(());
        }
        self.start_guest().map_err(host_error)
    }
    fn shutdown(&mut self) -> jinnxd_vulkan::Result<()> {
        Session::shutdown(self).map_err(host_error)
    }
    fn take_guest_memory_release(&mut self) -> Option<jinnxd_kernel::GuestMemoryRelease> {
        self.guest_memory.0.take()
    }
}
impl Session {
    fn reports_cache_activity(&self) -> bool {
        self.request.mode == LaunchMode::Run
            && self
                .providers
                .cache_activity
                .as_ref()
                .is_some_and(|sink| sink.program_id == self.launch.program_id)
    }

    fn expect_launch_confirmation(&mut self) {
        let title = self.launch.library_title_id();
        let game = if title != 0 {
            LaunchedGame::Title(title)
        } else {
            match crate::launch_history::library_file(&self.request.path) {
                Ok(path) => LaunchedGame::File(path),
                Err(error) => {
                    log::warn!(target: "Library", "Couldn't identify the game for launch history: {error}");
                    return;
                }
            }
        };
        self.control.shared.guest.expect_first_frame(game);
        self.awaiting_launch_confirmation = true;
    }

    fn retain_confirmed_launch(&mut self) {
        if self.awaiting_launch_confirmation
            && let Some(launch) = self.control.shared.guest.take_confirmed_launch()
        {
            self.awaiting_launch_confirmation = false;
            if let Err(error) = crate::launch_history::retain(&self.options.data_directory, &launch)
            {
                log::warn!(target: "Library", "Couldn't save launch history: {error}");
            }
        }
    }

    /// The checks that end the session: hosted callbacks, LDN, application
    /// hooks, the debugger, requested exits and the stop request.
    fn poll(&mut self) -> jinnxd_vulkan::Result<bool> {
        let processes = self.control.registry().map_err(host_error)?;
        jinnxd_kernel::check_hosted_callbacks(&processes).map_err(|error| {
            let error = Error::service_callback(&error);
            self.control.fail(error.clone());
            jinnxd_vulkan::Error::Session(Box::new(error))
        })?;
        if let Some(composition) = &self.composition {
            composition.services.check_ldn_fault().map_err(|error| {
                self.control.fail(error.clone());
                host_error(error)
            })?;
        }
        if let Some(hooks) = &self.providers.application {
            hooks.poll(&processes.lock().unwrap()).map_err(host_error)?;
        }
        if let Some(debugger) = &mut self.debugger {
            debugger.poll().map_err(host_error)?;
        }
        // A process that requested Exit is terminated as svcTerminateProcess
        // terminates it; its exit notification then ends the session as the
        // process's own exit does.
        for pid in self.control.take_exit_requests() {
            let process = processes.lock().unwrap().process(pid);
            if let Some(process) = process {
                process.terminate().map_err(|error| {
                    let error = Error::new("application exit", error);
                    self.control.fail(error.clone());
                    host_error(error)
                })?;
            }
        }
        let state = self.control.shared.state.lock().unwrap();
        if let Some(error) = &state.failure {
            return Err(jinnxd_vulkan::Error::Session(Box::new(error.clone())));
        }
        Ok(state.stop)
    }
}
impl Drop for Session {
    fn drop(&mut self) {
        if let Err(error) = self.shutdown() {
            log::error!("Session shutdown failed: {error}");
        }
        // The shutdown has joined every guest and service thread. A panic in
        // it has unwound past this point.
        if let Some(kernel) = self.kernel.upgrade() {
            kernel.close();
        }
        if let Some(sink) = &self.providers.cache_activity {
            self.cache_activity
                .report(sink, self.shader_status.as_ref());
        }
    }
}
fn application_loaded_message(
    program_id: u64,
    name: &str,
    version: &str,
    is_64_bit: bool,
    firmware_version: Option<&str>,
) -> String {
    let firmware = (0x0100000000000819..=0x010000000000081c).contains(&program_id);
    let prefix = if !firmware && program_id <= 0x0100000000007fff {
        "Firmware Application "
    } else {
        ""
    };
    let name = if firmware {
        "Firmware"
    } else if name.trim().is_empty() {
        "<Unknown Name>"
    } else {
        name
    };
    let version = if firmware {
        firmware_version.unwrap_or("?")
    } else if version.trim().is_empty() {
        "<Unknown Version>"
    } else {
        version
    };
    let architecture = if is_64_bit { "64-bit" } else { "32-bit" };
    format!(
        "Start: Application Loaded: {prefix}{name} v{version} [{program_id:016x}] [{architecture}]"
    )
}

// A selected NCA with no ExeFS is a failed process load, but the package load
// itself succeeded. Only selection/registration failures carry the original
// diagnostic.
fn is_try_load_failure(error: &jinnxd_catalog::CatalogError) -> bool {
    error
        .package_failure()
        .is_some_and(|failure| failure.stage == jinnxd_catalog::PackageFailureStage::BaseSelection)
}
fn log_try_load_failure(error: &Error) {
    log::error!(target: "Loader", "TryLoad: Unable to load: {error}");
}
fn log_nca_romfs_result(is_unpacked: bool, launch: &LaunchContent, result: &Result<ProcessLoad>) {
    // The missing-RomFS warning follows every returned load, even a failed one,
    // before the NSP's ExeFS retry. Faults and unpacked-directory loads do not
    // reach it.
    if result.is_ok() && !is_unpacked && !launch.homebrew && launch.romfs.is_none() {
        log::warn!(target: "Loader", "Load: No RomFS found in NCA");
    }
}

fn prepare_exefs_retry(
    loader: &ContentLoader,
    request: &LaunchRequest,
    providers: &RuntimeProviders,
) -> Result<LaunchContent> {
    let exefs = loader
        .open_package_exefs(&request.path)
        .map_err(|e| Error::content(&e))?;
    require_supported_target(exefs.target())?;
    let launch = if let Some(hooks) = &providers.application {
        hooks.prepare_exefs(exefs, request.options)
    } else {
        exefs
            .prepare(None, request.options)
            .map_err(|e| Error::content(&e))
    }?;
    if launch.modules.is_empty() {
        return Err(Error::new(
            "process preparation",
            jinnxd_kernel::PreparationError::EmptyImages,
        ));
    }
    Ok(launch)
}

/// Whether this computer runs games of `target`: Switch 2 games need AVX2
/// from the host CPU and operating system.
pub fn host_supports(target: jinnxd_content::GuestTarget) -> bool {
    guest_features(target).host_supported()
}

/// The console the content of `request` is made for, read as a launch with
/// `options` and the update choices of `selections` reads it.
pub fn launch_target(
    options: &RuntimeOptions,
    request: &LaunchRequest,
    selections: jinnxd_catalog::LaunchSelectionOverrides,
) -> Result<jinnxd_content::GuestTarget> {
    let mut loader = ContentLoader::new(
        load_keys(options)?,
        SelectionStore::new(options.data_directory.join("games")),
    );
    loader.set_selection_overrides(selections);
    let mut launch_options = request.options;
    launch_options.integrity = options.system.integrity;
    loader
        .inspect_launch(&request.path, launch_options)
        .map(|info| info.target)
        .map_err(|error| Error::content(&error))
}

/// Admits a target this host can execute. Unpacked content checks before its
/// save data is created, an ExeFS retry before its mod hook and every launch
/// before mod preparation; catalog metadata replacement cannot change the
/// target afterwards.
fn require_supported_target(target: jinnxd_content::GuestTarget) -> Result<()> {
    if host_supports(target) {
        return Ok(());
    }
    Err(Error::new(
        "host CPU",
        format_args!("{target} games require AVX2 support from the host CPU and operating system"),
    ))
}

fn guest_features(target: jinnxd_content::GuestTarget) -> jinnxd_cpu::guest::GuestFeatures {
    match target {
        jinnxd_content::GuestTarget::Nx1 => jinnxd_cpu::guest::GuestFeatures::nx1(),
        jinnxd_content::GuestTarget::Nx2 => jinnxd_cpu::guest::GuestFeatures::nx2(),
    }
}

fn log_process_initialization_error(result: jinnxd_kernel::KernelError) {
    log::error!(target: "Loader", "LoadNsos: Process initialization returned error \"{}\".", jinnxd_services::horizon_result_text(result.result_code()));
}

struct ApplicationPreparation(Option<Arc<dyn crate::ApplicationHooks>>);
impl Drop for ApplicationPreparation {
    fn drop(&mut self) {
        if let Some(hooks) = &self.0 {
            // Preserve the preparation failure while releasing application state.
            drop(hooks.shutdown());
        }
    }
}
/// Holds the renderer's GPU memory for the title whose cache is in `directory`. A title runs
/// without it too, allocating as it needs, so a failure is only logged.
fn hold_title_memory(
    renderer: &jinnxd_vulkan::gal::ThreadedRenderer,
    directory: &std::path::Path,
) -> Option<jinnxd_vulkan::TitleMemory> {
    let held = std::fs::create_dir_all(directory)
        .map_err(|error| format!("title directory {}: {error}", directory.display()))
        .and_then(|()| {
            renderer
                .image_domain()
                .begin_title(directory)
                .map_err(|error| error.to_string())
        });
    held.unwrap_or_else(|error| {
        log::warn!(target: "Gpu", "No GPU memory is held for this title: {error}");
        None
    })
}
fn host_error(error: impl std::fmt::Display) -> jinnxd_vulkan::Error {
    jinnxd_vulkan::Error::Message(error.to_string())
}

fn load_keys(options: &RuntimeOptions) -> Result<KeySet> {
    let mut keys = KeySet::default();
    let path = options
        .keys_file
        .clone()
        .unwrap_or_else(|| options.data_directory.join("system/prod.keys"));
    if path.exists() || options.keys_file.is_some() {
        let bytes = std::fs::read_to_string(&path).map_err(|e| Error::new("keys", e))?;
        keys.read_main(&bytes, 1 << 20)
            .map_err(|e| Error::new("keys", e))?;
        keys.derive_all_keys();
    }
    let titles = options.data_directory.join("system/title.keys");
    if titles.exists() {
        let bytes = std::fs::read_to_string(titles).map_err(|e| Error::new("title keys", e))?;
        keys.read_titles(&bytes, 1 << 20)
            .map_err(|e| Error::new("title keys", e))?;
    }
    Ok(keys)
}
fn validate(options: &RuntimeOptions) -> Result<()> {
    if options.system.region > 6 || options.system.language_index >= 20 {
        return Err(Error::new("system settings", "invalid region or language"));
    }
    if options.system.tick_scalar == 0 || options.system.custom_refresh_rate == 0 {
        return Err(Error::new(
            "system settings",
            "tick scalar and refresh rate must be positive",
        ));
    }
    if !options.audio.volume.is_finite() || !(0.0..=1.0).contains(&options.audio.volume) {
        return Err(Error::new("audio", "volume must be between zero and one"));
    }
    if !options.gpu.resolution_scale.is_finite() || options.gpu.resolution_scale <= 0.0 {
        return Err(Error::new("GPU", "resolution scale must be positive"));
    }
    Ok(())
}
/// Whether a launch starts the guest debugger: only a run does.
fn guest_debugger(options: &RuntimeOptions, request: &LaunchRequest) -> bool {
    options.debugger.enabled && request.mode == LaunchMode::Run
}
/// The engine options for a title. The low-power cache setting sizes only the
/// startup translation pool and the steady pool keeps its configured size; the
/// guest debugger selects debugging mode.
pub(super) fn effective_cpu_options(
    options: &crate::CpuSettings,
    debugging: bool,
    target: jinnxd_content::GuestTarget,
) -> jinnxd_cpu::dispatch::lifecycle::CpuOptions {
    jinnxd_cpu::dispatch::lifecycle::CpuOptions {
        guest_features: guest_features(target),
        low_power: options.low_power_cache,
        debugging,
        ..options.execution.clone()
    }
}
#[cfg(test)]
#[path = "tests.rs"]
mod tests;
fn title_language(system: u32) -> usize {
    [
        2, 0, 3, 4, 7, 6, 14, 12, 8, 10, 11, 13, 1, 9, 5, 14, 13, 15, 16, 17,
    ][system as usize]
}

#[cfg(test)]
#[path = "ldn_tests.rs"]
mod ldn_tests;

/// The frontend's summary of a shader preparation that ran to its end. The
/// part is complete whatever the pass found: failed programs, an empty static
/// set and read errors are logged, not failures.
fn preparation_summary(progress: &jinnxd_gpu::shader_session::ShaderSessionProgress) -> String {
    format!(
        "Shader preparation finished: {} cached programs, {} static programs, {} failed programs.",
        progress.prepared_cached_programs,
        progress.static_programs.prepared_programs,
        progress.static_programs.failed_programs
    )
}

/// The frontend's stage for a report of the CPU code cache's startup
/// translation; `None` for a report it does not show.
fn code_load_stage(state: PtcLoadingState, done: usize, total: usize) -> Option<LoadStage> {
    match state {
        PtcLoadingState::Start | PtcLoadingState::Loading if total > 0 => {
            Some(LoadStage::TranslatedCode {
                done: done as u64,
                total: total as u64,
            })
        }
        PtcLoadingState::Loaded => Some(LoadStage::Starting),
        _ => None,
    }
}
/// The frontend's stage for a report of the shader cache's startup load.
fn shader_load_stage(
    state: jinnxd_gpu::shader_session::ShaderCacheState,
    done: usize,
    total: usize,
) -> Option<LoadStage> {
    use jinnxd_gpu::shader_session::ShaderCacheState;
    match state {
        ShaderCacheState::Start | ShaderCacheState::Loading if total > 0 => {
            Some(LoadStage::Shaders {
                done: done as u64,
                total: total as u64,
            })
        }
        ShaderCacheState::Loaded => Some(LoadStage::Starting),
        _ => None,
    }
}

#[cfg(test)]
#[path = "jit_tests.rs"]
mod jit_tests;

/// Binds the host driver when selected. A failed bind of an explicit Switch 2 host-driver launch
/// is an error; any other failure runs on the emulated GPU.
fn bind_host_driver(
    process: &jinnxd_kernel::Process,
    target: jinnxd_content::GuestTarget,
    requested: jinnxd_nvn::GpuPath,
    host: &jinnxd_nvn::Host<'_>,
) -> jinnxd_vulkan::Result<ActiveGpuPath> {
    match jinnxd_nvn::bind(process, requested, host) {
        Ok(jinnxd_nvn::Binding::Bound { sdk_build_id }) => {
            let id: String = sdk_build_id[..8]
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect();
            log::info!(target: "Nvn", "host driver bound to sdk build {id}");
            Ok(ActiveGpuPath::Host)
        }
        Ok(jinnxd_nvn::Binding::NotSelected) => Ok(ActiveGpuPath::Emulated),
        Err(error) => refused_host_driver(error, target, requested),
    }
}

/// The GPU path of a launch whose host driver bind `error` refused: the refusal itself for an
/// explicit Switch 2 host-driver launch, the emulated GPU for any other.
fn refused_host_driver(
    error: jinnxd_nvn::BindError,
    target: jinnxd_content::GuestTarget,
    requested: jinnxd_nvn::GpuPath,
) -> jinnxd_vulkan::Result<ActiveGpuPath> {
    if target == jinnxd_content::GuestTarget::Nx2 && requested == jinnxd_nvn::GpuPath::Host {
        return Err(jinnxd_vulkan::Error::Session(Box::new(error)));
    }
    if error.is_unserved() {
        log::info!(target: "Nvn", "emulated GPU: the host driver cannot bind: {error}");
    } else {
        log::warn!(target: "Nvn", "emulated GPU: the host driver cannot bind: {error}");
    }
    Ok(ActiveGpuPath::Emulated)
}
