//! Process-owned shader cache: its load on the GPU thread and the static
//! prewarm; compilation uses one pool.
use crate::shader_prewarm::{
    PrewarmBounds, PrewarmLookupActivity, PrewarmObservations, PrewarmProgress, PrewarmState,
    Prewarmer, StaticProgramFile, StaticShaderPrewarmer, static_prewarm,
};
use jinnxd_shader::CompilationInput;
use jinnxd_vulkan::{
    Error,
    compute::{
        CompileRejectReason, ComputeCompiler, PrewarmStore, PrewarmTranslation,
        ProgramCompileTicket, ProgramSource, ProgramStatus, ShaderCacheConfig, ShaderCacheHandle,
        ShaderCacheStats, SourcesPrepared, StageModules,
    },
};
use std::{
    collections::VecDeque,
    path::PathBuf,
    sync::{
        Arc, Mutex, MutexGuard, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShaderCacheNamespace(String);
impl ShaderCacheNamespace {
    pub fn program(program_id: u64) -> Self {
        Self(format!("{program_id:016x}"))
    }
    /// Enables homebrew caching for a sixteen-byte ID containing hexadecimal
    /// digits after trimming ASCII whitespace. The stored ID keeps that whitespace.
    pub fn homebrew(value: Option<&str>) -> Option<Self> {
        let value = value?;
        if value.len() != 16 {
            return None;
        }
        let number = value.trim_matches(|character: char| {
            matches!(
                character,
                ' ' | '\t' | '\n' | '\r' | '\u{000b}' | '\u{000c}'
            )
        });
        if number.is_empty()
            || !number.bytes().all(|byte| byte.is_ascii_hexdigit())
            || u64::from_str_radix(number, 16).is_err()
        {
            return None;
        }
        Some(Self(value.to_ascii_lowercase()))
    }
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// How a session uses static shader programs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PrewarmMode {
    /// Serves stored translations to draws without preparing additional programs.
    #[default]
    Stored,
    /// Set by `JINNXD_SHADER_PREWARM=1`: a launch that plays also prepares
    /// the remaining programs in the background.
    Background,
    /// Completes preparation of all pending static shader programs before
    /// the GPU thread processes guest commands.
    Prepare,
}
#[derive(Clone, Debug)]
pub struct ShaderSessionOptions {
    pub namespace: Option<ShaderCacheNamespace>,
    pub cache_directory: Option<PathBuf>,
    pub dump_directory: Option<PathBuf>,
    pub prewarm_disk: bool,
    /// SSP input produced by the archive scanner. Content file
    /// enumeration and selection are supplied by the launch owner.
    pub static_programs: Option<PathBuf>,
    pub prewarm: PrewarmMode,
    pub translation: TranslationTarget,
}
/// The GPU path whose translations a session prepares and serves from its static programs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TranslationTarget {
    /// The emulated GPU's.
    #[default]
    Emulated,
    /// The host driver's, made with these parameters.
    HostDriver(crate::HostDriverTranslation),
}
impl TranslationTarget {
    /// The capture `stored` as this target translates it on `device`; `None` for a program the
    /// target does not translate.
    fn retarget(
        &self,
        stored: CompilationInput,
        device: &jinnxd_vulkan::Device,
    ) -> Option<CompilationInput> {
        match self {
            Self::Emulated if stored.options().pool_handles.is_none() => {
                let options = stored.options();
                stored.retarget(
                    device.capabilities().shader_host(),
                    device.binding_policy(),
                    options,
                )
            }
            Self::HostDriver(translation) if stored.options().pool_handles.is_some() => {
                translation.retarget(stored)
            }
            Self::Emulated | Self::HostDriver(_) => None,
        }
    }
    /// The graphics state and storage buffer alignment programs are prepared with when too few
    /// translations of this target were observed.
    fn unobserved_state(&self) -> (jinnxd_shader::GraphicsState, bool) {
        match self {
            Self::Emulated => (crate::shader_prewarm::default_prewarm_state(), false),
            Self::HostDriver(translation) => (
                crate::host_driver_initial_state(),
                translation.unaligned_storage_buffers,
            ),
        }
    }
    /// The prewarm store this target's programs are kept in.
    fn prewarm_translation(&self) -> PrewarmTranslation {
        match self {
            Self::Emulated => PrewarmTranslation::Emulated,
            Self::HostDriver(translation) => PrewarmTranslation::HostDriver(translation.key()),
        }
    }
}
impl Default for ShaderSessionOptions {
    fn default() -> Self {
        Self {
            namespace: None,
            cache_directory: None,
            dump_directory: None,
            prewarm_disk: true,
            static_programs: None,
            prewarm: PrewarmMode::default(),
            translation: TranslationTarget::default(),
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShaderSessionState {
    Initializing,
    Ready,
    Cancelled,
}
/// Cache load and prewarm phases, reported with current and total counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShaderCacheState {
    Start,
    Loading,
    Loaded,
    Prewarming,
    Prewarmed,
}
/// Receives the phase, current count and total count of cache work.
pub type ShaderProgressHandler = Arc<dyn Fn(ShaderCacheState, usize, usize) + Send + Sync>;
#[derive(Clone, Debug)]
pub struct ShaderSessionProgress {
    pub state: ShaderSessionState,
    pub prepared_cached_programs: usize,
    pub static_programs: PrewarmProgress,
    pub last_error: Option<String>,
}
struct Startup {
    cancel: AtomicBool,
    progress: Mutex<ShaderSessionProgress>,
    cache_activity: OnceLock<ShaderCacheActivity>,
}
impl Startup {
    fn progress(&self) -> MutexGuard<'_, ShaderSessionProgress> {
        self.progress
            .lock()
            .unwrap_or_else(|error| error.into_inner())
    }
    fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Acquire)
    }
}
/// A process shader session's startup progress.
#[derive(Clone)]
pub struct ShaderSessionStatus(Arc<Startup>);
impl ShaderSessionStatus {
    /// Snapshot only: no file IO, compilation, native readiness wait or GPU work.
    pub fn poll(&self) -> ShaderSessionProgress {
        self.0.progress().clone()
    }

    /// Returns the cache activity observed at shader session retirement.
    pub fn cache_activity(&self) -> Option<ShaderCacheActivity> {
        self.0.cache_activity.get().copied()
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ShaderCacheActivity {
    pub cache: ShaderCacheStats,
    pub static_lookups: Option<PrewarmLookupActivity>,
}
/// The prewarm worker and the GPU thread's half of background preparation.
struct PrewarmWorker {
    thread: JoinHandle<()>,
    prewarm: Option<StaticShaderPrewarmer>,
}
/// One-time shader cache initialization on the GPU thread.
enum Initialization {
    /// The cached programs load from this cache.
    Pending(ShaderCacheHandle),
    /// The prepare-shaders action without a shader cache.
    CacheDisabled,
    Done,
}
/// Startup program counts and the programs successfully created.
struct CacheLoad {
    total: usize,
    /// Programs created or failed.
    loaded: usize,
    /// Records that gave no program to create.
    skipped: usize,
    errors: usize,
    last_error: Option<String>,
    programs: Vec<LoadedProgram>,
}
/// A program created at startup for insertion into the process's program tables.
pub(crate) struct LoadedProgram {
    pub(crate) ticket: ProgramCompileTicket,
    pub(crate) source: ProgramSource,
}
impl LoadedProgram {
    pub(crate) fn is_compute(&self) -> bool {
        self.source.captured_input().is_some_and(|input| {
            input
                .stages()
                .first()
                .is_some_and(|stage| stage.stage() == jinnxd_shader::Stage::Compute)
        })
    }
}
pub struct ProcessShaderSession {
    compiler: Arc<ComputeCompiler>,
    cache: Option<ShaderCacheHandle>,
    startup: Arc<Startup>,
    options: ShaderSessionOptions,
    initialization: Initialization,
    /// Prepared translations available to draws after cache initialization.
    prewarmer: Option<Arc<Prewarmer>>,
    worker: Option<PrewarmWorker>,
    progress_handlers: Vec<ShaderProgressHandler>,
    /// The programs the startup load created, until the process's program
    /// tables take them.
    loaded: Vec<LoadedProgram>,
    /// The modules mods replace stages with, for the startup load of a host driver session.
    stage_modules: StageModules,
}
impl ProcessShaderSession {
    /// Called during process registration; the GPU thread initializes it
    /// (`initialize`) before it runs commands.
    pub fn new(
        compiler: Arc<ComputeCompiler>,
        options: ShaderSessionOptions,
    ) -> Result<Self, Error> {
        let persistent = options.namespace.is_some() && options.cache_directory.is_some();
        let cache = if persistent || options.dump_directory.is_some() {
            let mut configuration = ShaderCacheConfig::new(
                options.cache_directory.clone().unwrap_or_default(),
                options
                    .namespace
                    .as_ref()
                    .map_or("homebrew", ShaderCacheNamespace::as_str),
            );
            configuration.persistent = persistent;
            configuration.dump_directory = options.dump_directory.clone();
            configuration.prewarm_translation = options.translation.prewarm_translation();
            Some(compiler.open_cache(configuration)?)
        } else {
            None
        };
        let initialization = match &cache {
            Some(cache) if persistent => Initialization::Pending(cache.clone()),
            _ if options.prewarm == PrewarmMode::Prepare => Initialization::CacheDisabled,
            _ => Initialization::Done,
        };
        let startup = Arc::new(Startup {
            cancel: AtomicBool::new(false),
            cache_activity: OnceLock::new(),
            progress: Mutex::new(ShaderSessionProgress {
                state: match initialization {
                    Initialization::Pending(_) => ShaderSessionState::Initializing,
                    _ => ShaderSessionState::Ready,
                },
                prepared_cached_programs: 0,
                static_programs: PrewarmProgress::default(),
                last_error: None,
            }),
        });
        Ok(Self {
            compiler,
            cache,
            startup,
            options,
            initialization,
            prewarmer: None,
            worker: None,
            progress_handlers: Vec::new(),
            loaded: Vec::new(),
            stage_modules: StageModules::default(),
        })
    }
    /// Makes the load at start also create programs with `modules` in the stages they replace, as
    /// the host driver's draws name them. The driver shares the record of outcomes in `modules`.
    pub fn set_stage_modules(&mut self, modules: StageModules) {
        self.stage_modules = modules;
    }
    /// Adds a handler that hears every progress report.
    pub fn add_progress_handler(&mut self, handler: ShaderProgressHandler) {
        self.progress_handlers.push(handler);
    }
    fn report(&self, state: ShaderCacheState, current: usize, total: usize) {
        for handler in &self.progress_handlers {
            handler(state, current, total);
        }
    }
    /// The prepared programs a draw that misses the program table may take.
    pub(crate) fn prewarmer(&self) -> Option<&Arc<Prewarmer>> {
        self.prewarmer.as_ref()
    }
    /// The programs the startup load created, taken once by the process's
    /// program tables.
    pub(crate) fn take_loaded_programs(&mut self) -> Vec<LoadedProgram> {
        std::mem::take(&mut self.loaded)
    }
    /// Loads cached programs and indexes prepared programs on the GPU thread
    /// before guest commands run, then starts prewarming unless `stopped`.
    pub fn initialize(&mut self, stopped: impl Fn() -> bool) {
        let cache = match std::mem::replace(&mut self.initialization, Initialization::Done) {
            Initialization::Pending(cache) => cache,
            Initialization::CacheDisabled => {
                log::warn!(target: "Gpu", "Prepare shaders: the shader cache is disabled; nothing done.");
                self.report(ShaderCacheState::Prewarmed, 0, 0);
                return;
            }
            Initialization::Done => return,
        };
        let startup = self.startup.clone();
        let stopped = || stopped() || startup.cancelled();
        let (observations, load) = self.load_cached_programs(&cache, &stopped);
        self.loaded = load.programs;
        if !stopped() {
            self.initialize_prewarm(cache, observations, load.total, &stopped);
        }
        self.startup.progress().state = if stopped() {
            ShaderSessionState::Cancelled
        } else {
            ShaderSessionState::Ready
        };
    }
    /// Prepares cached programs on workers and admits them on this thread.
    /// At `min(available_parallelism, 8)` programs in creation, waits for the oldest;
    /// completed programs are collected oldest first. Returns observed graphics
    /// states and the load's counts and created programs.
    fn load_cached_programs(
        &self,
        cache: &ShaderCacheHandle,
        stopped: &dyn Fn() -> bool,
    ) -> (PrewarmObservations, CacheLoad) {
        let limit = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(8);
        let startup = self.startup.clone();
        let (target, device) = (self.options.translation, cache.device().clone());
        let mut records = cache.cached_programs_while(
            move |stored| target.retarget(stored, &device),
            move || !startup.cancelled(),
        );
        // The emulated GPU's draws name no modules.
        if matches!(target, TranslationTarget::HostDriver(_)) {
            records = records.with_stage_modules(self.stage_modules.clone());
        }
        let total = records.total();
        let mut load = CacheLoad {
            total,
            loaded: 0,
            skipped: 0,
            errors: 0,
            last_error: None,
            programs: Vec::new(),
        };
        let mut observations = PrewarmObservations::default();
        self.report(ShaderCacheState::Start, 0, load.total);
        log::info!(target: "Gpu", "Loading {} shaders from the cache...", load.total);
        let mut pending: VecDeque<LoadedProgram> = VecDeque::new();
        let (ready, completed) = std::sync::mpsc::channel();
        let mut preparing = 0;
        let mut next = records.next();
        while next.is_some() || preparing != 0 {
            if stopped() {
                self.cancel_load(pending);
                // Drain outstanding preparation results before returning. These
                // plans are dropped without admission after cancellation.
                for _ in 0..preparing {
                    drop(completed.recv().expect("source preparation result"));
                }
                return (observations, load);
            }
            // Workers prepare shader sources; admission stays on this thread.
            while preparing < 8
                && let Some(program) = next
            {
                next = records.next();
                if let Some(input) = program.source().captured_input() {
                    observations.observe_input(input);
                }
                if !self.options.prewarm_disk {
                    continue;
                }
                let compiler = self.compiler.clone();
                let ready = ready.clone();
                preparing += 1;
                rayon::spawn(move || {
                    let prepared = compiler.prepare_cached(program);
                    drop(compiler);
                    drop(ready.send(prepared));
                });
            }
            load.skipped = records.skipped();
            load.total = records.total();
            if preparing == 0 {
                continue;
            }
            let prepared = completed.recv().expect("source preparation result");
            preparing -= 1;
            if stopped() {
                drop(prepared);
                continue;
            }
            let prepared = match prepared {
                Ok(prepared) => prepared,
                Err(error) => {
                    self.fail_cached(&mut load, error.to_string());
                    continue;
                }
            };
            let source = prepared.source().clone();
            let Some(ticket) = self.admit_cached(prepared, &mut pending, &mut load, stopped) else {
                continue;
            };
            // At the creation bound, wait for the oldest program.
            pending.push_back(LoadedProgram { ticket, source });
            if pending.len() >= limit
                && let Some(oldest) = pending.pop_front()
            {
                let status = oldest.ticket.wait_metadata();
                self.finish_cached(&mut load, oldest, status);
            }
            // Collect completed programs oldest first.
            while let Some(oldest) = pending.front() {
                let status = oldest.ticket.metadata_status();
                if matches!(status, ProgramStatus::Pending) {
                    break;
                }
                let oldest = pending.pop_front().unwrap();
                self.finish_cached(&mut load, oldest, status);
            }
        }
        // Wait for the remaining admitted programs.
        while let Some(oldest) = pending.pop_front() {
            if stopped() {
                pending.push_front(oldest);
                self.cancel_load(pending);
                return (observations, load);
            }
            let status = oldest.ticket.wait_metadata();
            self.finish_cached(&mut load, oldest, status);
        }
        if let Some(last_error) = &load.last_error {
            log::warn!(
                target: "Gpu",
                "Failed to load {} shaders from the disk cache; last error: {last_error}",
                load.errors,
            );
        }
        log::info!(target: "Gpu", "Shader cache loaded.");
        (observations, load)
    }
    /// Admits a cached program; `None` when it cannot be created. On a capacity
    /// rejection, waits for the oldest admitted program to release its slot, or
    /// retries after a brief sleep if this load has no pending programs.
    fn admit_cached(
        &self,
        mut prepared: SourcesPrepared,
        pending: &mut VecDeque<LoadedProgram>,
        load: &mut CacheLoad,
        stopped: &dyn Fn() -> bool,
    ) -> Option<ProgramCompileTicket> {
        loop {
            match self.compiler.admit_sources(prepared) {
                Ok(ticket) => return Some(ticket),
                Err(rejected)
                    if !matches!(
                        rejected.reason,
                        CompileRejectReason::InvalidInput | CompileRejectReason::Closed
                    ) =>
                {
                    prepared = rejected
                        .prepared
                        .expect("capacity rejection retains sources");
                    match pending.pop_front() {
                        Some(oldest) => {
                            let status = oldest.ticket.wait_metadata();
                            self.finish_cached(load, oldest, status);
                        }
                        None => std::thread::sleep(Duration::from_millis(1)),
                    }
                    if stopped() {
                        return None;
                    }
                }
                Err(rejected) => {
                    if rejected.reason == CompileRejectReason::Closed {
                        self.startup.cancel.store(true, Ordering::Release);
                    }
                    self.fail_cached(
                        load,
                        format!("shader startup admission: {:?}", rejected.reason),
                    );
                    return None;
                }
            }
        }
    }
    /// Retains a successful program and reports its completion or failure.
    fn finish_cached(
        &self,
        load: &mut CacheLoad,
        program: LoadedProgram,
        status: ProgramStatus<Arc<jinnxd_vulkan::graphics::ProgramMetadata>>,
    ) {
        match status {
            ProgramStatus::Ready(_) => {
                self.startup.progress().prepared_cached_programs += 1;
                load.programs.push(program);
            }
            ProgramStatus::Failed(error) => return self.fail_cached(load, error.to_string()),
            ProgramStatus::CaptureRequired(error) => {
                return self.fail_cached(load, format!("cached shader needs capture: {error}"));
            }
            ProgramStatus::Cancelled | ProgramStatus::Pending => {}
        }
        self.finish_record(load);
    }
    /// Counts a cached program that could not be created, and reports it. The
    /// prepare-shaders action's own result does not include these errors.
    fn fail_cached(&self, load: &mut CacheLoad, error: String) {
        load.errors += 1;
        if self.options.prewarm != PrewarmMode::Prepare {
            self.startup.progress().last_error = Some(error.clone());
        }
        load.last_error = Some(error);
        self.finish_record(load);
    }
    fn finish_record(&self, load: &mut CacheLoad) {
        load.loaded += 1;
        self.report(
            ShaderCacheState::Loading,
            load.loaded + load.skipped,
            load.total,
        );
    }
    fn cancel_load(&self, pending: VecDeque<LoadedProgram>) {
        for program in pending {
            self.compiler.cancel_speculative_program(&program.ticket);
        }
    }
    /// Runs the prepare-shaders action to completion, or starts the play
    /// session's prewarmer. Reports the end of the startup load, `cached`
    /// programs, before the action or once prepared programs are indexed.
    fn initialize_prewarm(
        &mut self,
        cache: ShaderCacheHandle,
        observations: PrewarmObservations,
        cached: usize,
        stopped: &dyn Fn() -> bool,
    ) {
        match self.options.prewarm {
            PrewarmMode::Prepare => {
                self.report(ShaderCacheState::Loaded, cached, cached);
                let prepared_cached = self.startup.progress().prepared_cached_programs;
                if self.options.static_programs.is_none() && prepared_cached != 0 {
                    return;
                }
                let prepared = self.prepare_shaders(observations, stopped);
                self.report(ShaderCacheState::Prewarmed, prepared, prepared);
            }
            PrewarmMode::Stored | PrewarmMode::Background => {
                self.start_prewarmer(cache, observations, stopped);
                if !stopped() {
                    self.report(ShaderCacheState::Loaded, cached, cached);
                }
            }
        }
    }
    /// Indexes prepared programs on this thread so the first draws can use them.
    /// A session of the host driver also stores the programs it makes when the
    /// game creates them, so it opens the store without prepared programs too.
    /// Background mode then prepares the remaining programs on a lower-priority
    /// worker.
    fn start_prewarmer(
        &mut self,
        cache: ShaderCacheHandle,
        observations: PrewarmObservations,
        stopped: &dyn Fn() -> bool,
    ) {
        let background = self.options.prewarm == PrewarmMode::Background;
        let host_driver = matches!(self.options.translation, TranslationTarget::HostDriver(_));
        let path = self
            .options
            .static_programs
            .as_ref()
            .filter(|path| path.exists());
        let opened = match path {
            Some(path) if background || !host_driver && cache.has_prewarm_store() => {
                open_store(path, &cache).map(|(file, store)| (Some(file), store))
            }
            _ if host_driver && cache.is_persistent() => cache
                .open_prewarm_store(None)
                .map(|store| (None, store))
                .map_err(|error| error.to_string()),
            _ => return,
        };
        let (file, store) = match opened {
            Ok(opened) => opened,
            Err(error) => {
                log::warn!(target: "Gpu", "Shader prewarm unavailable: {error}");
                return;
            }
        };
        if let Some(file) = &file {
            log::info!(
                target: "Gpu",
                "Shader prewarm: {} static programs, {} prepared, {} skipped earlier",
                file.program_count(),
                store.program_count(),
                store.failure_count()
            );
        }
        if store.program_count() == 0 {
            // Every program the store then takes is created with this driver.
            if let Err(error) = store.set_current_driver() {
                log::warn!(target: "Gpu", "Shader prewarm unavailable: {error}");
                return;
            }
        } else if !host_driver && !store.is_current_driver() {
            log::warn!(
                target: "Gpu",
                "Shader prewarm: the graphics driver changed since the shaders were prepared; they compile on first use until \"Prepare shaders\" runs again."
            );
        }
        let store = Arc::new(store);
        let mut prewarmer = Prewarmer::new(cache.clone(), observations, &store);
        if host_driver {
            prewarmer = prewarmer.storing_created(store.clone());
        }
        let prewarmer = Arc::new(prewarmer);
        let (feed, prewarm) = if background && let Some(file) = file {
            match static_prewarm(
                self.compiler.clone(),
                file,
                store,
                prewarmer.clone(),
                self.options.translation,
                PrewarmState::Learned,
                PrewarmBounds::BACKGROUND,
            ) {
                Ok((feed, prewarm)) => (Some(feed.with_cache_handle(Some(cache))), Some(prewarm)),
                Err(error) => {
                    log::warn!(target: "Gpu", "Shader prewarm unavailable: {error}");
                    return;
                }
            }
        } else {
            (None, None)
        };
        if stopped() {
            return;
        }
        self.prewarmer = Some(prewarmer);
        let Some(feed) = feed else {
            return;
        };
        let startup = self.startup.clone();
        match spawn_worker(move || {
            jinnxd_common::thread_priority::lower_current_thread();
            feed.run(&|| startup.cancelled());
        }) {
            Ok(thread) => self.worker = Some(PrewarmWorker { thread, prewarm }),
            Err(error) => self.startup.progress().last_error = Some(error.to_string()),
        }
    }
    /// Recompiles stored programs for a changed driver, then uses a worker to
    /// prepare missing programs and admits them on this thread. Returns the
    /// number of stored programs.
    fn prepare_shaders(
        &mut self,
        observations: PrewarmObservations,
        stopped: &dyn Fn() -> bool,
    ) -> usize {
        self.report(ShaderCacheState::Prewarming, 0, 0);
        let started = Instant::now();
        let Some(path) = self
            .options
            .static_programs
            .as_ref()
            .filter(|path| path.exists())
        else {
            log::warn!(
                target: "Gpu",
                "Prepare shaders: the game's files are not available for scanning; nothing done."
            );
            self.startup.progress().last_error = Some("no static shader input is available".into());
            return 0;
        };
        let Some(cache) = self.cache.clone() else {
            log::warn!(
                target: "Gpu",
                "Prepare shaders: needs the shader cache and shader objects on this device; nothing done."
            );
            self.startup.progress().last_error = Some("no shader cache is configured".into());
            return 0;
        };
        let (file, store) = match open_store(path, &cache) {
            Ok(opened) => opened,
            Err(error) => {
                log::error!(target: "Gpu", "Prepare shaders failed: {error}");
                self.startup.progress().last_error = Some(error.to_string());
                return 0;
            }
        };
        let store = Arc::new(store);
        let (state, unaligned) = observations
            .learned()
            .unwrap_or_else(|| self.options.translation.unobserved_state());
        let pending = (0..file.program_count())
            .filter(|&index| !store.is_processed(file.program_id(index)))
            .count();
        // Programs prepared for another driver keep their translation; only
        // their shader binaries are rebuilt.
        let stale = if store.is_current_driver() {
            0
        } else {
            store.program_count()
        };
        log::info!(
            target: "Gpu",
            "Prepare shaders: {pending} of {} programs to prepare ({} done earlier), {stale} prepared programs to recompile for this driver",
            file.program_count(),
            file.program_count() - pending,
        );
        let total = pending + stale;
        if stale != 0 {
            self.recompile(&cache, &store, total, stopped);
        }
        if pending == 0 {
            if !stopped() {
                self.set_current_driver(&store);
            }
            return store.program_count();
        }
        let prewarmer = Prewarmer::new(cache.clone(), PrewarmObservations::default(), &store);
        let Ok((feed, mut prewarm)) = static_prewarm(
            self.compiler.clone(),
            file,
            store.clone(),
            Arc::new(prewarmer),
            self.options.translation,
            PrewarmState::Fixed(state, unaligned),
            PrewarmBounds::prepare(),
        ) else {
            log::warn!(
                target: "Gpu",
                "Prepare shaders: needs the shader cache and shader objects on this device; nothing done."
            );
            return 0;
        };
        let feed = feed.with_cache_handle(Some(cache));
        let startup = self.startup.clone();
        let worker = match spawn_worker(move || feed.run(&|| startup.cancelled())) {
            Ok(worker) => worker,
            Err(error) => {
                self.startup.progress().last_error = Some(error.to_string());
                return 0;
            }
        };
        let mut reported = 0;
        while !prewarm.finished() {
            if stopped() {
                prewarm.cancel();
                break;
            }
            let progressed = prewarm.pump();
            let progress = prewarm.progress();
            let done = stale + progress.translated_programs;
            if done - reported >= PROGRESS_INTERVAL {
                reported = done;
                self.report(ShaderCacheState::Prewarming, done, total);
            }
            self.startup.progress().static_programs = progress;
            if !progressed {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        if worker.join().is_err() {
            self.startup.progress().last_error = Some("shader prewarm worker panicked".into());
        }
        if let Err(error) = prewarm.finish_store() {
            self.startup.progress().last_error = Some(error.to_string());
        }
        if !stopped() && self.startup.progress().last_error.is_none() {
            self.set_current_driver(&store);
        }
        let progress = prewarm.progress();
        log::info!(
            target: "Gpu",
            "Prepare shaders: {} programs prepared in {:.0} s, skipped: {}",
            progress.prepared_programs,
            started.elapsed().as_secs_f64(),
            prewarm.skipped()
        );
        self.startup.progress().static_programs = progress;
        store.program_count()
    }
    /// Records the current driver when session cancellation has not been requested.
    fn set_current_driver(&self, store: &PrewarmStore) {
        if let Err(error) = store.set_current_driver() {
            log::error!(target: "Gpu", "Prepare shaders failed: {error}");
            self.startup.progress().last_error = Some(error.to_string());
        }
    }
    /// Recreates programs from stored translations so compile workers can save
    /// shader binaries for the current driver. Reads and plans entries on this
    /// thread without translating them again.
    fn recompile(
        &self,
        cache: &ShaderCacheHandle,
        store: &PrewarmStore,
        total: usize,
        stopped: &dyn Fn() -> bool,
    ) {
        let started = Instant::now();
        let max_in_flight = PrewarmBounds::prepare().creating();
        let mut stale = store.programs();
        let mut refused = None;
        let mut linking = Vec::new();
        let (mut done, mut recompiled, mut unusable) = (0, 0, 0);
        let mut more = true;
        while !stopped() && (more || refused.is_some() || !linking.is_empty()) {
            let mut progressed = false;
            while linking.len() < max_in_flight {
                let inline = match refused.take() {
                    Some(inline) => inline,
                    None => {
                        let Some(program) = stale.next() else {
                            more = false;
                            break;
                        };
                        progressed = true;
                        match program
                            .ok()
                            .and_then(|program| cache.prepared_translation(&program).ok())
                        {
                            Some(inline) => inline,
                            None => {
                                unusable += 1;
                                done += 1;
                                continue;
                            }
                        }
                    }
                };
                match self.compiler.admit_prewarm_translated(&inline) {
                    Ok(ticket) => linking.push(ticket),
                    Err(rejected) if rejected.reason == CompileRejectReason::Closed => {
                        more = false;
                        break;
                    }
                    Err(rejected) if rejected.reason == CompileRejectReason::InvalidInput => {
                        done += 1;
                    }
                    // Capacity: retried once a program in creation ends, as
                    // the prepare pass's other admissions are.
                    Err(_) => {
                        refused = Some(inline);
                        break;
                    }
                }
            }
            linking.retain(|ticket: &ProgramCompileTicket| {
                let status = ticket.metadata_status();
                if matches!(status, ProgramStatus::Pending) {
                    return true;
                }
                recompiled += usize::from(matches!(status, ProgramStatus::Ready(_)));
                done += 1;
                progressed = true;
                if done % PROGRESS_INTERVAL == 0 {
                    self.report(ShaderCacheState::Prewarming, done, total);
                }
                false
            });
            if !progressed {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        for ticket in linking {
            self.compiler.cancel_speculative_program(&ticket);
        }
        log::info!(
            target: "Gpu",
            "Prepare shaders: recompiled {recompiled} prepared programs for this driver in {:.0} s ({unusable} unreadable)",
            started.elapsed().as_secs_f64()
        );
    }
    /// Admits background prewarm programs and polls their creation on the GPU
    /// thread without waiting for compilation.
    pub(crate) fn process_on_gpu_thread(&mut self) {
        let Some(prewarm) = self
            .worker
            .as_mut()
            .and_then(|worker| worker.prewarm.as_mut())
        else {
            return;
        };
        if self.startup.cancelled() {
            prewarm.cancel();
        }
        prewarm.pump();
        self.startup.progress().static_programs = prewarm.progress();
        if prewarm.finished()
            && let Some(worker) = &mut self.worker
        {
            worker.prewarm = None;
        }
    }
    /// Ends the prewarm and joins its worker.
    fn stop_prewarm(&mut self) {
        let Some(worker) = self.worker.take() else {
            return;
        };
        if let Some(mut prewarm) = worker.prewarm {
            prewarm.cancel();
            self.startup.progress().static_programs = prewarm.progress();
        }
        if worker.thread.join().is_err() {
            self.startup.progress().last_error = Some("shader prewarm worker panicked".into());
        }
    }
    pub fn compiler(&self) -> &Arc<ComputeCompiler> {
        &self.compiler
    }
    pub fn cache_handle(&self) -> Option<ShaderCacheHandle> {
        self.cache.clone()
    }
    /// The startup progress, for the session's main loop once the GPU thread
    /// owns this session.
    pub fn status(&self) -> ShaderSessionStatus {
        ShaderSessionStatus(self.startup.clone())
    }
    pub fn cancel(&mut self) {
        self.startup.cancel.store(true, Ordering::Release);
        self.stop_prewarm();
        let mut progress = self.startup.progress();
        if progress.state == ShaderSessionState::Initializing {
            progress.state = ShaderSessionState::Cancelled;
        }
    }
    /// Stop the prewarm and drain already admitted persistence. Shader
    /// ownership is retired by the compiler and native submissions independently.
    pub fn shutdown(&mut self) -> Result<(), Error> {
        self.cancel();
        if let Some(cache) = &self.cache {
            if let Err(error) = cache.flush() {
                self.startup
                    .progress()
                    .last_error
                    .get_or_insert_with(|| error.to_string());
            }
            self.startup
                .cache_activity
                .get_or_init(|| ShaderCacheActivity {
                    cache: cache.stats(),
                    static_lookups: self.prewarmer.as_deref().map(Prewarmer::activity),
                });
        }
        Ok(())
    }
}
impl Drop for ProcessShaderSession {
    fn drop(&mut self) {
        self.cancel();
    }
}
/// Completed work items between prepare-shaders progress reports.
const PROGRESS_INTERVAL: usize = 64;
/// Opens the static programs file and the prewarm store for its content identity.
fn open_store(
    path: &std::path::Path,
    cache: &ShaderCacheHandle,
) -> Result<(StaticProgramFile, PrewarmStore), String> {
    let file = StaticProgramFile::open(path).map_err(|error| error.to_string())?;
    let store = cache
        .open_prewarm_store(Some(file.identity()))
        .map_err(|error| error.to_string())?;
    Ok((file, store))
}
fn spawn_worker(work: impl FnOnce() + Send + 'static) -> std::io::Result<JoinHandle<()>> {
    std::thread::Builder::new()
        .name("GPU.ShaderPrewarm".into())
        .spawn(work)
}
