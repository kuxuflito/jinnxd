//! Launch-time mod policy and the native cache owners retained by a session.
use crate::{ApplicationHooks, Error, Result, preparation_progress};
use chrono::Utc;
use jinnxd_catalog::{ApplicationStore, LaunchContent, LaunchOptions, ModSelection};
use jinnxd_cheats::{PlayerIndex, TamperMachine};
use jinnxd_common::input::ControllerSample;
use jinnxd_cpu::dispatch::persistence_session::{PersistentPaths, PtcCacheInfo};
use jinnxd_gpu::shader_session::{
    PrewarmMode, ProcessShaderSession, ShaderCacheNamespace, ShaderCacheState,
    ShaderSessionOptions, TranslationTarget,
};
use jinnxd_ipc::ServiceFault;
use jinnxd_kernel::{Process, ProcessRegistry};
use jinnxd_mods::{ModEntry, ModLoader, ModSettings, ProcessTamperInfo, ensure_base_dir_structure};
use jinnxd_services::{
    applet::functions::{InMemoryUserChannel, UserChannel},
    filesystem::{RomFsMods, process_services::NroPatches},
};
use jinnxd_vulkan::compute::ComputeCompiler;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

const SYSTEM_PROGRAM_ID_MAX: u64 = 0x0100000000007fff;

pub struct ApplicationStateOptions {
    pub data_directory: PathBuf,
    pub mods_directory: PathBuf,
    pub sd_mods_directory: PathBuf,
    pub cpu_cache: bool,
    pub shader_cache: bool,
    pub homebrew_shader_cache_id: Option<String>,
    pub shader: ShaderSessionOptions,
    pub release_cache_root: Option<(u64, PathBuf)>,
    pub mod_selections: Option<Vec<ModSelection>>,
    pub enabled_cheats: Option<Vec<String>>,
}
impl ApplicationStateOptions {
    pub fn new(data_directory: PathBuf) -> Self {
        Self {
            mods_directory: data_directory.join("mods"),
            sd_mods_directory: data_directory.join("sdcard/atmosphere"),
            data_directory,
            cpu_cache: true,
            shader_cache: true,
            homebrew_shader_cache_id: None,
            shader: ShaderSessionOptions::default(),
            release_cache_root: None,
            mod_selections: None,
            enabled_cheats: None,
        }
    }
}

struct PlaySession {
    application_id: u64,
    active: Duration,
    running_since: Option<Instant>,
}

impl PlaySession {
    fn pause(&mut self, paused: bool) {
        if paused {
            if let Some(start) = self.running_since.take() {
                self.active += start.elapsed();
            }
        } else if self.running_since.is_none() {
            self.running_since = Some(Instant::now());
        }
    }
}

/// One owner is retained across guest program switches. A fresh emulator launch
/// creates a fresh user channel; only metadata, selections and caches use disk.
pub struct ApplicationState {
    options: ApplicationStateOptions,
    store: ApplicationStore,
    mods: Arc<Mutex<ModLoader>>,
    tamper: TamperMachine,
    channel: Arc<InMemoryUserChannel>,
    selector: Mutex<Option<String>>,
    cpu_errors: Mutex<BTreeMap<u64, Option<String>>>,
    /// Each process's disk-cache progress subscription.
    cpu_loading: Mutex<BTreeMap<u64, jinnxd_cpu::dispatch::load_state::LoadSubscription>>,
    mod_program: Arc<AtomicU64>,
    play: Mutex<Option<PlaySession>>,
}
/// Logs disk-cache progress: one line per state change, Precompiling at most once a second.
fn log_cache_progress(
    state: jinnxd_cpu::dispatch::load_state::PtcLoadingState,
    current: usize,
    total: usize,
) {
    use jinnxd_cpu::dispatch::load_state::PtcLoadingState;
    if state == PtcLoadingState::Precompiling
        && !preparation_progress::process_gate().admit(preparation_progress::monotonic_millis())
    {
        return;
    }
    let label = match state {
        PtcLoadingState::Precompiling | PtcLoadingState::Precompiled => "Precompile",
        _ => "PTC",
    };
    log::info!(target: "Application", "ProgressHandler: {label} : {current}/{total}");
}
/// Logs shader-cache progress the same way: preparing shaders at most once a second, through
/// the CPU's gate.
fn log_shader_progress(state: ShaderCacheState, current: usize, total: usize) {
    if state == ShaderCacheState::Prewarming
        && !preparation_progress::process_gate().admit(preparation_progress::monotonic_millis())
    {
        return;
    }
    let label = match state {
        ShaderCacheState::Prewarming | ShaderCacheState::Prewarmed => "Prepare shaders",
        _ => "Shaders",
    };
    log::info!(target: "Application", "ProgressHandler: {label} : {current}/{total}");
}
impl ApplicationState {
    pub fn new(options: ApplicationStateOptions) -> Self {
        let store = ApplicationStore::new(options.data_directory.join("games"));
        let metadata = store.clone();
        let mod_program = Arc::new(AtomicU64::new(0));
        let selected_program = mod_program.clone();
        let mod_selections = options.mod_selections.clone();
        let mods = ModLoader::new(ModSettings {
            mods_dir: options.mods_directory.clone(),
            mod_metadata: Arc::new(move |id| {
                let entries = if id == selected_program.load(Ordering::Acquire)
                    && let Some(entries) = &mod_selections
                {
                    Ok(entries.clone())
                } else {
                    metadata.mod_entries(id)
                };
                entries
                    .map(|entries| {
                        entries
                            .into_iter()
                            .map(|entry| ModEntry {
                                path: entry.path,
                                enabled: entry.enabled,
                            })
                            .collect()
                    })
                    .map_err(|_| {
                        metadata
                            .mod_metadata_path(id)
                            .to_string_lossy()
                            .into_owned()
                    })
            }),
        });
        Self {
            options,
            store,
            mods: Arc::new(Mutex::new(mods)),
            tamper: TamperMachine::new(),
            channel: Arc::new(InMemoryUserChannel::default()),
            selector: Mutex::new(None),
            cpu_errors: Mutex::new(BTreeMap::new()),
            cpu_loading: Mutex::new(BTreeMap::new()),
            mod_program,
            play: Mutex::new(None),
        }
    }
    pub fn store(&self) -> &ApplicationStore {
        &self.store
    }
    pub fn channel(&self) -> Arc<InMemoryUserChannel> {
        self.channel.clone()
    }
    /// Filesystem command 202 uses the same collected DLC mods.
    pub fn romfs_mods(&self) -> RomFsMods {
        let mods = self.mods.clone();
        Arc::new(move |id, storage| {
            mods.lock()
                .unwrap()
                .apply_romfs_mods(id, storage)
                .map_err(|error| ServiceFault::Native(Box::new(error)))
        })
    }
    /// The dynamic `ro` service patches decoded NROs without a second decoder.
    pub fn nro_patches(&self) -> NroPatches {
        let mods = self.mods.clone();
        Arc::new(move |image| {
            mods.lock()
                .unwrap()
                .apply_nro_patches(image)
                .map_err(|error| ServiceFault::Native(Box::new(error)))
        })
    }
    fn initialize_cpu_cache(
        &self,
        launch: &LaunchContent,
        process_id: u64,
        firmware_version: Option<&str>,
    ) -> Result<Option<PersistentPaths>> {
        // The applet ranges win over the system range they sit in.
        #[expect(
            clippy::match_overlapping_arm,
            reason = "applet subranges and program ID zero take precedence over the enclosing system range"
        )]
        let process_kind = match launch.program_id {
            0 => "Application",
            0x0100000000001000..=0x0100000000001fff => "SystemApplet",
            0x0100000000000800..=0x0100000000000fff => "LibraryApplet",
            0..=SYSTEM_PROGRAM_ID_MAX => "SystemApplication",
            _ => "Application",
        };
        let display_version = if launch.metadata.view().program_id() > SYSTEM_PROGRAM_ID_MAX {
            launch.display_version.clone()
        } else {
            firmware_version.unwrap_or("").to_owned()
        };
        let info = PtcCacheInfo::new(
            process_id,
            format!("{:016x}", launch.program_id),
            format!("{:016x}", launch.program_id & !0xf),
            launch.program_index,
            display_version,
            process_kind.into(),
            self.selector.lock().unwrap().clone().unwrap_or_default(),
        );
        let enabled = self.options.cpu_cache && !launch.is_standalone_homebrew();
        match self.release_cache_root(launch.program_id) {
            Some(cache) => PersistentPaths::in_cache(cache, info, enabled),
            None => PersistentPaths::initialize(
                &self.options.data_directory.join("games"),
                info,
                enabled,
            ),
        }
        .map_err(|error| Error::new("CPU cache", error))
    }

    /// The cache directory of title `program_id`.
    fn cache_root(&self, program_id: u64) -> PathBuf {
        self.release_cache_root(program_id).map_or_else(
            || {
                self.options
                    .data_directory
                    .join("games")
                    .join(format!("{program_id:016x}"))
                    .join("cache")
            },
            Path::to_path_buf,
        )
    }
    fn release_cache_root(&self, program_id: u64) -> Option<&Path> {
        let (program, path) = self.options.release_cache_root.as_ref()?;
        (*program == program_id).then_some(path.as_path())
    }
}
impl ApplicationHooks for ApplicationState {
    fn set_enabled_cheats(&self, enabled: &[String]) -> bool {
        self.tamper.set_enabled_cheats(enabled)
    }
    fn disabled_mod_paths(&self) -> std::collections::BTreeSet<String> {
        self.mods
            .lock()
            .unwrap()
            .disabled_mod_paths(self.mod_program.load(Ordering::Acquire))
    }
    fn program_replacements(&self) -> jinnxd_mods::ProgramReplacements {
        self.mods
            .lock()
            .unwrap()
            .program_replacements(self.mod_program.load(Ordering::Acquire))
    }
    fn collect_mods(
        &self,
        program_id: u64,
        add_on_content: &jinnxd_catalog::AddOnContentCatalog,
        search_directories: bool,
    ) -> Result<()> {
        self.mod_program.store(program_id, Ordering::Release);
        let mut mods = self.mods.lock().unwrap();
        let search = if search_directories {
            vec![
                ensure_base_dir_structure(&self.options.mods_directory)
                    .map_err(|e| Error::new("mods", e))?,
                ensure_base_dir_structure(&self.options.sd_mods_directory)
                    .map_err(|e| Error::new("mods", e))?,
            ]
        } else {
            Vec::new()
        };
        mods.collect_mods(
            std::iter::once(program_id).chain(add_on_content.title_ids()),
            &search,
        )
        .map_err(|e| Error::new("mods", e))
    }
    fn prepare(&self, launch: &mut LaunchContent, options: LaunchOptions) -> Result<()> {
        let mods = self.mods.lock().unwrap();
        *self.selector.lock().unwrap() = if launch.exefs.is_some() {
            mods.apply_exefs_to_launch(launch, options)
                .map_err(|e| Error::new("ExeFS mods", e))?
        } else {
            None
        };
        if !launch.homebrew {
            mods.apply_romfs_to_launch(launch)
                .map_err(|e| Error::new("RomFS mods", e))?;
        }
        Ok(())
    }
    fn prepare_exefs(
        &self,
        mut exefs: jinnxd_catalog::OpenedExeFs,
        options: LaunchOptions,
    ) -> Result<LaunchContent> {
        let mods = self.mods.lock().unwrap();
        if let Some(replacement) = mods
            .replace_exefs_partition(exefs.program_id())
            .map_err(|e| Error::new("ExeFS mods", e))?
        {
            exefs
                .replace_partition(replacement)
                .map_err(|e| Error::new("ExeFS mods", e))?;
        }
        let mut launch = exefs
            .prepare(None, options)
            .map_err(|e| Error::content(&e))?;
        *self.selector.lock().unwrap() = mods
            .apply_exefs_files_to_launch(&mut launch, options)
            .map_err(|e| Error::new("ExeFS mods", e))?;
        Ok(launch)
    }
    fn process_created(
        &self,
        process: &Process,
        launch: &LaunchContent,
        firmware_version: Option<&str>,
    ) -> Result<()> {
        let pid = process.identity().id;
        let info = ProcessTamperInfo::from_process(process);
        self.mods
            .lock()
            .unwrap()
            .load_cheats(launch.program_id, info.as_ref(), &self.tamper)
            .map_err(|e| Error::new("cheats", e))?;
        if let Some(engine) = process.cpu_engine() {
            // The persistent cache stays off while the guest debugger is enabled.
            if let Some(paths) = self.initialize_cpu_cache(launch, pid, firmware_version)?
                && !engine.debugging()
            {
                process
                    .start_cpu_persistence(paths)
                    .map_err(|e| Error::new("CPU cache", e))?;
                self.cpu_errors.lock().unwrap().insert(pid, None);
            }
            self.cpu_loading.lock().unwrap().insert(
                pid,
                engine.load_state().subscribe(Arc::new(log_cache_progress)),
            );
        }
        if let Some(enabled) = &self.options.enabled_cheats {
            self.tamper.enable_cheats(enabled);
        }
        if self.play.lock().unwrap().is_none() {
            let application_id = launch.program_id;
            let mut metadata = self
                .store
                .metadata(application_id)
                .map_err(|e| Error::new("application metadata", e))?;
            if !launch.program_name.is_empty() {
                metadata.title = Some(launch.program_name.clone());
            }
            metadata.record_launch(Utc::now());
            self.store
                .save_metadata(application_id, &metadata)
                .map_err(|e| Error::new("application metadata", e))?;
            *self.play.lock().unwrap() = Some(PlaySession {
                application_id,
                active: Duration::ZERO,
                running_since: Some(Instant::now()),
            });
        }
        Ok(())
    }
    fn title_cache_directory(&self, launch: &LaunchContent) -> Option<PathBuf> {
        (!launch.is_standalone_homebrew()).then(|| self.cache_root(launch.program_id))
    }
    fn shader_session(
        &self,
        launch: &LaunchContent,
        compiler: Arc<ComputeCompiler>,
        static_programs: Option<PathBuf>,
        prewarm: PrewarmMode,
        translation: TranslationTarget,
    ) -> Result<Option<ProcessShaderSession>> {
        let mut options = self.options.shader.clone();
        options.static_programs = static_programs.or(options.static_programs);
        options.translation = translation;
        // `JINNXD_SHADER_PREWARM=1` prewarms stored programs in the background.
        options.prewarm = match prewarm {
            PrewarmMode::Stored if std::env::var("JINNXD_SHADER_PREWARM").as_deref() == Ok("1") => {
                PrewarmMode::Background
            }
            prewarm => prewarm,
        };
        options.namespace = if launch.is_standalone_homebrew() {
            ShaderCacheNamespace::homebrew(self.options.homebrew_shader_cache_id.as_deref())
        } else {
            Some(ShaderCacheNamespace::program(launch.program_id))
        };
        options.cache_directory = if self.options.shader_cache {
            Some(
                options
                    .cache_directory
                    .unwrap_or_else(|| self.cache_root(launch.program_id).join("shader")),
            )
        } else {
            None
        };
        let mut session = ProcessShaderSession::new(compiler, options)
            .map_err(|e| Error::new("shader cache", e))?;
        session.add_progress_handler(Arc::new(log_shader_progress));
        Ok(Some(session))
    }
    fn pause(&self, paused: bool) -> Result<()> {
        if let Some(play) = self.play.lock().unwrap().as_mut() {
            play.pause(paused);
        }
        Ok(())
    }
    fn update_input(&self, controllers: &[ControllerSample]) {
        self.tamper.update_input(controllers.iter().map(|sample| {
            (
                PlayerIndex::from(u64::from(sample.player)),
                sample.buttons as i64,
            )
        }));
    }
    fn poll(&self, processes: &ProcessRegistry) -> Result<()> {
        self.cpu_loading
            .lock()
            .unwrap()
            .retain(|pid, _| processes.process(*pid).is_some());
        self.cpu_errors.lock().unwrap().retain(|pid, reported| {
            let Some(process) = processes.process(*pid) else {
                return false;
            };
            let error = process.cpu_persistence_error();
            if error != *reported {
                if let Some(error) = &error {
                    log::warn!(target:"Ptc", "Native cache writer: {error}");
                }
                *reported = error;
            }
            true
        });
        Ok(())
    }
    fn shutdown(&self) -> Result<()> {
        let mut error = self
            .tamper
            .shutdown()
            .err()
            .map(|_| Error::new("cheats", "runner panicked"));
        self.cpu_errors.lock().unwrap().clear();
        self.cpu_loading.lock().unwrap().clear();
        if let Some(mut play) = self.play.lock().unwrap().take() {
            play.pause(true);
            let saved = self
                .store
                .metadata(play.application_id)
                .and_then(|mut metadata| {
                    metadata.record_played(Utc::now(), play.active)?;
                    self.store.save_metadata(play.application_id, &metadata)
                });
            if let Err(e) = saved {
                error.get_or_insert_with(|| Error::new("application metadata", e));
            }
        }
        error.map_or(Ok(()), Err)
    }
    fn user_channel(&self) -> Arc<dyn UserChannel> {
        self.channel.clone()
    }
}
impl Drop for ApplicationState {
    fn drop(&mut self) {
        // Explicit shutdown returns failures; Drop is best-effort.
        drop(self.shutdown());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jinnxd_catalog::{ContentLoader, SelectionStore};
    use jinnxd_content::keys::KeySet;
    use jinnxd_kernel::{
        PreparationLimits, PreparationOptions, ProcessConfig, ProcessMemoryInput, ProcessStatus,
    };
    use std::fs;
    const APP: u64 = 0x0100000000010000;
    fn nso() -> Vec<u8> {
        let mut bytes = vec![0; 0x3100];
        bytes[..4].copy_from_slice(b"NSO0");
        for (header, file, memory) in [
            (0x10, 0x100u32, 0u32),
            (0x20, 0x1100, 0x1000),
            (0x30, 0x2100, 0x2000),
        ] {
            bytes[header..header + 4].copy_from_slice(&file.to_le_bytes());
            bytes[header + 4..header + 8].copy_from_slice(&memory.to_le_bytes());
            bytes[header + 8..header + 12].copy_from_slice(&0x1000u32.to_le_bytes());
        }
        bytes[0x40] = 0x42;
        bytes[0x100..0x104].copy_from_slice(&0x91000400u32.to_le_bytes());
        bytes[0x104..0x108].copy_from_slice(&0xd40000e1u32.to_le_bytes());
        bytes
    }
    fn launch(root: &std::path::Path) -> LaunchContent {
        let exefs = root.join("exefs");
        fs::create_dir_all(&exefs).unwrap();
        fs::write(exefs.join("main"), nso()).unwrap();
        fs::write(
            exefs.join("main.npdm"),
            crate::test_fixtures::program_npdm(APP),
        )
        .unwrap();
        let loader = ContentLoader::new(KeySet::default(), SelectionStore::new(root.join("games")));
        let mut launch = loader
            .open_unpacked(&exefs)
            .and_then(|exefs| exefs.prepare(None, LaunchOptions::default()))
            .unwrap();
        launch.program_id = APP;
        launch.application_id = APP;
        launch.program_name = "State test".into();
        launch
    }
    fn process(registry: &mut ProcessRegistry, launch: &mut LaunchContent) -> u64 {
        let modules = std::mem::take(&mut launch.modules);
        let (names, images): (Vec<_>, Vec<_>) = modules
            .into_iter()
            .map(|module| (module.name, module.image))
            .unzip();
        let input = ProcessMemoryInput::application(
            &images,
            &launch.metadata.view(),
            b"state",
            launch.program_id,
            PreparationLimits {
                max_modules: 1,
                max_code_bytes: 0x3000,
                max_metadata_bytes: 0x8000,
            },
            PreparationOptions::default(),
        )
        .unwrap();
        launch.modules = names
            .into_iter()
            .zip(images)
            .map(|(name, image)| jinnxd_catalog::ExecutableModule { name, image })
            .collect();
        let pid = registry
            .create_application(
                input,
                ProcessConfig {
                    process_id: 0,
                    main_thread_id: 0,
                    memory_limit: 0x100000,
                    thread_limit: 800,
                    tls_page_limit: u32::MAX,
                    check_kernel_version: false,
                    allow_code_memory_for_jit: false,
                },
            )
            .unwrap();
        registry
            .process(pid)
            .unwrap()
            .configure_cpu(jinnxd_cpu::dispatch::lifecycle::CpuOptions {
                workers: 1,
                ..Default::default()
            })
            .unwrap();
        pid
    }
    #[test]
    fn session_precompile_reuses_artifacts_without_window() {
        use crate::{
            AudioBackend, AudioOptions, LaunchMode, LaunchRequest, RuntimeOptions,
            RuntimeProviders, Session, SessionState,
        };
        let root =
            std::env::temp_dir().join(format!("jinnxd-session-precompile-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        // The existing unpacked NSO fixture enables a real title cache; NRO
        // homebrew would exercise only the refusal for a disabled cache.
        let _ = launch(&root);
        let state = Arc::new(ApplicationState::new(ApplicationStateOptions::new(
            root.clone(),
        )));
        let options = || RuntimeOptions {
            data_directory: root.clone(),
            audio: AudioOptions {
                backend: AudioBackend::Dummy,
                volume: 1.0,
            },
            ..Default::default()
        };
        let mut request = LaunchRequest::new(root.join("exefs"));
        request.mode = LaunchMode::PrecompileCpu;
        let mut session = Session::prepare(
            options(),
            request.clone(),
            RuntimeProviders {
                application: Some(state.clone()),
                ..Default::default()
            },
        )
        .unwrap();
        let native = root
            .join("games")
            .join(format!("{:016x}", session.launch_content().program_id))
            .join("cache/cpu/0/0-default.ptc2");
        let control = session.control();
        let weak = {
            let registry = control.process_registry().unwrap();
            let processes = registry.lock().unwrap();
            let process = processes.process(session.process_id()).unwrap();
            assert_eq!(process.status(), ProcessStatus::Created);
            assert_eq!(process.cpu_engine().unwrap().cached_count(), 0);
            Arc::downgrade(&process.cpu_engine().unwrap())
        };
        session
            .precompile_cpu(&std::sync::atomic::AtomicBool::new(false))
            .unwrap();
        assert_eq!(control.state(), SessionState::Stopped);
        assert!(control.process_registry().is_none());
        assert!(weak.upgrade().is_none());
        assert!(native.is_file());
        assert!(
            session
                .precompile_cpu(&std::sync::atomic::AtomicBool::new(false))
                .is_err()
        );
        // A second static pass reads the index without installing native code.
        let mut warm = Session::prepare(
            options(),
            request,
            RuntimeProviders {
                application: Some(state.clone()),
                ..Default::default()
            },
        )
        .unwrap();
        {
            let registry = warm.control().process_registry().unwrap();
            let processes = registry.lock().unwrap();
            let process = processes.process(warm.process_id()).unwrap();
            assert_eq!(process.status(), ProcessStatus::Created);
            assert_eq!(process.cpu_engine().unwrap().cached_count(), 0);
        }
        warm.precompile_cpu(&std::sync::atomic::AtomicBool::new(false))
            .unwrap();
        assert_eq!(warm.control().state(), SessionState::Stopped);
        let mut run_request = LaunchRequest::new(root.join("exefs"));
        run_request.mode = LaunchMode::Run;
        let mut normal = Session::prepare(
            options(),
            run_request,
            RuntimeProviders {
                application: Some(state.clone()),
                ..Default::default()
            },
        )
        .unwrap();
        {
            let registry = normal.control().process_registry().unwrap();
            let processes = registry.lock().unwrap();
            let process = processes.process(normal.process_id()).unwrap();
            assert_eq!(process.status(), ProcessStatus::Created);
            assert_eq!(process.cpu_engine().unwrap().cached_count(), 0);
        }
        normal.shutdown().unwrap();
        drop(normal);
        drop(warm);
        drop(session);
        drop(state);
        // Without a cache the pass refuses, and its report still ends the session.
        fs::remove_file(&native).unwrap();
        let mut disabled = ApplicationStateOptions::new(root.clone());
        disabled.cpu_cache = false;
        let mut request = LaunchRequest::new(root.join("exefs"));
        request.mode = LaunchMode::PrecompileCpu;
        let mut refused = Session::prepare(
            options(),
            request,
            RuntimeProviders {
                application: Some(Arc::new(ApplicationState::new(disabled))),
                ..Default::default()
            },
        )
        .unwrap();
        refused
            .precompile_cpu(&std::sync::atomic::AtomicBool::new(false))
            .unwrap();
        assert_eq!(refused.control().state(), SessionState::Stopped);
        assert!(!native.exists());
        drop(refused);
        fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn failed_module_load_clears_previous_title_patches() {
        let root = std::env::temp_dir().join(format!(
            "jinnxd-unpacked-collection-failure-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let patches = root.join("mods/exefs_patches/Previous");
        fs::create_dir_all(&patches).unwrap();
        let mut ips = b"PATCH\0\x01\0\0\x04".to_vec();
        ips.extend_from_slice(&0x91000800u32.to_le_bytes());
        ips.extend_from_slice(b"EOF");
        fs::write(patches.join("42.ips"), ips).unwrap();
        let state = Arc::new(ApplicationState::new(ApplicationStateOptions::new(
            root.clone(),
        )));
        let mut previous = launch(&root);
        {
            let mut mods = state.mods.lock().unwrap();
            mods.collect_mods(
                [APP],
                &[ensure_base_dir_structure(&root.join("mods")).unwrap()],
            )
            .unwrap();
            mods.apply_exefs_to_launch(&mut previous, LaunchOptions::default())
                .unwrap();
        }
        assert_eq!(
            &previous.modules[0].image.program()[..4],
            &0x91000800u32.to_le_bytes()
        );
        fs::write(root.join("exefs/main"), b"invalid NSO").unwrap();
        let options = crate::RuntimeOptions {
            data_directory: root.clone(),
            audio: crate::AudioOptions {
                backend: crate::AudioBackend::Dummy,
                volume: 1.0,
            },
            ..Default::default()
        };
        let error = crate::Session::prepare(
            options,
            crate::LaunchRequest::new(root.join("exefs")),
            crate::RuntimeProviders {
                application: Some(state.clone()),
                ..Default::default()
            },
        )
        .err()
        .expect("the unpacked module is invalid");
        assert_eq!(error.phase, "content launch");
        let mut fresh = launch(&root);
        state
            .mods
            .lock()
            .unwrap()
            .apply_exefs_to_launch(&mut fresh, LaunchOptions::default())
            .unwrap();
        assert_eq!(
            &fresh.modules[0].image.program()[..4],
            &0x91000400u32.to_le_bytes(),
            "unpacked collection clears previous patches before reading modules"
        );
        drop(state);
        fs::remove_dir_all(root).unwrap();
    }

    /// A NUP launch replaces the base's ExeFS and RomFS with its bundled
    /// update's, so title mods must match the update's modules and layer over
    /// the update's RomFS, not the base's.
    #[test]
    fn nup_launch_applies_mods_to_its_bundled_update() {
        use jinnxd_content::romfs::{RomFsArchive, RomFsLimits};
        use jinnxd_filesystem::StorageReader;
        const NUP_APP: u64 = 0x0100000012340000;
        // The fixture fills each `main` build ID with its text byte: the base
        // with 0x31 and the bundled update with 0x73.
        let base_build_id = "31".repeat(32);
        let update_build_id = "73".repeat(32);
        let root = std::env::temp_dir().join(format!("jinnxd-nup-mods-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let title = root.join(format!("mods/contents/{NUP_APP:016x}/Mod"));
        fs::create_dir_all(title.join("romfs/nested")).unwrap();
        fs::create_dir_all(title.join("exefs")).unwrap();
        fs::write(title.join("romfs/nested/shared"), b"modded").unwrap();
        fs::write(title.join("romfs/added"), b"added").unwrap();
        // IPS offsets count the 0x100-byte NSO header, so 0x100 is text byte 0.
        for (build_id, offset, byte) in [
            (&update_build_id, 0x100u32, 0xaa),
            (&base_build_id, 0x101, 0xbb),
        ] {
            // One record: a 24-bit big-endian offset, a 16-bit big-endian size
            // and the data.
            let mut ips = b"PATCH".to_vec();
            ips.extend_from_slice(&offset.to_be_bytes()[1..]);
            ips.extend_from_slice(&1u16.to_be_bytes());
            ips.push(byte);
            ips.extend_from_slice(b"EOF");
            fs::write(title.join(format!("exefs/{build_id}.ips")), ips).unwrap();
        }
        let path = root.join("bundle.nup");
        fs::write(
            &path,
            include_bytes!("../../jinnxd-content/tests/data/nup-bundle.nup"),
        )
        .unwrap();
        // The synthetic fixture cannot start a process, so this makes the two
        // calls `Session::prepare` makes for a package launch before process
        // creation: `hooks.collect_mods(launch.program_id,
        // &launch.add_on_content, true)` and `hooks.prepare(&mut launch, ..)`.
        let state = ApplicationState::new(ApplicationStateOptions::new(root.clone()));
        let mut launch =
            ContentLoader::new(KeySet::default(), SelectionStore::new(root.join("games")))
                .prepare_with_registration(&path, LaunchOptions::default(), |_, _| Ok(()))
                .unwrap();
        state
            .collect_mods(launch.program_id, &launch.add_on_content, true)
            .unwrap();
        state
            .prepare(&mut launch, LaunchOptions::default())
            .unwrap();
        assert_eq!(launch.modules[0].name, "main");
        assert_eq!(
            &launch.modules[0].image.program()[..4],
            [0xaa, 0x73, 0x73, 0x73]
        );
        let mut archive = RomFsArchive::open(
            StorageReader::new(launch.romfs.clone().unwrap()),
            RomFsLimits {
                max_metadata_bytes: 1 << 20,
                max_entries: 1 << 10,
            },
        )
        .unwrap();
        // Only the base's RomFS has `/removed`; the update's does not.
        assert!(archive.find_file(b"/removed").unwrap().is_none());
        let mut read = |path: &str| {
            let node = archive.find_file(path.as_bytes()).unwrap().unwrap();
            let mut bytes = vec![0; archive.entry(node).unwrap().size as usize];
            archive.read(node, 0, &mut bytes).unwrap();
            bytes
        };
        assert_eq!(read("/nested/shared"), b"modded");
        assert_eq!(read("/added"), b"added");
        assert_eq!(read("/plain"), b"raw");
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn cpu_cache_identity_selects_firmware_only_for_system_programs() {
        let root =
            std::env::temp_dir().join(format!("jinnxd-cache-version-{}", std::process::id()));
        let state = ApplicationState::new(ApplicationStateOptions::new(root.clone()));
        let mut launch = launch(&root);
        launch.display_version = "1.2.3".into();
        for (program_id, metadata_id, firmware, version) in [
            (
                SYSTEM_PROGRAM_ID_MAX,
                SYSTEM_PROGRAM_ID_MAX,
                Some("19.0.0"),
                "19.0.0",
            ),
            (
                SYSTEM_PROGRAM_ID_MAX + 1,
                SYSTEM_PROGRAM_ID_MAX + 1,
                Some("19.0.0"),
                "1.2.3",
            ),
            (0x0100000000001000, 0x0100000000001000, None, "0"),
            (
                0x0100000000001000,
                0x0100000000001000,
                Some("20.0.0"),
                "20.0.0",
            ),
            (APP, SYSTEM_PROGRAM_ID_MAX, Some("19.0.0"), "19.0.0"),
            (SYSTEM_PROGRAM_ID_MAX, APP, Some("19.0.0"), "1.2.3"),
        ] {
            launch.program_id = program_id;
            launch.metadata = jinnxd_catalog::ProgramMetadata::from_bytes(
                crate::test_fixtures::program_npdm(metadata_id),
            )
            .unwrap();
            let paths = state
                .initialize_cpu_cache(&launch, 1, firmware)
                .unwrap()
                .unwrap();
            let cache = root.join(format!("games/{program_id:016x}/cache/cpu/0"));
            assert_eq!(paths.native, cache.join(format!("{version}-default.ptc2")));
            assert_eq!(paths.profile, cache.join(format!("{version}-default.info")));
        }
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn invalid_cache_metadata_disables_only_persistence() {
        let root =
            std::env::temp_dir().join(format!("jinnxd-invalid-cache-{}", std::process::id()));
        let state = ApplicationState::new(ApplicationStateOptions::new(root.clone()));
        let mut launch = launch(&root);
        launch.display_version = "1.0/invalid".into();
        state
            .collect_mods(launch.program_id, &launch.add_on_content, true)
            .unwrap();
        let mut registry = crate::test_registry::create(0x1000000).unwrap();
        let pid = process(&mut registry, &mut launch);
        let process = registry.process(pid).unwrap();
        state.process_created(&process, &launch, None).unwrap();
        assert!(!root.join(format!("games/{APP:016x}/cache/cpu")).exists());
        process.start().unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        let exit = process.identity().wait_source();
        while !exit.is_signaled() || process.status() != ProcessStatus::Exited {
            assert!(Instant::now() < deadline, "guest did not signal exit");
            std::thread::yield_now();
        }
        assert!(process.halt().is_none());
        assert_eq!(process.status(), ProcessStatus::Exited);
        state.shutdown().unwrap();
        drop(registry);
        drop(state);
        fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn application_hooks_keep_channel_across_guest_restart() {
        let root =
            std::env::temp_dir().join(format!("jinnxd-application-hooks-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let patches = root.join("mods/exefs_patches/State");
        fs::create_dir_all(&patches).unwrap();
        let mut ips = b"PATCH\0\x01\0\0\x04".to_vec();
        ips.extend_from_slice(&0x91000800u32.to_le_bytes());
        ips.extend_from_slice(b"EOF");
        fs::write(patches.join("42.ips"), ips).unwrap();
        let state = ApplicationState::new(ApplicationStateOptions::new(root.clone()));
        let mut launch = launch(&root);
        state
            .collect_mods(launch.program_id, &launch.add_on_content, true)
            .unwrap();
        state
            .prepare(&mut launch, LaunchOptions::default())
            .unwrap();
        assert_eq!(
            &launch.modules[0].image.program()[..4],
            &0x91000800u32.to_le_bytes()
        );
        let mut registry = crate::test_registry::create(0x1000000).unwrap();
        let pid = process(&mut registry, &mut launch);
        let process = registry.process(pid).unwrap();
        state.process_created(&process, &launch, None).unwrap();
        process.start().unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let exit = process.identity().wait_source();
        while !exit.is_signaled() || process.status() != ProcessStatus::Exited {
            assert!(
                std::time::Instant::now() < deadline,
                "patched guest did not signal exit"
            );
            std::thread::yield_now();
        }
        assert!(process.halt().is_none());
        assert_eq!(process.status(), ProcessStatus::Exited);
        let mut metadata = state.store().metadata(APP).unwrap();
        metadata.favorite = true;
        state.store().save_metadata(APP, &metadata).unwrap();
        state.channel().push(Arc::new(Mutex::new(vec![0x12])));
        state.channel().execute_program(0, 3).unwrap();
        state.pause(true).unwrap();
        state.shutdown().unwrap();
        let metadata = ApplicationStore::new(root.join("games"))
            .metadata(APP)
            .unwrap();
        assert!(metadata.favorite);
        assert!(metadata.played_ticks > 0);
        state.shutdown().unwrap();
        assert_eq!(
            state.store().metadata(APP).unwrap().played_ticks,
            metadata.played_ticks
        );
        state
            .collect_mods(launch.program_id, &launch.add_on_content, true)
            .unwrap();
        state
            .prepare(&mut launch, LaunchOptions::default())
            .unwrap();
        assert_eq!(state.channel().index(), 3);
        assert_eq!(&*state.channel().pop().unwrap().lock().unwrap(), &[0x12]);
        let fresh = ApplicationState::new(ApplicationStateOptions::new(root.clone()));
        assert!(fresh.channel().is_empty());
        assert_eq!(fresh.channel().index(), 0);
        drop(registry);
        drop(state);
        drop(fresh);
        fs::remove_dir_all(root).unwrap();
    }
}
