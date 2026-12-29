use crate::{
    ClockStart, Error, Result, RuntimeOptions, RuntimeProviders, SessionControl, VsyncMode,
};
use jinnxd_catalog::{InstalledCatalog, LaunchContent, LaunchOptions};
use jinnxd_content::keys::KeySet;
use jinnxd_filesystem::{ProcessRomFs, SaveRepository};
use jinnxd_gpu::GpuRuntime;
use jinnxd_kernel::{
    ProcessRegistry,
    service_host::{
        HleServerOwner, HleSmStartup, HostedOptions, HostedServer, KernelSmRegistry,
        ServiceStorage, SmServiceFactory, start_hle,
    },
};
use jinnxd_services::{
    applet::{
        self, AmEnvironment,
        configured::ConfiguredProvider,
        context::AppletContext,
        functions::{
            ApplicationFunctionsContext, InMemoryUserChannel, application_functions_factory,
        },
        layers::IndirectLayers,
        operation_mode::OperationMode,
        seams::Seams,
        state::AppletState,
    },
    application::{self, AccountStore, arp::ArpRegistry, fonts::FontStore, mii::MiiDatabase},
    display::{
        DisplayManager,
        adjunct::{Backlight, ClockRequests},
        capture::AlbumManager,
    },
    filesystem::{
        self, ContentAccess, FsServices, FsTime, LoadedPrograms, SplService,
        process_services::ProcessServices,
    },
    gsv::GraphicsSystem,
    hid::{self, HidState},
    network::{
        self,
        bsd_service::BsdRuntime,
        dns::{NativeLookup, Resolver},
        ldn::LdnRuntime,
        nifm::NifmState,
        nsd::NsdState,
        ssl_service::SslCertificateStore,
    },
    nfc::NfcState,
    nv::{NvDriver, host1x::Host1x},
    sdk::{self, SdkServerOwner},
    system::{
        self,
        power::PerformanceState,
        settings::{SettingsState, language_code},
        time::{TickSource, TimeState, compensate_time_offset, host_is_daylight_saving_time},
        timezone_service::TimeZoneState,
    },
};
use std::sync::{
    Arc, Mutex, RwLock,
    atomic::{AtomicBool, AtomicU64},
};

pub(crate) struct Services {
    pub processes: Arc<Mutex<ProcessRegistry>>,
    pub registry: Arc<KernelSmRegistry>,
    hle: Vec<Arc<HleServerOwner>>,
    sdk: Vec<Arc<SdkServerOwner>>,
    jit: Arc<jinnxd_services::jit::JitRuntime>,
    pub gpu: GpuRuntime,
    pub nv: Option<Arc<NvDriver>>,
    pub(crate) gsv: Option<Arc<GraphicsSystem>>,
    pub display: Option<Arc<DisplayManager>>,
    pub ldn: Option<Arc<LdnRuntime>>,
    bsd: Option<Arc<BsdRuntime>>,
    closed: bool,
}
pub(crate) struct Composition {
    pub services: Services,
    /// The GPU queue's consumer, until the GPU thread's executor owns it.
    pub gpu_queue: Option<jinnxd_gpu::QueueOwner>,
    pub hid: Arc<HidState>,
    /// Docked or handheld, which the frontend changes while the game runs.
    pub operation_mode: OperationMode,
    pub nfc: Arc<NfcState>,
    pub programs: Arc<LoadedPrograms>,
    pub romfs: Arc<ProcessRomFs>,
    pub filesystem: Arc<FsServices>,
    pub accounts: Arc<AccountStore>,
    pub arp: Arc<ArpRegistry>,
    pub bcat_application_id: Arc<AtomicU64>,
    pub firmware_version: Option<String>,
    /// The installed firmware's version, none when the compatibility
    /// baseline stands in for missing firmware.
    pub installed_firmware: Option<String>,
}
/// Save state initialized before unpacked executable loading and retained for
/// the session's FS and account services.
pub(crate) struct PreparedSaveData {
    pub time: Arc<FsTime>,
    pub saves: Arc<SaveRepository>,
    pub accounts: Arc<AccountStore>,
}
impl Services {
    pub(crate) fn check_ldn_fault(&self) -> Result<()> {
        self.ldn
            .as_ref()
            .and_then(|ldn| ldn.take_host_fault())
            .map_or(Ok(()), |fault| Err(Error::service("LDN callback", fault)))
    }
    fn start_hle(&mut self, name: &[u8], ignore_missing: bool) -> Result<Arc<HostedServer>> {
        let owner = start_hle(
            &self.processes,
            name,
            hle_options(false, ignore_missing),
            None,
        )
        .map_err(|e| Error::new("service startup", e))?;
        self.hle.push(owner.clone());
        owner
            .wait_ready()
            .map_err(|e| Error::new("service readiness", e))
    }
    fn register(
        &self,
        factories: Vec<(jinnxd_ipc::sm::ServiceName, SmServiceFactory)>,
    ) -> Result<()> {
        for (name, factory) in factories {
            self.registry
                .register_factory(name, factory)
                .map_err(|e| Error::service("service registration", e))?;
        }
        Ok(())
    }
    /// Disposes SurfaceFlinger once the application is terminated: every
    /// layer's queue prepares for exit.
    pub(crate) fn prepare_for_exit(&self) {
        if let Some(display) = &self.display {
            display.shutdown();
        }
    }
    /// The rest of the teardown after the application and `prepare_for_exit`:
    /// the HLE services terminate, then the NV devices close, and the GPU is
    /// disposed last. A stage that fails or panics skips none of the later
    /// ones; the first panic continues after them.
    pub(crate) fn shutdown(&mut self) -> Result<()> {
        if self.closed {
            return Ok(());
        }
        self.closed = true;
        let mut stages = ShutdownStages::default();
        // A service thread inside a blocking socket call cannot end until its socket closes.
        if let Some(bsd) = &self.bsd {
            stages.run(|| {
                bsd.close_all();
                Ok(())
            });
        }
        stages.run(|| {
            self.jit
                .shutdown()
                .map_err(|error| Error::service("JIT shutdown", error))
        });
        for owner in self.sdk.drain(..).rev() {
            stages.run(|| {
                owner
                    .shutdown()
                    .map_err(|error| Error::service("SDK shutdown", error))
            });
        }
        stages.run(|| {
            jinnxd_kernel::shutdown_hosted(&self.processes)
                .map_err(|error| Error::service("service shutdown", error))
        });
        stages.run(|| {
            self.hle.clear();
            Ok(())
        });
        if let Some(nv) = &self.nv {
            stages.run(|| {
                nv.shutdown()
                    .map_err(|error| Error::service("NV shutdown", error))
            });
        }
        stages.run(|| {
            self.gpu.shutdown();
            Ok(())
        });
        stages.finish()
    }
}
/// Runs every stage of a shutdown and keeps the first error and panic.
#[derive(Default)]
struct ShutdownStages {
    failure: Option<Error>,
    panic: Option<Box<dyn std::any::Any + Send>>,
}
impl ShutdownStages {
    fn run(&mut self, stage: impl FnOnce() -> Result<()>) {
        // The services are used for nothing but their later stages, and the
        // panic resumes once those have run.
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(stage)) {
            Ok(Ok(())) => {}
            Ok(Err(error)) => {
                self.failure.get_or_insert(error);
            }
            Err(panic) => {
                self.panic.get_or_insert(panic);
            }
        }
    }
    /// Resumes the first panic: the threads its stage had yet to stop may
    /// still run, which the session's owner must learn. The panic hides the
    /// first error from the owner, so that is logged.
    fn finish(self) -> Result<()> {
        if let Some(panic) = self.panic {
            if let Some(error) = &self.failure {
                log::error!(target: "Service", "Service teardown failed: {error}");
            }
            std::panic::resume_unwind(panic);
        }
        self.failure.map_or(Ok(()), Err)
    }
}
impl Drop for Services {
    /// Services composed for a session that never ran end as at its
    /// shutdown, the display first. Nobody is left to return a failure to,
    /// so it is logged.
    fn drop(&mut self) {
        if !self.closed {
            self.prepare_for_exit();
            if let Err(error) = self.shutdown() {
                log::error!(target: "Service", "Service teardown failed: {error}");
            }
        }
    }
}

pub(crate) fn compose(
    options: &mut RuntimeOptions,
    providers: &mut RuntimeProviders,
    control: &SessionControl,
    launch: &LaunchContent,
    keys: KeySet,
    launch_options: LaunchOptions,
    prepared_saves: Option<PreparedSaveData>,
) -> Result<Composition> {
    let (prepared_storage, prepared_accounts) = match prepared_saves {
        Some(prepared) => (
            Some((prepared.time, prepared.saves)),
            Some(prepared.accounts),
        ),
        None => (None, None),
    };
    let processes = control.registry()?;
    let kernel = processes.lock().unwrap().kernel.clone();
    let registry = Arc::new(KernelSmRegistry::new());
    let (gpu, gpu_queue) = GpuRuntime::new();
    gpu.set_gpu_time(options.gpu.gpu_time);
    let mut services = Services {
        processes: processes.clone(),
        registry: registry.clone(),
        hle: Vec::new(),
        sdk: Vec::new(),
        jit: Arc::new(jinnxd_services::jit::JitRuntime::new(
            &processes,
            &registry,
            {
                let control = control.clone();
                let mut cpu = crate::session::effective_cpu_options(
                    &options.cpu,
                    options.debugger.enabled,
                    launch.target(),
                );
                cpu.workers = 0;
                Arc::new(move |process| {
                    process
                        .configure_cpu(cpu.clone())
                        .map_err(|error| jinnxd_ipc::ServiceFault::Native(Box::new(error)))?;
                    crate::cpu::GuestExecution::configure_background(&control, process)
                        .map_err(|error| jinnxd_ipc::ServiceFault::Native(Box::new(error)))
                })
            },
        )),
        gpu: gpu.clone(),
        nv: None,
        gsv: None,
        display: None,
        ldn: None,
        bsd: None,
        closed: false,
    };
    let common = Arc::new(Mutex::new(None::<Arc<HleServerOwner>>));
    let startup_common = common.clone();
    let weak = Arc::downgrade(&processes);
    let ignore_missing = options.system.ignore_missing_services;
    let sm = start_hle(
        &processes,
        b"Sm",
        hle_options(true, ignore_missing),
        Some(HleSmStartup {
            registry: registry.clone(),
            create_common: Arc::new(move || {
                let mut common = startup_common.lock().unwrap();
                if let Some(owner) = &*common {
                    return Ok(owner.clone());
                }
                let processes = weak
                    .upgrade()
                    .ok_or(jinnxd_kernel::KernelError::InvalidState)?;
                let owner = start_hle(
                    &processes,
                    b"Common",
                    hle_options(false, ignore_missing),
                    None,
                )?;
                *common = Some(owner.clone());
                Ok(owner)
            }),
        }),
    )
    .map_err(|e| Error::new("SM startup", e))?;
    services.hle.push(sm.clone());
    sm.wait_ready().map_err(|e| Error::new("SM readiness", e))?;
    let common_owner = {
        let mut common = common.lock().unwrap();
        if let Some(owner) = &*common {
            owner.clone()
        } else {
            let owner = start_hle(
                &processes,
                b"Common",
                hle_options(false, ignore_missing),
                None,
            )
            .map_err(|e| Error::new("Common startup", e))?;
            *common = Some(owner.clone());
            owner
        }
    };
    services.hle.push(common_owner.clone());
    let common_server = common_owner
        .wait_ready()
        .map_err(|e| Error::new("Common readiness", e))?;
    let fs_server = services.start_hle(b"Fs", ignore_missing)?;
    let hid_server = services.start_hle(b"Hid", ignore_missing)?;
    let nv_server = services.start_hle(b"Nv", ignore_missing)?;
    let time_server = services.start_hle(b"Time", ignore_missing)?;
    let bsd_server = services.start_hle(b"Bsd", ignore_missing)?;
    let ldn_server = services.start_hle(b"Ldn", ignore_missing)?;
    let catalog = Arc::new(Mutex::new(
        InstalledCatalog::new(&options.data_directory)
            .map_err(|e| Error::new("installed content", e))?,
    ));
    let runtime_version = jinnxd_catalog::FirmwareManager::runtime_version_in(
        &mut catalog.lock().unwrap(),
        &keys,
        launch_options,
    )
    .map_err(|error| Error::new("firmware version", error))?;
    let version = runtime_version.version;
    let firmware_major = u32::from(version.major);
    let installed_firmware = runtime_version
        .installed
        .then(|| version.version_string.clone());
    let firmware_version = Some(version.version_string);
    let content = Arc::new(ContentAccess::new(
        catalog,
        Arc::new(RwLock::new(keys.clone())),
        launch_options,
    ));
    let programs = Arc::new(LoadedPrograms::new(kernel.clone()));
    let settings = Arc::new(RwLock::new(SettingsState {
        language_code: language_code(options.system.language_index)
            .map_err(|e| Error::new("language", e))?,
        region: options.system.region,
        ..Default::default()
    }));
    let performance = Arc::new(Mutex::new(PerformanceState::default()));
    let scalar = control.shared.clock.scalar();
    let clock = control.shared.clock.clone();
    let ticks: TickSource = Arc::new(move || {
        use jinnxd_cpu::guest::SystemRegisterSource;
        (clock.counter(), clock.frequency())
    });
    let now = boot_time(options.system.clock_start)?;
    let time = Arc::new(
        TimeState::new(
            &kernel.scheduler.wake_handle(),
            kernel.boot_memory.time.clone(),
            ticks.clone(),
            now,
        )
        .map_err(|e| Error::new("time startup", e))?,
    );
    let timezone = Arc::new(
        TimeZoneState::new(content.clone()).map_err(|e| Error::service("timezone startup", e))?,
    );
    timezone
        .initialize(&options.system.timezone, &time)
        .map_err(|e| Error::service("timezone initialization", e))?;
    let hid = HidState::new(
        &kernel.scheduler.wake_handle(),
        kernel.boot_memory.hid.clone(),
        kernel.boot_memory.infrared.clone(),
    )
    .map_err(|e| Error::new("HID startup", e))?;
    let applet_state = Arc::new(AppletState::boot(&kernel.scheduler.wake_handle()));
    let operation_mode = OperationMode {
        settings: settings.clone(),
        performance: performance.clone(),
        hid: hid.clone(),
        applet: applet_state.clone(),
    };
    operation_mode.apply(options.system.docked);
    let indirect = Arc::new(IndirectLayers::default());
    let host1x = Arc::new(Host1x::new(gpu.clone()));
    let nv = NvDriver::with_host1x(gpu.clone(), &nv_server, Some(host1x));
    services.nv = Some(nv.clone());
    let display = DisplayManager::new(
        nv.clone(),
        kernel.clone(),
        applet_state.clone(),
        indirect.clone(),
        settings.clone(),
        false,
        ticks,
    )
    .map_err(|e| Error::new("display startup", e))?;
    services.display = Some(display.clone());
    let hz = match options.system.vsync_mode {
        VsyncMode::Switch => 60,
        VsyncMode::Custom => u64::from(options.system.custom_refresh_rate),
        VsyncMode::Unbounded => 1,
    };
    display
        .configure_pacing(
            hz,
            scalar,
            options.system.vsync_mode == VsyncMode::Unbounded,
        )
        .map_err(|e| Error::service("display pacing", e))?;
    let ratio = options.gpu.aspect_ratio.ratio();
    display.set_aspect(ratio.is_none(), ratio.unwrap_or(16.0 / 9.0), 1.0);
    services.hle.extend(
        display
            .start_servers(&processes, &registry, ignore_missing)
            .map_err(|e| Error::new("VI startup", e))?,
    );
    let (fs_time, saves) = match prepared_storage {
        Some(storage) => storage,
        None => crate::save_data::open_save_repository(options)?,
    };
    let romfs = Arc::new(ProcessRomFs::default());
    let addons = Arc::new(Mutex::new(launch.add_on_content.clone()));
    let mut filesystem = FsServices::new(
        fs_time,
        saves.clone(),
        content.clone(),
        romfs.clone(),
        programs.clone(),
        addons.clone(),
        providers
            .romfs_mods
            .clone()
            .unwrap_or_else(|| Arc::new(|_, storage| Ok(storage))),
    );
    filesystem = filesystem.with_xc2_menu_fix(
        options.system.xc2_menu_softlock_fix
            && matches!(
                launch.program_id,
                0x0100_f340_0332_c000 | 0x0100_e950_0403_8000
            ),
    );
    if let Some(sink) = &providers.fs_access_log {
        filesystem = filesystem.with_access_log_sink(sink.clone());
    }
    let filesystem = Arc::new(filesystem);
    filesystem.set_access_log_mode(options.system.fs_access_log_mode);
    filesystem
        .initialize_application(launch)
        .map_err(|e| Error::service("application filesystem", e))?;
    let mut process_services = ProcessServices::new(kernel.clone(), launch.target());
    if let Some(patches) = &providers.nro_patches {
        process_services = process_services.with_nro_patches(patches.clone());
    }
    let spl = Arc::new(SplService::new(
        options.system.memory.size,
        options.system.memory.arrangement.configuration_value(),
    ));
    services.register(filesystem::hle_factories(
        filesystem.clone(),
        fs_server,
        spl,
        Arc::new(process_services),
    ))?;
    services.register(hid::hle_factories(hid.clone(), hid_server, launch.target()))?;
    services.register(nv.factories())?;
    services.register(system::registrations::empty_hle_registrations())?;
    services.register(system::registrations::settings_hle_registrations(
        settings.clone(),
        version.data,
    ))?;
    services.register(system::registrations::power_hle_registrations(
        performance.clone(),
    ))?;
    services.register(system::registrations::time_hle_registrations(
        time.clone(),
        timezone,
        time_server,
    ))?;
    services.register(system::registrations::adjunct_hle_registrations(
        time,
        Arc::default(),
        programs.clone(),
        Arc::new(|_, _| {}),
        providers
            .fatal_log
            .clone()
            .unwrap_or_else(|| {
                Arc::new(|report| {
                    log::info!(target: "ServiceFatal", "ThrowFatalWithCpuContextImpl: {report}")
                })
            }),
    ))?;
    let accounts = match prepared_accounts {
        Some(accounts) => accounts,
        None => prepare_accounts(options, providers)?,
    };
    let fonts = Arc::new(FontStore::new(
        content.clone(),
        kernel.boot_memory.font.clone(),
    ));
    let mii = MiiDatabase::open(saves.clone(), control.shared.wake.elapsed_ns())
        .map_err(|e| Error::new("Mii startup", e))?;
    let provider = providers.applets.take().unwrap_or_else(|| {
        Arc::new(ConfiguredProvider::new(
            options.applet_answers.clone(),
            accounts.clone(),
        ))
    });
    services.register(application::hle_factories(
        kernel.scheduler.wake_handle(),
        accounts.clone(),
        programs.clone(),
        addons,
        fonts,
        mii,
        provider.creates_users(),
        launch.target(),
    ))?;
    let nfc = Arc::new(
        NfcState::new(
            &options.data_directory,
            options.data_directory.join("system/key_retail.bin"),
            accounts.clone(),
        )
        .map_err(|e| Error::new("NFC startup", e))?,
    );
    services.register(jinnxd_services::nfc::hle_factories(nfc.clone()))?;
    let backlight = Arc::new(Backlight::default());
    let arp = Arc::new(ArpRegistry::default());
    let seams = Seams {
        display_layers: Some(display.clone()),
        capture: Some(control.guest_control().capture_adapter()),
        backlight: Some(backlight.clone()),
        npads: Some(hid.clone()),
        amiibo: Some(nfc.clone()),
        program_transition: Some(Arc::new(control.clone())),
        application_exit: Some(Arc::new(control.clone())),
        system_content: Some(Arc::new(crate::system_content::InstalledSystem {
            content: content.clone(),
            max_file_bytes: launch_options.max_file_bytes,
        })),
    };
    let applets = Arc::new(AppletContext {
        wake: common_server.scheduler_wake(),
        host: Arc::downgrade(&common_server),
        provider,
        accounts: accounts.clone(),
        focus: applet_state.clone(),
        layers: indirect,
        settings: settings.clone(),
        seams: seams.clone(),
    });
    let user_channel = providers
        .application
        .as_ref()
        .map(|hooks| hooks.user_channel())
        .unwrap_or_else(|| Arc::new(InMemoryUserChannel::default()));
    let functions = application_functions_factory(ApplicationFunctionsContext {
        wake: kernel.scheduler.wake_handle(),
        programs: programs.clone(),
        accounts: accounts.clone(),
        settings: settings.clone(),
        saves: Arc::new(filesystem.application_save_data(launch.target())),
        user_channel,
        program_transition: seams.program_transition.clone(),
        jit: Some(services.jit.clone()),
        applet: applet_state.clone(),
        target: launch.target(),
    });
    let graphics = (launch.target() == jinnxd_content::GuestTarget::Nx2)
        .then(|| GraphicsSystem::new(nv.clone(), display.clone()));
    services.gsv = graphics.clone();
    services.register(applet::am_hle_registrations(Arc::new(AmEnvironment {
        state: applet_state,
        applets,
        programs: programs.clone(),
        settings,
        performance,
        seams,
        application_functions: Some(functions),
        target: launch.target(),
        graphics,
    })))?;
    services.register(
        AlbumManager::new(
            options.data_directory.join("sdcard"),
            programs.clone(),
            control.guest_control().capture_adapter(),
        )
        .registrations(),
    )?;
    let local_wireless = Arc::new(RwLock::new(std::mem::take(
        &mut options.network.local_wireless,
    )));
    let ldn = Arc::new(LdnRuntime::new(local_wireless.clone(), programs.clone()));
    let bsd = Arc::new(BsdRuntime::new(local_wireless.clone(), ldn.active_proxy()));
    services.register(network::ldn::hle_factories(ldn.clone(), ldn_server))?;
    services.ldn = Some(ldn);
    services.register(network::bsd_service::hle_factories(bsd.clone(), bsd_server))?;
    services.bsd = Some(bsd.clone());
    let internet = Arc::new(AtomicBool::new(options.network.internet_access));
    let interface = local_wireless.read().unwrap().interface_id.clone();
    services.register(network::nifm::hle_factories(Arc::new(NifmState::new(
        internet.clone(),
        Arc::new(RwLock::new(interface)),
        Arc::new(AtomicBool::new(options.system.nifm_disable_any_request)),
    ))))?;
    let nsd =
        Arc::new(NsdState::from_system_settings().map_err(|e| Error::service("NSD startup", e))?);
    services.register(network::nsd::hle_factories(nsd.clone()))?;
    services.register(network::resolver_service::hle_factories(
        Arc::new(Resolver::new(Arc::new(NativeLookup))),
        nsd,
        internet.clone(),
        options.data_directory.join("sdcard"),
    ))?;
    services.register(network::ssl_service::hle_factories(
        bsd,
        Arc::new(
            SslCertificateStore::from_content(&content, &options.data_directory)
                .map_err(|e| Error::service("SSL startup", e))?,
        ),
    ))?;
    services.register(network::lp2p::hle_factories())?;
    services.register(network::nim::hle_factories(programs.clone()))?;
    services.register(network::ntc::hle_factories(internet))?;
    services.register(network::registrations::empty_hle_factories())?;
    services.sdk.push(
        sdk::start_arp(&processes, arp.clone()).map_err(|e| Error::service("ARP startup", e))?,
    );
    services.sdk.push(
        sdk::start_friends(&processes, accounts.clone(), launch.target())
            .map_err(|e| Error::service("Friends startup", e))?,
    );
    services
        .sdk
        .push(sdk::start_ngc(&processes, content).map_err(|e| Error::service("Ngc startup", e))?);
    let bcat_application_id = Arc::new(AtomicU64::new(launch.application_id));
    services.sdk.push(
        sdk::start_bcat(
            &processes,
            Arc::new(network::bcat::BcatServices::new(
                saves,
                bcat_application_id.clone(),
            )),
        )
        .map_err(|e| Error::service("Bcat startup", e))?,
    );
    let target = launch.target();
    let mut audio = match providers.audio.take() {
        // The guest's console selects the audio services, whatever a supplied
        // configuration says.
        Some(audio) => jinnxd_services::sdk::AudioSettings { target, ..audio },
        None => control
            .shared
            .audio
            .settings(options.audio, firmware_major, target),
    };
    control
        .shared
        .audio
        .bind_renderer(&mut audio, control.shared.clock.clone());
    services
        .sdk
        .push(sdk::start_audio(&processes, audio).map_err(|e| Error::service("audio startup", e))?);
    services.sdk.push(
        sdk::start_hwopus(&processes, target).map_err(|e| Error::service("hwopus startup", e))?,
    );
    services.sdk.push(
        sdk::start_prepo(
            &processes,
            arp.clone(),
            providers.play_report.clone().unwrap_or_else(|| {
                Arc::new(|report| log::info!(target: "ServicePrepo", "ProcessPlayReport: {report}"))
            }),
        )
        .map_err(|e| Error::service("PREPO startup", e))?,
    );
    services.sdk.push(
        sdk::start_log_manager(
            &processes,
            providers.guest_log.clone().unwrap_or_else(|| {
                // `Guest::` selects the Guest level in the log bridge.
                Arc::new(|entry| log::info!(target: "Guest::ServiceLm", "Log: {entry}"))
            }),
        )
        .map_err(|e| Error::service("LM startup", e))?,
    );
    services.sdk.push(
        sdk::start_backlight(&processes, backlight)
            .map_err(|e| Error::service("backlight startup", e))?,
    );
    services.sdk.push(
        sdk::start_clock_requests(&processes, Arc::new(ClockRequests::default()))
            .map_err(|e| Error::service("clock requests startup", e))?,
    );
    for start in [
        sdk::start_temperature,
        sdk::start_hshl,
        sdk::start_ins,
        sdk::start_ovln,
        sdk::start_psc,
        sdk::start_srepo,
        sdk::start_usb,
        sdk::start_wlan,
    ] {
        services
            .sdk
            .push(start(&processes).map_err(|e| Error::service("SDK startup", e))?);
    }
    Ok(Composition {
        services,
        gpu_queue: Some(gpu_queue),
        hid,
        operation_mode,
        nfc,
        programs,
        romfs,
        filesystem,
        accounts,
        arp,
        bcat_application_id,
        firmware_version,
        installed_firmware,
    })
}
/// The Unix time the guest clock reads at boot.
fn boot_time(start: ClockStart) -> Result<i64> {
    match start {
        ClockStart::Fixed { unix_seconds } => Ok(unix_seconds),
        ClockStart::Host { offset_seconds } => {
            let host = chrono::Utc::now().timestamp();
            compensate_time_offset(host, offset_seconds, host_is_daylight_saving_time)
                .and_then(|offset| host.checked_add(offset))
                .ok_or_else(|| Error::new("system time", "time offset overflow"))
        }
    }
}
pub(crate) fn prepare_accounts(
    options: &RuntimeOptions,
    providers: &mut RuntimeProviders,
) -> Result<Arc<AccountStore>> {
    let accounts = match providers.accounts.take() {
        Some(accounts) => accounts,
        None => Arc::new(
            AccountStore::open(&options.data_directory, options.profile_name.as_deref())
                .map_err(|e| Error::new("profiles", e))?,
        ),
    };
    if let Some(user) = options.applet_answers.user {
        if !accounts.contains(user) {
            return Err(Error::new("profile", "selected profile does not exist"));
        }
        accounts
            .open_user(user)
            .map_err(|e| Error::new("profile", e))?;
    }
    Ok(accounts)
}
fn hle_options(sm_server: bool, ignore_missing: bool) -> HostedOptions {
    HostedOptions {
        storage: ServiceStorage::Hle { sm_server },
        domain_entries: 0,
        max_domains: 0,
        ignore_missing,
    }
}
