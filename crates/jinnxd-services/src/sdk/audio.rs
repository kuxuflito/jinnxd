use super::*;
use crate::audio::{
    device_service::AudioDeviceRegistry,
    devmgr::DeviceManager,
    manager::{DirectAudioManager, DirectAudioRuntime, DirectOpener},
    recorder::RecorderManager,
    renderer::{
        RendererControl, RendererManager, RendererOpener, RendererRuntime, RendererTickSource,
        monotonic_renderer_ticks,
    },
    snoop::AudioSnoopManager,
    stream::StreamRuntime,
    sysmix::SoundMixer,
    user_client::UserClientSession,
};
use jinnxd_audio::{
    device::{DirectOutput, RendererOutput},
    native::{NativePlayback, host_layout},
    renderer::{DeviceChannels, RendererPlatform},
};
use jinnxd_content::GuestTarget;
use jinnxd_ipc::ServiceObject;

/// Firmware selects the `auddev` command set; the output openers and layout
/// configure the host audio devices used by the audio user process.
pub struct AudioSettings {
    /// Major system version.
    pub firmware_major: u32,
    /// The console the guest targets; Switch 2 guests also reach the managers
    /// through `aud:u`, and their renderer server applies Switch 2 revision
    /// rules.
    pub target: GuestTarget,
    /// Layout renderer sessions mix for and renderer outputs open with; the
    /// virtual devices report its channel count.
    pub layout: DeviceChannels,
    /// Opens the audio processor's two outputs.
    pub renderer_output: RendererOpener,
    /// Opens the output of each `audout:u` session.
    pub direct_output: DirectOpener,
    /// The pause event the audio processor waits on.
    pub renderer_control: Arc<RendererControl>,
    /// Guest tick source for performance frame timestamps.
    pub renderer_ticks: RendererTickSource,
}
impl AudioSettings {
    /// Native outputs that follow the host's default device, with the host
    /// layout queried once at startup.
    pub fn native(firmware_major: u32) -> Self {
        Self {
            firmware_major,
            target: GuestTarget::Nx1,
            renderer_control: Arc::default(),
            renderer_ticks: monotonic_renderer_ticks(GuestTarget::Nx1),
            layout: host_layout(),
            renderer_output: Arc::new(|channels| {
                NativePlayback::open(channels, 4800).map(|output| output as Arc<dyn RendererOutput>)
            }),
            direct_output: Arc::new(|channels| {
                NativePlayback::open(channels, 4800).map(|output| output as Arc<dyn DirectOutput>)
            }),
        }
    }
}

/// The audio service roots and the renderer's shutdown, registered by
/// [`start_audio_user`].
pub struct AudioUserRoots {
    pub renderer: ServiceObject,
    pub output: ServiceObject,
    pub input: ServiceObject,
    pub recorder: ServiceObject,
    pub snoop: ServiceObject,
    /// The services only Switch 2 guests get.
    pub switch2: Option<Switch2AudioRoots>,
    pub renderer_shutdown: Arc<dyn Fn() -> Result<(), ServiceFault> + Send + Sync>,
}
/// `aud:u`, `auddmg:u` and `audsmx:u`, and the streams the last two share.
pub struct Switch2AudioRoots {
    user_client: ServiceObject,
    device_manager: ServiceObject,
    sound_mixer: ServiceObject,
    streams: Arc<StreamRuntime>,
}
impl AudioUserRoots {
    /// Creates the renderer manager with its runtime and virtual device registry, direct
    /// output and input managers on `direct`, the final output recorder and
    /// the snoop manager for the firmware.
    pub fn new(
        host: &HostedServer,
        direct: Arc<DirectAudioRuntime>,
        settings: AudioSettings,
    ) -> Result<Self, ServiceFault> {
        let renderer = RendererRuntime::with_control(
            host,
            settings.renderer_output,
            settings.layout,
            settings.renderer_control,
            settings.renderer_ticks,
        )?;
        let platform = match settings.target {
            GuestTarget::Nx1 => RendererPlatform::Switch,
            GuestTarget::Nx2 => RendererPlatform::Switch2,
        };
        let renderer_manager: ServiceObject = RendererManager::new(
            renderer.clone(),
            AudioDeviceRegistry::new(settings.layout, platform),
            platform,
        );
        let output: ServiceObject =
            DirectAudioManager::output(direct.clone(), settings.direct_output.clone());
        let input: ServiceObject = DirectAudioManager::input(direct);
        let switch2 = match settings.target {
            GuestTarget::Nx1 => None,
            GuestTarget::Nx2 => Some(StreamRuntime::new(settings.direct_output)?),
        }
        .map(|streams| Switch2AudioRoots {
            user_client: Arc::new(UserClientSession::new(
                input.clone(),
                output.clone(),
                renderer_manager.clone(),
            )),
            device_manager: Arc::new(DeviceManager::new(
                host,
                streams.clone(),
                settings.layout.count(),
            )),
            sound_mixer: Arc::new(SoundMixer::new(streams.clone())),
            streams,
        });
        Ok(Self {
            renderer: renderer_manager,
            output,
            input,
            recorder: Arc::new(RecorderManager),
            snoop: Arc::new(AudioSnoopManager::new(settings.firmware_major)),
            switch2,
            renderer_shutdown: Arc::new(move || renderer.shutdown()),
        })
    }
}

/// Starts the audio user process (`audren:u`, `audout:u`, `audin:u`,
/// `audrec:u`, `auddev` and, for Switch 2 guests, `aud:u`, `auddmg:u` and
/// `audsmx:u`) with the roots of [`AudioUserRoots::new`].
pub fn start_audio(
    processes: &Arc<Mutex<ProcessRegistry>>,
    settings: AudioSettings,
) -> Result<Arc<SdkServerOwner>, HostedShutdownError> {
    let wake = processes.lock().unwrap().kernel.scheduler.wake_handle();
    let direct = DirectAudioRuntime::new(&wake);
    let runtime = direct.clone();
    let target = settings.target;
    start_audio_user(processes, direct, target, move |host| {
        AudioUserRoots::new(host, runtime, settings)
    })
}

struct AudioManagersCleanup {
    direct: Arc<DirectAudioRuntime>,
    streams: Option<Arc<StreamRuntime>>,
    renderer: Option<Arc<dyn Fn() -> Result<(), ServiceFault> + Send + Sync>>,
    finished: bool,
}
impl AudioManagersCleanup {
    fn finish(&mut self) -> Result<(), ServiceFault> {
        if self.finished {
            return Ok(());
        }
        self.finished = true;
        self.direct.shutdown();
        if let Some(streams) = self.streams.take() {
            streams.shutdown();
        }
        if let Some(renderer) = self.renderer.take() {
            renderer()?;
        }
        Ok(())
    }
}
impl Drop for AudioManagersCleanup {
    fn drop(&mut self) {
        // Early SDK failures must retire host resources even if callers retain
        // the runtime. Keep the original SDK error if cleanup also fails.
        let _ = self.finish();
    }
}
/// Domains of the Switch 2 sound mixer sessions: one per session, with a
/// stream object for each of its streams.
const SWITCH2_DOMAINS: usize = 8;
const SWITCH2_DOMAIN_ENTRIES: u32 = 64;

/// `target` selects the Switch 2 services, whose sound mixer the SDK
/// converts to a domain.
pub fn start_audio_user(
    processes: &Arc<Mutex<ProcessRegistry>>,
    runtime: Arc<DirectAudioRuntime>,
    target: GuestTarget,
    make_roots: impl FnOnce(&HostedServer) -> Result<AudioUserRoots, ServiceFault> + Send + 'static,
) -> Result<Arc<SdkServerOwner>, HostedShutdownError> {
    let switch2 = target == GuestTarget::Nx2;
    let mut managers = AudioManagersCleanup {
        direct: runtime.clone(),
        streams: None,
        renderer: None,
        finished: false,
    };
    start_process(
        processes,
        b"Audio",
        move |process, id, mut thread, ready| {
            let mut sm = SmClient::new();
            sm.initialize(&mut thread)?;
            let pointer_address = allocate_pointer_arena(&mut thread, 0xB40, 30)?;
            let server = HostedServer::new(
                &process,
                id,
                HostedOptions {
                    storage: ServiceStorage::Horizon {
                        pointer_address,
                        pointer_size: 0xB40,
                        max_sessions: 30,
                    },
                    domain_entries: if switch2 { SWITCH2_DOMAIN_ENTRIES } else { 0 },
                    max_domains: if switch2 { SWITCH2_DOMAINS } else { 0 },
                    ignore_missing: false,
                },
            )
            .map_err(jinnxd_kernel::HostedThreadError::Kernel)?;
            runtime.attach_host(&server)?;
            let roots = make_roots(&server)?;
            // The server's domains are chosen before the roots exist.
            if roots.switch2.is_some() != switch2 {
                return Err(ServiceFault::Native(Box::new(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "Switch 2 audio roots do not match the guest target",
                )))
                .into());
            }
            managers.renderer = Some(roots.renderer_shutdown);
            let thread = Arc::new(Mutex::new(thread));
            let sm = Arc::new(Mutex::new(sm));
            let switch2_ports = roots.switch2.into_iter().flat_map(|roots| {
                managers.streams = Some(roots.streams);
                [
                    (ServiceName(*b"aud:u\0\0\0"), roots.user_client),
                    (ServiceName(*b"auddmg:u"), roots.device_manager),
                    (ServiceName(*b"audsmx:u"), roots.sound_mixer),
                ]
            });
            for (name, object) in [
                (ServiceName(*b"audren:u"), roots.renderer),
                (ServiceName(*b"audout:u"), roots.output),
                (ServiceName(*b"audin:u\0"), roots.input),
                (ServiceName(*b"audrec:u"), roots.recorder),
                (ServiceName(*b"auddev\0\0"), roots.snoop),
            ]
            .into_iter()
            .chain(switch2_ports)
            {
                register_managed_port(
                    &server,
                    &thread,
                    &sm,
                    name,
                    30,
                    Arc::new(move || object.clone()),
                )?;
            }
            publish_ready(&ready, &server)?;
            server.run_horizon(&mut thread.lock().unwrap())?;
            server.shutdown()?;
            // Stop the update worker and output/input owners before the renderer.
            managers.finish()?;
            sm.lock().unwrap().close(&mut thread.lock().unwrap())?;
            thread.lock().unwrap().finish()?;
            Ok(())
        },
    )
}
