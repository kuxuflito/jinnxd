use super::*;
use jinnxd_runtime as runtime;

impl Config {
    pub(crate) fn runtime_options(&self) -> Result<runtime::RuntimeOptions, String> {
        self.validate()?;
        let data_directory = self.data_directory();
        let input = self.input_configuration(&data_directory)?;
        let system = runtime::SystemOptions {
            language_index: self.language_index()?,
            region: self.system.region.index(),
            timezone: self.system.timezone.clone(),
            clock_start: match self.system.fixed_start_time {
                Some(start) => runtime::ClockStart::Fixed {
                    unix_seconds: start.timestamp(),
                },
                None if self.system.match_host_time => {
                    runtime::ClockStart::Host { offset_seconds: 0 }
                }
                None => runtime::ClockStart::Host {
                    offset_seconds: self.system.time_offset_seconds,
                },
            },
            docked: self.system.docked,
            memory: self.system.dram_size.native(),
            integrity: if self.system.integrity_checks {
                jinnxd_content::nca::IntegrityPolicy::Verify
            } else {
                jinnxd_content::nca::IntegrityPolicy::Unchecked
            },
            fs_access_log_mode: self.system.fs_access_log_mode,
            ignore_missing_services: self.system.ignore_missing_services,
            vsync_mode: self.system.vsync.native(),
            custom_refresh_rate: self.system.custom_refresh_rate,
            enable_custom_vsync_interval: self.system.custom_vsync_enabled,
            tick_scalar: self.system.tick_scalar,
            xc2_menu_softlock_fix: self.system.xc2_menu_softlock_fix,
            nifm_disable_any_request: self.system.nifm_disable_any_request,
        };
        let gpu = runtime::GpuSettings {
            engine: jinnxd_runtime::GpuSettings::default().engine,
            resolution_scale: self.graphics.resolution_scale,
            max_anisotropy: self.graphics.max_anisotropy,
            aspect_ratio: self.graphics.aspect_ratio.native(),
            shader_cache: self.graphics.shader_cache,
            shader_dump_directory: self.graphics.shader_dump_directory.clone(),
            device: runtime::DeviceSettings {
                preferred_gpu: self.graphics.preferred_gpu.clone(),
                gpu_accuracy: self.graphics.gpu_accuracy.native(),
                shading_rate: self.graphics.shading_rate.native(),
            },
            gpu_path: self.graphics.gpu_path.native(),
            task_stage: self.graphics.task_stage.native(),
            gpu_time: self.graphics.gpu_time.native(),
            large_level_conversion: self.graphics.large_level_conversion.native(),
        };
        let mut options = runtime::RuntimeOptions {
            data_directory,
            keys_file: self.paths.keys_file.clone(),
            profile_name: self.launch.profile.clone(),
            system,
            cpu: runtime::CpuSettings {
                persistent_cache: self.cpu.persistent_cache,
                low_power_cache: self.cpu.low_power_cache,
                call_flag_elision: self.cpu.call_flag_elision,
                ..Default::default()
            },
            gpu,
            input,
            audio: runtime::AudioOptions {
                backend: match self.audio.backend {
                    AudioBackend::Native => runtime::AudioBackend::Native,
                    AudioBackend::Dummy => runtime::AudioBackend::Dummy,
                },
                volume: self.audio.volume,
            },
            network: runtime::NetworkOptions {
                internet_access: self.network.internet_access,
                local_wireless: jinnxd_services::network::ldn::LocalWirelessConfig {
                    mode: match self.network.multiplayer {
                        Multiplayer::Disabled => {
                            jinnxd_services::network::ldn::MultiplayerMode::Disabled
                        }
                        Multiplayer::LdnRyu => {
                            jinnxd_services::network::ldn::MultiplayerMode::LdnRyu
                        }
                        Multiplayer::LdnMitm => {
                            jinnxd_services::network::ldn::MultiplayerMode::LdnMitm
                        }
                    },
                    interface_id: self.network.lan_interface.clone(),
                    server: self.network.server.clone(),
                    passphrase: self.network.passphrase.clone(),
                    disable_p2p: self.network.disable_p2p,
                },
            },
            applet_answers: jinnxd_services::applet::configured::AppletAnswers {
                user: None,
                error_details: self.applets.error_details,
                amiibo_nickname: self.applets.amiibo_nickname.clone(),
                keyboard: self
                    .applets
                    .keyboard
                    .iter()
                    .map(
                        |answer| jinnxd_services::applet::configured::KeyboardAnswer {
                            header: answer.header.clone(),
                            text: answer.text.clone(),
                        },
                    )
                    .collect(),
            },
            debugger: self.debugger.clone(),
        };
        options.gpu.engine.macro_hle = self.graphics.macro_hle;
        let conversion = &mut options.gpu.engine.texture_conversion;
        conversion.recompression = self.graphics.texture_recompression;
        conversion.gpu_astc_conversion = self.graphics.gpu_astc_conversion;
        Ok(options)
    }
    fn input_configuration(
        &self,
        data_directory: &std::path::Path,
    ) -> Result<jinnxd_host::native_input::InputConfiguration, String> {
        let mut input = jinnxd_host::native_input::InputConfiguration {
            enable_keyboard: self.input.enable_keyboard,
            enable_mouse: self.input.enable_mouse,
            disable_when_unfocused: self.input.disable_when_unfocused
                || matches!(
                    self.window.policy.focus_lost,
                    jinnxd_host::FocusLostAction::BlockInput
                        | jinnxd_host::FocusLostAction::BlockInputAndMuteAudio
                ),
            allow_duplicate_devices: self.input.allow_duplicate_devices,
            rainbow_speed: self.input.rainbow_speed,
            profiles_directory: self
                .input
                .profiles_directory
                .clone()
                .unwrap_or_else(|| data_directory.join("profiles")),
            mapping_database: self.input.mapping_database.clone(),
            primary_selections: self.input.primary.as_ref().map(|selections| {
                selections
                    .iter()
                    .map(
                        |selection| jinnxd_host::native_input::PrimaryInputSelection {
                            player: selection.player,
                            id: selection.id.clone(),
                            profile_name: selection.profile.clone(),
                        },
                    )
                    .collect()
            }),
            ..Default::default()
        };
        if let Some(profiles) = &self.input.profiles {
            input.profiles = profiles
                .iter()
                .map(|profile| {
                    jinnxd_host::native_input::InputProfile::from_json(&profile.to_string())
                        .map_err(|error| format!("input profile: {error}"))
                })
                .collect::<Result<_, _>>()?;
        }
        input.assignments = self
            .input
            .assignments
            .iter()
            .map(|assignment| {
                jinnxd_host::native_input::PlayerAssignment::from_json(&assignment.to_string())
                    .map_err(|error| format!("input assignment: {error}"))
            })
            .collect::<Result<_, _>>()?;
        let order = self.input.controller_order.clone();
        input.controllers = match &self.input.controller_setups {
            None => jinnxd_host::native_input::ControllerSettings::Convert { order },
            Some(setups) => jinnxd_host::native_input::ControllerSettings::Saved {
                setups: setups.clone(),
                order: order.unwrap_or_default(),
            },
        };
        input.docked = self.system.docked;
        input.validate().map_err(|error| error.to_string())?;
        Ok(input)
    }
    /// The configured data directory, else the platform's default.
    fn data_directory(&self) -> PathBuf {
        self.paths
            .data_directory
            .clone()
            .unwrap_or_else(runtime::default_data_directory)
    }
    pub(crate) fn host_options(&self) -> jinnxd_host::Options {
        let mut window_policy = self.window.policy.clone();
        window_policy.mouse_enabled = self.input.enable_mouse;
        jinnxd_host::Options {
            width: self.window.width,
            height: self.window.height,
            fullscreen: self.window.fullscreen,
            vsync: self.presentation.vsync && self.system.vsync != Vsync::Unbounded,
            color_space_passthrough: self.presentation.color_space_passthrough,
            presentation: self.presentation.native_settings(),
            allocation: self.allocation.native_settings(),
            title_directory: self.title_directory.clone(),
            renderer_shader_cache: self
                .graphics
                .shader_cache
                .then(|| self.data_directory().join("cache/shader")),
            window_policy,
            hotkeys: self.window.hotkeys,
            touch_aspect: self.graphics.aspect_ratio.native().ratio(),
            validation: self.graphics.validation,
            motion_effects: if self.window.reduce_motion {
                jinnxd_host::ui::MotionEffects::Reduced
            } else {
                jinnxd_host::ui::MotionEffects::Full
            },
            ..Default::default()
        }
    }
    pub(crate) fn launch_request(&self) -> Result<runtime::LaunchRequest, String> {
        let mut request = runtime::LaunchRequest::new(
            self.launch
                .path
                .clone()
                .ok_or("no application path was supplied")?,
        );
        request.options.application_id = self.launch.application_id;
        request.options.program_index = self.launch.program_index;
        request.options.integrity = if self.system.integrity_checks {
            jinnxd_content::nca::IntegrityPolicy::Verify
        } else {
            jinnxd_content::nca::IntegrityPolicy::Unchecked
        };
        request.arguments = self.launch.arguments.clone();
        request.romfs = self.launch.romfs.clone();
        request.release_shader_scan =
            crate::remote::release_cache_root(self, &self.data_directory())
                .map(|(_, root)| root.join("shader/static-programs.bin"));
        Ok(request)
    }
    pub(crate) fn selection_overrides(&self) -> jinnxd_catalog::LaunchSelectionOverrides {
        jinnxd_catalog::LaunchSelectionOverrides {
            selected_update: if self.launch.use_saved_update {
                self.launch.update.clone()
            } else {
                Some(std::path::PathBuf::new())
            },
            update_version: self.launch.update_version,
            dlc: self
                .launch
                .dlc
                .as_ref()
                .map(|entries| dlc_containers(entries)),
        }
    }
}
fn dlc_containers(entries: &[Dlc]) -> Vec<jinnxd_catalog::DlcContainer> {
    let mut containers = Vec::<jinnxd_catalog::DlcContainer>::new();
    for entry in entries {
        let path = entry.container.to_string_lossy().into_owned();
        let content = jinnxd_catalog::DlcNca {
            path: Some(entry.path.clone()),
            title_id: entry.title_id,
            is_enabled: entry.enabled,
        };
        if let Some(container) = containers
            .iter_mut()
            .find(|container| container.path.as_deref() == Some(path.as_str()))
        {
            container
                .dlc_nca_list
                .as_mut()
                .expect("configured DLC list")
                .push(content);
        } else {
            containers.push(jinnxd_catalog::DlcContainer {
                path: Some(path),
                dlc_nca_list: Some(vec![content]),
            });
        }
    }
    containers
}
impl DramSize {
    fn native(self) -> jinnxd_kernel::KernelMemoryConfiguration {
        use jinnxd_kernel::{MemoryArrangement as Arrangement, MemorySize as Size};
        let (size, arrangement) = match self {
            Self::GiB4 => (Size::GiB4, Arrangement::GiB4),
            Self::GiB4AppletDev => (Size::GiB4, Arrangement::GiB4AppletDev),
            Self::GiB4SystemDev => (Size::GiB4, Arrangement::GiB4SystemDev),
            Self::GiB6 => (Size::GiB6, Arrangement::GiB6),
            Self::GiB6AppletDev => (Size::GiB6, Arrangement::GiB6AppletDev),
            Self::GiB8 => (Size::GiB8, Arrangement::GiB8),
            Self::GiB12 => (Size::GiB12, Arrangement::GiB12),
        };
        jinnxd_kernel::KernelMemoryConfiguration { size, arrangement }
    }
}
impl Vsync {
    pub(crate) fn native(self) -> runtime::VsyncMode {
        match self {
            Self::Switch => runtime::VsyncMode::Switch,
            Self::Unbounded => runtime::VsyncMode::Unbounded,
            Self::Custom => runtime::VsyncMode::Custom,
        }
    }
}
impl GpuPath {
    pub(crate) fn native(self) -> runtime::GpuPath {
        match self {
            Self::Automatic => runtime::GpuPath::Automatic,
            Self::Emulated => runtime::GpuPath::Emulated,
            Self::Host => runtime::GpuPath::Host,
        }
    }
}
impl TaskStage {
    fn native(self) -> runtime::TaskStage {
        match self {
            Self::Native => runtime::TaskStage::Native,
            Self::Compute => runtime::TaskStage::Compute,
        }
    }
}
impl GpuTime {
    fn native(self) -> runtime::GpuTime {
        match self {
            Self::Fast => runtime::GpuTime::Fast,
            Self::Real => runtime::GpuTime::Real,
        }
    }
}
impl LargeLevelConversion {
    fn native(self) -> runtime::LargeLevelConversion {
        match self {
            Self::OverFrames => runtime::LargeLevelConversion::OverFrames,
            Self::AtLoad => runtime::LargeLevelConversion::AtLoad,
        }
    }
}
impl GpuAccuracy {
    fn native(self) -> jinnxd_host::GpuAccuracy {
        match self {
            Self::Accurate => jinnxd_host::GpuAccuracy::Accurate,
            Self::Fast => jinnxd_host::GpuAccuracy::Fast,
        }
    }
}
impl ShadingRate {
    fn native(self) -> jinnxd_host::ShadingRate {
        match self {
            Self::Game => jinnxd_host::ShadingRate::Game,
            Self::Full => jinnxd_host::ShadingRate::Full,
        }
    }
}
impl AspectRatio {
    fn native(self) -> runtime::AspectRatio {
        match self {
            Self::Fixed4x3 => runtime::AspectRatio::Fixed4x3,
            Self::Fixed16x9 => runtime::AspectRatio::Fixed16x9,
            Self::Fixed16x10 => runtime::AspectRatio::Fixed16x10,
            Self::Fixed21x9 => runtime::AspectRatio::Fixed21x9,
            Self::Fixed32x9 => runtime::AspectRatio::Fixed32x9,
            Self::Stretched => runtime::AspectRatio::Stretched,
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn file_policy_reaches_existing_native_consumers() {
        let config=Config::parse(r#"{"version":3,"paths":{"data_directory":"data"},"system":{"language":"es-419","region":"europe","docked":false,"dram_size":"gi_b6_applet_dev","integrity_checks":false,"vsync":"custom","custom_refresh_rate":90},"graphics":{"macro_hle":false,"aspect_ratio":"fixed4x3","resolution_scale":1.5,"texture_recompression":true,"gpu_astc_conversion":false},"input":{"enable_mouse":true,"rainbow_speed":2},"audio":{"volume":0.3},"applets":{"keyboard":[{"header":null,"text":"Player"}]}}"#).unwrap();
        let options = config.runtime_options().unwrap();
        assert_eq!(options.system.language_index, 14);
        assert_eq!(options.system.region, 2);
        assert!(!options.system.docked);
        assert_eq!(
            options.system.memory.arrangement,
            jinnxd_kernel::MemoryArrangement::GiB6AppletDev
        );
        assert!(matches!(
            options.system.integrity,
            jinnxd_content::nca::IntegrityPolicy::Unchecked
        ));
        assert!(!options.gpu.engine.macro_hle);
        let conversion = options.gpu.engine.texture_conversion;
        assert!(conversion.recompression);
        assert!(!conversion.gpu_astc_conversion);
        assert_eq!(options.gpu.resolution_scale, 1.5);
        assert_eq!(options.input.rainbow_speed, 2.0);
        assert_eq!(options.audio.volume, 0.3);
        assert_eq!(options.applet_answers.keyboard[0].text, "Player");
        let host = config.host_options();
        assert!(host.window_policy.mouse_enabled);
        assert_eq!(host.touch_aspect, Some(4.0 / 3.0));
    }
    #[test]
    fn invalid_input_profile_bindings_fail_before_native_startup() {
        let config =
            Config::parse(r#"{"version":2,"input":{"profiles":[{"backend":"Unknown"}]}}"#).unwrap();
        assert!(
            config
                .runtime_options()
                .err()
                .unwrap()
                .contains("input profile")
        );
    }
}
