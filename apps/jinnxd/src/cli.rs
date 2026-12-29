use crate::config::Config;
use std::{ffi::OsString, path::PathBuf};

pub(crate) struct LaunchCommand {
    pub config: Config,
    /// The settings file path and the command-line overrides stay available to
    /// the persistent frontend.
    pub config_path: Option<PathBuf>,
    pub overrides: Vec<(String, serde_json::Value)>,
    pub mode: jinnxd_runtime::LaunchMode,
    pub shader_device: Option<String>,
    pub frames: Option<u32>,
    pub capture: Option<PathBuf>,
    pub renderdoc: Option<String>,
    pub validation: bool,
}
impl LaunchCommand {
    /// The console the launched game is made for.
    pub(crate) fn launch_target(&self) -> Result<jinnxd_content::GuestTarget, String> {
        jinnxd_runtime::launch_target(
            &self.config.runtime_options()?,
            &self.config.launch_request()?,
            self.config.selection_overrides(),
        )
        .map_err(|error| error.to_string())
    }
    /// Lays the defaults of `target` over the settings, keeping the command
    /// line's settings over both.
    pub(crate) fn apply_console_defaults(
        &mut self,
        target: jinnxd_content::GuestTarget,
    ) -> Result<(), String> {
        let mut config = self.config.for_console(target)?;
        // Console defaults hold no launch settings, so the application path
        // given apart from the overrides stays.
        for (field, value) in &self.overrides {
            if !field.starts_with("launch.") {
                apply_override(&mut config, field, value.clone())?;
            }
        }
        config.validate()?;
        self.config = config;
        Ok(())
    }
    pub(crate) fn shader_validation(&self) -> jinnxd_runtime::ShaderValidation {
        if self.validation || self.config.graphics.validation {
            jinnxd_runtime::ShaderValidation::Enabled
        } else {
            jinnxd_runtime::ShaderValidation::Disabled
        }
    }
}
pub(crate) fn list_input_ids(args: &[OsString]) -> Result<(), String> {
    let command = launch(args)?;
    let devices = jinnxd_host::native_input::list_input_devices(
        command.config.input.mapping_database.as_deref(),
    )
    .map_err(|error| error.to_string())?;
    for device in devices {
        println!(
            "{} ({})",
            device.id,
            serde_json::to_string(&device.name).map_err(|error| error.to_string())?
        );
    }
    Ok(())
}
pub(crate) fn launch(args: &[OsString]) -> Result<LaunchCommand, String> {
    launch_with(args, Settings::Required)
}
/// The `ui` command's launch options, with its `--config` file read as
/// [`Settings::Recoverable`].
pub(crate) fn frontend_launch(args: &[OsString]) -> Result<LaunchCommand, String> {
    launch_with(args, Settings::Recoverable)
}
/// How a launch reads its `--config` file.
#[derive(Clone, Copy)]
enum Settings {
    /// The file must load; its error ends the launch.
    Required,
    /// The path is used only when it is an existing file, else the frontend
    /// runs on the data folder's settings file. A file that does not load is
    /// left to the services' settings recovery, which sets it aside and
    /// restores its last good copy, or keeps a newer one read only: the
    /// frontend starts on the other options meanwhile.
    Recoverable,
}
fn launch_with(args: &[OsString], settings: Settings) -> Result<LaunchCommand, String> {
    let mut config_path = None;
    let mut overrides = Vec::<(String, serde_json::Value)>::new();
    let mut path = None;
    let mut update_version = None;
    let mut frames = None;
    let mut capture = None;
    let mut renderdoc = None;
    let mut validation = false;
    let mut mode = jinnxd_runtime::LaunchMode::Run;
    let mut shader_device = None;
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let flag = arg.to_str();
        match flag {
            Some("--config") => {
                if config_path.is_some() {
                    return Err("--config specified more than once".into());
                }
                config_path = Some(PathBuf::from(
                    args.next().ok_or("--config requires a path")?,
                ));
            }
            Some("--set") => overrides.push(set_override(&mut args)?),
            Some(
                "--data-directory" | "--root-data-dir" | "--keys" | "--profile" | "--update"
                | "--romfs" | "--arguments",
            ) => {
                let flag = flag.unwrap();
                let value = args
                    .next()
                    .ok_or_else(|| format!("{flag} requires a value"))?;
                let field = value_field(flag);
                let text=value.to_str().ok_or_else(||format!("{flag} requires a UTF-8 value; put non-UTF-8 paths in the application positional argument"))?;
                overrides.push((field.into(), serde_json::Value::String(text.into())));
            }
            Some(flag @ ("--width" | "--height" | "--frames" | "--update-version")) => {
                let value = integer(flag, args.next())?;
                match flag {
                    "--frames" if !(1..=1_000_000).contains(&value) => {
                        return Err("--frames must be between 1 and 1000000".into());
                    }
                    "--frames" => frames = Some(value),
                    "--update-version" => update_version = Some(value),
                    "--width" => overrides.push(("window.width".into(), value.into())),
                    _ => overrides.push(("window.height".into(), value.into())),
                }
            }
            Some(
                flag @ ("--fullscreen" | "--windowed" | "--vsync" | "--no-vsync" | "--docked"
                | "--handheld"),
            ) => overrides.extend(switch_overrides(flag)),
            Some("--capture") => {
                capture = Some(PathBuf::from(
                    args.next().ok_or("--capture requires a path")?,
                ))
            }
            Some("--renderdoc") => {
                let text = args
                    .next()
                    .and_then(|value| value.to_str())
                    .ok_or("--renderdoc requires a title")?;
                if text.contains('\0') {
                    return Err("RenderDoc title contains a NUL byte".into());
                }
                renderdoc = Some(text.to_owned());
            }
            Some("--validation") => validation = true,
            Some("--precompile" | "--prewarm-shaders" | "--prewarm-shaders-on") => {
                if mode != jinnxd_runtime::LaunchMode::Run {
                    return Err("supply only one preparation mode".into());
                }
                mode = if flag == Some("--precompile") {
                    jinnxd_runtime::LaunchMode::PrecompileCpu
                } else {
                    jinnxd_runtime::LaunchMode::PrewarmShaders
                };
                if flag == Some("--prewarm-shaders-on") {
                    shader_device = Some(
                        args.next()
                            .and_then(|value| value.to_str())
                            .filter(|id| !id.is_empty())
                            .ok_or("--prewarm-shaders-on requires a device identifier")?
                            .to_owned(),
                    );
                }
            }
            Some("--") => {
                let value = args.next().ok_or("-- requires an application path")?;
                if path.replace(PathBuf::from(value)).is_some() || args.next().is_some() {
                    return Err("supply one application path".into());
                }
            }
            Some(flag) if flag.starts_with('-') => {
                return Err(format!("unknown launch option: {flag}"));
            }
            _ => {
                if path.replace(PathBuf::from(arg)).is_some() {
                    return Err("supply one application path".into());
                }
            }
        }
    }
    let config_path = match settings {
        Settings::Required => config_path,
        Settings::Recoverable => config_path.filter(|path| path.is_file()),
    };
    let mut config = load_configuration(config_path.as_deref(), &overrides, path, settings)?;
    config.launch.update_version = update_version;
    if update_version.is_some() && config.launch.update.is_none() {
        return Err("--update-version requires an update path".into());
    }
    if mode != jinnxd_runtime::LaunchMode::Run && (frames.is_some() || capture.is_some()) {
        return Err("preparation modes cannot use --frames or --capture".into());
    }
    Ok(LaunchCommand {
        config,
        config_path,
        overrides,
        mode,
        shader_device,
        frames,
        capture,
        renderdoc,
        validation,
    })
}
fn load_configuration(
    config_path: Option<&std::path::Path>,
    overrides: &[(String, serde_json::Value)],
    application_path: Option<PathBuf>,
    settings: Settings,
) -> Result<Config, String> {
    let mut config = match (config_path, settings) {
        (Some(path), Settings::Required) => Config::load(path)?,
        (Some(path), Settings::Recoverable) => Config::load(path).unwrap_or_default(),
        (None, _) => Config::default(),
    };
    if config.version == 1 {
        config.version = crate::config::VERSION;
    }
    for (field, value) in overrides {
        apply_override(&mut config, field, value.clone())?;
    }
    if let Some(path) = application_path {
        config.launch.path = Some(path);
    }
    config.validate()?;
    Ok(config)
}
/// `--set`'s setting name and value: JSON, else the text as a string.
fn set_override<'a>(
    args: &mut impl Iterator<Item = &'a OsString>,
) -> Result<(String, serde_json::Value), String> {
    let field = args
        .next()
        .and_then(|value| value.to_str())
        .ok_or("--set requires a setting name and value")?;
    let text = args
        .next()
        .and_then(|value| value.to_str())
        .ok_or("--set requires a UTF-8 value")?;
    if field == "version" {
        return Err("configuration version cannot be overridden".into());
    }
    let value =
        serde_json::from_str(text).unwrap_or_else(|_| serde_json::Value::String(text.into()));
    Ok((field.into(), value))
}
/// An integer option's value.
fn integer(flag: &str, value: Option<&OsString>) -> Result<u32, String> {
    value
        .and_then(|value| value.to_str())
        .ok_or_else(|| format!("{flag} requires an integer"))?
        .parse::<u32>()
        .map_err(|_| format!("invalid integer for {flag}"))
}
/// The setting a value option sets.
fn value_field(flag: &str) -> &'static str {
    match flag {
        "--data-directory" | "--root-data-dir" => "paths.data_directory",
        "--keys" => "paths.keys_file",
        "--profile" => "launch.profile",
        "--update" => "launch.update",
        "--romfs" => "launch.romfs",
        _ => "launch.arguments",
    }
}
/// The settings a switch sets, with their values.
fn switch_overrides(flag: &str) -> Vec<(String, serde_json::Value)> {
    let field = match flag {
        "--fullscreen" | "--windowed" => "window.fullscreen",
        "--vsync" | "--no-vsync" => "presentation.vsync",
        _ => "system.docked",
    };
    let mut overrides = vec![(
        field.into(),
        matches!(flag, "--fullscreen" | "--vsync" | "--docked").into(),
    )];
    if matches!(flag, "--vsync" | "--no-vsync") {
        overrides.push((
            "system.vsync".into(),
            if flag == "--vsync" {
                "switch"
            } else {
                "unbounded"
            }
            .into(),
        ));
    }
    overrides
}
pub(crate) fn apply_override(
    config: &mut Config,
    field: &str,
    value: serde_json::Value,
) -> Result<(), String> {
    let mut document = serde_json::to_value(&*config).map_err(|error| error.to_string())?;
    let mut target = &mut document;
    let mut parts = field.split('.').peekable();
    while let Some(part) = parts.next() {
        target = target
            .as_object_mut()
            .and_then(|object| object.get_mut(part))
            .ok_or_else(|| format!("unknown configuration setting: {field}"))?;
        if parts.peek().is_none() {
            *target = value;
            break;
        }
    }
    *config = serde_json::from_value(document)
        .map_err(|error| format!("invalid setting {field}: {error}"))?;
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    fn args(values: &[&str]) -> Vec<OsString> {
        values.iter().map(OsString::from).collect()
    }
    #[test]
    fn overrides_reach_typed_launch_configuration() {
        let command = launch(&args(&[
            "game.nro",
            "--set",
            "system.language",
            "es-419",
            "--set",
            "audio.volume",
            "0.2",
            "--profile",
            "Mario",
            "--width",
            "640",
            "--handheld",
            "--no-vsync",
        ]))
        .unwrap();
        assert_eq!(command.config.launch.path, Some(PathBuf::from("game.nro")));
        assert_eq!(command.config.system.language, "es-419");
        assert_eq!(command.config.audio.volume, 0.2);
        assert_eq!(command.config.launch.profile.as_deref(), Some("Mario"));
        assert_eq!(command.config.window.width, 640);
        assert!(!command.config.system.docked);
        assert_eq!(
            command.config.runtime_options().unwrap().system.vsync_mode,
            jinnxd_runtime::VsyncMode::Unbounded
        );
        assert!(!command.config.host_options().vsync);
    }
    #[test]
    fn invalid_and_inert_overrides_fail_before_runtime_creation() {
        for values in [
            &["--set", "system.unknown", "true"][..],
            &["--set", "audio.volume", "2"],
            &["--set", "system.language", "unsupported"],
            &["--set", "version", "9"],
            &["--set", "system.docked", "yes"],
            &["--frames", "0"],
            &["one.nro", "two.nro"],
        ] {
            assert!(launch(&args(values)).is_err(), "accepted {values:?}");
        }
    }
    #[test]
    fn file_overrides_apply_regardless_of_argument_order() {
        let path =
            std::env::temp_dir().join(format!("jinnxd-launch-config-{}.json", std::process::id()));
        std::fs::write(&path,r#"{"version":2,"window":{"width":0},"audio":{"volume":0.8},"launch":{"path":"file.nro"}}"#).unwrap();
        let command = launch(&[
            "--width".into(),
            "320".into(),
            "--config".into(),
            path.clone().into_os_string(),
            "override.nro".into(),
        ]);
        std::fs::remove_file(path).unwrap();
        let command = command.unwrap();
        assert_eq!(command.config.window.width, 320);
        assert_eq!(command.config.audio.volume, 0.8);
        assert_eq!(
            command.config.launch.path,
            Some(PathBuf::from("override.nro"))
        );
    }
}
