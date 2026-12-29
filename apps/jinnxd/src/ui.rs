use jinnxd_host::native_input::{PAUSE_CHORD_HINT, PAUSE_CHORD_HOLD};
use std::ffi::OsString;
use std::path::{Path, PathBuf};

struct Command {
    launch: crate::cli::LaunchCommand,
    directories: Vec<PathBuf>,
    assets: PathBuf,
}
fn parse(args: &[OsString], executable: &Path) -> Result<Command, String> {
    let mut common = Vec::new();
    let mut directories = Vec::new();
    let mut assets = None;
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let flag = arg.to_str();
        match flag {
            Some("--") => {
                directories.extend(args.map(PathBuf::from));
                break;
            }
            Some("--assets") => {
                if assets.is_some() {
                    return Err("--assets specified more than once".into());
                }
                let value = args
                    .next()
                    .filter(|v| !v.is_empty() && !v.to_str().is_some_and(|s| s.starts_with("--")))
                    .ok_or("--assets requires a path")?;
                assets = Some(PathBuf::from(value));
            }
            Some("--precompile" | "--prewarm-shaders" | "--prewarm-shaders-on") => {
                return Err("ui requires interactive run mode".into());
            }
            Some("--update-version") => {
                return Err("--update-version requires a game launch".into());
            }
            Some(flag) if flag.starts_with('-') => {
                common.push(arg.clone());
                let count = match flag {
                    "--set" => 2,
                    "--config" | "--data-directory" | "--root-data-dir" | "--keys"
                    | "--profile" | "--update" | "--romfs" | "--arguments" | "--width"
                    | "--height" | "--frames" | "--capture" | "--renderdoc" => 1,
                    _ => 0,
                };
                for _ in 0..count {
                    common.push(
                        args.next()
                            .ok_or_else(|| format!("{flag} requires a value"))?
                            .clone(),
                    );
                }
            }
            _ if arg.is_empty() => return Err("library directory cannot be empty".into()),
            _ => directories.push(arg.into()),
        }
    }
    let mut launch = crate::cli::frontend_launch(&common)?;
    // UI launch identity comes from the selected catalog entry.
    launch.config.launch.path = None;
    if directories
        .iter()
        .any(|directory| directory.as_os_str().is_empty())
    {
        return Err("library directory cannot be empty".into());
    }
    Ok(Command {
        launch,
        directories,
        assets: assets.unwrap_or(
            executable
                .parent()
                .ok_or("executable has no parent directory")?
                .join("assets/ui"),
        ),
    })
}

/// The UI assets installed beside the executable.
pub(crate) fn installed_assets() -> Result<PathBuf, String> {
    Ok(std::env::current_exe()
        .map_err(|e| format!("executable path: {e}"))?
        .parent()
        .ok_or("executable has no parent directory")?
        .join("assets/ui"))
}

/// Starts jinnxd with a game, as a command line or shortcut naming one does:
/// the frontend opens with its intro and starts the game. Frame-count,
/// capture and RenderDoc runs, exact update launches, folders, and installs without the frontend's
/// assets run the game in a window of its own, as `jinnxd launch` does.
pub(crate) fn run_game(mut command: crate::cli::LaunchCommand) -> Result<(), String> {
    command.config.validate_launch_paths()?;
    let assets = installed_assets()?;
    let interactive = command.mode == jinnxd_runtime::LaunchMode::Run
        && command.frames.is_none()
        && command.capture.is_none()
        && command.renderdoc.is_none()
        && command.config.launch.update_version.is_none();
    let game = command
        .config
        .launch
        .path
        .clone()
        .filter(|path| interactive && path.is_file());
    let Some(game) = game else {
        return crate::runtime_launch::run(command, None);
    };
    if let Some(missing) = jinnxd_host::ui::missing_asset(&assets) {
        return crate::runtime_launch::run(command, Some(&missing));
    }
    // The game's identity comes from the file, as for a library entry.
    command.config.launch.path = None;
    crate::runtime_launch::run_frontend(command, assets, Vec::new(), Some(game))
}

pub fn run(args: &[OsString]) -> Result<(), String> {
    if args.len() == 1 && (args[0] == "--help" || args[0] == "-h") {
        println!(
            "Usage: jinnxd ui [DIRECTORY...] [--assets PATH] [launch/window options]\nUses --config, --set, --data-directory and --keys.\nScans the saved game folders and, for this session, the given directories. Assets default beside the executable.\nArrows / D-pad move; Enter / physical South selects; Esc / physical East goes back.\nDuring gameplay, Esc opens Resume / Library / Stop. On a controller: {PAUSE_CHORD_HINT} (Start and both triggers) for {} s.",
            PAUSE_CHORD_HOLD.as_secs_f32()
        );
        return Ok(());
    }
    let executable = std::env::current_exe().map_err(|e| format!("executable path: {e}"))?;
    let command = parse(args, &executable)?;
    if let Some(path) = jinnxd_host::ui::missing_asset(&command.assets) {
        return Err(format!(
            "UI asset missing: {}; use --assets PATH or install assets/ui beside the executable",
            path.display()
        ));
    }
    command.launch.config.validate_paths(false)?;
    crate::runtime_launch::run_frontend(command.launch, command.assets, command.directories, None)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn options(values: &[&str]) -> Result<Command, String> {
        parse(
            &values.iter().map(OsString::from).collect::<Vec<_>>(),
            Path::new("/opt/jinnxd/jinnxd"),
        )
    }
    #[test]
    fn settings_require_an_existing_file_and_defer_damage_recovery() {
        let root = std::env::temp_dir().join(format!("ui-config-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let file = root.join("damaged.json");
        std::fs::write(&file, "{ damaged").unwrap();
        let path = file.to_str().unwrap();
        let command = options(&["--config", path, "--width", "640"]).unwrap();
        assert_eq!(command.launch.config_path.as_deref(), Some(file.as_path()));
        assert_eq!(command.launch.config.window.width, 640);
        assert!(
            options(&["--config", path, "--width", "wide"]).is_err(),
            "another option's error still ends the start"
        );
        let missing = root.join("missing.json");
        for other in [root.as_path(), missing.as_path()] {
            let command =
                options(&["--config", other.to_str().unwrap(), "--width", "640"]).unwrap();
            assert_eq!(command.launch.config_path, None, "{}", other.display());
            assert_eq!(command.launch.config.window.width, 640);
        }
        assert!(!missing.exists());
        let command = options(&["--arguments", "--config", "--width", "640"]).unwrap();
        assert_eq!(command.launch.config_path, None);
        assert_eq!(
            command.launch.config.launch.arguments.as_deref(),
            Some("--config")
        );
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn directories_and_shared_configuration_reach_the_ui_command() {
        let command = options(&[
            "one",
            "--set",
            "title_directory",
            "configured",
            "--set",
            "audio.volume",
            "0.2",
            "two",
            "--keys",
            "keys.file",
            "--assets",
            "custom",
            "--width",
            "640",
        ])
        .unwrap();
        assert_eq!(
            command.directories,
            vec![PathBuf::from("one"), PathBuf::from("two")]
        );
        assert_eq!(command.launch.config.window.width, 640);
        assert_eq!(command.launch.config.audio.volume, 0.2);
        assert_eq!(
            command.launch.config.paths.keys_file,
            Some("keys.file".into())
        );
        assert_eq!(command.assets, Path::new("custom"));
        let command = options(&[
            "--set",
            "title_directory",
            "configured",
            "--set",
            "launch.path",
            "old.nro",
        ])
        .unwrap();
        assert!(command.directories.is_empty());
        assert_eq!(
            command.launch.config.title_directory,
            Some(PathBuf::from("configured"))
        );
        assert!(command.launch.config.launch.path.is_none());
        assert_eq!(command.assets, Path::new("/opt/jinnxd/assets/ui"));
        assert_eq!(
            options(&["--", "--directory"]).unwrap().directories,
            vec![PathBuf::from("--directory")]
        );
    }
    #[test]
    fn bare_launch_keeps_config_and_explicit_content_options() {
        use crate::frontend_services::{ServiceHost, ServiceOptions};
        use serde_json::json;

        let root = std::env::temp_dir().join(format!("ui-game-options-{}", std::process::id()));
        std::fs::create_dir_all(root.join("data/games/0000000000010000")).unwrap();
        for name in [
            "game.nro",
            "saved-update.nsp",
            "saved.romfs",
            "cli-update.nsp",
            "cli.romfs",
        ] {
            std::fs::write(root.join(name), b"fixture").unwrap();
        }
        let settings = root.join("settings.json");
        std::fs::write(
            &settings,
            serde_json::to_vec(&json!({
                "version": 2,
                "paths": {"data_directory": "data"},
                "audio": {"volume": 0.6},
                "launch": {
                    "update": "saved-update.nsp",
                    "romfs": "saved.romfs",
                    "arguments": "saved arguments"
                }
            }))
            .unwrap(),
        )
        .unwrap();
        std::fs::write(
            root.join("data/games/0000000000010000/frontend.json"),
            r#"{"version":2,"audio":{"volume":0.25}}"#,
        )
        .unwrap();

        for explicit in [false, true] {
            let game = root.join("game.nro");
            let mut args = vec![
                game.clone().into_os_string(),
                "--config".into(),
                settings.clone().into_os_string(),
            ];
            if explicit {
                args.extend([
                    "--update".into(),
                    root.join("cli-update.nsp").into_os_string(),
                    "--romfs".into(),
                    root.join("cli.romfs").into_os_string(),
                    "--arguments".into(),
                    "--guest-option value".into(),
                    "--set".into(),
                    "audio.volume".into(),
                    "0.4".into(),
                ]);
            }
            let command = crate::cli::launch(&args).unwrap();
            command.config.validate_launch_paths().unwrap();
            let host = ServiceHost::start(ServiceOptions {
                config: command.config,
                config_path: command.config_path,
                overrides: command.overrides,
                directories: vec![],
                controllers: None,
                start: None,
            })
            .unwrap();
            let snapshot = host
                .launcher()
                .prepare_launch(jinnxd_host::ui::Entry {
                    path: game.clone(),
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
            let request = snapshot.config.launch_request().unwrap();
            let selection = snapshot.config.selection_overrides();
            let (update, romfs, arguments, volume) = if explicit {
                ("cli-update.nsp", "cli.romfs", "--guest-option value", 0.4)
            } else {
                ("saved-update.nsp", "saved.romfs", "saved arguments", 0.25)
            };
            assert_eq!(request.path, game, "explicit options: {explicit}");
            assert_eq!(
                request.romfs,
                Some(root.join(romfs)),
                "explicit options: {explicit}"
            );
            assert_eq!(
                request.arguments.as_deref(),
                Some(arguments),
                "explicit options: {explicit}"
            );
            assert_eq!(
                selection.selected_update,
                Some(root.join(update)),
                "explicit options: {explicit}"
            );
            assert_eq!(
                snapshot.config.audio.volume, volume,
                "explicit options: {explicit}"
            );
            drop(snapshot);
            drop(host);
        }
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn malformed_options_fail_before_native_startup() {
        for args in [
            &["--assets"][..],
            &["--assets", "a", "--assets", "b"],
            &["--unknown"],
            &["--width", "0"],
            &["--set", "bad.field", "1"],
            &["--frames", "0"],
            &["--precompile"],
            &["--", ""],
        ] {
            assert!(options(args).is_err(), "accepted {args:?}");
        }
    }
}
