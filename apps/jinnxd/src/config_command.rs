use crate::{config::Config, frontend_services::store};
use serde::Serialize;
use std::{ffi::OsString, io::Write, path::Path};

pub(crate) fn run(args: &[OsString]) -> Result<(), String> {
    match args.first().and_then(|arg| arg.to_str()) {
        Some("init") => {
            if args.len() != 2 {
                return Err("config init requires a destination path".into());
            }
            save(&changed_settings(&Config::default())?, Path::new(&args[1]))?;
            println!("Created {}", Path::new(&args[1]).display());
        }
        Some("check") => {
            if args.len() != 2 {
                return Err("config check requires a configuration path".into());
            }
            let config = Config::load(Path::new(&args[1]))?;
            config.validate_paths(false)?;
            config.runtime_options()?;
            println!("Configuration is valid");
        }
        _ => return Err("config requires init or check".into()),
    }
    Ok(())
}
/// The version and the settings of `config` that differ from the defaults,
/// leaving out every value equal to its default so that later defaults
/// still apply to it.
fn changed_settings(config: &Config) -> Result<serde_json::Value, String> {
    let encode = |config: &Config| serde_json::to_value(config).map_err(|error| error.to_string());
    let mut settings = store::differences(&encode(config)?, &encode(&Config::default())?);
    settings["version"] = config.version.into();
    Ok(settings)
}
fn save(config: &impl Serialize, path: &Path) -> Result<(), String> {
    let bytes = serde_json::to_vec_pretty(config).map_err(|error| error.to_string())?;
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|error| format!("configuration {}: {error}", path.display()))?;
    file.write_all(&bytes)
        .and_then(|_| file.write_all(b"\n"))
        .and_then(|_| file.sync_all())
        .map_err(|error| format!("configuration {}: {error}", path.display()))
}
