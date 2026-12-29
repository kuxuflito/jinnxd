//! The profile files: independent snapshots of a setup in the profiles
//! folder, `keyboard/` for the keyboard and `controller/` for the controllers,
//! one `<name>.json` each. Links are never followed, and a profile a saved
//! player assignment names is not changed.
use crate::frontend_services::store::{ConfigStore, durable_json};
use jinnxd_host::{
    frontend::services::{ControllersEvent, ProfileOperation},
    native_input::{InputError, InputProfile},
};
use serde_json::{Value, json};
use std::{
    io::ErrorKind,
    path::{Path, PathBuf},
};

/// The longest profile name, in characters.
const NAME_LENGTH: usize = 64;
/// A larger file is not a profile.
const LARGEST: u64 = 1024 * 1024;
/// Names Windows reserves for devices, refused so profiles move between
/// systems.
const RESERVED: [&str; 22] = [
    "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8",
    "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
];
const CALIBRATION: [&str; 7] = [
    "calibration_device_id",
    "gyro_bias_x",
    "gyro_bias_y",
    "gyro_bias_z",
    "right_gyro_bias_x",
    "right_gyro_bias_y",
    "right_gyro_bias_z",
];
const GONE: &str = "This profile no longer exists. Refresh profiles.";
const TAKEN: &str = "A profile with this name already exists. Choose another name.";

type Result<T> = std::result::Result<T, String>;

/// Carries out `operation` on the keyboard's or the controllers' profiles;
/// the answer is for the screen's `request`.
pub(super) fn run(
    store: &ConfigStore,
    request: u64,
    keyboard: bool,
    operation: ProfileOperation,
) -> ControllersEvent {
    let profiles = match Profiles::open(store, keyboard) {
        Ok(profiles) => profiles,
        Err(error) => {
            return match operation {
                ProfileOperation::List => ControllersEvent::Profiles {
                    request,
                    result: Err(error),
                },
                ProfileOperation::Load(_) => ControllersEvent::Read {
                    request,
                    result: Err(error),
                },
                _ => ControllersEvent::Done {
                    request,
                    result: Err(error),
                },
            };
        }
    };
    match operation {
        ProfileOperation::List => ControllersEvent::Profiles {
            request,
            result: profiles.list().map_err(|error| {
                log::error!(target: "Configuration", "Couldn't list the controller profiles: {error}");
                "Couldn't load profiles.".to_owned()
            }),
        },
        ProfileOperation::Load(name) => ControllersEvent::Read {
            request,
            result: profiles.load(&name),
        },
        ProfileOperation::Save {
            name,
            body,
            replace,
        } => ControllersEvent::Done {
            request,
            result: profiles.save(&name, &body, replace),
        },
        ProfileOperation::Rename { from, to } => ControllersEvent::Done {
            request,
            result: profiles.rename(&from, &to),
        },
        ProfileOperation::Delete(name) => ControllersEvent::Done {
            request,
            result: profiles.delete(&name),
        },
    }
}

struct Profiles {
    keyboard: bool,
    folder: PathBuf,
    /// The profile names saved player assignments use for this kind of
    /// device.
    linked: Vec<String>,
}
impl Profiles {
    fn open(store: &ConfigStore, keyboard: bool) -> Result<Self> {
        let input = store.effective()?.runtime_options()?.input;
        let root = input.profiles_directory;
        if root.as_os_str().is_empty() {
            return Err("Profiles unavailable.".into());
        }
        let folder = root.join(if keyboard { "keyboard" } else { "controller" });
        reject_link(&root)?;
        reject_link(&folder)?;
        let kind = if keyboard { "Keyboard" } else { "Controller" };
        let linked = input
            .assignments
            .iter()
            .flat_map(|assignment| &assignment.devices)
            .filter(|device| device.kind == kind)
            .filter_map(|device| device.profile_name.clone())
            .filter(|name| !name.trim().is_empty())
            .collect();
        Ok(Self {
            keyboard,
            folder,
            linked,
        })
    }
    fn list(&self) -> std::io::Result<Vec<String>> {
        let entries = match std::fs::read_dir(&self.folder) {
            Ok(entries) => entries,
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
            Err(error) => return Err(error),
        };
        let mut names = Vec::new();
        for entry in entries {
            let entry = entry?;
            let path = entry.path();
            if entry.file_type()?.is_file()
                && path
                    .extension()
                    .is_some_and(|extension| extension == "json")
                && let Some(name) = path.file_stem().and_then(|stem| stem.to_str())
            {
                names.push(name.to_owned());
            }
        }
        names.sort_by_key(|name| name.to_lowercase());
        Ok(names)
    }
    fn exists(&self, name: &str) -> Result<bool> {
        let names = self.list().map_err(failed)?;
        Ok(names.iter().any(|listed| listed.eq_ignore_ascii_case(name)))
    }
    /// The file of the profile `name`, once the name is one a profile may
    /// have.
    fn path(&self, name: &str) -> Result<PathBuf> {
        let stem = name.split('.').next().unwrap_or_default();
        let valid = !name.trim().is_empty()
            && name.chars().count() <= NAME_LENGTH
            && name == name.trim()
            && !name.ends_with('.')
            && !name
                .chars()
                .any(|c| c.is_control() || "<>:\"/\\|?*".contains(c))
            && !RESERVED
                .iter()
                .any(|reserved| reserved.eq_ignore_ascii_case(stem));
        if !valid {
            return Err("Use up to 64 characters, without / \\ : * ? \" < > |".into());
        }
        let path = self.folder.join(format!("{name}.json"));
        reject_link(&path)?;
        Ok(path)
    }
    /// Refuses to change a profile a saved player assignment names.
    fn unlinked(&self, names: &[&str]) -> Result<()> {
        let linked = names.iter().any(|name| {
            self.linked
                .iter()
                .any(|linked| linked.eq_ignore_ascii_case(name))
        });
        if linked {
            return Err("This profile is in use by a controller.".into());
        }
        Ok(())
    }
    /// The profile `name` without its calibration, once it reads as a
    /// profile for this kind of device.
    fn load(&self, name: &str) -> Result<Value> {
        let path = self.path(name)?;
        let size = std::fs::metadata(&path).map_err(missing)?.len();
        if size > LARGEST {
            return Err("This profile is too large to open.".into());
        }
        let text = std::fs::read_to_string(&path).map_err(missing)?;
        let mut profile: Value = serde_json::from_str(&text)
            .ok()
            .filter(Value::is_object)
            .ok_or("The profile is invalid.")?;
        let mut parsed = profile.clone();
        parsed["id"] = json!("profile");
        parsed["player_index"] = json!(0);
        match InputProfile::from_json(&parsed.to_string()) {
            Ok(read) if read.keyboard() != self.keyboard => {
                return Err("This profile uses another kind of input device.".into());
            }
            Ok(_) => {}
            Err(InputError::Json(_) | InputError::UnsupportedBackend(_)) => {
                return Err("The profile is invalid.".into());
            }
            Err(_) => {
                return Err(
                    "This profile contains an unsupported mapping. Choose another profile.".into(),
                );
            }
        }
        clear_calibration(&mut profile);
        Ok(profile)
    }
    /// Saves `body` as the profile `name`, a new one unless `replace`.
    fn save(&self, name: &str, body: &Value, replace: bool) -> Result<()> {
        self.unlinked(&[name])?;
        let path = self.path(name)?;
        if replace && !path.exists() {
            return Err(GONE.into());
        }
        if !replace && self.exists(name)? {
            return Err(TAKEN.into());
        }
        let mut snapshot = body.clone();
        clear_calibration(&mut snapshot);
        snapshot["id"] = json!("");
        snapshot["player_index"] = json!(0);
        std::fs::create_dir_all(&self.folder).map_err(failed)?;
        durable_json(&path, &snapshot).map_err(|error| failed(error.to_string()))
    }
    fn rename(&self, from: &str, to: &str) -> Result<()> {
        self.unlinked(&[from, to])?;
        let (source, destination) = (self.path(from)?, self.path(to)?);
        if self.exists(to)? {
            return Err(TAKEN.into());
        }
        if !source.exists() {
            return Err(GONE.into());
        }
        std::fs::rename(source, destination).map_err(failed)
    }
    fn delete(&self, name: &str) -> Result<()> {
        self.unlinked(&[name])?;
        let path = self.path(name)?;
        std::fs::remove_file(path).map_err(missing)
    }
}

fn reject_link(path: &Path) -> Result<()> {
    match std::fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_symlink() => {
            Err("This profile can't be edited here.".into())
        }
        _ => Ok(()),
    }
}
/// A saved profile is a snapshot of mappings and tuning: a calibration
/// belongs to the controller it was measured on.
fn clear_calibration(profile: &mut Value) {
    if let Some(motion) = profile.get_mut("motion").and_then(Value::as_object_mut) {
        for field in CALIBRATION {
            motion.remove(field);
        }
    }
}
fn missing(error: std::io::Error) -> String {
    if error.kind() == ErrorKind::NotFound {
        GONE.into()
    } else {
        failed(error)
    }
}
fn failed(error: impl std::fmt::Display) -> String {
    log::error!(target: "Configuration", "Couldn't change the controller profiles: {error}");
    "Couldn't change profiles.".into()
}
