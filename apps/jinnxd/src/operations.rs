use crate::{cli, config::Config};
use jinnxd_diagnostics::operations::{
    CacheKind, CheckFailed, ExtractSection, Operation, OperationContext, XciAction,
};
use std::{
    ffi::OsString,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

pub(crate) struct Request {
    pub config: Config,
    pub operation: Operation,
}
struct OperationArguments {
    settings: Vec<OsString>,
    positional: Vec<OsString>,
    application_directories: Vec<PathBuf>,
    search_directories: Vec<PathBuf>,
}

fn split_arguments(group: &str, args: &[OsString]) -> Result<OperationArguments, String> {
    let mut settings = Vec::new();
    let mut positional = Vec::new();
    let mut application_directories = Vec::new();
    let mut search_directories = Vec::new();
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("--config" | "--data-directory" | "--root-data-dir" | "--keys") => {
                settings.push(arg.clone());
                settings.push(args.next().ok_or("global option requires a value")?.clone());
            }
            Some("--set") => {
                settings.push(arg.clone());
                settings.push(args.next().ok_or("--set requires a setting")?.clone());
                settings.push(args.next().ok_or("--set requires a value")?.clone());
            }
            Some("--application-directory" | "--search-directory") => {
                let path = PathBuf::from(args.next().ok_or("directory option requires a path")?);
                if arg == "--application-directory" {
                    application_directories.push(path);
                } else {
                    search_directories.push(path);
                }
            }
            Some(flag) if flag.starts_with('-') => {
                return Err(format!("unknown {group} option: {flag}"));
            }
            _ => positional.push(arg.clone()),
        }
    }
    Ok(OperationArguments {
        settings,
        positional,
        application_directories,
        search_directories,
    })
}

pub(crate) fn parse(group: &str, args: &[OsString]) -> Result<Request, String> {
    let OperationArguments {
        settings,
        positional,
        application_directories,
        search_directories,
    } = split_arguments(group, args)?;
    let command = cli::launch(&settings)?;
    let verb = positional
        .first()
        .and_then(|arg| arg.to_str())
        .ok_or_else(|| format!("{group} requires an operation"))?;
    let values = &positional[1..];
    if verb != "autoload" && (!application_directories.is_empty() || !search_directories.is_empty())
    {
        return Err(
            "--application-directory and --search-directory require an autoload operation".into(),
        );
    }
    let need = |count| -> Result<(), String> {
        if values.len() == count {
            Ok(())
        } else {
            Err(format!("{group} {verb} requires {count} arguments"))
        }
    };
    let path = |index: usize| PathBuf::from(&values[index]);
    let number = |index: usize| -> Result<u64, String> {
        let value = values[index].to_str().ok_or("identifier must be UTF-8")?;
        u64::from_str_radix(value.trim_start_matches("0x"), 16)
            .map_err(|_| format!("invalid hexadecimal identifier: {value}"))
    };
    let space = |index: usize| -> Result<u8, String> {
        values[index]
            .to_str()
            .ok_or("save space must be an integer")?
            .parse()
            .map_err(|_| "save space must be an integer between 0 and 255".into())
    };
    let operation = match (group, verb) {
        ("content" | "update" | "dlc", "autoload") => {
            need(0)?;
            if application_directories.is_empty() || search_directories.is_empty() {
                return Err(
                    "autoload requires at least one --application-directory and --search-directory"
                        .into(),
                );
            }
            Operation::AutoLoadContent {
                application_directories,
                search_directories,
                updates: group != "dlc",
                dlc: group != "update",
            }
        }
        ("xci", "inspect" | "check-padding" | "trim" | "untrim") => {
            need(1)?;
            Operation::Xci {
                path: path(0),
                action: match verb {
                    "inspect" => XciAction::Inspect,
                    "check-padding" => XciAction::CheckPadding,
                    "trim" => XciAction::Trim,
                    _ => XciAction::Untrim,
                },
            }
        }
        ("extract", "exefs" | "romfs" | "logo") => {
            need(2)?;
            Operation::Extract {
                source: path(0),
                destination: path(1),
                section: match verb {
                    "exefs" => ExtractSection::ExeFs,
                    "romfs" => ExtractSection::RomFs,
                    _ => ExtractSection::Logo,
                },
            }
        }
        ("extract", "aocromfs") => {
            need(3)?;
            Operation::Extract {
                source: path(0),
                destination: path(1),
                section: ExtractSection::AddOnContent(number(2)?),
            }
        }
        ("library", "scan") => {
            if values.is_empty() {
                return Err("library scan requires at least one directory".into());
            }
            Operation::LibraryScan {
                directories: values.iter().map(PathBuf::from).collect(),
            }
        }
        ("library", "info") => {
            need(1)?;
            Operation::LibraryInfo { source: path(0) }
        }
        ("content", "verify") => {
            need(1)?;
            Operation::ContentVerify { source: path(0) }
        }
        ("update", "list") => {
            need(1)?;
            Operation::DiscoverUpdates { source: path(0) }
        }
        ("dlc", "list") => {
            need(1)?;
            Operation::DiscoverDlc { source: path(0) }
        }
        ("update", "select") => {
            need(2)?;
            Operation::SelectUpdate {
                application_id: number(0)?,
                path: (values[1] != "none").then(|| path(1)),
            }
        }
        ("update", "remove") => {
            need(2)?;
            Operation::RemoveUpdate {
                application_id: number(0)?,
                path: path(1),
            }
        }
        ("dlc", "select") => {
            need(2)?;
            Operation::SelectDlc {
                application_id: number(0)?,
                containers: serde_json::from_str(
                    &std::fs::read_to_string(path(1))
                        .map_err(|error| format!("DLC selection: {error}"))?,
                )
                .map_err(|error| format!("invalid DLC selection: {error}"))?,
            }
        }
        ("keys", "verify" | "install") => {
            need(1)?;
            if verb == "verify" {
                Operation::KeysVerify { source: path(0) }
            } else {
                Operation::KeysInstall { source: path(0) }
            }
        }
        ("firmware", "verify" | "install") => {
            need(1)?;
            if verb == "verify" {
                Operation::FirmwareVerify { source: path(0) }
            } else {
                Operation::FirmwareInstall { source: path(0) }
            }
        }
        ("firmware", "current") => {
            need(0)?;
            Operation::FirmwareCurrent
        }
        ("cache", "cpu" | "cpu-all" | "shader" | "decompressed") => {
            need(1)?;
            Operation::PurgeCache {
                application_id: number(0)?,
                kind: match verb {
                    "cpu" => CacheKind::Cpu,
                    "cpu-all" => CacheKind::CpuAll,
                    "shader" => CacheKind::Shader,
                    _ => CacheKind::Decompressed,
                },
            }
        }
        ("save", "list" | "repair") => {
            need(1)?;
            if verb == "list" {
                Operation::SaveList { space: space(0)? }
            } else {
                Operation::SaveRepair { space: space(0)? }
            }
        }
        ("save", "path" | "delete") => {
            need(2)?;
            if verb == "path" {
                Operation::SavePath {
                    space: space(0)?,
                    id: number(1)?,
                }
            } else {
                Operation::SaveDelete {
                    space: space(0)?,
                    id: number(1)?,
                }
            }
        }
        _ => return Err(format!("unknown operation: {group} {verb}")),
    };
    Ok(Request {
        config: command.config,
        operation,
    })
}
pub(crate) fn run(request: Request) -> Result<(), String> {
    let runtime = request.config.runtime_options()?;
    if let Some(path) = &runtime.keys_file
        && !path.is_file()
    {
        return Err(format!("keys file does not exist: {}", path.display()));
    }
    let mut keys = jinnxd_content::keys::KeySet::default();
    let keys_path = runtime
        .keys_file
        .unwrap_or_else(|| runtime.data_directory.join("system/prod.keys"));
    if keys_path.exists() {
        keys.read_main(
            &std::fs::read_to_string(&keys_path)
                .map_err(|error| format!("keys {}: {error}", keys_path.display()))?,
            1 << 20,
        )
        .map_err(|error| error.to_string())?;
        keys.derive_all_keys();
    }
    let titles = runtime.data_directory.join("system/title.keys");
    if titles.exists() {
        keys.read_titles(
            &std::fs::read_to_string(&titles).map_err(|error| format!("title keys: {error}"))?,
            1 << 20,
        )
        .map_err(|error| error.to_string())?;
    }
    let mut context = OperationContext::new(runtime.data_directory, keys);
    context.options = request.config.launch_request_for_operations();
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_signal = cancel.clone();
    let _ctrl_c = jinnxd_host::CtrlC::attach(move || cancel_signal.store(true, Ordering::Release))
        .map_err(|error| format!("cancellation: {error}"))?;
    let result = context
        .execute(request.operation, &cancel, &mut |progress| {
            if progress.complete {
                eprintln!("Completed {}", progress.path.display());
            }
        })
        .map_err(|error| match error.downcast::<CheckFailed>() {
            // A failed check still prints its report before the process fails.
            Ok(failed) => {
                print_report(&failed.report).map_or_else(|error| error, |()| failed.to_string())
            }
            Err(error) => error.to_string(),
        })?;
    print_report(&result)
}
fn print_report(report: &serde_json::Value) -> Result<(), String> {
    println!(
        "{}",
        serde_json::to_string_pretty(report).map_err(|error| error.to_string())?
    );
    Ok(())
}
impl Config {
    fn launch_request_for_operations(&self) -> jinnxd_catalog::LaunchOptions {
        jinnxd_catalog::LaunchOptions {
            application_id: self.launch.application_id,
            program_index: self.launch.program_index,
            language: [
                2, 0, 3, 4, 7, 6, 14, 12, 8, 10, 11, 13, 1, 9, 5, 14, 13, 15, 16, 17,
            ][self.language_index().expect("validated language") as usize],
            integrity: if self.system.integrity_checks {
                jinnxd_content::nca::IntegrityPolicy::Verify
            } else {
                jinnxd_content::nca::IntegrityPolicy::Unchecked
            },
            ..Default::default()
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn args(values: &[&str]) -> Vec<OsString> {
        values.iter().map(OsString::from).collect()
    }
    #[test]
    fn maintenance_preserves_explicit_ids_and_global_config() {
        let request = parse(
            "cache",
            &args(&["shader", "0100000000000001", "--data-directory", "data"]),
        )
        .unwrap();
        assert_eq!(
            request.config.paths.data_directory,
            Some(PathBuf::from("data"))
        );
        assert!(matches!(
            request.operation,
            Operation::PurgeCache {
                application_id: 0x0100000000000001,
                kind: CacheKind::Shader
            }
        ));
        assert!(matches!(
            parse("update", &args(&["select", "0100000000000000", "none"]))
                .unwrap()
                .operation,
            Operation::SelectUpdate { path: None, .. }
        ));
        assert!(parse("save", &args(&["delete", "1", "invalid"])).is_err());
        assert!(parse("xci", &args(&["trim"])).is_err());
    }
}
