use std::ffi::OsString;
use std::path::{Path, PathBuf};

#[derive(Debug)]
struct Command {
    directories: Vec<PathBuf>,
    assets: PathBuf,
    frames: Option<u32>,
    capture: Option<PathBuf>,
    width: u32,
    height: u32,
    validation: bool,
}

fn parse(args: &[OsString], executable: &Path) -> Result<Command, String> {
    let mut command = Command {
        directories: Vec::new(),
        assets: executable
            .parent()
            .ok_or("executable has no parent directory")?
            .join("assets/ui"),
        frames: None,
        capture: None,
        width: 1280,
        height: 720,
        validation: false,
    };
    let mut seen = std::collections::BTreeSet::new();
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let flag = arg.to_str();
        if flag == Some("--") {
            command.directories.extend(args.map(PathBuf::from));
            break;
        }
        match flag {
            Some(
                flag @ ("--assets" | "--capture" | "--frames" | "--width" | "--height"
                | "--validation"),
            ) => {
                if !seen.insert(flag.to_owned()) {
                    return Err(format!("{flag} specified more than once"));
                }
                if flag == "--validation" {
                    command.validation = true;
                    continue;
                }
                let value = args
                    .next()
                    .ok_or_else(|| format!("{flag} requires a value"))?;
                if value.is_empty() || value.to_str().is_some_and(|s| s.starts_with("--")) {
                    return Err(format!("{flag} requires a value"));
                }
                match flag {
                    "--assets" => command.assets = value.into(),
                    "--capture" => command.capture = Some(value.into()),
                    _ => {
                        let number = value
                            .to_str()
                            .and_then(|s| s.parse::<u32>().ok())
                            .ok_or_else(|| format!("{flag} requires a positive integer"))?;
                        let max = if flag == "--frames" {
                            1_000_000
                        } else {
                            16_384
                        };
                        if !(1..=max).contains(&number) {
                            return Err(format!("{flag} must be between 1 and {max}"));
                        }
                        match flag {
                            "--frames" => command.frames = Some(number),
                            "--width" => command.width = number,
                            _ => command.height = number,
                        }
                    }
                }
            }
            Some(flag) if flag.starts_with('-') => {
                return Err(format!("unknown ui-preview option: {flag}"));
            }
            _ if arg.is_empty() => return Err("library directory cannot be empty".into()),
            _ => command.directories.push(arg.into()),
        }
    }
    if command.capture.is_some() && command.frames.is_none() {
        return Err("--capture requires --frames so a final frame can be captured".into());
    }
    Ok(command)
}

pub fn run(args: &[OsString]) -> Result<(), String> {
    if args.len() == 1 && (args[0] == "--help" || args[0] == "-h") {
        println!(
            "Usage: jinnxd ui-preview [DIRECTORY...] [--assets PATH] [--frames N] [--capture PATH]\n                         [--width N] [--height N] [--validation]\n\nAssets default to assets/ui beside the executable.\nArrow keys move selection; Esc closes. Capture writes a PPM image and requires --frames.\nCatalog keys are read from the default data directory's system folder."
        );
        return Ok(());
    }
    let executable =
        std::env::current_exe().map_err(|error| format!("executable path: {error}"))?;
    let command = parse(args, &executable)?;
    if let Some(path) = jinnxd_host::ui::missing_asset(&command.assets) {
        return Err(format!(
            "UI asset missing: {}; use --assets PATH or install assets/ui beside the executable",
            path.display()
        ));
    }
    let data = crate::config::Config::default()
        .runtime_options()?
        .data_directory;
    let library = load_library(&command.directories, &data);
    let options = jinnxd_host::Options {
        width: command.width,
        height: command.height,
        frames: command.frames,
        capture: command.capture,
        validation: command.validation,
        ui_preview: Some(jinnxd_host::ui::Preview {
            assets: command.assets,
            library,
        }),
        ..Default::default()
    };
    jinnxd_host::run(options).map_err(|error| error.to_string())
}

fn load_library(directories: &[PathBuf], data: &Path) -> jinnxd_host::ui::Library {
    load_catalog(
        directories,
        data,
        None,
        jinnxd_catalog::LaunchOptions::default(),
        None,
        "ui-preview",
    )
}

pub(crate) fn load_catalog(
    directories: &[PathBuf],
    data: &Path,
    keys_file: Option<PathBuf>,
    options: jinnxd_catalog::LaunchOptions,
    selections: Option<jinnxd_catalog::LaunchSelectionOverrides>,
    source: &str,
) -> jinnxd_host::ui::Library {
    use jinnxd_catalog::{ContentLoader, KeyDiscovery, SelectionStore};
    use std::collections::BTreeSet;
    let problem = |location: &Path, reason: String| jinnxd_host::ui::LibraryProblem {
        location: location.display().to_string(),
        reason,
    };
    let mut problems = Vec::new();
    let mut keys = jinnxd_content::keys::KeySet::default();
    let keys_directory = data.join("system");
    let key_result = match keys_file.as_deref() {
        Some(path) => load_explicit_keys(path, &keys_directory, &mut keys),
        None => KeyDiscovery::new(None, keys_directory.clone()).reload(&mut keys),
    };
    match key_result {
        Ok(report) => {
            if report.files.is_empty() && !directories.is_empty() {
                problems.push(problem(
                    &keys_directory,
                    "No keys found; encrypted applications may be unavailable.".into(),
                ));
            }
            if !report.diagnostics.is_empty() {
                problems.push(problem(
                    &keys_directory,
                    format!(
                        "{} key-file diagnostics; verify keys with the keys command.",
                        report.diagnostics.len()
                    ),
                ));
            }
        }
        Err(error) => problems.push(problem(&keys_directory, error.to_string())),
    }
    let key_problems = std::mem::take(&mut problems);
    let mut pending = directories.to_vec();
    let mut visited = BTreeSet::new();
    let mut candidates = BTreeSet::new();
    while let Some(directory) = pending.pop() {
        let result = (|| {
            let canonical = directory.canonicalize()?;
            if !visited.insert(canonical.clone()) {
                return Ok(());
            }
            for row in std::fs::read_dir(&canonical)? {
                let row = match row {
                    Ok(row) => row,
                    Err(error) => {
                        problems.push(problem(&directory, error.to_string()));
                        continue;
                    }
                };
                let path = row.path();
                match std::fs::metadata(&path) {
                    Ok(metadata) if metadata.is_dir() => pending.push(path),
                    Ok(metadata) if metadata.is_file() && application_file(&path) => {
                        match path.canonicalize() {
                            Ok(path) => {
                                candidates.insert(path);
                            }
                            Err(error) => problems.push(problem(&path, error.to_string())),
                        }
                    }
                    Ok(_) => {}
                    Err(error) => problems.push(problem(&path, error.to_string())),
                }
            }
            Ok::<(), std::io::Error>(())
        })();
        if let Err(error) = result {
            problems.push(problem(&directory, error.to_string()));
        }
    }
    let mut loader = ContentLoader::new(keys, SelectionStore::new(data.join("games")));
    if let Some(selections) = selections {
        loader.set_selection_overrides(selections);
    }
    let mut entries = Vec::new();
    for path in candidates {
        match loader.inspect_library(&path, options) {
            Ok(found) => entries.extend(found.into_iter().map(|entry| jinnxd_host::ui::Entry {
                path: entry.path,
                application_id: entry.application_id,
                name: entry.name,
                publisher: entry.publisher,
                display_version: entry.display_version,
                file_size: entry.file_size,
                own_update: entry.own_update,
                target: entry.target,
                facts: Default::default(),
            })),
            Err(error) => problems.push(problem(&path, error.to_string())),
        }
    }
    entries.sort_by(|a, b| {
        a.name
            .to_lowercase()
            .cmp(&b.name.to_lowercase())
            .then(a.path.cmp(&b.path))
    });
    problems.extend(key_problems);
    for problem in &problems {
        eprintln!("{source}: {}: {}", problem.location, problem.reason);
    }
    jinnxd_host::ui::Library::new(entries, problems)
}

fn load_explicit_keys(
    path: &Path,
    system: &Path,
    keys: &mut jinnxd_content::keys::KeySet,
) -> jinnxd_catalog::Result<jinnxd_catalog::KeyLoadReport> {
    // --keys names a file, whereas KeyDiscovery's first path names a directory.
    // Use the runtime's explicit-file policy, retaining local title keys only.
    let mut report = jinnxd_catalog::KeyLoadReport::default();
    let text = std::fs::read_to_string(path)?;
    report.diagnostics.extend(
        keys.read_main(&text, 1 << 20)?
            .into_iter()
            .map(|diagnostic| (path.to_owned(), diagnostic)),
    );
    report.files.push(path.to_owned());
    report.derivation = keys.derive_all_keys();
    let titles = system.join("title.keys");
    if titles.exists() {
        let text = std::fs::read_to_string(&titles)?;
        report.diagnostics.extend(
            keys.read_titles(&text, 1 << 20)?
                .into_iter()
                .map(|diagnostic| (titles.clone(), diagnostic)),
        );
        report.files.push(titles);
    }
    Ok(report)
}

fn application_file(path: &Path) -> bool {
    jinnxd_catalog::ContentFormat::of(path).is_some()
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
    fn defaults_are_executable_relative_and_options_are_typed() {
        let command = options(&[
            "games",
            "--frames",
            "3",
            "--capture",
            "shot.ppm",
            "--width",
            "640",
            "--height",
            "480",
            "--validation",
        ])
        .unwrap();
        assert_eq!(command.assets, Path::new("/opt/jinnxd/assets/ui"));
        assert_eq!(command.directories, vec![PathBuf::from("games")]);
        assert_eq!(command.frames, Some(3));
        assert_eq!([command.width, command.height], [640, 480]);
        assert!(command.validation);
        assert_eq!(
            options(&["--assets", "custom", "--", "--directory"])
                .unwrap()
                .directories,
            vec![PathBuf::from("--directory")]
        );
    }
    #[test]
    fn malformed_options_fail_before_opening_a_window() {
        for values in [
            &["--width", "0"][..],
            &["--height", "16385"],
            &["--frames", "1000001"],
            &["--frames", "-1"],
            &["--frames", "nan"],
            &["--width"],
            &["--assets"],
            &["--assets", "--validation"],
            &["--capture", "shot.ppm"],
            &["--width", "1", "--width", "2"],
            &["--validation", "--validation"],
            &["--launch"],
            &[""],
        ] {
            assert!(options(values).is_err(), "accepted {values:?}");
        }
    }
    #[test]
    fn catalog_explicit_key_file_overrides_default_keys() {
        let root =
            std::env::temp_dir().join(format!("jinnxd-ui-explicit-keys-{}", std::process::id()));
        std::fs::create_dir_all(root.join("system")).unwrap();
        let explicit = root.join("custom.keys");
        std::fs::write(&explicit, "invalid_key = 00").unwrap();
        std::fs::write(root.join("system/prod.keys"), "").unwrap();
        let mut keys = jinnxd_content::keys::KeySet::default();
        let report = load_explicit_keys(&explicit, &root.join("system"), &mut keys).unwrap();
        assert_eq!(report.files, vec![explicit.clone()]);
        assert_eq!(report.diagnostics.len(), 1);
        assert_eq!(report.diagnostics[0].0, explicit.clone());
        let library = load_catalog(
            &[],
            &root,
            Some(explicit),
            jinnxd_catalog::LaunchOptions::default(),
            None,
            "ui-test",
        );
        assert!(
            library
                .problems()
                .iter()
                .any(|problem| problem.reason.contains("1 key-file diagnostics"))
        );
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn catalog_reads_files_and_shows_unreadable_directories() {
        let root = std::env::temp_dir().join(format!("jinnxd-ui-library-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let mut nro = vec![0; 0x40];
        nro[0x18..0x1c].copy_from_slice(&0x40u32.to_le_bytes());
        std::fs::write(root.join("Homebrew 日本語.nro"), nro).unwrap();
        let library = load_library(&[root.clone(), root.join("missing")], &root.join("data"));
        assert_eq!(library.selected(), Some(0));
        assert_eq!(library.entries()[0].name, "Homebrew 日本語");
        assert!(library.problems()[0].location.contains("missing"));
        assert!(
            library
                .problems()
                .iter()
                .any(|problem| problem.reason.contains("No keys found"))
        );
        let empty = load_library(&[], &root.join("data"));
        assert_eq!(empty.selected(), None);
        std::fs::remove_dir_all(root).unwrap();
    }
}
