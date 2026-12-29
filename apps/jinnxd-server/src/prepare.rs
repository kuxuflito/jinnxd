use crate::{
    artifacts,
    catalog::{self, Catalog},
};
use jinnxd_local::{CacheTarget, ObjectError, ObjectId, Package, Release, StagedObject};
use std::{
    fs::{self, File},
    io::{self, Read, Seek},
    path::{Path, PathBuf},
    process::{Child, Command, ExitStatus, Output, Stdio},
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

const WAIT_INTERVAL: Duration = Duration::from_millis(25);
const PROBE_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Clone, Copy)]
pub(crate) enum Parts {
    Cpu,
    Shaders,
    Both,
}

#[derive(Clone, Copy)]
enum Pass {
    Cpu,
    Shaders,
}

pub(crate) struct Emulator {
    pub(crate) path: PathBuf,
    pub(crate) config: Option<PathBuf>,
}

impl Emulator {
    fn configure(&self, command: &mut Command) {
        if let Some(config) = &self.config {
            command.arg("--config").arg(config);
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum Error {
    #[error(transparent)]
    Catalog(#[from] catalog::Error),
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error(transparent)]
    Object(#[from] ObjectError),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Artifacts(#[from] artifacts::Error),
    #[error("release {0} is not in the library")]
    UnknownRelease(ObjectId),
    #[error("{kind} preparation exited with {status}")]
    Failed {
        kind: &'static str,
        status: ExitStatus,
    },
    #[error("Cache target probe exited with {status}: {message}")]
    Probe { status: ExitStatus, message: String },
}

#[derive(serde::Serialize)]
struct DlcArgument<'a> {
    container: &'a Path,
    path: &'a str,
    title_id: u64,
}

pub(crate) fn run(
    root: &Path,
    id: &ObjectId,
    emulator: &Emulator,
    parts: Parts,
) -> Result<(), Error> {
    let catalog = Catalog::new(root.to_owned());
    let release = catalog
        .release(id)?
        .ok_or_else(|| Error::UnknownRelease(id.clone()))?;
    run_release(root, &release, emulator, parts, &AtomicBool::new(false))
}

pub(crate) fn run_release(
    root: &Path,
    release: &Release,
    emulator: &Emulator,
    parts: Parts,
    cancelled: &AtomicBool,
) -> Result<(), Error> {
    let catalog = Catalog::new(root.to_owned());
    let id = &release.id;
    let directory = root.join("preparation").join(id.to_string());
    fs::create_dir_all(&directory)?;
    let directory = directory.canonicalize()?;
    let lock = File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(directory.join("prepare.lock"))?;
    loop {
        check_cancelled(cancelled)?;
        match lock.try_lock() {
            Ok(()) => break,
            Err(fs::TryLockError::WouldBlock) => std::thread::sleep(WAIT_INTERVAL),
            Err(fs::TryLockError::Error(error)) => return Err(error.into()),
        }
    }
    let objects = directory.join("objects");
    let content = &release.content;
    let mut installed = Vec::new();
    for package in content.packages() {
        check_cancelled(cancelled)?;
        installed.push((package, install(&catalog, package, &objects)?));
    }
    let path = |package: &Package| {
        installed
            .iter()
            .find_map(|(installed, path)| (*installed == package).then_some(path.as_path()))
            .expect("all release packages are installed before configuration")
    };
    let mut command = Command::new(&emulator.path);
    command
        .arg("launch")
        .arg(path(&content.base))
        .args(["--set", "audio.backend", "dummy"])
        .args(["--set", "paths.mods_directory", "null"])
        .args(["--set", "launch.mods", "null"])
        .args(["--set", "launch.romfs", "null"])
        .args(["--set", "graphics.shader_dump_directory", "null"])
        .args([
            "--set",
            "launch.application_id",
            &release.application_id.to_string(),
        ])
        .args([
            "--set",
            "launch.program_index",
            &release.program_index.to_string(),
        ]);
    emulator.configure(&mut command);
    if let Some(update) = content.update.package(&content.base) {
        command.args(["--set", "launch.use_saved_update", "true"]);
        command.arg("--update").arg(path(update));
        if let Some(version) = content.update.version() {
            command.args(["--update-version", &version.to_string()]);
        }
    } else {
        command.args(["--set", "launch.update", "null"]);
        command.args(["--set", "launch.use_saved_update", "false"]);
    }
    let mut dlc = Vec::new();
    for add_ons in &content.add_ons {
        let container = path(&add_ons.package);
        dlc.extend(add_ons.contents.iter().map(|entry| DlcArgument {
            container,
            path: &entry.path,
            title_id: entry.title_id,
        }));
    }
    command.args(["--set", "launch.dlc", &serde_json::to_string(&dlc)?]);
    let system = root.join("system");
    let keys = system.join("prod.keys");
    if keys.is_file() {
        command.arg("--keys").arg(keys.canonicalize()?);
    }
    let passes = [Pass::Cpu, Pass::Shaders];
    let selected = match parts {
        Parts::Cpu => &passes[..1],
        Parts::Shaders => &passes[1..],
        Parts::Both => &passes,
    };
    let mut result = Ok(());
    for &pass in selected {
        let prepared = prepare_part(root, &directory, id, &command, emulator, pass, cancelled);
        result = result.and(prepared);
    }
    result
}

fn prepare_part(
    root: &Path,
    directory: &Path,
    release: &ObjectId,
    launch: &Command,
    emulator: &Emulator,
    pass: Pass,
    cancelled: &AtomicBool,
) -> Result<(), Error> {
    check_cancelled(cancelled)?;
    let shader = matches!(pass, Pass::Shaders);
    let targets: Vec<CacheTarget> = match pass {
        Pass::Cpu => vec![probe_target(emulator, "cpu", Some(cancelled))?],
        Pass::Shaders => probe_target(emulator, "shader", Some(cancelled))?,
    };
    let target = targets.first().ok_or(artifacts::Error::Empty)?;
    let target_directory = directory.join(target.id()?.to_string());
    fs::create_dir_all(&target_directory)?;
    let attempt = tempfile::Builder::new()
        .prefix("attempt-")
        .tempdir_in(&target_directory)?;
    let data = attempt.path().join("data");
    let artifacts = artifacts::Artifacts::new(root);
    stage_title_keys(&root.join("system/title.keys"), &data.join("system"))?;
    if shader {
        artifacts.seed_shader_captures(release, &data)?;
    } else {
        artifacts.seed_profiles(release, &data)?;
    }
    let mut command = Command::new(launch.get_program());
    command
        .args(launch.get_args())
        .arg("--data-directory")
        .arg(&data);
    match pass {
        Pass::Cpu => command.arg("--precompile"),
        Pass::Shaders => command.arg("--prewarm-shaders"),
    };
    check_cancelled(cancelled)?;
    let mut child = command.spawn()?;
    let status = wait_for_child(&mut child, cancelled, None)?;
    if !status.success() {
        return Err(Error::Failed {
            kind: if shader { "shader" } else { "CPU" },
            status,
        });
    }
    let mut published = false;
    for target in targets {
        check_cancelled(cancelled)?;
        match artifacts.publish(&data, release, target) {
            Ok(()) => published = true,
            Err(artifacts::Error::Empty) if shader => {}
            Err(error) => return Err(error.into()),
        }
    }
    if published {
        Ok(())
    } else {
        Err(artifacts::Error::Empty.into())
    }
}

fn wait_for_child(
    child: &mut Child,
    cancelled: &AtomicBool,
    deadline: Option<Instant>,
) -> io::Result<ExitStatus> {
    loop {
        if let Some(status) = child.try_wait()? {
            return Ok(status);
        }
        let interrupted = check_cancelled(cancelled).err().or_else(|| {
            deadline
                .is_some_and(|deadline| Instant::now() >= deadline)
                .then(|| io::Error::new(io::ErrorKind::TimedOut, "emulator probe timed out"))
        });
        if let Some(error) = interrupted {
            let killed = child.kill();
            child.wait()?;
            killed?;
            return Err(error);
        }
        std::thread::sleep(WAIT_INTERVAL);
    }
}

fn check_cancelled(cancelled: &AtomicBool) -> io::Result<()> {
    if cancelled.load(Ordering::Acquire) {
        Err(cancelled_error())
    } else {
        Ok(())
    }
}

fn cancelled_error() -> io::Error {
    io::Error::new(io::ErrorKind::Interrupted, "preparation cancelled")
}

pub(crate) fn probe<T: serde::de::DeserializeOwned>(
    emulator: &Emulator,
    kind: &'static str,
) -> Result<T, Error> {
    probe_target(emulator, kind, None)
}

fn probe_target<T: serde::de::DeserializeOwned>(
    emulator: &Emulator,
    kind: &'static str,
    cancelled: Option<&AtomicBool>,
) -> Result<T, Error> {
    let mut command = Command::new(&emulator.path);
    command.args(["remote", "cache-target", kind]);
    emulator.configure(&mut command);
    let output = match cancelled {
        Some(cancelled) => probe_output(&mut command, cancelled)?,
        None => command.output()?,
    };
    if !output.status.success() {
        return Err(Error::Probe {
            status: output.status,
            message: String::from_utf8_lossy(&output.stderr).trim().to_owned(),
        });
    }
    Ok(serde_json::from_slice(&output.stdout)?)
}

fn probe_output(command: &mut Command, cancelled: &AtomicBool) -> io::Result<Output> {
    check_cancelled(cancelled)?;
    // A probe can emit more than a pipe holds before its child exits.
    let mut stdout = tempfile::tempfile()?;
    let mut stderr = tempfile::tempfile()?;
    let mut child = command
        .stdin(Stdio::null())
        .stdout(stdout.try_clone()?)
        .stderr(stderr.try_clone()?)
        .spawn()?;
    let status = wait_for_child(&mut child, cancelled, Some(Instant::now() + PROBE_TIMEOUT))?;
    stdout.rewind()?;
    stderr.rewind()?;
    let mut output = Output {
        status,
        stdout: Vec::new(),
        stderr: Vec::new(),
    };
    stdout.read_to_end(&mut output.stdout)?;
    stderr.read_to_end(&mut output.stderr)?;
    Ok(output)
}

fn stage_title_keys(source: &Path, directory: &Path) -> io::Result<()> {
    let destination = directory.join("title.keys");
    let mut source = match File::open(source) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            return match fs::remove_file(destination) {
                Ok(()) => Ok(()),
                Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
                Err(error) => Err(error),
            };
        }
        Err(error) => return Err(error),
    };
    fs::create_dir_all(directory)?;
    let mut staged = tempfile::NamedTempFile::new_in(directory)?;
    io::copy(&mut source, &mut staged)?;
    staged.as_file().sync_all()?;
    staged.persist(destination).map_err(|error| error.error)?;
    Ok(())
}

fn install(catalog: &Catalog, package: &Package, directory: &Path) -> Result<PathBuf, Error> {
    fs::create_dir_all(directory)?;
    let destination = directory.join(package.filename());
    if destination.is_file() {
        package.object.verify_file(&destination)?;
        return Ok(destination);
    }
    let source = catalog.object_path(&package.object.id);
    package.object.verify_file(&source)?;
    if fs::hard_link(&source, &destination).is_ok() {
        return Ok(destination);
    }
    let source = File::open(source)?;
    let staged = StagedObject::copy(directory, "", source, package.object.length)?;
    staged.verify(&package.object)?;
    staged.publish(&destination)?;
    Ok(destination)
}
