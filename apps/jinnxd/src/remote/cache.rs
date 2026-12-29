use super::{Cancellation, Cancelled, PairingFileError, ReleaseError};
use crate::config::Config;
use jinnxd_local::{CacheManifest, CacheTarget, Client, ClientError, ObjectId, Release};
use jinnxd_runtime::prepared_files::{self, NativeCacheMerge};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs, io,
    path::{Path, PathBuf},
};

mod seed;
pub(super) use seed::{local_seeded, seed_local};

#[derive(Debug, thiserror::Error)]
pub(super) enum Error {
    #[error("{0}")]
    Config(String),
    #[error(transparent)]
    Client(#[from] ClientError),
    #[error(transparent)]
    Pairing(#[from] PairingFileError),
    #[error(transparent)]
    Release(#[from] ReleaseError),
    #[error(transparent)]
    Vulkan(#[from] prepared_files::ShaderDeviceError),
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
    #[error("Cache for {program:016x}: {source}")]
    Lock { program: u64, source: io::Error },
    #[error("The shader cache is disabled in the emulator configuration.")]
    Disabled,
    #[error("Expected cpu, cpu-profile, shader, shader-translation or shader-scan.")]
    Kind,
    #[error("The server has no cache for this target.")]
    Missing,
    #[error("The cache manifest names an unrelated program.")]
    Program,
}

pub(super) fn target(config: &Config, kind: &str) -> Result<CacheTarget, Error> {
    match kind {
        "cpu" => {
            let runtime = config.runtime_options().map_err(Error::Config)?;
            Ok(CacheTarget::Cpu {
                schema: prepared_files::CPU_CACHE_FORMAT,
                platform: prepared_files::cpu_platform().to_owned(),
                features: prepared_files::cpu_features(),
                call_flags: runtime.cpu.call_flag_elision,
                memory_bytes: runtime.system.memory.size.bytes(),
                compiler_targets: prepared_files::native_cache_targets(
                    runtime.cpu.call_flag_elision,
                    runtime.debugger.enabled,
                ),
            })
        }
        "shader" => shader_targets(config).map(|[_, binaries]| binaries),
        "shader-translation" => shader_targets(config).map(|[translations, _]| translations),
        "shader-scan" => Ok(shader_scan()),
        "cpu-profile" => Ok(profile_target()),
        _ => Err(Error::Kind),
    }
}

pub(super) fn profile_target() -> CacheTarget {
    CacheTarget::CpuProfile {
        format: prepared_files::CPU_PROFILE_FORMAT,
    }
}

pub(super) fn shader_scan() -> CacheTarget {
    CacheTarget::ShaderScan {
        format: prepared_files::SHADER_SCAN_VERSION,
    }
}

pub(super) fn shader_targets(config: &Config) -> Result<[CacheTarget; 2], Error> {
    shader_targets_on(config, None, jinnxd_runtime::ShaderValidation::Disabled)
}

pub(super) fn shader_targets_on(
    config: &Config,
    required_device: Option<&str>,
    validation: jinnxd_runtime::ShaderValidation,
) -> Result<[CacheTarget; 2], Error> {
    if required_device.is_some() {
        require_shader_cache(config)?;
    }
    let settings = config.runtime_options().map_err(Error::Config)?.gpu.device;
    shader_targets_for(settings, required_device, validation)
}

pub(super) fn shader_targets_for(
    settings: jinnxd_runtime::DeviceSettings,
    required_device: Option<&str>,
    validation: jinnxd_runtime::ShaderValidation,
) -> Result<[CacheTarget; 2], Error> {
    let shader = prepared_files::shader_targets(settings, required_device, validation)?;
    let generator = prepared_files::SHADER_CODE_VERSION;
    Ok([
        CacheTarget::ShaderTranslation {
            generator,
            host_key: shader.translation_key,
            namespace: shader.translation_namespace,
        },
        CacheTarget::Shader {
            generator,
            binary_key: shader.binary_key,
        },
    ])
}

#[derive(Serialize)]
pub(super) struct ShaderDevice {
    id: String,
    name: String,
    driver: String,
    driver_version: String,
    unavailable: Option<String>,
}

pub(super) fn shader_devices(
    command: &crate::cli::LaunchCommand,
) -> Result<Vec<ShaderDevice>, Error> {
    require_shader_cache(&command.config)?;
    let devices = prepared_files::shader_devices(
        command
            .config
            .runtime_options()
            .map_err(Error::Config)?
            .gpu
            .device,
        command.shader_validation(),
    )?;
    Ok(devices
        .into_iter()
        .map(|device| ShaderDevice {
            id: device.id,
            name: device.hardware.model,
            driver: device.hardware.driver,
            driver_version: device.hardware.driver_version,
            unavailable: device.unavailable.map(|error| error.to_string()),
        })
        .collect())
}

fn require_shader_cache(config: &Config) -> Result<(), Error> {
    if !config.graphics.shader_cache {
        return Err(Error::Disabled);
    }
    Ok(())
}

pub(super) fn fetch(
    command: &crate::cli::LaunchCommand,
    id: &ObjectId,
    kind: &str,
) -> Result<(), Error> {
    let directory = super::directory(command);
    let release = super::installed_release(&directory, id)?;
    let client = super::Pairing::open(&directory)?.client()?;
    let cancel = Cancellation::default();
    if kind == "shader-translation" {
        install(&command.config, &release, shader_scan(), &client, &cancel)?;
    }
    let targets = if kind == "shader" {
        let mut targets = vec![shader_scan()];
        match shader_targets(&command.config) {
            Ok(host) => targets.extend(host),
            Err(error) => {
                log::debug!(target: "Library", "Couldn't select a Vulkan sync target: {error}")
            }
        }
        targets
    } else {
        vec![target(&command.config, kind)?]
    };
    let mut installed = None;
    for target in targets {
        if let Some(count) = install(&command.config, &release, target, &client, &cancel)? {
            *installed.get_or_insert(0) += count;
        }
    }
    let installed = installed.ok_or(Error::Missing)?;
    println!("Installed {installed} program caches.");
    Ok(())
}

pub(super) fn install(
    config: &Config,
    release: &Release,
    target: CacheTarget,
    client: &Client,
    cancel: &Cancellation,
) -> Result<Option<usize>, Error> {
    cancel.check()?;
    if config.launch.romfs.is_some() {
        return Ok(None);
    }
    let runtime = config.runtime_options().map_err(Error::Config)?;
    let cpu = matches!(
        target,
        CacheTarget::Cpu { .. } | CacheTarget::CpuProfile { .. }
    );
    if (cpu && !runtime.cpu.persistent_cache) || (!cpu && !runtime.gpu.shader_cache) {
        return Ok(None);
    }
    let data = &runtime.data_directory;
    let program = release_program_id(release);
    if !uses_release_cache(config, data, program) {
        return Ok(None);
    }
    let manifest = match client.cache_manifest(&release.id, &target) {
        Ok(manifest) => manifest,
        Err(ClientError::Status(404)) => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    if manifest.files.iter().any(|file| file.program_id != program) {
        return Err(Error::Program);
    }
    let root = cache_root_for_release(data, release);
    let selected = select(&root, &manifest, cpu).collect::<Vec<_>>();
    if selected.is_empty() {
        return Ok(Some(0));
    }
    fs::create_dir_all(&root)?;
    let staged = tempfile::Builder::new()
        .prefix(".prepare-")
        .tempdir_in(&root)?;
    let mut groups = BTreeMap::new();
    for file in selected {
        cancel.check()?;
        client.fetch_cache_file(&manifest, file, &join(staged.path(), &file.components))?;
        groups.insert(publication(&file.components), &file.object.id);
    }
    cancel.check()?;
    let _lock = prepared_files::lock_cache_for_installer(data, program)
        .map_err(|source| Error::Lock { program, source })?;
    publish_groups(&root, staged.path(), groups, &manifest, cancel).map(Some)
}

fn select<'a>(
    root: &'a Path,
    manifest: &'a CacheManifest,
    cpu: bool,
) -> impl Iterator<Item = &'a jinnxd_local::CacheFile> {
    let generation = manifest.generation.to_string();
    let scan = root.join("shader/static-programs.bin");
    manifest.files.iter().filter(move |file| {
        let group = publication(&file.components);
        let destination = join(root, group);
        if group.len() < file.components.len() {
            return scan.is_file()
                && !receipt_matches_at(
                    &destination.join("remote-skipped"),
                    &scan,
                    &manifest.generation,
                )
                && (!fs::read_to_string(destination.join("remote-generation"))
                    .is_ok_and(|received| received == generation)
                    || !destination.join("store.bin").is_file());
        }
        if cpu {
            !receipt_matches(&destination, &file.object.id)
        } else {
            !destination.exists()
        }
    })
}

fn publish_groups(
    root: &Path,
    staged: &Path,
    groups: BTreeMap<&[String], &ObjectId>,
    manifest: &CacheManifest,
    cancel: &Cancellation,
) -> Result<usize, Error> {
    let mut changed = false;
    for (group, object) in groups {
        cancel.check()?;
        let destination = join(root, group);
        let incoming = join(staged, group);
        changed |= if group
            .last()
            .is_some_and(|part| part.starts_with("prewarm_"))
        {
            publish_prewarm(root, &destination, &incoming, &manifest.generation, cancel)?
        } else if matches!(manifest.target, CacheTarget::CpuProfile { .. }) {
            let mut merged =
                prepared_files::merge_profiles(&destination, &incoming, &|| check_io(cancel))?;
            if !destination.is_file() {
                publish_file(&incoming, &destination)?;
                merged = true;
            }
            record_receipt(&destination, object, ReceiptOutcome::Applied)?;
            merged
        } else if matches!(manifest.target, CacheTarget::Cpu { .. }) {
            publish_native(&destination, &incoming, object, cancel)?
        } else if destination.exists() {
            false
        } else {
            publish_file(&incoming, &destination)?;
            true
        };
    }
    Ok(usize::from(changed))
}

fn publish_prewarm(
    root: &Path,
    destination: &Path,
    incoming: &Path,
    generation: &ObjectId,
    cancel: &Cancellation,
) -> Result<bool, Error> {
    let scan = root.join("shader/static-programs.bin");
    if !prepared_files::prewarm_matches_scan(&incoming.join("store.bin"), &scan)? {
        record_receipt_at(
            &destination.join("remote-skipped"),
            &scan,
            generation,
            ReceiptOutcome::Incompatible,
        )?;
        return Ok(false);
    }
    let changed = if destination.is_dir() {
        prepared_files::merge_prewarm_store(destination, incoming, &|| check_io(cancel))?
    } else {
        publish_file(incoming, destination)?;
        true
    };
    jinnxd_catalog::write_file_atomically(
        &destination.join("remote-generation"),
        generation.to_string().as_bytes(),
    )?;
    Ok(changed)
}

fn publish_native(
    destination: &Path,
    incoming: &Path,
    object: &ObjectId,
    cancel: &Cancellation,
) -> Result<bool, Error> {
    let (changed, outcome) = if !destination.is_file() {
        publish_file(incoming, destination)?;
        (true, ReceiptOutcome::Applied)
    } else {
        match prepared_files::merge_native_cache(destination, incoming, &|| check_io(cancel))? {
            NativeCacheMerge::Incompatible => (false, ReceiptOutcome::Incompatible),
            NativeCacheMerge::Merged => (true, ReceiptOutcome::Applied),
            NativeCacheMerge::Unchanged => (false, ReceiptOutcome::Applied),
        }
    };
    record_receipt(destination, object, outcome)?;
    Ok(changed)
}

fn publish_file(incoming: &Path, destination: &Path) -> io::Result<()> {
    fs::create_dir_all(destination.parent().expect("cache record has a parent"))?;
    fs::rename(incoming, destination)
}

fn check_io(cancel: &Cancellation) -> io::Result<()> {
    cancel.check().map_err(io::Error::other)
}

#[derive(Clone, Copy, Deserialize, Serialize, PartialEq, Eq)]
enum ReceiptOutcome {
    Applied,
    Incompatible,
}

#[derive(Deserialize, Serialize, PartialEq, Eq)]
struct Receipt {
    object: ObjectId,
    outcome: ReceiptOutcome,
    length: u64,
    modified: std::time::SystemTime,
}

impl Receipt {
    fn for_file(path: &Path, object: &ObjectId, outcome: ReceiptOutcome) -> std::io::Result<Self> {
        let metadata = fs::metadata(path)?;
        Ok(Self {
            object: object.clone(),
            outcome,
            length: metadata.len(),
            modified: metadata.modified()?,
        })
    }
}

fn receipt_path(path: &Path) -> std::path::PathBuf {
    let name = path.file_name().expect("cache record file name");
    let mut receipt = name.to_owned();
    receipt.push(".remote");
    path.with_file_name(receipt)
}

fn receipt_matches(path: &Path, object: &ObjectId) -> bool {
    receipt_matches_at(&receipt_path(path), path, object)
}

fn receipt_matches_at(receipt: &Path, path: &Path, object: &ObjectId) -> bool {
    let Ok(file) = fs::File::open(receipt) else {
        return false;
    };
    serde_json::from_reader::<_, Receipt>(file).is_ok_and(|received| {
        Receipt::for_file(path, object, received.outcome).is_ok_and(|current| current == received)
    })
}

fn record_receipt(path: &Path, object: &ObjectId, outcome: ReceiptOutcome) -> Result<(), Error> {
    record_receipt_at(&receipt_path(path), path, object, outcome)
}

fn record_receipt_at(
    receipt_path: &Path,
    path: &Path,
    object: &ObjectId,
    outcome: ReceiptOutcome,
) -> Result<(), Error> {
    let receipt = Receipt::for_file(path, object, outcome)?;
    let bytes = serde_json::to_vec(&receipt)?;
    Ok(jinnxd_catalog::write_file_atomically(receipt_path, &bytes)?)
}

fn has_mods(config: &Config, data: &Path, program: u64) -> bool {
    let roots = [
        config
            .paths
            .mods_directory
            .clone()
            .unwrap_or_else(|| data.join("mods")),
        data.join("sdcard/atmosphere"),
    ];
    config
        .launch
        .mods
        .as_ref()
        .is_some_and(|mods| !mods.is_empty())
        || !prepared_files::mods_fingerprint(&roots, &[], program).is_empty()
        || roots.iter().any(|root| {
            fs::read_dir(root.join("exefs_patches"))
                .is_ok_and(|mut entries| entries.next().is_some())
        })
}

pub(super) fn release_program_id(release: &Release) -> u64 {
    release.application_id | u64::from(release.program_index)
}

pub(super) fn cache_root_for_release(data: &Path, release: &Release) -> PathBuf {
    root_for_id(data, release_program_id(release), &release.id)
}

fn root_for_id(data: &Path, program: u64, release: &ObjectId) -> PathBuf {
    prepared_files::cache_root(data, program)
        .join(jinnxd_catalog::RELEASE_CACHE_PART)
        .join(release.to_string())
}

pub(crate) fn uses_release_cache(config: &Config, data: &Path, program: u64) -> bool {
    config.launch.romfs.is_none() && !has_mods(config, data, program)
}

pub(crate) fn release_cache_root(config: &Config, data: &Path) -> Option<(u64, PathBuf)> {
    let release = config.launch.server_release.as_ref()?;
    let program = config.launch.application_id | u64::from(config.launch.program_index);
    uses_release_cache(config, data, program)
        .then(|| (program, root_for_id(data, program, release)))
}

fn join(root: &Path, components: &[String]) -> std::path::PathBuf {
    components
        .iter()
        .fold(root.to_owned(), |path, name| path.join(name))
}

fn publication(components: &[String]) -> &[String] {
    // A prewarm store and its referenced files share a publication boundary.
    match components {
        [_, _, _, layer, _] if layer.starts_with("prewarm_") => &components[..4],
        _ => components,
    }
}
