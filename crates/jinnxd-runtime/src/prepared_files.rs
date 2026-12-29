//! What a game's precompiled files depend on beside the game: the cache
//! formats, this machine's CPU, and whether the files exist.
use jinnxd_catalog::ModSelection;
use jinnxd_cpu::{
    dispatch::persistent::NATIVE_EXTENSION,
    x86_64::compiler::{OptimizingProvider, host_features, host_platform},
};
use jinnxd_gpu::shader_session::ShaderCacheNamespace;
pub use jinnxd_vulkan::Error as ShaderDeviceError;
use jinnxd_vulkan::compute::{GENERATOR_VERSION, ShaderCacheConfig};
pub use jinnxd_vulkan::compute::{
    SHADER_CAPTURE_FORMAT, export_shader_capture, merge_prewarm_store,
};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    fmt::Write,
    fs::{self, File},
    io,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

/// The CPU translation cache's format.
pub const CPU_CACHE_FORMAT: u32 = OptimizingProvider::SCHEMA_VERSION;
pub const CPU_PROFILE_FORMAT: u32 = jinnxd_cpu::dispatch::persistent::PROFILE_FORMAT;

pub use jinnxd_cpu::dispatch::persistent::{
    NativeCacheMerge, merge_native_cache, merge_profiles, native_cache_targets,
};
/// The shader translator's version.
pub const SHADER_CODE_VERSION: u32 = GENERATOR_VERSION;
pub const SHADER_SCAN_VERSION: u32 = jinnxd_gpu::shader_prewarm::StaticProgramFile::FORMAT_VERSION;

pub fn prewarm_matches_scan(index: &Path, scan: &Path) -> io::Result<bool> {
    let scan = jinnxd_gpu::shader_prewarm::StaticProgramFile::open(scan)?;
    Ok(jinnxd_vulkan::compute::prewarm_input_identity(index)? == Some(scan.identity()))
}

/// The settings that select which translations preparing shaders makes: the GPU path, which
/// decides between the emulated GPU's translations and the host driver's, and whether a Texture
/// filtering level is forced, which the host driver's translations read.
pub fn shader_settings(gpu_path: crate::GpuPath, max_anisotropy: f32) -> String {
    let filtering = if jinnxd_gpu::forced_anisotropy(max_anisotropy).is_some() {
        "forced"
    } else {
        "game"
    };
    let path = match gpu_path {
        crate::GpuPath::Automatic => "Automatic",
        crate::GpuPath::Host => "Host",
        crate::GpuPath::Emulated => "Emulated",
    };
    format!("{path} {filtering}")
}

/// The host CPU features translated code is compiled for, in hex.
pub fn cpu_features() -> String {
    format!("{:x}", host_features())
}
/// The host calling convention translated code is compiled for.
pub fn cpu_platform() -> &'static str {
    host_platform()
}

#[derive(Debug)]
pub struct ShaderTargets {
    pub binary_key: String,
    pub translation_namespace: String,
    pub translation_key: String,
}

/// The compilation identities reported by a windowless Vulkan device.
pub fn shader_targets(
    settings: crate::DeviceSettings,
    required_device: Option<&str>,
    validation: crate::ShaderValidation,
) -> jinnxd_vulkan::Result<ShaderTargets> {
    let (device, _queue) = open_shader_device(settings, required_device, validation)?;
    shader_targets_for(&device)
}

pub(crate) fn shader_targets_for(
    device: &jinnxd_vulkan::Device,
) -> jinnxd_vulkan::Result<ShaderTargets> {
    let (translation_namespace, translation_key) =
        jinnxd_vulkan::compute::shader_translation_key(device)?;
    Ok(ShaderTargets {
        binary_key: jinnxd_vulkan::compute::shader_binary_key(device),
        translation_namespace,
        translation_key,
    })
}

/// Reports devices and drivers visible to headless shader preparation.
pub fn shader_devices(
    settings: crate::DeviceSettings,
    validation: crate::ShaderValidation,
) -> jinnxd_vulkan::Result<Vec<jinnxd_vulkan::HeadlessDevice>> {
    jinnxd_vulkan::Device::headless_devices(&shader_instance(validation)?, settings)
}

pub(crate) fn open_shader_device(
    settings: crate::DeviceSettings,
    required_device: Option<&str>,
    validation: crate::ShaderValidation,
) -> jinnxd_vulkan::Result<(std::sync::Arc<jinnxd_vulkan::Device>, jinnxd_vulkan::Queue)> {
    let instance = shader_instance(validation)?;
    match required_device {
        Some(id) => jinnxd_vulkan::Device::headless_with_target(&instance, settings, id),
        None => jinnxd_vulkan::Device::headless_with(&instance, settings),
    }
}

fn shader_instance(
    validation: crate::ShaderValidation,
) -> jinnxd_vulkan::Result<std::sync::Arc<jinnxd_vulkan::Instance>> {
    jinnxd_vulkan::Instance::new(&[], validation == crate::ShaderValidation::Enabled)
}

fn open_cache_lock(data: &Path, program_id: u64) -> io::Result<File> {
    let directory = data.join("cache-locks");
    fs::create_dir_all(&directory)?;
    File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(directory.join(format!("{program_id:016x}.lock")))
}

pub(crate) fn lock_cache_for_session(
    options: &crate::RuntimeOptions,
    program_id: u64,
) -> crate::Result<Option<File>> {
    if program_id == 0 || !options.cpu.persistent_cache && !options.gpu.shader_cache {
        return Ok(None);
    }
    let file = open_cache_lock(&options.data_directory, program_id)
        .map_err(|error| crate::Error::new("cache ownership", error))?;
    file.lock_shared()
        .map_err(|error| crate::Error::new("cache ownership", error))?;
    Ok(Some(file))
}

/// Reserves an idle program's cache for installation. The file holds the lock.
pub fn lock_cache_for_installer(data: &Path, program_id: u64) -> io::Result<File> {
    let file = open_cache_lock(data, program_id)?;
    file.try_lock()?;
    Ok(file)
}

/// The program's default cache root.
pub fn cache_root(data_directory: &Path, program_id: u64) -> PathBuf {
    data_directory
        .join("games")
        .join(format!("{program_id:016x}"))
        .join("cache")
}

/// Whether this cache root holds a CPU translation file.
pub fn cpu_cache_exists(root: &Path) -> bool {
    fs::read_dir(root.join("cpu/0")).is_ok_and(|entries| {
        entries.flatten().any(|entry| {
            entry
                .file_name()
                .to_string_lossy()
                .ends_with(NATIVE_EXTENSION)
                && entry.path().is_file()
        })
    })
}
/// Whether this cache root holds a static shader prewarm store of the current format.
pub fn prewarm_store_exists(root: &Path, program_id: u64) -> bool {
    let namespace = ShaderCacheNamespace::program(program_id);
    ShaderCacheConfig::new(root.join("shader"), namespace.as_str()).has_prewarm_store()
}

/// The identity of a game's mods, over the files under `contents/<title id>/`
/// in each mod root (`roots`, in the order given) with their sizes and
/// modification times, and the mods that are off in `mods`. Cheats never
/// count. Lower-case SHA-256 hex, or empty when the game has no counted files.
pub fn mods_fingerprint(roots: &[PathBuf], mods: &[ModSelection], program_id: u64) -> String {
    let title = format!("{program_id:016x}");
    let mut lines = Vec::new();
    let mut files = Vec::new();
    for (index, root) in roots.iter().enumerate() {
        let Some(directory) = title_directory(&root.join("contents"), &title) else {
            continue;
        };
        let mut pending = vec![directory.clone()];
        while let Some(folder) = pending.pop() {
            let Ok(entries) = std::fs::read_dir(&folder) else {
                continue;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                let Ok(metadata) = std::fs::metadata(&path) else {
                    continue;
                };
                if metadata.is_dir() {
                    pending.push(path);
                    continue;
                }
                let relative = path
                    .strip_prefix(&directory)
                    .unwrap_or(&path)
                    .to_string_lossy()
                    .replace('\\', "/");
                if relative
                    .split('/')
                    .any(|segment| segment.eq_ignore_ascii_case("cheats"))
                {
                    continue;
                }
                lines.push(format!(
                    "{index}:{relative}|{}|{}",
                    metadata.len(),
                    metadata.modified().map_or(0, ticks)
                ));
                files.push(std::path::absolute(&path).unwrap_or(path));
            }
        }
    }
    if lines.is_empty() {
        return String::new();
    }
    lines.sort_unstable();
    let mut text = String::new();
    for line in &lines {
        text.push_str(line);
        text.push('\n');
    }
    // The mods that are off, when they hold counted files.
    let off: BTreeSet<String> = mods
        .iter()
        .filter(|selection| !selection.enabled && !selection.path.is_empty())
        .filter_map(|selection| std::path::absolute(&selection.path).ok())
        .filter(|full| files.iter().any(|file| file.starts_with(full)))
        .map(|full| relative_to_roots(roots, &full))
        .collect();
    for line in off {
        text.push_str("off|");
        text.push_str(&line);
        text.push('\n');
    }
    let mut hex = String::with_capacity(64);
    for byte in Sha256::digest(text.as_bytes()) {
        write!(hex, "{byte:02x}").expect("String formatting");
    }
    hex
}

/// A modification time in ticks: 100 ns units since 0001-01-01.
fn ticks(time: SystemTime) -> i128 {
    const UNIX_EPOCH_TICKS: i128 = 621_355_968_000_000_000;
    let since = match time.duration_since(UNIX_EPOCH) {
        Ok(after) => after.as_nanos() as i128,
        Err(before) => -(before.duration().as_nanos() as i128),
    };
    UNIX_EPOCH_TICKS + since.div_euclid(100)
}

/// A mod's path relative to the root that holds it, so a moved data folder
/// keeps the fingerprint.
fn relative_to_roots(roots: &[PathBuf], full: &Path) -> String {
    roots
        .iter()
        .enumerate()
        .find_map(|(index, root)| {
            let root = std::path::absolute(root).ok()?;
            let rest = full.strip_prefix(&root).ok()?;
            (!rest.as_os_str().is_empty()).then(|| format!("{index}:{}", rest.to_string_lossy()))
        })
        .unwrap_or_else(|| full.to_string_lossy().into_owned())
        .replace('\\', "/")
}

/// The game's folder under `contents`: the lower-case name, else the first
/// name that matches it ignoring case, as the mod loader matches it.
fn title_directory(contents: &Path, title: &str) -> Option<PathBuf> {
    let exact = contents.join(title);
    if exact.is_dir() {
        return Some(exact);
    }
    let mut matches: Vec<PathBuf> = std::fs::read_dir(contents)
        .ok()?
        .flatten()
        .filter(|entry| {
            entry
                .file_name()
                .to_string_lossy()
                .eq_ignore_ascii_case(title)
        })
        .map(|entry| entry.path())
        .filter(|path| path.is_dir())
        .collect();
    matches.sort();
    matches.into_iter().next()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!("prepared-{name}-{}", std::process::id()));
        drop(std::fs::remove_dir_all(&root));
        root
    }
    fn write(path: &Path) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, b"x").unwrap();
    }

    #[test]
    fn mods_fingerprint_counts_files_and_off_mods_but_never_cheats() {
        let root = scratch("mods");
        let roots = [root.join("mods"), root.join("sdcard/atmosphere")];
        let title = 0x0100_0000_0000_1000;
        let game = roots[0].join("contents/0100000000001000");
        assert_eq!(mods_fingerprint(&roots, &[], title), "");
        write(&game.join("cheats/codes.txt"));
        assert_eq!(mods_fingerprint(&roots, &[], title), "", "cheats only");

        write(&game.join("Speed/romfs/data.bin"));
        let installed = mods_fingerprint(&roots, &[], title);
        assert_eq!(installed.len(), 64);
        write(&game.join("Speed/cheats/more.txt"));
        assert_eq!(mods_fingerprint(&roots, &[], title), installed);

        let off = |path: &Path| ModSelection {
            name: None,
            path: path.to_string_lossy().into_owned(),
            enabled: false,
        };
        let speed_off = mods_fingerprint(&roots, &[off(&game.join("Speed"))], title);
        assert_ne!(speed_off, installed);
        assert_eq!(
            mods_fingerprint(&roots, &[off(&game.join("cheats"))], title),
            installed,
            "a mod without counted files"
        );

        write(&roots[1].join("contents/0100000000001000/Other/exefs/main"));
        assert_ne!(mods_fingerprint(&roots, &[], title), installed);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn only_a_translation_cache_file_counts_as_a_cpu_cache() {
        let root = scratch("cpu");
        let title = 0x0100_0000_0000_1000;
        let folder = root.join("games/0100000000001000/cache/cpu/0");
        std::fs::create_dir_all(&folder).unwrap();
        let cache = cache_root(&root, title);
        assert!(!cpu_cache_exists(&cache));
        write(&folder.join("profile.info"));
        assert!(!cpu_cache_exists(&cache));
        write(&folder.join(format!("0-default{NATIVE_EXTENSION}")));
        assert!(cpu_cache_exists(&cache));
        std::fs::remove_dir_all(&root).unwrap();
    }
}
