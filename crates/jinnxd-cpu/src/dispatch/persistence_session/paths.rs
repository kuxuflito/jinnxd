//! Cache owner identity and the primary/backup directory selection.
use crate::dispatch::persistent::{COMPACTION_SUFFIX, NATIVE_EXTENSION, merge_profiles};
use std::{
    fs, io,
    path::{Path, PathBuf},
    sync::Arc,
};

const DEFAULT_TITLE: &str = "0000000000000000";
const MAX_CACHE_FILENAME_LENGTH: usize = 255;

#[derive(Clone, Debug)]
pub struct PtcCacheInfo {
    pub(in crate::dispatch) process_id: u64,
    pub(in crate::dispatch) title_id_text: String,
    pub(in crate::dispatch) application_id_text: String,
    pub(in crate::dispatch) program_index: u8,
    pub(in crate::dispatch) display_version: String,
    pub(in crate::dispatch) process_kind: String,
    pub(in crate::dispatch) cache_selector: String,
}
impl PtcCacheInfo {
    pub fn new(
        process_id: u64,
        title_id_text: String,
        application_id_text: String,
        program_index: u8,
        display_version: String,
        process_kind: String,
        cache_selector: String,
    ) -> Self {
        Self {
            process_id,
            title_id_text: if title_id_text.is_empty() {
                DEFAULT_TITLE.into()
            } else {
                title_id_text
            },
            application_id_text: if application_id_text.is_empty() {
                DEFAULT_TITLE.into()
            } else {
                application_id_text
            },
            program_index,
            display_version: if display_version.is_empty() {
                "0".into()
            } else {
                display_version
            },
            process_kind,
            cache_selector: if cache_selector.is_empty() {
                "default".into()
            } else {
                cache_selector
            },
        }
    }
    pub(in crate::dispatch) fn cache_key(&self) -> String {
        format!("{}-{}", self.display_version, self.cache_selector)
    }
    pub(in crate::dispatch) fn log_profile(&self, action: &str, path: &Path, count: usize) {
        let size = fs::metadata(path).map_or(0, |metadata| metadata.len());
        log::info!(target: "Ptc", "{action} (pid: {}, title: {}, version: '{}', kind: {}, selector: '{}', key: '{}', path: '{}', size: {size} bytes, profiled functions: {count}).", self.process_id, self.title_id_text, self.display_version, self.process_kind, self.cache_selector, self.cache_key(), path.display());
    }
}

#[derive(Clone, Debug)]
pub struct PersistentPaths {
    pub native: PathBuf,
    pub profile: PathBuf,
    pub(in crate::dispatch) profile_backup: PathBuf,

    pub(in crate::dispatch) cache_info: Arc<PtcCacheInfo>,
}
impl PersistentPaths {
    pub(in crate::dispatch) fn call_flags_record(&self) -> PathBuf {
        self.native.with_extension("cbf2")
    }

    /// The files of `cache_info`'s cache in a title's CPU cache directory `root`.
    fn in_directory(root: &Path, cache_info: PtcCacheInfo) -> Self {
        let key = cache_info.cache_key();
        Self {
            native: root.join("0").join(format!("{key}{NATIVE_EXTENSION}")),
            profile: root.join("0").join(format!("{key}.info")),
            profile_backup: root.join("1").join(format!("{key}.info")),
            cache_info: Arc::new(cache_info),
        }
    }

    /// The title's caches with the same selector under other version names, the last written
    /// first.
    pub(in crate::dispatch) fn of_other_versions(&self) -> io::Result<Vec<Self>> {
        let directory = self.native.parent().expect("a cache file has a directory");
        let root = directory
            .parent()
            .expect("a cache file lies in a CPU cache directory");
        let ending = format!("-{}{NATIVE_EXTENSION}", self.cache_info.cache_selector);
        let mut caches = Vec::new();
        for entry in fs::read_dir(directory)? {
            let entry = entry?;
            let name = entry.file_name();
            let Some(version) = name.to_str().and_then(|name| name.strip_suffix(&ending)) else {
                continue;
            };
            if version == self.cache_info.display_version {
                continue;
            }
            let info = PtcCacheInfo {
                display_version: version.into(),
                ..PtcCacheInfo::clone(&self.cache_info)
            };
            caches.push((
                entry.metadata()?.modified()?,
                Self::in_directory(root, info),
            ));
        }
        caches.sort_by_key(|&(modified, _)| std::cmp::Reverse(modified));
        Ok(caches.into_iter().map(|(_, cache)| cache).collect())
    }

    /// Gives `other`'s files the names of this cache and returns whether the translation cache
    /// was still there. It goes last: a takeover that a stopped process left unfinished is
    /// repeated at the next start. The other files are optional, so one that cannot move stays
    /// under its old name. Entries of a profile this cache already has stay. Another process that
    /// still runs `other` continues with a new cache under the old name.
    pub(in crate::dispatch) fn take_over(&self, other: &Self) -> io::Result<bool> {
        for (from, to) in [
            (&other.profile, &self.profile),
            (&other.profile_backup, &self.profile_backup),
            (&other.call_flags_record(), &self.call_flags_record()),
        ] {
            let moved = if !from.exists() {
                Ok(())
            } else if !to.exists() {
                fs::rename(from, to)
            } else if to == &self.profile {
                merge_profiles(to, from, &|| Ok(())).and_then(|_| fs::remove_file(from))
            } else {
                Ok(())
            };
            if let Err(error) = moved {
                log::warn!(target: "Ptc", "'{}' could not be taken over with its translation cache: {error}", from.display());
            }
        }
        match fs::rename(&other.native, &self.native) {
            Ok(()) => Ok(true),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
            Err(error) => Err(error),
        }
    }

    pub fn initialize(
        games_directory: &Path,
        cache_info: PtcCacheInfo,
        enabled: bool,
    ) -> io::Result<Option<Self>> {
        let root = games_directory
            .join(&cache_info.title_id_text)
            .join("cache");
        Self::in_cache(&root, cache_info, enabled)
    }

    pub fn in_cache(
        directory: &Path,
        cache_info: PtcCacheInfo,
        enabled: bool,
    ) -> io::Result<Option<Self>> {
        log::info!(target: "Ptc", "Initializing Profiled Persistent Translation Cache v{}\n\t\t (pid: {}, title: {}, application: {}, programIndex: {}, version: '{}', kind: {}, selector: '{}', key: '{}', enabled: {enabled}).", crate::x86_64::compiler::OptimizingProvider::SCHEMA_VERSION, cache_info.process_id, cache_info.title_id_text, cache_info.application_id_text, cache_info.program_index, cache_info.display_version, cache_info.process_kind, cache_info.cache_selector, cache_info.cache_key());
        if !enabled || cache_info.title_id_text == DEFAULT_TITLE {
            return Ok(None);
        }
        // The key joins version and selector unchecked. A key that is not one valid host file name
        // disables this optional cache, not the launch.
        let key = cache_info.cache_key();
        if !valid_cache_paths(&cache_info) {
            log::warn!(target: "Ptc", "Translation cache disabled for this session: '{key}' is not a valid cache file name.");
            return Ok(None);
        }
        let root = directory.join("cpu");
        fs::create_dir_all(root.join("0"))?;
        fs::create_dir_all(root.join("1"))?;
        Ok(Some(Self::in_directory(&root, cache_info)))
    }
}

fn valid_cache_paths(info: &PtcCacheInfo) -> bool {
    let key = info.cache_key();
    let name_length = if cfg!(target_os = "windows") {
        key.encode_utf16().count()
    } else {
        key.len()
    };
    info.title_id_text.len() == 16
        && info
            .title_id_text
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit())
        && !key.chars().any(|character| {
            character.is_control()
                || "/\\".contains(character)
                || (cfg!(target_os = "windows") && ":<>\"|?*".contains(character))
        })
        && (!cfg!(target_os = "windows") || valid_windows_device_prefix(&key))
        && name_length + NATIVE_EXTENSION.len() + COMPACTION_SUFFIX.len()
            <= MAX_CACHE_FILENAME_LENGTH
}

fn valid_windows_device_prefix(key: &str) -> bool {
    let prefix = key.split('.').next().unwrap().to_ascii_uppercase();
    !matches!(prefix.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        && !prefix
            .strip_prefix("COM")
            .or_else(|| prefix.strip_prefix("LPT"))
            .is_some_and(|digit| {
                matches!(
                    digit,
                    "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" | "¹" | "²" | "³"
                )
            })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_valid_version_names_keep_their_cache_paths() {
        let root =
            std::env::temp_dir().join(format!("jinnxd-cache-host-name-{}", std::process::id()));
        let version = if cfg!(target_os = "windows") {
            "1.0..2"
        } else {
            "1.0..2:<>\"|?*"
        };
        let paths = PersistentPaths::initialize(
            &root,
            PtcCacheInfo::new(
                1,
                "0000000000000001".into(),
                "0000000000000001".into(),
                0,
                version.into(),
                "Application".into(),
                "default".into(),
            ),
            true,
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            paths.native,
            root.join("0000000000000001/cache/cpu/0")
                .join(format!("{version}-default.ptc2"))
        );
        assert!(paths.native.parent().unwrap().is_dir());
        fs::remove_dir_all(root).unwrap();
    }
}
