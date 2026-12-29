//! Mod discovery: the search directories, application directories and mod
//! directories, and cheat files.

use crate::{
    Cheat, LOG_TARGET, Mod, ModCache, ModEntry, ModError, ModLoader, ModMetadataSource, PatchCache,
    ProgramReplacements, directories, eq_ignore_case, files, full_name, full_path, name_of,
    split_extension,
};
use std::path::{Path, PathBuf};

const ROMFS_DIR: &str = "romfs";
const ROMFS_PATCH_DIR: &str = "romfs_patches";
const EXEFS_DIR: &str = "exefs";
/// The mod content folder of cheat files; in the application directory it
/// holds the application's own cheats.
pub const CHEAT_DIR: &str = "cheats";
const SHADER_DIR: &str = "shaders";
/// A RomFS image in the application directory, layered after loose mod files.
pub const ROMFS_CONTAINER: &str = "romfs.bin";
/// An ExeFS partition in the application directory that replaces the game's.
pub const EXEFS_CONTAINER: &str = "exefs.nsp";
const CHEAT_EXTENSION: &str = ".txt";
const DEFAULT_CHEAT_NAME: &str = "<default>";
const CONTENTS_DIR: &str = "contents";
const NSO_PATCH_DIR: &str = "exefs_patches";
const NRO_PATCH_DIR: &str = "nro_patches";
const KIP_PATCH_DIR: &str = "kip_patches";

/// The folders whose presence makes a directory a mod: one per kind of mod
/// content, matched without case.
pub const CONTENT_FOLDERS: [&str; 5] =
    [ROMFS_DIR, ROMFS_PATCH_DIR, EXEFS_DIR, CHEAT_DIR, SHADER_DIR];

/// Atmosphere names a cheat file after the first 8 bytes of the build id.
pub(crate) const CHEAT_ID_SIZE: usize = 16;

impl ModLoader {
    /// Forgets earlier mods, then searches each directory for the given
    /// applications (the program and its add-on content) and for patches. A
    /// search directory that does not exist stops the search.
    pub fn collect_mods(
        &mut self,
        applications: impl IntoIterator<Item = u64>,
        search_dirs: &[PathBuf],
    ) -> Result<(), ModError> {
        self.app_mods.clear();
        self.patches = PatchCache::default();
        for application_id in applications {
            match self
                .app_mods
                .iter_mut()
                .find(|(id, _)| *id == application_id)
            {
                Some((_, mods)) => *mods = ModCache::default(),
                None => self.app_mods.push((application_id, ModCache::default())),
            }
        }
        for path in search_dirs {
            let search_dir = full_path(path)?;
            if !search_dir.is_dir() {
                log::warn!(
                    target: LOG_TARGET,
                    "CollectMods: Mod Search Dir '{}' doesn't exist",
                    full_name(&search_dir)
                );
                return Ok(());
            }
            if !self.try_query(&search_dir)? {
                for subdir in directories(&search_dir)? {
                    self.try_query(&subdir)?;
                }
            }
        }
        self.patches.initialized = true;
        for (_, mods) in &mut self.app_mods {
            mods.shader_dirs.sort_by(|a, b| a.name.cmp(&b.name));
            mods.program_replacements = ProgramReplacements::read(&mods.shader_dirs);
        }
        Ok(())
    }

    fn try_query(&mut self, search_dir: &Path) -> Result<bool, ModError> {
        let name = name_of(search_dir);
        if eq_ignore_case(CONTENTS_DIR, &name) {
            let metadata = &self.settings.mod_metadata;
            for (application_id, mods) in &mut self.app_mods {
                query_contents_dir(mods, search_dir, *application_id, &[], metadata)?;
            }
            Ok(true)
        } else if [NSO_PATCH_DIR, NRO_PATCH_DIR, KIP_PATCH_DIR]
            .iter()
            .any(|dir| eq_ignore_case(dir, &name))
        {
            query_patch_dirs(&mut self.patches, search_dir)?;
            Ok(true)
        } else {
            Ok(false)
        }
    }
}

/// The first subdirectory whose name equals `application_id` without case.
pub(crate) fn find_application_dir(
    contents_dir: &Path,
    application_id: &str,
) -> Result<Option<PathBuf>, std::io::Error> {
    if !contents_dir.is_dir() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!(
                "Could not find a part of the path '{}'.",
                full_name(contents_dir)
            ),
        ));
    }
    Ok(directories(contents_dir)?
        .into_iter()
        .find(|dir| name_of(dir).eq_ignore_ascii_case(application_id)))
}

fn query_patch_dirs(cache: &mut PatchCache, patch_dir: &Path) -> Result<(), ModError> {
    if cache.initialized || !patch_dir.is_dir() {
        return Ok(());
    }
    let name = name_of(patch_dir);
    let (patches, kind) = if eq_ignore_case(NSO_PATCH_DIR, &name) {
        (&mut cache.nso, "NSO")
    } else if eq_ignore_case(NRO_PATCH_DIR, &name) {
        (&mut cache.nro, "NRO")
    } else if eq_ignore_case(KIP_PATCH_DIR, &name) {
        (&mut cache.kip, "KIP")
    } else {
        return Ok(());
    };
    for mod_dir in directories(patch_dir)? {
        let name = name_of(&mod_dir);
        log::info!(target: LOG_TARGET, "QueryPatchDirs: Found {kind} patch '{name}'");
        patches.push(Mod {
            name,
            path: mod_dir,
            enabled: true,
        });
    }
    Ok(())
}

/// Searches a `contents` directory for an application's mods;
/// `installed_dlcs` is empty for every caller.
fn query_contents_dir(
    mods: &mut ModCache,
    contents_dir: &Path,
    application_id: u64,
    installed_dlcs: &[u64],
    metadata: &ModMetadataSource,
) -> Result<(), ModError> {
    if !contents_dir.is_dir() {
        return Ok(());
    }
    log::info!(
        target: LOG_TARGET,
        "QueryContentsDir: Searching mods for {} {application_id:016X} in \"{}\"",
        if application_id & 0x1000 != 0 { "DLC" } else { "Application" },
        full_name(contents_dir)
    );
    if let Some(dir) = find_application_dir(contents_dir, &format!("{application_id:016x}"))? {
        query_application_dir(mods, &dir, application_id, metadata)?;
    }
    for dlc in installed_dlcs {
        if let Some(dir) = find_application_dir(contents_dir, &format!("{dlc:016x}"))? {
            query_application_dir(mods, &dir, application_id, metadata)?;
        }
    }
    Ok(())
}

fn query_application_dir(
    mods: &mut ModCache,
    application_dir: &Path,
    application_id: u64,
    metadata: &ModMetadataSource,
) -> Result<(), ModError> {
    let metadata = metadata(application_id).unwrap_or_else(|path| {
        log::warn!(
            target: LOG_TARGET,
            "QueryApplicationDir: Failed to deserialize mod data for {application_id:016X} at {path}"
        );
        Vec::new()
    });
    let metadata = metadata.as_slice();
    mods.disabled_mod_paths.extend(
        metadata
            .iter()
            .filter(|entry| !entry.enabled)
            .map(|entry| entry.path.clone()),
    );
    let dir_name = name_of(application_dir);
    // Containers are enabled unless an entry's path is part of the file's path.
    let container_enabled = |file: &Path| {
        let path = full_name(file);
        metadata
            .iter()
            .find(|entry| path.contains(&entry.path))
            .is_none_or(|entry| entry.enabled)
    };
    let file = application_dir.join(ROMFS_CONTAINER);
    if file.is_file() {
        mods.romfs_containers.push(Mod {
            name: format!("<{dir_name} RomFs>"),
            enabled: container_enabled(&file),
            path: file,
        });
    }
    let file = application_dir.join(EXEFS_CONTAINER);
    if file.is_file() {
        mods.exefs_containers.push(Mod {
            name: format!("<{dir_name} ExeFs>"),
            enabled: container_enabled(&file),
            path: file,
        });
    }
    add_mods_from_directory(mods, application_dir, metadata, true)
}

fn add_mods_from_directory(
    mods: &mut ModCache,
    dir: &Path,
    metadata: &[ModEntry],
    application_root: bool,
) -> Result<(), ModError> {
    // A directory mod is enabled unless an entry names its parent directory.
    let dir_enabled = || {
        let parent = full_name(dir);
        metadata
            .iter()
            .find(|entry| entry.path == parent)
            .is_none_or(|entry| entry.enabled)
    };
    for mod_dir in directories(dir)? {
        let name = name_of(&mod_dir);
        let mut types = String::new();
        // A cheats directory is logged under an unnamed, enabled mod.
        let mut found = (String::new(), true);
        if eq_ignore_case(ROMFS_DIR, &name) {
            let enabled = dir_enabled();
            found = (name_of(dir), enabled);
            mods.romfs_dirs.push(Mod {
                name: found.0.clone(),
                path: mod_dir,
                enabled,
            });
            types.push('R');
        } else if eq_ignore_case(ROMFS_PATCH_DIR, &name) {
            let enabled = dir_enabled();
            found = (name_of(dir), enabled);
            mods.romfs_patch_dirs.push(Mod {
                name: found.0.clone(),
                path: mod_dir,
                enabled,
            });
            types.push('P');
        } else if eq_ignore_case(EXEFS_DIR, &name) {
            let enabled = dir_enabled();
            found = (name_of(dir), enabled);
            mods.exefs_dirs.push(Mod {
                name: found.0.clone(),
                path: mod_dir,
                enabled,
            });
            types.push('E');
        } else if eq_ignore_case(SHADER_DIR, &name) {
            let enabled = dir_enabled();
            found = (name_of(dir), enabled);
            mods.shader_dirs.push(Mod {
                name: found.0.clone(),
                path: mod_dir,
                enabled,
            });
            types.push('S');
        } else if eq_ignore_case(CHEAT_DIR, &name) {
            if application_root || dir_enabled() {
                let count = query_cheats_dir(mods, &mod_dir)?;
                types.extend(std::iter::repeat_n('C', count));
            } else {
                log::info!(target: LOG_TARGET, "Skipping the cheats of disabled mod '{}'", name_of(dir));
            }
        } else {
            add_mods_from_directory(mods, &mod_dir, metadata, false)?;
        }
        if !types.is_empty() {
            log::info!(
                target: LOG_TARGET,
                "AddModsFromDirectory: Found {} mod '{}' [{types}]",
                if found.1 { "enabled" } else { "disabled" },
                found.0
            );
        }
    }
    Ok(())
}

/// Adds the cheats of every `<build id>.txt` file; returns how many files
/// contributed a cheat.
fn query_cheats_dir(mods: &mut ModCache, cheats_dir: &Path) -> Result<usize, ModError> {
    if !cheats_dir.is_dir() {
        return Ok(0);
    }
    let mut count = 0;
    for file in files(cheats_dir)? {
        let name = name_of(&file);
        let (cheat_id, extension) = split_extension(&name);
        if !eq_ignore_case(CHEAT_EXTENSION, extension)
            || cheat_id.encode_utf16().count() != CHEAT_ID_SIZE
            || !is_hex_number(cheat_id)
        {
            continue;
        }
        let before = mods.cheats.len();
        cheats_in_file(&file, &mut mods.cheats)?;
        if mods.cheats.len() > before {
            count += 1;
        }
    }
    Ok(count)
}

/// Whether `text` is hexadecimal digits, with optional surrounding ASCII
/// white space.
fn is_hex_number(text: &str) -> bool {
    let white = |c: char| matches!(c, '\t'..='\r' | ' ');
    let digits = text.trim_matches(white);
    !digits.is_empty() && digits.chars().all(|c| c.is_ascii_hexdigit())
}

/// Reads a cheat file: `[name]` lines start a cheat, other non-empty lines are
/// its instructions. A malformed section line ignores the rest of the file;
/// cheats before it are kept.
fn cheats_in_file(file: &Path, cheats: &mut Vec<Cheat>) -> Result<(), ModError> {
    cheats.extend(
        read_cheat_file(file)?
            .cheats
            .into_iter()
            .map(|cheat| Cheat {
                name: format!("<{} Cheat>", cheat.name),
                path: file.to_owned(),
                instructions: cheat.instructions,
            }),
    );
    Ok(())
}

/// A parsed Atmosphere section; the section name excludes the engine's wrapper.
#[derive(Debug)]
pub struct ParsedCheat {
    pub name: String,
    pub(crate) instructions: Vec<String>,
}

/// A malformed header ends parsing; sections completed before it remain available.
#[derive(Debug)]
pub struct ParsedCheatFile {
    pub cheats: Vec<ParsedCheat>,
    pub malformed: bool,
}

/// Reads the same section and instruction representation used by launch.
pub fn read_cheat_file(file: &Path) -> Result<ParsedCheatFile, ModError> {
    let data = std::fs::read(file)?;
    let mut name = DEFAULT_CHEAT_NAME.to_owned();
    let mut instructions = Vec::new();
    let mut result = ParsedCheatFile {
        cheats: Vec::new(),
        malformed: false,
    };
    for line in jinnxd_patches::text_lines(&data) {
        let line = line.trim();
        if line.starts_with('[') {
            if !line.ends_with(']') || line.encode_utf16().count() < 3 {
                log::warn!(target: LOG_TARGET, "GetCheatsInFile: Ignoring cheat '{}' because it is malformed", full_name(file));
                result.malformed = true;
                return Ok(result);
            }
            if !instructions.is_empty() {
                result.cheats.push(ParsedCheat {
                    name,
                    instructions: std::mem::take(&mut instructions),
                });
            }
            name = line[1..line.len() - 1].to_owned();
        } else if !line.is_empty() {
            instructions.push(line.to_owned());
        }
    }
    if !instructions.is_empty() {
        result.cheats.push(ParsedCheat { name, instructions });
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ModSettings, test_support::*};
    use std::sync::Arc;

    #[test]
    fn disabled_mod_cheats_preserve_title_cheats() {
        let root = tempfile::tempdir().unwrap();
        let app = root.path().join("contents/0100000000010000");
        write(
            &app.join("cheats/1111111111111111.txt"),
            b"[Title]\n04000000 00000000 00000001\n",
        );
        write(
            &app.join("Disabled/cheats/1111111111111111.txt"),
            b"[Disabled]\n04000000 00000000 00000001\n",
        );
        write(
            &app.join("Enabled/cheats/1111111111111111.txt"),
            b"[Enabled]\n04000000 00000000 00000001\n",
        );
        let disabled = full_name(&app.join("Disabled"));
        let title = full_name(&app);
        let mut loader = ModLoader::new(ModSettings {
            mods_dir: root.path().to_owned(),
            mod_metadata: Arc::new(move |_| {
                Ok(vec![
                    ModEntry {
                        path: disabled.clone(),
                        enabled: false,
                    },
                    ModEntry {
                        path: title.clone(),
                        enabled: false,
                    },
                ])
            }),
        });
        loader
            .collect_mods([0x0100000000010000], &[root.path().to_owned()])
            .unwrap();
        assert_eq!(
            loader.disabled_mod_paths(0x0100000000010000),
            std::collections::BTreeSet::from([full_name(&app), full_name(&app.join("Disabled"))]),
        );
        let mut paths = loader
            .mods(0x0100000000010000)
            .unwrap()
            .cheats
            .iter()
            .map(|cheat| cheat.path.clone())
            .collect::<Vec<_>>();
        paths.sort();
        assert_eq!(
            paths,
            [
                app.join("Enabled/cheats/1111111111111111.txt"),
                app.join("cheats/1111111111111111.txt")
            ]
        );
    }

    #[test]
    fn finds_mods_patches_and_cheats_in_the_mod_directory_layout() {
        let root = tempfile::tempdir().unwrap();
        let mods = root.path().join("mods");
        let app = mods.join("contents/0100000000010000");
        write(&app.join("Speed/romfs/a.txt"), b"a");
        write(&app.join("Speed/exefs/main"), b"");
        write(&app.join("Group/Off/romfs/b.txt"), b"b");
        write(&app.join("romfs.bin"), b"");
        write(
            &app.join("cheats/0123456789ABCDEF.txt"),
            b"[Moon Jump]\r\n04000000 00000000 00000001\n\n[Empty]\n{Master}\n80000000\n",
        );
        write(&app.join("cheats/0123.txt"), b"[Short id]\n00000000");
        write(
            &app.join("cheats/0123456789ABCDEX.txt"),
            b"[Not hex]\n00000000",
        );
        write(&mods.join("exefs_patches/Fps/x.ips"), b"");
        write(&mods.join("nro_patches/Ro/y.ips"), b"");
        let off = full_name(&app.join("Group/Off"));
        // Containers match an entry contained in their path.
        let container = full_name(&app.join("romfs"));
        let mut loader = ModLoader::new(ModSettings {
            mod_metadata: Arc::new(move |id| {
                assert_eq!(id, 0x0100000000010000);
                Ok(vec![
                    ModEntry {
                        path: off.clone(),
                        enabled: false,
                    },
                    ModEntry {
                        path: container.clone(),
                        enabled: false,
                    },
                ])
            }),
            ..Default::default()
        });
        // Search directories are normalized to absolute paths without `..`.
        let search = root.path().join("unused/../mods");
        let (result, logs) = capture_logs(|| loader.collect_mods([0x0100000000010000], &[search]));
        result.unwrap();
        let cache = loader.mods(0x0100000000010000).unwrap();
        let mut romfs: Vec<_> = cache
            .romfs_dirs
            .iter()
            .map(|m| (m.name.as_str(), m.enabled))
            .collect();
        romfs.sort();
        assert_eq!(romfs, [("Off", false), ("Speed", true)]);
        assert_eq!(cache.exefs_dirs.len(), 1);
        assert_eq!(cache.romfs_containers[0].name, "<0100000000010000 RomFs>");
        assert!(!cache.romfs_containers[0].enabled);
        let cheats: Vec<_> = cache
            .cheats
            .iter()
            .map(|c| (c.name.as_str(), c.instructions.clone()))
            .collect();
        assert_eq!(
            cheats,
            [
                (
                    "<Moon Jump Cheat>",
                    vec!["04000000 00000000 00000001".to_owned()]
                ),
                (
                    "<Empty Cheat>",
                    vec!["{Master}".to_owned(), "80000000".to_owned()]
                ),
            ]
        );
        assert_eq!(loader.patches.nso[0].name, "Fps");
        assert_eq!(loader.patches.nro[0].name, "Ro");
        assert!(logs.contains(&(
            "Info".into(),
            "AddModsFromDirectory: Found enabled mod '' [C]".into()
        )));
        assert!(logs.contains(&(
            "Info".into(),
            "AddModsFromDirectory: Found disabled mod 'Off' [R]".into()
        )));
        assert!(logs.contains(&(
            "Info".into(),
            "QueryPatchDirs: Found NSO patch 'Fps'".into()
        )));
        assert!(logs.contains(&(
            "Info".into(),
            format!(
                "QueryContentsDir: Searching mods for Application 0100000000010000 in \"{}\"",
                full_name(&mods.join("contents"))
            )
        )));
    }

    #[test]
    fn malformed_section_keeps_earlier_cheats_and_drops_the_rest() {
        let root = tempfile::tempdir().unwrap();
        let file = root.path().join("0123456789ABCDEF.txt");
        write(
            &file,
            b"[One]\n00000000\n[Two]\n11111111\n[]\n[Three]\n22222222\n",
        );
        let mut cheats = Vec::new();
        let (result, logs) = capture_logs(|| cheats_in_file(&file, &mut cheats));
        result.unwrap();
        let names: Vec<_> = cheats.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, ["<One Cheat>"]);
        assert_eq!(logs.len(), 1);
        assert!(logs[0].1.ends_with("because it is malformed"));
    }

    #[test]
    fn missing_search_dir_stops_the_search() {
        let root = tempfile::tempdir().unwrap();
        let later = root.path().join("sd");
        write(&later.join("exefs_patches/Fps/x.ips"), b"");
        let mut loader = ModLoader::new(ModSettings::default());
        let (result, logs) =
            capture_logs(|| loader.collect_mods([1], &[root.path().join("missing"), later]));
        result.unwrap();
        assert!(loader.patches.nso.is_empty());
        assert!(!loader.patches.initialized);
        assert_eq!(logs[0].0, "Warning");
        assert!(logs[0].1.starts_with("CollectMods: Mod Search Dir '"));
    }

    #[test]
    fn unreadable_mods_json_warns_on_each_search() {
        let root = tempfile::tempdir().unwrap();
        let mods = root.path().join("mods");
        write(&mods.join("contents/0100000000010000/A/romfs/a"), b"");
        let mut loader = ModLoader::new(ModSettings {
            mod_metadata: Arc::new(|_| Err("games/0100000000010000/mods.json".into())),
            ..Default::default()
        });
        let (result, logs) = capture_logs(|| {
            loader.collect_mods([0x0100000000010000], &[mods.clone(), mods.clone()])
        });
        result.unwrap();
        let warning = (
            "Warning".to_owned(),
            "QueryApplicationDir: Failed to deserialize mod data for 0100000000010000 at games/0100000000010000/mods.json".to_owned(),
        );
        assert_eq!(logs.iter().filter(|log| **log == warning).count(), 2);
        assert!(loader.mods(0x0100000000010000).unwrap().romfs_dirs[0].enabled);
    }
}
