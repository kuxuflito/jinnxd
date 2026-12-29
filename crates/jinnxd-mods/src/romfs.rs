//! RomFS mods: loose mod files and the base RomFS's remaining files, laid out
//! as a new RomFS image, with the RomFS patches of enabled mods written into
//! the files they name.

use crate::romfs_patches::{self, PatchesByPath};
use crate::{LOG_TARGET, ModError, ModLoader};
use jinnxd_content::romfs::{RomFsArchive, RomFsEntryId, RomFsEntryKind, RomFsLimits};
use jinnxd_filesystem::{RomFsBuilder, Storage, StorageReader, StreamStorage};
use std::collections::HashSet;
use std::fs::File;
use std::io::{self, Read, Seek};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

const ROMFS_LIMITS: RomFsLimits = RomFsLimits {
    max_metadata_bytes: 64 << 20,
    max_entries: 1 << 20,
};

impl ModLoader {
    /// The base storage when the application has no RomFS mod files and no
    /// RomFS patches, otherwise a new RomFS of the mod files (earlier mods
    /// win) and the base files they do not replace. Used for the program's
    /// RomFS and for add-on content data storage.
    ///
    /// Files of an enabled `romfs.bin` follow the loose files and are read from
    /// inside the container. A file named by RomFS patches is read whole from
    /// the layer that serves it and served patched from memory.
    pub fn apply_romfs_mods(
        &self,
        application_id: u64,
        base: Arc<dyn Storage>,
    ) -> Result<Arc<dyn Storage>, ModError> {
        let Some(mods) = self.mods(application_id).filter(|mods| {
            mods.romfs_dirs.len() + mods.romfs_containers.len() + mods.romfs_patch_dirs.len() != 0
        }) else {
            return Ok(base);
        };
        let mut patches = romfs_patches::read_patches(&mods.romfs_patch_dirs)?;
        let mut file_set = HashSet::new();
        let mut builder = RomFsBuilder::default();
        let mut count = 0;
        log::info!(
            target: LOG_TARGET,
            "ApplyRomFsMods: Applying RomFS mods for Application {application_id:016X}"
        );
        for mod_ in mods.romfs_dirs.iter().filter(|mod_| mod_.enabled) {
            let mut entries = Vec::new();
            host_files(&mod_.path, &mut String::new(), &mut entries)?;
            sort_ordinal(&mut entries, |(path, _, _)| path);
            for (path, host, size) in entries {
                if !add_unique(&mut file_set, &path, &mod_.name) {
                    continue;
                }
                match patched(&mut patches, &path, || Ok(std::fs::read(&host)?))? {
                    Some(bytes) => builder.add_bytes_file(&path, bytes)?,
                    None => builder.add_host_file(&path, size, host)?,
                }
            }
            count += 1;
        }
        for mod_ in mods.romfs_containers.iter().filter(|mod_| mod_.enabled) {
            log::info!(
                target: LOG_TARGET,
                "ApplyRomFsMods: Found 'romfs.bin' for Application {application_id:016X}"
            );
            let container: Arc<dyn Storage> =
                Arc::new(StreamStorage::new(File::open(&mod_.path)?)?);
            let archive = RomFsArchive::open(StorageReader::new(container), ROMFS_LIMITS)?;
            let mut entries = archive_files(&archive)?;
            sort_ordinal(&mut entries, |(path, _, _)| path);
            let archive = Arc::new(Mutex::new(archive));
            for (path, id, size) in entries {
                if !add_unique(&mut file_set, &path, &mod_.name) {
                    continue;
                }
                match patched(&mut patches, &path, || archive_file(&archive, id, size))? {
                    Some(bytes) => builder.add_bytes_file(&path, bytes)?,
                    None => builder.add_archive_file(&path, size, archive.clone(), id)?,
                }
            }
            count += 1;
        }
        if file_set.is_empty() && patches.is_empty() {
            log::info!(target: LOG_TARGET, "ApplyRomFsMods: No files found. Using base RomFS");
            return Ok(base);
        }
        log::info!(
            target: LOG_TARGET,
            "ApplyRomFsMods: Replaced {} file(s) over {count} mod(s). Processing base storage...",
            file_set.len()
        );
        let archive = RomFsArchive::open(StorageReader::new(base), ROMFS_LIMITS)?;
        let mut entries = archive_files(&archive)?;
        entries.retain(|(path, _, _)| !file_set.contains(path));
        sort_ordinal(&mut entries, |(path, _, _)| path);
        let archive = Arc::new(Mutex::new(archive));
        for (path, id, size) in entries {
            match patched(&mut patches, &path, || archive_file(&archive, id, size))? {
                Some(bytes) => builder.add_bytes_file(&path, bytes)?,
                None => builder.add_archive_file(&path, size, archive.clone(), id)?,
            }
        }
        romfs_patches::warn_missing(&patches);
        log::info!(target: LOG_TARGET, "ApplyRomFsMods: Building new RomFS...");
        let storage = builder.build();
        log::info!(target: LOG_TARGET, "ApplyRomFsMods: Using modded RomFS");
        Ok(Arc::new(storage))
    }
}

/// The first mod providing a path wins; a later duplicate is logged and skipped.
fn add_unique(file_set: &mut HashSet<String>, path: &str, mod_name: &str) -> bool {
    if file_set.insert(path.to_owned()) {
        return true;
    }
    log::warn!(
        target: LOG_TARGET,
        "ApplyRomFsMods:     Skipped duplicate file '{path}' from '{mod_name}'"
    );
    false
}

/// The patched bytes of `path` when patches name it and one applies; `read`
/// supplies the file as its layer stores it.
fn patched(
    patches: &mut PatchesByPath,
    path: &str,
    read: impl FnOnce() -> Result<Vec<u8>, ModError>,
) -> Result<Option<Vec<u8>>, ModError> {
    let Some(file_patches) = patches.remove(path) else {
        return Ok(None);
    };
    Ok(romfs_patches::apply(path, &file_patches, &read()?))
}

/// The whole of one file of a RomFS image.
fn archive_file(
    archive: &Mutex<RomFsArchive<StorageReader>>,
    id: RomFsEntryId,
    size: u64,
) -> Result<Vec<u8>, ModError> {
    let length = usize::try_from(size)
        .map_err(|error| io::Error::new(io::ErrorKind::FileTooLarge, error))?;
    let mut bytes = vec![0; length];
    archive.lock().unwrap().read(id, 0, &mut bytes)?;
    Ok(bytes)
}

/// Sorts by path in UTF-16 code unit order.
fn sort_ordinal<T>(entries: &mut [T], key: impl Fn(&T) -> &String) {
    entries.sort_by(|a, b| key(a).encode_utf16().cmp(key(b).encode_utf16()));
}

/// Every file under a host directory as (RomFS path, host path, size).
pub(crate) fn host_files(
    dir: &Path,
    prefix: &mut String,
    files: &mut Vec<(String, PathBuf, u64)>,
) -> Result<(), ModError> {
    for entry in std::fs::read_dir(dir)? {
        let host = entry?.path();
        let length = prefix.len();
        prefix.push('/');
        prefix.push_str(&crate::name_of(&host));
        if host.is_dir() {
            host_files(&host, prefix, files)?;
        } else {
            files.push((
                prefix.clone(),
                host.clone(),
                std::fs::metadata(&host)?.len(),
            ));
        }
        prefix.truncate(length);
    }
    Ok(())
}

/// Every file of a RomFS as (path, entry, size).
fn archive_files<R: Read + Seek>(
    archive: &RomFsArchive<R>,
) -> Result<Vec<(String, RomFsEntryId, u64)>, ModError> {
    let mut files = Vec::new();
    let mut pending = vec![(String::new(), archive.root())];
    while let Some((path, id)) = pending.pop() {
        for child in archive.children(id)? {
            let child_path = format!("{path}/{}", String::from_utf8_lossy(child.name));
            match child.kind {
                RomFsEntryKind::Directory => pending.push((child_path, child.id)),
                RomFsEntryKind::File => files.push((child_path, child.id, child.size)),
            }
        }
    }
    Ok(files)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ModSettings, test_support::*};

    type Image = RomFsArchive<std::io::Cursor<Vec<u8>>>;
    type Logs = Vec<(String, String)>;

    /// A RomFS image of the given files, built with the same builder.
    fn image(files: &[(&str, &[u8])]) -> Vec<u8> {
        let mut builder = RomFsBuilder::default();
        let root = tempfile::tempdir().unwrap();
        for (index, (path, data)) in files.iter().enumerate() {
            let host = root.path().join(index.to_string());
            write(&host, data);
            builder
                .add_host_file(path, data.len() as u64, host)
                .unwrap();
        }
        read_all(&builder.build())
    }

    fn read_all(storage: &dyn Storage) -> Vec<u8> {
        let mut bytes = vec![0; storage.size().unwrap() as usize];
        storage.read(0, &mut bytes).unwrap();
        bytes
    }

    fn file(archive: &mut Image, path: &str) -> Option<Vec<u8>> {
        let id = archive.find_file(path.as_bytes()).unwrap()?;
        let mut data = vec![0; archive.entry(id).unwrap().size as usize];
        archive.read(id, 0, &mut data).unwrap();
        Some(data)
    }

    fn names(archive: &Image, path: &str) -> Vec<String> {
        let id = archive.find_directory(path.as_bytes()).unwrap().unwrap();
        archive
            .children(id)
            .unwrap()
            .map(|entry| String::from_utf8_lossy(entry.name).into_owned())
            .collect()
    }

    /// The RomFS the loader lays out over `base` for the mods under `root`,
    /// with the records it logged. Directory enumeration order decides which
    /// RomFS mod is first; the layout makes it the order of mod names.
    fn layout(root: &Path, base: &[(&str, &[u8])]) -> (Image, Logs) {
        let mut loader = ModLoader::new(ModSettings::default());
        loader
            .collect_mods([0x0100000000010000], &[root.join("mods")])
            .unwrap();
        let cache = &mut loader.app_mods[0].1;
        cache.romfs_dirs.sort_by(|a, b| a.name.cmp(&b.name));
        let base: Arc<dyn Storage> = Arc::new(
            jinnxd_filesystem::StreamStorage::new(std::io::Cursor::new(image(base))).unwrap(),
        );
        let (layered, logs) = capture_logs(|| loader.apply_romfs_mods(0x0100000000010000, base));
        let bytes = read_all(layered.unwrap().as_ref());
        let archive = RomFsArchive::open(std::io::Cursor::new(bytes), ROMFS_LIMITS).unwrap();
        (archive, logs)
    }

    fn warnings(logs: &Logs) -> usize {
        logs.iter().filter(|(level, _)| level == "Warning").count()
    }

    #[test]
    fn earlier_mods_replace_base_files_and_directories_merge() {
        let root = tempfile::tempdir().unwrap();
        let app = root.path().join("mods/contents/0100000000010000");
        write(&app.join("A/romfs/data/new.bin"), b"new");
        write(&app.join("A/romfs/data/shared.bin"), b"from A");
        write(&app.join("B/romfs/data/shared.bin"), b"from B");
        let (mut archive, logs) = layout(
            root.path(),
            &[("/data/shared.bin", b"base"), ("/data/old.bin", b"old")],
        );
        assert_eq!(file(&mut archive, "/data/shared.bin").unwrap(), b"from A");
        assert_eq!(file(&mut archive, "/data/new.bin").unwrap(), b"new");
        assert_eq!(file(&mut archive, "/data/old.bin").unwrap(), b"old");
        // Mod files first, each mod's in path order, then the base files.
        assert_eq!(
            names(&archive, "/data"),
            ["new.bin", "shared.bin", "old.bin"]
        );
        assert!(logs.contains(&(
            "Warning".into(),
            "ApplyRomFsMods:     Skipped duplicate file '/data/shared.bin' from 'B'".into()
        )));
        assert!(logs.contains(&(
            "Info".into(),
            "ApplyRomFsMods: Replaced 2 file(s) over 2 mod(s). Processing base storage...".into()
        )));
    }

    #[test]
    fn container_files_are_read_from_inside_the_container() {
        let root = tempfile::tempdir().unwrap();
        let app = root.path().join("mods/contents/0100000000010000");
        write(&app.join("Loose/romfs/data/a.bin"), b"loose");
        write(
            &app.join("romfs.bin"),
            &image(&[("/data/a.bin", b"packed"), ("/data/b.bin", b"inside")]),
        );
        let (mut archive, _) = layout(root.path(), &[("/x", b"x")]);
        // Loose files win over the container's; the container fills the rest.
        assert_eq!(file(&mut archive, "/data/a.bin").unwrap(), b"loose");
        assert_eq!(file(&mut archive, "/data/b.bin").unwrap(), b"inside");
        assert_eq!(file(&mut archive, "/x").unwrap(), b"x");
    }

    #[test]
    fn romfs_patches_apply_in_directory_name_order() {
        let root = tempfile::tempdir().unwrap();
        let app = root.path().join("mods/contents/0100000000010000");
        let patch = |name: &str, offset: u32, original: &str, bytes: &str| {
            let text = format!(
                "encoding = \"zstd\"\n[[writes]]\noffset = {offset:#x}\noriginal = \"{original}\"\nbytes = \"{bytes}\"\n"
            );
            write(
                &app.join(name).join("romfs_patches/data/table.bin.zs.toml"),
                text.as_bytes(),
            );
        };
        patch("A", 1, "0102", "aabb");
        patch("B", 4, "04", "cc");
        // Overlaps A's write: a conflict, so B2's patch is skipped.
        patch("B2", 2, "02", "dd");
        let table: Vec<u8> = (0..8).collect();
        let stored = zstd::encode_all(&table[..], 19).unwrap();
        let (mut archive, logs) = layout(
            root.path(),
            &[("/data/table.bin.zs", &stored), ("/x", b"x")],
        );
        let served =
            zstd::decode_all(&file(&mut archive, "/data/table.bin.zs").unwrap()[..]).unwrap();
        assert_eq!(served, [0, 0xaa, 0xbb, 3, 0xcc, 5, 6, 7]);
        assert_eq!(file(&mut archive, "/x").unwrap(), b"x");
        assert_eq!(warnings(&logs), 1);
    }

    #[test]
    fn romfs_patch_with_other_original_leaves_the_file_as_is() {
        let root = tempfile::tempdir().unwrap();
        let app = root.path().join("mods/contents/0100000000010000");
        write(&app.join("A/romfs/data/table.bin"), b"from A");
        write(
            &app.join("B/romfs_patches/data/table.bin.toml"),
            b"encoding = \"none\"\n[[writes]]\noffset = 0\noriginal = \"6261\"\nbytes = \"0000\"\n",
        );
        let (mut archive, logs) = layout(root.path(), &[("/data/table.bin", b"base")]);
        // The patch reads the file the mod layer serves, whose bytes differ.
        assert_eq!(file(&mut archive, "/data/table.bin").unwrap(), b"from A");
        assert_eq!(warnings(&logs), 1);
    }
}
