use crate::{Error, Result};
use jinnxd_catalog::LaunchContent;
use jinnxd_content::{
    SegmentKind,
    romfs::{RomFsArchive, RomFsLimits},
};
use jinnxd_filesystem::{
    DirectoryMode, EntryType, FileStorage, FileSystem, OpenMode, RomFileSystem, StorageReader,
};
use jinnxd_gpu::shader_prewarm::{ScanLimits, ShaderScanFile, ShaderScanner};
use std::{
    io,
    path::{Path, PathBuf},
    sync::Arc,
};

pub(crate) fn scan_romfs(launch: &LaunchContent, output: PathBuf) -> Result<Option<PathBuf>> {
    if launch.homebrew {
        return Ok(output.is_file().then_some(output));
    }
    let mut files: Vec<ShaderScanFile<'_>> = Vec::new();
    if let Some(storage) = launch.romfs.as_ref() {
        let archive = RomFsArchive::open(
            StorageReader::new(storage.clone()),
            RomFsLimits {
                max_metadata_bytes: 64 << 20,
                max_entries: 1 << 20,
            },
        )
        .map_err(|error| Error::new("static shader RomFS", error))?;
        let filesystem: Arc<dyn FileSystem> = Arc::new(RomFileSystem::new(archive));
        let (mut paths, sniff_paths) = enumerate(filesystem.as_ref())?;
        paths.extend(sniff(filesystem.as_ref(), sniff_paths));
        files = paths
            .into_iter()
            .map(|path| scan_file(&filesystem, path))
            .collect();
    }
    if files.is_empty() && launch.modules.is_empty() {
        return Ok(output.is_file().then_some(output));
    }
    let mut scanner = ShaderScanner::new(ScanLimits::default());
    for module in &launch.modules {
        for kind in [SegmentKind::Ro, SegmentKind::Data] {
            if scanner.limit_reached() {
                break;
            }
            let bytes = &module.image.segment(kind).data;
            // A segment is program data, not a game file: bytes in it that start like a
            // container and then fail to parse end that segment's scan without failing the
            // scan of the game's files.
            if !bytes.is_empty()
                && let Err(error) = scanner.scan(bytes)
            {
                log::debug!("Static shaders: skipped module segment: {error}");
            }
        }
    }
    std::fs::create_dir_all(output.parent().expect("shader cache parent"))
        .map_err(|error| Error::new("static shader cache", error))?;
    let progress = scanner
        .build(&mut files, &output)
        .map_err(|error| Error::new("static shader scan", error))?;
    log::info!(
        "Static shaders: scanned {} files, found {} programs in {} files; {} unreadable files",
        progress.files_read,
        progress.programs,
        progress.files_with_shaders,
        progress.failed_files
    );
    if progress.limit_reached {
        log::warn!(
            "Static shaders: the scan reached its program or byte limit; the remaining files were not scanned"
        );
    }
    Ok(Some(output))
}

/// A RomFS file the scanner opens when it reads it.
fn scan_file<'a>(filesystem: &Arc<dyn FileSystem>, path: String) -> ShaderScanFile<'a> {
    let filesystem = filesystem.clone();
    let source = path.clone();
    ShaderScanFile {
        path,
        open: Box::new(move || {
            let file = filesystem
                .open_file(&source, OpenMode::READ)
                .map_err(io::Error::other)?;
            Ok(Box::new(StorageReader::new(Arc::new(FileStorage::new(
                file,
            )))))
        }),
    }
}

/// The most files without a known shader name opened to look for shader or container magic
/// bytes; each costs an open and two small reads at startup.
const MAX_SNIFF_PROBES: usize = 256;

/// Lists the RomFS files the scanner reads by name, and the files without a known shader
/// name that are worth sniffing.
fn enumerate(filesystem: &dyn FileSystem) -> Result<(Vec<String>, Vec<String>)> {
    let mut directories = vec![(String::new(), 0)];
    let mut files = Vec::new();
    let mut sniff_candidates = Vec::new();
    let mut entries = 0usize;
    let mut path_bytes = 0usize;
    while let Some((parent, depth)) = directories.pop() {
        let mut directory = filesystem
            .open_directory(
                if parent.is_empty() { "/" } else { &parent },
                DirectoryMode::ALL,
            )
            .map_err(|error| Error::new("static shader directory", error))?;
        loop {
            let batch = directory
                .read(256)
                .map_err(|error| Error::new("static shader directory", error))?;
            if batch.is_empty() {
                break;
            }
            for entry in batch {
                entries += 1;
                let name = std::str::from_utf8(&entry.name)
                    .map_err(|error| Error::new("static shader path", error))?;
                let path = format!("{parent}/{name}");
                path_bytes = path_bytes.saturating_add(path.len());
                if entries > 1 << 20 || depth > 256 || path_bytes > 64 << 20 {
                    return Err(Error::new(
                        "static shader directory",
                        "RomFS enumeration exceeds startup limits",
                    ));
                }
                match entry.kind {
                    EntryType::Directory => directories.push((path, depth + 1)),
                    EntryType::File if ShaderScanner::is_candidate(&path) => files.push(path),
                    EntryType::File if ShaderScanner::is_sniff_candidate(&path) => {
                        sniff_candidates.push(path);
                    }
                    EntryType::File => {}
                }
            }
        }
    }
    files.sort_unstable();
    sniff_candidates.sort_unstable();
    Ok((files, sniff_candidates))
}

/// The paths whose first and last bytes name a shader or container format, from the
/// shallowest `MAX_SNIFF_PROBES` of `paths`. A file that cannot be opened or read is kept: the
/// scan opens it again and counts it among the unreadable files.
fn sniff(filesystem: &dyn FileSystem, mut paths: Vec<String>) -> Vec<String> {
    paths.sort_by_key(|path| path.bytes().filter(|&byte| byte == b'/').count());
    paths.truncate(MAX_SNIFF_PROBES);
    paths.retain(|path| {
        let Ok(file) = filesystem.open_file(path, OpenMode::READ) else {
            return true;
        };
        let mut stream = StorageReader::new(Arc::new(FileStorage::new(file)));
        ShaderScanner::sniff_stream(&mut stream).unwrap_or(true)
    });
    paths
}

pub(crate) fn static_program_path(launch: &LaunchContent, data_directory: &Path) -> PathBuf {
    data_directory
        .join("games")
        .join(format!("{:016x}", launch.program_id))
        .join("cache/shader/static-programs.bin")
}
