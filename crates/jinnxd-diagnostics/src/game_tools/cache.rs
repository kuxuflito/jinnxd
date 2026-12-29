use jinnxd_catalog::NCA_CACHE_PART;
use std::{
    fs, io,
    path::{Path, PathBuf},
};

#[derive(Clone, Copy, Debug)]
pub enum CachePart {
    Cpu,
    Shader,
    /// The NCAs decompressed from the game's NSZ and XCZ packages.
    Decompressed,
}
#[derive(Clone, Copy, Debug, Default)]
pub struct CacheSizes {
    pub cpu: u64,
    pub shader: u64,
    pub decompressed: u64,
}

pub fn cache_sizes(games: &Path, title: u64) -> CacheSizes {
    let mut sizes = CacheSizes::default();
    let mut error = None;
    for folder in title_folders(games, title, &mut error) {
        match cache_root(&folder) {
            Ok(Some(root)) => {
                sizes.cpu = sizes.cpu.saturating_add(size(&root.join("cpu")));
                sizes.shader = sizes.shader.saturating_add(size(&root.join("shader")));
                sizes.decompressed = sizes
                    .decompressed
                    .saturating_add(size(&root.join(NCA_CACHE_PART)));
            }
            Ok(None) => {}
            Err(failure) => remember(&mut error, Err(failure)),
        }
    }
    if let Some(error) = error {
        log::warn!(target: "Application", "Couldn't measure game cache {title:016x}: {error}");
    }
    sizes
}

/// Attempts every entry, retaining the first failure after the remaining work.
pub fn clear_cache(games: &Path, title: u64, part: CachePart) -> io::Result<()> {
    let mut error = None;
    for folder in title_folders(games, title, &mut error) {
        let root = match cache_root(&folder) {
            Ok(Some(root)) => root,
            Ok(None) => continue,
            Err(failure) => {
                remember(&mut error, Err(failure));
                continue;
            }
        };
        let path = root.join(match part {
            CachePart::Cpu => "cpu",
            CachePart::Shader => "shader",
            CachePart::Decompressed => NCA_CACHE_PART,
        });
        remember(&mut error, clear_contents(&path));
    }
    error.map_or(Ok(()), Err)
}

fn cache_root(folder: &Path) -> io::Result<Option<PathBuf>> {
    let root = folder.join("cache");
    match fs::metadata(&root) {
        Ok(metadata) => Ok(metadata.is_dir().then_some(root)),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error),
    }
}

fn title_folders(games: &Path, title: u64, error: &mut Option<io::Error>) -> Vec<PathBuf> {
    let rows = match fs::read_dir(games) {
        Ok(rows) => rows,
        Err(failure) if failure.kind() == io::ErrorKind::NotFound => return Vec::new(),
        Err(failure) => {
            remember(error, Err(failure));
            return Vec::new();
        }
    };
    let name = format!("{title:016x}");
    let mut folders = Vec::new();
    for row in rows {
        let entry = match row {
            Ok(entry) => entry,
            Err(failure) => {
                remember(error, Err(failure));
                continue;
            }
        };
        if !entry.file_name().eq_ignore_ascii_case(&name) {
            continue;
        }
        match fs::metadata(entry.path()) {
            Ok(metadata) if metadata.is_dir() => folders.push(entry.path()),
            Ok(_) => {}
            Err(failure) => remember(error, Err(failure)),
        }
    }
    folders
}

fn size(root: &Path) -> u64 {
    let mut pending = vec![root.to_owned()];
    let mut total = 0u64;
    while let Some(path) = pending.pop() {
        let metadata = match if path == root {
            fs::metadata(&path)
        } else {
            fs::symlink_metadata(&path)
        } {
            Ok(metadata) => metadata,
            Err(error) => {
                if error.kind() != io::ErrorKind::NotFound {
                    log::warn!(target: "Application", "Couldn't measure cache {}: {error}", path.display());
                }
                continue;
            }
        };
        if metadata.is_file() {
            total = total.saturating_add(metadata.len());
        } else if metadata.is_dir() {
            match fs::read_dir(&path) {
                Ok(rows) => {
                    for entry in rows {
                        match entry {
                            Ok(entry) => pending.push(entry.path()),
                            Err(error) => {
                                log::warn!(target: "Application", "Couldn't measure cache {}: {error}", path.display())
                            }
                        }
                    }
                }
                Err(error) => {
                    log::warn!(target: "Application", "Couldn't measure cache {}: {error}", path.display())
                }
            }
        }
    }
    total
}

fn clear_contents(path: &Path) -> io::Result<()> {
    let metadata = match fs::metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error),
    };
    if !metadata.is_dir() {
        return Ok(());
    }
    let mut error = None;
    for entry in fs::read_dir(path)? {
        let result = (|| {
            let entry = entry?;
            let path = entry.path();
            if entry.file_type()?.is_dir() {
                let contents = clear_contents(&path);
                let directory = fs::remove_dir(&path);
                contents.and(directory)
            } else {
                unlink(&path, entry.file_type()?)
            }
        })();
        remember(&mut error, result);
    }
    error.map_or(Ok(()), Err)
}

fn unlink(path: &Path, _kind: fs::FileType) -> io::Result<()> {
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileTypeExt;
        if _kind.is_symlink_dir() {
            return fs::remove_dir(path);
        }
    }
    fs::remove_file(path)
}

fn remember(first: &mut Option<io::Error>, result: io::Result<()>) {
    if let Err(error) = result {
        log::warn!(target: "Application", "Couldn't access game cache: {error}");
        if first.is_none() {
            *first = Some(error);
        }
    }
}
