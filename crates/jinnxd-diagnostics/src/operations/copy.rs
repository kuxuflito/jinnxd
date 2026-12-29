use super::{Progress, Result};
use jinnxd_filesystem::{DirectoryMode, EntryType, FileSystem, OpenMode};
use serde::Serialize;
use std::{
    fs,
    io::{self, Write},
    path::{Component, Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
};
#[derive(Default, Serialize)]
pub(super) struct CopyResult {
    pub files: u64,
    pub bytes: u64,
    pub cancelled: bool,
}
/// Streaming export uses bounded scratch; open archive files retain their backing.
/// Destination path traversal and existing symlinks are rejected before writing.
pub(super) fn export_file_system(
    source: &dyn FileSystem,
    destination: &Path,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(Progress),
) -> Result<CopyResult> {
    ensure_directory(destination)?;
    let mut pending = vec![("/".to_owned(), destination.to_owned())];
    let mut copied = CopyResult::default();
    let mut buffer = vec![0; 1024 * 1024];
    while let Some((guest, host)) = pending.pop() {
        if cancel.load(Ordering::Acquire) {
            copied.cancelled = true;
            return Ok(copied);
        }
        let mut directory = source.open_directory(&guest, DirectoryMode::ALL)?;
        loop {
            let entries = directory.read(128)?;
            if entries.is_empty() {
                break;
            }
            for entry in entries {
                if cancel.load(Ordering::Acquire) {
                    copied.cancelled = true;
                    return Ok(copied);
                }
                let name = std::str::from_utf8(&entry.name)?;
                if name.is_empty()
                    || name.contains(['/', '\\', ':'])
                    || Path::new(name)
                        .components()
                        .any(|c| !matches!(c, Component::Normal(_)))
                {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "unsafe archive export path",
                    )
                    .into());
                }
                let next_guest = format!(
                    "{}{name}",
                    if guest == "/" {
                        guest.clone()
                    } else {
                        format!("{guest}/")
                    }
                );
                let target = host.join(name);
                match entry.kind {
                    EntryType::Directory => {
                        ensure_directory(&target)?;
                        pending.push((next_guest, target));
                    }
                    EntryType::File => {
                        reject_symlink(&target)?;
                        let file = source.open_file(&next_guest, OpenMode::READ)?;
                        let size = file.size()?;
                        let mut output = fs::File::create(&target)?;
                        let mut offset = 0;
                        while offset < size {
                            if cancel.load(Ordering::Acquire) {
                                copied.cancelled = true;
                                return Ok(copied);
                            }
                            let count = (size - offset).min(buffer.len() as u64) as usize;
                            let read = file.read(i64::try_from(offset)?, &mut buffer[..count])?;
                            if read == 0 {
                                return Err(io::Error::from(io::ErrorKind::UnexpectedEof).into());
                            }
                            output.write_all(&buffer[..read])?;
                            offset += read as u64;
                            copied.bytes += read as u64;
                            progress(Progress {
                                current: offset,
                                total: Some(size),
                                path: target.clone(),
                                complete: offset == size,
                            });
                        }
                        output.flush()?;
                        copied.files += 1;
                    }
                }
            }
        }
    }
    Ok(copied)
}
fn reject_symlink(path: &Path) -> io::Result<()> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_symlink() => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "export destination contains a symlink",
        )),
        Ok(_) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}
fn ensure_directory(path: &Path) -> io::Result<()> {
    // Check every existing ancestor, including the user-selected output root.
    let mut current = PathBuf::new();
    for component in path.components() {
        current.push(component);
        reject_symlink(&current)?;
    }
    fs::create_dir_all(path)
}
