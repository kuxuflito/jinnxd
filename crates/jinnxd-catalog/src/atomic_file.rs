use std::{
    fs,
    io::{self, Write},
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
};

static NEXT: AtomicU64 = AtomicU64::new(0);

/// Replaces `path` with `contents` so that readers and a crash afterwards see
/// either the old file or the complete new one. The temporary file is unique
/// per process and write, so concurrent writers never share it, and it is
/// removed when the write fails.
///
/// On Unix the parent directory is synced after the replace, so that the new
/// name survives a crash. The file is already replaced at that point. When
/// the filesystem does not support syncing a directory (EINVAL, ENOTSUP or
/// EOPNOTSUPP, ENOSYS), the write succeeds with a debug log; any other sync
/// error is returned even though the file has been replaced.
pub fn write_file_atomically(path: &Path, contents: &[u8]) -> io::Result<()> {
    write_with_directory_sync(path, |file| file.write_all(contents), sync_directory)
}
/// [`write_file_atomically`] with the contents written by `write`, for
/// contents produced as a stream. An error from `write` removes the
/// temporary file and leaves `path` unchanged.
pub(crate) fn write_file_atomically_with<E: From<io::Error>>(
    path: &Path,
    write: impl FnOnce(&mut fs::File) -> Result<(), E>,
) -> Result<(), E> {
    write_with_directory_sync(path, write, sync_directory)
}
fn write_with_directory_sync<E: From<io::Error>>(
    path: &Path,
    write: impl FnOnce(&mut fs::File) -> Result<(), E>,
    sync_parent: impl FnOnce(&Path) -> io::Result<()>,
) -> Result<(), E> {
    let parent = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    fs::create_dir_all(parent)?;
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let temp = parent.join(format!(
        ".{name}-{}-{}.tmp",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let result = (|| {
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp)?;
        write(&mut file)?;
        file.sync_all()?;
        drop(file);
        Ok(replace(&temp, path)?)
    })();
    if result.is_err() {
        // Cleanup must not replace the write or replacement failure.
        drop(fs::remove_file(temp));
        return result;
    }
    match sync_parent(parent) {
        Err(error) if directory_sync_unsupported(&error) => {
            log::debug!(
                target: "Application",
                "Replaced {} without syncing {}: {error}",
                path.display(),
                parent.display()
            );
            Ok(())
        }
        result => Ok(result?),
    }
}
#[cfg(unix)]
fn sync_directory(directory: &Path) -> io::Result<()> {
    fs::File::open(directory)?.sync_all()
}
#[cfg(unix)]
fn directory_sync_unsupported(error: &io::Error) -> bool {
    // ENOTSUP and EOPNOTSUPP are the same value on Linux but not on macOS.
    let unsupported = [libc::EINVAL, libc::ENOTSUP, libc::EOPNOTSUPP, libc::ENOSYS];
    error
        .raw_os_error()
        .is_some_and(|code| unsupported.contains(&code))
}
#[cfg(not(unix))]
fn sync_directory(_: &Path) -> io::Result<()> {
    Ok(())
}
#[cfg(not(unix))]
fn directory_sync_unsupported(_: &io::Error) -> bool {
    false
}
#[cfg(not(windows))]
fn replace(source: &Path, destination: &Path) -> io::Result<()> {
    fs::rename(source, destination)
}
/// `MoveFileExW` with `MOVEFILE_WRITE_THROUGH` is the Windows counterpart of
/// the directory sync: it returns after the move is on disk. `fs::rename`
/// does not request write-through, so it is not used here.
#[cfg(windows)]
fn replace(source: &Path, destination: &Path) -> io::Result<()> {
    use windows_sys::Win32::Storage::FileSystem::{
        MOVEFILE_REPLACE_EXISTING, MOVEFILE_WRITE_THROUGH, MoveFileExW,
    };
    let a = win32_path(source)?;
    let b = win32_path(destination)?;
    // SAFETY: both paths are owned NUL-terminated UTF-16 buffers valid for
    // this call; MoveFileExW retains no pointer.
    if unsafe {
        MoveFileExW(
            a.as_ptr(),
            b.as_ptr(),
            MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
        )
    } == 0
    {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}
/// The NUL-terminated verbatim form of `path`, which the Win32 file API does
/// not limit to MAX_PATH. Verbatim paths skip the API's normalization, so the
/// path is made absolute and normalized first (`GetFullPathNameW`).
#[cfg(windows)]
fn win32_path(path: &Path) -> io::Result<Vec<u16>> {
    use std::os::windows::ffi::OsStrExt;
    let absolute: Vec<u16> = std::path::absolute(path)?
        .as_os_str()
        .encode_wide()
        .collect();
    if absolute.contains(&0) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "path contains a NUL character",
        ));
    }
    let mut path = verbatim(&absolute);
    path.push(0);
    Ok(path)
}
/// `C:\a` becomes `\\?\C:\a` and `\\server\share\a` becomes
/// `\\?\UNC\server\share\a`. Paths already in the `\\?\`, `\\.\` or `\??\`
/// namespace are kept.
#[cfg(windows)]
fn verbatim(absolute: &[u16]) -> Vec<u16> {
    let utf16 = |text: &str| text.encode_utf16().collect::<Vec<u16>>();
    let has_prefix = |prefix: &str| absolute.starts_with(&utf16(prefix));
    let (prefix, rest) = if has_prefix(r"\\?\") || has_prefix(r"\\.\") || has_prefix(r"\??\") {
        ("", absolute)
    } else if has_prefix(r"\\") {
        (r"\\?\UNC\", &absolute[2..])
    } else {
        (r"\\?\", absolute)
    };
    let mut path = utf16(prefix);
    path.extend_from_slice(rest);
    path
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Directory(std::path::PathBuf);
    impl Directory {
        fn new() -> Self {
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../target/tmp")
                .join(format!(
                    "atomic-file-{}-{}",
                    std::process::id(),
                    NEXT.fetch_add(1, Ordering::Relaxed)
                ));
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }
    impl Drop for Directory {
        fn drop(&mut self) {
            drop(fs::remove_dir_all(&self.0));
        }
    }

    /// The file is replaced before the directory sync, so a filesystem that
    /// cannot sync directories still completes the write.
    #[cfg(unix)]
    #[test]
    fn unsupported_directory_sync_keeps_completed_replace() {
        let directory = Directory::new();
        let path = directory.0.join("Profiles.json");
        fs::write(&path, b"old").unwrap();
        for errno in [libc::EINVAL, libc::ENOTSUP, libc::EOPNOTSUPP, libc::ENOSYS] {
            let unsupported = |_: &Path| Err(io::Error::from_raw_os_error(errno));
            write_with_directory_sync(&path, |file| file.write_all(b"new"), unsupported).unwrap();
            assert_eq!(fs::read(&path).unwrap(), b"new");
            fs::write(&path, b"old").unwrap();
        }
        let failed = |_: &Path| Err(io::Error::from_raw_os_error(libc::EIO));
        let error: io::Error =
            write_with_directory_sync(&path, |file| file.write_all(b"new"), failed).unwrap_err();
        assert_eq!(error.raw_os_error(), Some(libc::EIO));
        assert_eq!(fs::read(&path).unwrap(), b"new");
        assert_eq!(fs::read_dir(&directory.0).unwrap().count(), 1);
    }

    #[cfg(windows)]
    #[test]
    fn windows_replace_paths_are_verbatim() {
        let convert = |path: &str| {
            let path: Vec<u16> = path.encode_utf16().collect();
            String::from_utf16(&verbatim(&path)).unwrap()
        };
        let long = format!(r"C:\{}\Profiles.json", "d".repeat(300));
        assert_eq!(convert(&long), format!(r"\\?\{long}"));
        assert_eq!(convert(r"\\server\share\a"), r"\\?\UNC\server\share\a");
        for kept in [
            r"\\?\C:\a",
            r"\\?\UNC\server\share\a",
            r"\\.\pipe\a",
            r"\??\C:\a",
        ] {
            assert_eq!(convert(kept), kept);
        }
    }

    /// Windows limits paths without the verbatim prefix to MAX_PATH unless the
    /// process opts into long paths. Wine does not enforce that limit, so this
    /// test also passes there without the prefix.
    #[cfg(windows)]
    #[test]
    fn replace_succeeds_beyond_max_path() {
        let directory = Directory::new();
        let mut parent = directory.0.clone();
        for _ in 0..4 {
            parent.push("d".repeat(80));
        }
        let path = parent.join("Profiles.json");
        write_file_atomically(&path, b"old").unwrap();
        write_file_atomically(&path, b"new").unwrap();
        assert!(path.as_os_str().len() > 260);
        assert_eq!(fs::read(&path).unwrap(), b"new");
    }
}
