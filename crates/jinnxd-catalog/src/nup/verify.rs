//! The integrity check that reads skip: every file decoded and compared with its SHA-256.
use crate::{CatalogError, Result};
use jinnxd_content::nup::{NupArchive, NupError};
use std::{
    fs,
    io::{self, Write},
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
};

/// A file that failed to decode or whose contents differ from its SHA-256.
#[derive(Debug)]
pub struct NupFileFailure {
    /// The package's title ID and version, then the file's path in the package.
    pub path: String,
    pub error: NupError,
}
#[derive(Debug)]
pub struct NupVerification {
    /// Files checked, including the failures.
    pub files: u64,
    pub failures: Vec<NupFileFailure>,
    /// Cancellation stopped the check before the last file was checked.
    pub cancelled: bool,
}

/// How far the check of one file has got.
#[derive(Clone, Copy, Debug)]
pub struct NupProgress<'a> {
    pub path: &'a str,
    /// Decoded bytes checked so far.
    pub current: u64,
    /// The file's decoded size.
    pub total: u64,
}

/// Decodes every file of the NUP archive at `path` and checks its SHA-256, reporting each
/// decoded chunk to `progress` and stopping within a file once `cancel` is set. A file that
/// cannot be read is a failure, not an error.
///
/// # Errors
/// Returns the errors of opening the file and the archive.
pub fn verify_nup(
    path: &Path,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(NupProgress<'_>),
) -> Result<NupVerification> {
    let mut archive = NupArchive::open(fs::File::open(path)?)?;
    let mut pending: Vec<_> = archive
        .packages()
        .iter()
        .rev()
        .map(|package| {
            (
                format!("{:016x} v{}", package.title_id, package.version),
                package.root,
            )
        })
        .collect();
    let mut report = NupVerification {
        files: 0,
        failures: Vec::new(),
        cancelled: false,
    };
    while let Some((path, node)) = pending.pop() {
        if let Some(children) = archive.children(node) {
            for &child in children.iter().rev() {
                let name = archive
                    .entry(child)
                    .ok_or(CatalogError::UnsupportedInput)?
                    .name;
                pending.push((format!("{path}/{name}"), child));
            }
            continue;
        }
        let total = archive
            .entry(node)
            .and_then(|entry| entry.size)
            .ok_or(CatalogError::UnsupportedInput)?;
        let mut checked = Checked {
            cancel,
            progress: &mut *progress,
            path: &path,
            current: 0,
            total,
        };
        let result = archive.copy_verified(node, &mut checked);
        // Cancellation surfaces as the destination's write error, which is not a failure of
        // the file.
        if cancel.load(Ordering::Acquire) {
            report.cancelled = true;
            break;
        }
        if total == 0 {
            progress(NupProgress {
                path: &path,
                current: 0,
                total,
            });
        }
        report.files += 1;
        if let Err(error) = result {
            report.failures.push(NupFileFailure { path, error });
        }
    }
    Ok(report)
}

/// The destination of a checked file: it reports progress and fails once `cancel` is set.
struct Checked<'a> {
    cancel: &'a AtomicBool,
    progress: &'a mut dyn FnMut(NupProgress<'_>),
    path: &'a str,
    current: u64,
    total: u64,
}
impl Write for Checked<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if self.cancel.load(Ordering::Acquire) {
            return Err(io::Error::other("NUP verification cancelled"));
        }
        self.current += bytes.len() as u64;
        (self.progress)(NupProgress {
            path: self.path,
            current: self.current,
            total: self.total,
        });
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
