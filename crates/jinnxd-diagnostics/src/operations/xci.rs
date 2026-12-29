use super::Progress;
use serde::Serialize;
use std::{
    fs::{self, File, OpenOptions},
    io::{self, Read, Seek, SeekFrom, Write},
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
};
const BUFFER_SIZE: usize = 8 << 20;
#[derive(Clone, Copy, Serialize)]
pub(crate) struct XciInfo {
    pub key_area: bool,
    pub file_size: u64,
    pub data_size: u64,
    pub cart_size: u64,
}
impl XciInfo {
    pub(crate) fn trimmed_size(&self) -> u64 {
        self.data_size + if self.key_area { 0x1000 } else { 0 }
    }
    pub(crate) fn untrimmed_size(&self) -> u64 {
        self.cart_size + if self.key_area { 0x1000 } else { 0 }
    }
}
#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
pub enum XciOutcome {
    InvalidXciFile,
    NoTrimNecessary,
    NoUntrimPossible,
    FreeSpaceCheckFailed,
    FileIoWriteError,
    ReadOnlyFileCannotFix,
    FileSizeChanged,
    Successful,
    Cancelled,
}
#[derive(Clone, Copy, Debug)]
pub enum XciAction {
    Inspect,
    CheckPadding,
    Trim,
    Untrim,
}
#[derive(Serialize)]
pub(crate) struct XciResult {
    pub info: Option<XciInfo>,
    pub outcome: Option<XciOutcome>,
    pub padding_valid: Option<bool>,
}
pub(crate) fn inspect_xci(path: &Path) -> io::Result<XciInfo> {
    inspect(&mut File::open(path)?)
}
fn inspect(file: &mut File) -> io::Result<XciInfo> {
    let file_size = file.metadata()?.len();
    if file_size < 32 * 1024 {
        return Err(io::ErrorKind::InvalidData.into());
    }
    for offset in [0, 0x1000] {
        file.seek(SeekFrom::Start(offset + 0x100))?;
        let mut magic = [0; 4];
        file.read_exact(&mut magic)?;
        if &magic != b"HEAD" {
            continue;
        }
        file.seek(SeekFrom::Start(offset + 0x10d))?;
        let mut id = [0];
        file.read_exact(&mut id)?;
        let gb = match id[0] {
            0xfa => 1,
            0xf8 => 2,
            0xf0 => 4,
            0xe0 => 8,
            0xe1 => 16,
            0xe2 => 32,
            _ => continue,
        };
        file.seek(SeekFrom::Start(offset + 0x118))?;
        let mut records = [0; 4];
        file.read_exact(&mut records)?;
        return Ok(XciInfo {
            key_area: offset != 0,
            file_size,
            data_size: (u64::from(u32::from_le_bytes(records)) + 1) * 512,
            cart_size: gb * 952 * 1024 * 1024,
        });
    }
    Err(io::Error::new(
        io::ErrorKind::InvalidData,
        "invalid XCI header or cartridge size",
    ))
}
pub(super) fn xci_operation(
    path: &Path,
    action: XciAction,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(Progress),
) -> io::Result<XciResult> {
    run_xci(path, action, cancel, progress, ReadOnly::Repair)
}
pub(crate) enum ReadOnly {
    Repair,
    Refuse,
}
pub(crate) fn run_xci(
    path: &Path,
    action: XciAction,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(Progress),
    read_only: ReadOnly,
) -> io::Result<XciResult> {
    let info = match inspect_xci(path) {
        Ok(info) => info,
        Err(_error) if action_matches_mutation(action) => {
            return Ok(XciResult {
                info: None,
                outcome: Some(XciOutcome::InvalidXciFile),
                padding_valid: None,
            });
        }
        Err(error) => return Err(error),
    };
    let mut result = XciResult {
        info: Some(info),
        outcome: None,
        padding_valid: None,
    };
    if matches!(action, XciAction::Inspect) {
        return Ok(result);
    }
    if matches!(action, XciAction::CheckPadding | XciAction::Trim) {
        if info.file_size <= info.trimmed_size() {
            result.outcome = Some(XciOutcome::NoTrimNecessary);
            return Ok(result);
        }
        let Some(valid) = check_padding(path, info, cancel, progress)? else {
            result.outcome = Some(XciOutcome::Cancelled);
            return Ok(result);
        };
        result.padding_valid = Some(valid);
        if !valid {
            result.outcome = Some(XciOutcome::FreeSpaceCheckFailed);
            return Ok(result);
        }
        if matches!(action, XciAction::CheckPadding) {
            return Ok(result);
        }
    } else if info.file_size >= info.untrimmed_size() {
        result.outcome = Some(XciOutcome::NoUntrimPossible);
        return Ok(result);
    }
    let metadata = fs::metadata(path)?;
    if metadata.permissions().readonly() {
        if matches!(read_only, ReadOnly::Refuse) {
            result.outcome = Some(XciOutcome::ReadOnlyFileCannotFix);
            return Ok(result);
        }
        let mut permissions = metadata.permissions();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            permissions.set_mode(permissions.mode() | 0o200);
        }
        #[cfg(windows)]
        permissions.set_readonly(false);
        if fs::set_permissions(path, permissions).is_err() {
            result.outcome = Some(XciOutcome::ReadOnlyFileCannotFix);
            return Ok(result);
        }
    }
    let write = (|| -> io::Result<XciOutcome> {
        let mut file = OpenOptions::new().write(true).open(path)?;
        if file.metadata()?.len() != info.file_size {
            return Ok(XciOutcome::FileSizeChanged);
        }
        if matches!(action, XciAction::Trim) {
            // Cancellation is checked during the padding verification pass;
            // the truncation itself is not cancellable.
            file.set_len(info.trimmed_size())?;
        } else {
            file.seek(SeekFrom::End(0))?;
            let total = info.untrimmed_size() - info.file_size;
            let mut written = 0;
            let padding = vec![0xff; BUFFER_SIZE];
            while written != total {
                if cancel.load(Ordering::Acquire) {
                    progress(Progress {
                        current: written,
                        total: Some(total),
                        path: path.to_owned(),
                        complete: true,
                    });
                    return Ok(XciOutcome::Cancelled);
                }
                let count = (total - written).min(BUFFER_SIZE as u64) as usize;
                file.write_all(&padding[..count])?;
                written += count as u64;
                progress(Progress {
                    current: written,
                    total: Some(total),
                    path: path.to_owned(),
                    complete: written == total,
                });
            }
        }
        file.sync_all()?;
        Ok(XciOutcome::Successful)
    })();
    result.outcome = Some(write.unwrap_or(XciOutcome::FileIoWriteError));
    result.info = inspect_xci(path).ok();
    Ok(result)
}
fn check_padding(
    path: &Path,
    info: XciInfo,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(Progress),
) -> io::Result<Option<bool>> {
    let mut file = File::open(path)?;
    file.seek(SeekFrom::Start(info.trimmed_size()))?;
    let mut buffer = vec![0; BUFFER_SIZE];
    let mut checked = 0;
    let total = info.file_size - info.trimmed_size();
    let valid = loop {
        if cancel.load(Ordering::Acquire) {
            return Ok(None);
        }
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break true;
        }
        checked += count as u64;
        progress(Progress {
            current: checked,
            total: Some(total),
            path: path.to_owned(),
            complete: false,
        });
        if buffer[..count].iter().any(|&b| b != 0xff) {
            break false;
        }
    };
    progress(Progress {
        current: checked,
        total: Some(total),
        path: path.to_owned(),
        complete: true,
    });
    Ok(Some(valid))
}
fn action_matches_mutation(action: XciAction) -> bool {
    matches!(action, XciAction::Trim | XciAction::Untrim)
}
