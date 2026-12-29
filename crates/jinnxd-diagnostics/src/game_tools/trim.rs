use crate::operations::{
    XciAction,
    xci::{ReadOnly, XciOutcome, inspect_xci, run_xci},
};
use jinnxd_filesystem::HostFileSystem;
use std::{
    fs::{self, OpenOptions},
    io::{self, Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
};

#[derive(Clone, Copy, Debug, Default)]
pub struct TrimInfo {
    pub can_trim: bool,
    pub can_untrim: bool,
    pub bytes_freed: u64,
    pub file_size: u64,
    pub read_only: bool,
}
#[derive(Clone, Copy, Debug)]
pub enum TrimAction {
    Trim,
    Untrim,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrimStatus {
    Done,
    ReadOnly,
    NotEnoughSpace,
    Failed,
}
#[derive(Clone, Copy, Debug)]
pub struct TrimResult {
    pub status: TrimStatus,
    pub outcome: Option<XciOutcome>,
    pub changed: bool,
}

pub fn inspect(path: &Path) -> io::Result<TrimInfo> {
    let target = target(path)?;
    let metadata = fs::metadata(&target)?;
    let read_only = metadata.permissions().readonly();
    let info = match inspect_xci(&target) {
        Ok(info) => info,
        Err(error) if error.kind() == io::ErrorKind::InvalidData => {
            return Ok(TrimInfo {
                file_size: metadata.len(),
                read_only,
                ..Default::default()
            });
        }
        Err(error) => return Err(error),
    };
    Ok(TrimInfo {
        can_trim: info.file_size > info.trimmed_size(),
        can_untrim: info.file_size < info.untrimmed_size(),
        bytes_freed: info.file_size.saturating_sub(info.trimmed_size()),
        file_size: info.file_size,
        read_only,
    })
}

/// Runs one complete file operation; a batch stops between calls.
pub fn run(path: &Path, action: TrimAction, report: &mut dyn FnMut(f64)) -> TrimResult {
    let mut result = TrimResult {
        status: TrimStatus::Failed,
        outcome: None,
        changed: false,
    };
    let before = (|| {
        let target = target(path)?;
        let metadata = fs::metadata(&target)?;
        Ok::<_, io::Error>((target, metadata))
    })();
    let (target, before) = match before {
        Ok(before) => before,
        Err(error) => {
            log::warn!(target: "Application", "Couldn't inspect cartridge {}: {error}", path.display());
            result.outcome = Some(XciOutcome::InvalidXciFile);
            return result;
        }
    };
    if before.permissions().readonly() {
        result.status = TrimStatus::ReadOnly;
        return result;
    }
    let original_length = before.len();
    let needed = if matches!(action, TrimAction::Untrim) {
        inspect_xci(&target)
            .map(|info| info.untrimmed_size().saturating_sub(original_length))
            .unwrap_or(0)
    } else {
        0
    };
    if insufficient_space(&target, needed) {
        result.status = TrimStatus::NotEnoughSpace;
        return result;
    }
    let outcome = execute(&target, action, report);
    if matches!(action, TrimAction::Untrim)
        && matches!(
            outcome,
            XciOutcome::FileIoWriteError | XciOutcome::Cancelled
        )
        && let Err(error) = rollback_padding(&target, original_length)
    {
        log::warn!(target: "Application", "Couldn't remove partial cartridge padding {}: {error}", target.display());
    }
    result.changed = fs::metadata(&target).is_ok_and(|metadata| metadata.len() != original_length);
    result.outcome = Some(outcome);
    result.status = match outcome {
        XciOutcome::Successful => {
            report(1.0);
            TrimStatus::Done
        }
        XciOutcome::ReadOnlyFileCannotFix => TrimStatus::ReadOnly,
        _ if insufficient_space(&target, needed) => TrimStatus::NotEnoughSpace,
        _ => TrimStatus::Failed,
    };
    result
}

fn execute(path: &Path, action: TrimAction, report: &mut dyn FnMut(f64)) -> XciOutcome {
    let mut last = -1.0;
    let result = run_xci(
        path,
        match action {
            TrimAction::Trim => XciAction::Trim,
            TrimAction::Untrim => XciAction::Untrim,
        },
        &AtomicBool::new(false),
        &mut |progress| {
            if !progress.complete {
                let fraction = progress
                    .total
                    .filter(|&total| total > 0)
                    .map_or(0.0, |total| progress.current as f64 / total as f64)
                    .clamp(0.0, 1.0);
                if fraction > last {
                    last = fraction;
                    report(fraction);
                }
            }
        },
        ReadOnly::Refuse,
    );
    match result {
        Ok(result) => result.outcome.expect("a file mutation has an outcome"),
        Err(error) => {
            log::warn!(target: "Application", "Couldn't change cartridge {}: {error}", path.display());
            XciOutcome::FileIoWriteError
        }
    }
}

fn target(path: &Path) -> io::Result<PathBuf> {
    if !path
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("xci"))
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Not an XCI file",
        ));
    }
    fs::canonicalize(path)
}

fn insufficient_space(target: &Path, needed: u64) -> bool {
    needed > 0
        && target
            .parent()
            .and_then(|folder| HostFileSystem::open(folder, false).ok())
            .and_then(|filesystem| filesystem.space("/").ok())
            .is_some_and(|(free, _)| free < needed)
}

fn rollback_padding(path: &Path, original_length: u64) -> io::Result<()> {
    let mut file = OpenOptions::new().read(true).write(true).open(path)?;
    if file.metadata()?.len() <= original_length {
        return Ok(());
    }
    file.seek(SeekFrom::Start(original_length))?;
    let mut buffer = vec![0; 1 << 20];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        if buffer[..count].iter().any(|&byte| byte != 0xff) {
            log::warn!(target: "Application", "Keeping cartridge tail that contains data: {}", path.display());
            return Ok(());
        }
    }
    file.set_len(original_length)?;
    file.sync_all()
}
