use super::*;
use jinnxd_content::nup::{NupArchive, NupError};
use jinnxd_diagnostics::game_tools::{TrimAction, TrimStatus};
use std::{fs, path::Path};

pub(super) enum FileResult {
    Done {
        changed: bool,
        notice: Option<String>,
    },
    Running,
    Failed {
        message: String,
        changed: bool,
    },
}
impl FileResult {
    pub(super) fn error(&self) -> Option<&str> {
        match self {
            Self::Done { .. } => None,
            Self::Running => Some(STOP_FIRST),
            Self::Failed { message, .. } => Some(message),
        }
    }
    pub(super) fn notice(&self) -> Option<&str> {
        match self {
            Self::Done { notice, .. } => notice.as_deref(),
            Self::Running | Self::Failed { .. } => None,
        }
    }
    pub(super) fn changed(&self) -> bool {
        match self {
            Self::Done { changed, .. } | Self::Failed { changed, .. } => *changed,
            Self::Running => false,
        }
    }
}
pub(super) fn start(
    job: &mut Job,
    games: PathBuf,
    resources: Arc<Resources>,
    send: SyncSender<Report>,
    refusal: Option<String>,
    record_error: Option<String>,
) -> std::io::Result<JoinHandle<()>> {
    let id = job.id;
    let files = job.files.clone();
    let refresh = job.refresh.clone();
    let batch = job.batch;
    let task = job.task;
    let stop = job.stop.clone();
    let hold = job.hold.take();
    thread::Builder::new().name("game-tools".into()).spawn(move || {
        let mut hold = hold;
        let total = files.len();
        let mut completed = 0;
        for (index, entry) in files.into_iter().enumerate() {
            if batch && stop.load(Ordering::Acquire) { break; }
            if send.send(Report::Progress { job: id, index, fraction: 0. }).is_err() { break; }
            let target = Target::new(entry.application_id, &entry.path);
            let mut result = if target.as_ref().map_or(true, |target| resources.playing(target)) {
                FileResult::Running
            } else if let Some(error) = &refusal {
                FileResult::Failed { message: error.clone(), changed: false }
            } else {
                execute(&entry, task, &games, &stop, &mut |fraction| {
                    drop(send.send(Report::Progress { job: id, index, fraction }));
                })
            };
            if let Some(error) = &record_error && matches!(result, FileResult::Done { .. }) {
                result = FileResult::Failed { message: error.clone(), changed: false };
            }
            if let Some(error) = result.error() {
                log::warn!(target: "Application", "Game tool {task:?} on {}: {error}", entry.path.display());
            }
            if let (Some(hold), Ok(target)) = (&mut hold, &target) { hold.release(target); }
            let facts = Box::new(Facts::read(entry, &games, !batch));
            if send.send(Report::FileDone { job: id, index, result, facts }).is_err() { break; }
            completed += 1;
        }
        if batch && completed == total {
            drop(send.send(Report::Progress { job: id, index: total, fraction: 0. }));
        }
        let facts = refresh.into_iter().map(|entry| Facts::read(entry, &games, false)).collect();
        drop(hold);
        drop(send.send(Report::Finished { job: id, facts }));
    })
}
fn execute(
    entry: &Entry,
    task: GameToolsTask,
    games: &Path,
    stop: &AtomicBool,
    progress: &mut dyn FnMut(f64),
) -> FileResult {
    if task == GameToolsTask::VerifyPackage {
        return verify_package(&entry.path, stop, progress);
    }
    let part = match task {
        GameToolsTask::ClearCpu => Some(CachePart::Cpu),
        GameToolsTask::ClearShaders => Some(CachePart::Shader),
        GameToolsTask::ClearDecompressed => Some(CachePart::Decompressed),
        _ => None,
    };
    if let Some(part) = part {
        return match files::clear_cache(games, base_title(entry.application_id), part) {
            Ok(()) => FileResult::Done {
                changed: false,
                notice: None,
            },
            Err(error) => {
                log::warn!(target: "Application", "Couldn't clear cache for {:016x}: {error}", entry.application_id);
                FileResult::Failed {
                    message: CLEAR_FAILED.into(),
                    changed: false,
                }
            }
        };
    }
    let mut last_percent = None;
    let result = files::run(
        &entry.path,
        if task == GameToolsTask::Trim {
            TrimAction::Trim
        } else {
            TrimAction::Untrim
        },
        &mut |fraction| {
            let percent = (fraction.clamp(0., 1.) * 100.) as u32;
            if last_percent != Some(percent) {
                last_percent = Some(percent);
                progress(fraction);
            }
        },
    );
    if result.status == TrimStatus::Done {
        return FileResult::Done {
            changed: result.changed,
            notice: None,
        };
    }
    log::warn!(target: "Application", "Cartridge {}: {:?} ({:?})", entry.path.display(), result.status, result.outcome);
    let error = match result.status {
        TrimStatus::ReadOnly => "The file is read-only.",
        TrimStatus::NotEnoughSpace => "Not enough space.",
        _ => TRIM_FAILED,
    };
    FileResult::Failed {
        message: error.into(),
        changed: result.changed,
    }
}

/// The bytes of every file in the NUP package at `path`.
fn nup_total_bytes(path: &Path) -> std::result::Result<u64, NupError> {
    let archive = NupArchive::open(fs::File::open(path)?)?;
    let mut pending: Vec<_> = archive.packages().iter().map(|pkg| pkg.root).collect();
    let mut total = 0u64;
    while let Some(node) = pending.pop() {
        if let Some(children) = archive.children(node) {
            pending.extend_from_slice(children);
        } else if let Some(size) = archive.entry(node).and_then(|entry| entry.size) {
            total = total.saturating_add(size);
        }
    }
    Ok(total)
}

fn verify_package(path: &Path, stop: &AtomicBool, progress: &mut dyn FnMut(f64)) -> FileResult {
    // Verification reads the package again and reports its own failure; the
    // size only drives the progress bar.
    let total_bytes = nup_total_bytes(path).unwrap_or_else(|error| {
        log::warn!(target: "Application", "Couldn't measure package {}: {error}", path.display());
        0
    });
    let mut completed_bytes = 0u64;
    let mut current_path = String::new();
    let mut current_total = 0u64;
    let mut last_percent = None;
    let result = jinnxd_catalog::verify_nup(path, stop, &mut |step| {
        if current_path != step.path {
            completed_bytes = completed_bytes.saturating_add(current_total);
            current_path.clear();
            current_path.push_str(step.path);
            current_total = step.total;
        }
        if total_bytes > 0 {
            let done = completed_bytes.saturating_add(step.current);
            let fraction = (done as f64 / total_bytes as f64).clamp(0., 1.);
            let percent = (fraction * 100.) as u32;
            if last_percent != Some(percent) {
                last_percent = Some(percent);
                progress(fraction);
            }
        }
    });
    match result {
        Ok(report) if report.cancelled => FileResult::Done {
            changed: false,
            notice: Some("Verification stopped.".into()),
        },
        Ok(report) if report.failures.is_empty() => {
            let noun = if report.files == 1 { "file" } else { "files" };
            FileResult::Done {
                changed: false,
                notice: Some(format!(
                    "Verified {} {noun}. No problems found.",
                    report.files
                )),
            }
        }
        Ok(report) => {
            let count = report.failures.len();
            let noun = if count == 1 { "file" } else { "files" };
            let first = &report.failures[0].path;
            FileResult::Failed {
                message: format!("{count} {noun} failed verification (first: {first})."),
                changed: false,
            }
        }
        Err(error) => {
            log::warn!(target: "Application", "Couldn't verify package {}: {error}", path.display());
            FileResult::Failed {
                message: VERIFY_FAILED.into(),
                changed: false,
            }
        }
    }
}
