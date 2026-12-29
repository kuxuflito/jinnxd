//! The startup check that the data folder can be written, before anything
//! writes to it, and the message that holds the start until it can.
use super::worker::{Output, Work};
use jinnxd_host::frontend::services::{
    Command, DataFolderAnswer, DataFolderMessage, Event, Services,
};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    sync::mpsc::{Receiver, RecvTimeoutError},
    time::Duration,
};

/// Creates the folder when it is missing, then writes a probe file in it
/// and deletes it. False when any step fails: a read-only or full disk,
/// missing rights, a file in the way.
pub(super) fn writable(folder: &Path) -> bool {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let probe = folder.join(format!(".write-check-{}-{stamp}", std::process::id()));
    let written = fs::create_dir_all(folder).and_then(|()| {
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&probe)?;
        file.write_all(&[0])?;
        file.sync_all()
    });
    let removed = fs::remove_file(&probe);
    written.is_ok() && removed.is_ok()
}

/// How the data-folder message ended.
pub(super) enum Gate {
    /// A Retry found the folder writable; the controller service installed
    /// meanwhile comes with it.
    Passed(Option<Services>),
    /// Quit, or the frontend closed.
    Ended,
}

/// Shows the message naming `folder` and answers Retry and Quit until the
/// folder can be written. Other work waits for the start: commands are
/// dropped and launches refused.
pub(super) fn hold(folder: PathBuf, receive: &Receiver<Work>, output: &Output) -> Gate {
    let mut controllers = None;
    output.deliver(Event::DataFolder(Some(DataFolderMessage {
        folder: folder.clone(),
        retry_failed: false,
    })));
    while !output.closed() {
        match receive.recv_timeout(Duration::from_millis(20)) {
            Ok(Work::Command(Command::DataFolder(DataFolderAnswer::Retry))) => {
                if writable(&folder) {
                    output.deliver(Event::DataFolder(None));
                    return Gate::Passed(controllers);
                }
                output.deliver(Event::DataFolder(Some(DataFolderMessage {
                    folder: folder.clone(),
                    retry_failed: true,
                })));
            }
            Ok(Work::Command(Command::DataFolder(DataFolderAnswer::Quit))) => {
                output.deliver(Event::Quit);
                return Gate::Ended;
            }
            Ok(Work::Controllers(port)) => controllers = Some(port),
            Ok(Work::Launch { reply, .. }) => {
                // A requester that stopped waiting no longer needs the answer.
                drop(reply.send(Err("Couldn't write to the data folder.".into())));
            }
            Ok(Work::Command(_)) | Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => break,
        }
    }
    Gate::Ended
}
