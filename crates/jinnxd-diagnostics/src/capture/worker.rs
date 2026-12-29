use super::save_guest_capture;
use jinnxd_vulkan::GameCapture;
use std::{
    io,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        mpsc::{self, SyncSender, TrySendError},
    },
    thread::{self, JoinHandle},
};

type Mailbox<T> = Arc<Mutex<Option<SyncSender<T>>>>;
type ErrorSink = Arc<dyn Fn(&Path, &io::Error) + Send + Sync>;
/// Learns once whether a submitted capture was written.
type Saved = Box<dyn FnOnce(bool) + Send>;
struct Job {
    path: PathBuf,
    capture: GameCapture,
    saved: Saved,
}
/// One active PNG write and one queued capture hold their pixels.
/// Closing the owner also closes surviving callback handles before joining.
pub struct ScreenshotWriter {
    sink: ScreenshotSink,
    worker: Option<JoinHandle<()>>,
}
#[derive(Clone)]
pub struct ScreenshotSink {
    mailbox: Mailbox<Job>,
}
impl ScreenshotWriter {
    pub fn new(on_error: ErrorSink) -> io::Result<Self> {
        let (mailbox, worker) = spawn_worker(move |job: Job| {
            let result = save_guest_capture(&job.path, &job.capture);
            if let Err(error) = &result {
                on_error(&job.path, error);
            }
            (job.saved)(result.is_ok());
        })?;
        Ok(Self {
            sink: ScreenshotSink { mailbox },
            worker: Some(worker),
        })
    }
    pub fn sink(&self) -> ScreenshotSink {
        self.sink.clone()
    }
    pub fn shutdown(&mut self) -> io::Result<()> {
        close_worker(&self.sink.mailbox, &mut self.worker)
    }
}
impl Drop for ScreenshotWriter {
    fn drop(&mut self) {
        // Explicit shutdown returns errors; Drop remains best effort.
        drop(self.shutdown());
    }
}
impl ScreenshotSink {
    /// Reject overflow without blocking the presentation loop or copying pixels.
    /// `saved` runs after the write, or at once for a capture not queued.
    pub fn submit(&self, path: PathBuf, capture: GameCapture, saved: Saved) -> io::Result<()> {
        let job = Job {
            path,
            capture,
            saved,
        };
        submit(&self.mailbox, job).map_err(|(error, job)| {
            (job.saved)(false);
            error
        })
    }
}
fn spawn_worker<T: Send + 'static>(
    mut write: impl FnMut(T) + Send + 'static,
) -> io::Result<(Mailbox<T>, JoinHandle<()>)> {
    let (sender, receiver) = mpsc::sync_channel(1);
    let worker = thread::Builder::new()
        .name("Screenshot".into())
        .spawn(move || {
            for job in receiver {
                write(job);
            }
        })?;
    Ok((Arc::new(Mutex::new(Some(sender))), worker))
}
/// A job that was not queued comes back with its error.
fn submit<T>(mailbox: &Mailbox<T>, job: T) -> Result<(), (io::Error, T)> {
    let sender = mailbox.lock().unwrap_or_else(|error| error.into_inner());
    let Some(sender) = sender.as_ref() else {
        let error = io::Error::new(io::ErrorKind::BrokenPipe, "screenshot writer is closed");
        return Err((error, job));
    };
    sender.try_send(job).map_err(|error| match error {
        TrySendError::Full(job) => (
            io::Error::new(io::ErrorKind::WouldBlock, "screenshot queue is full"),
            job,
        ),
        TrySendError::Disconnected(job) => (
            io::Error::new(io::ErrorKind::BrokenPipe, "screenshot writer has stopped"),
            job,
        ),
    })
}
fn close_worker<T>(mailbox: &Mailbox<T>, worker: &mut Option<JoinHandle<()>>) -> io::Result<()> {
    mailbox
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .take();
    if let Some(worker) = worker.take() {
        worker
            .join()
            .map_err(|_| io::Error::other("screenshot writer panicked"))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn capture_worker_retains_handles_until_writes_finish() {
        // Each job holds a clone; the strong count shows the jobs alive.
        let pixels = Arc::new(());
        let held = || Arc::strong_count(&pixels) - 1;
        let (started_tx, started_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let (mailbox, worker) = spawn_worker(move |job: Arc<()>| {
            started_tx.send(()).unwrap();
            release_rx.recv().unwrap();
            drop(job);
        })
        .unwrap();
        let surviving_handle = mailbox.clone();
        submit(&mailbox, pixels.clone())
            .map_err(|(error, _)| error)
            .unwrap();
        started_rx.recv().unwrap();
        submit(&mailbox, pixels.clone())
            .map_err(|(error, _)| error)
            .unwrap();
        assert_eq!(
            submit(&mailbox, pixels.clone()).unwrap_err().0.kind(),
            io::ErrorKind::WouldBlock
        );
        assert_eq!(held(), 2);
        release_tx.send(()).unwrap();
        started_rx.recv().unwrap();
        assert_eq!(held(), 1);
        release_tx.send(()).unwrap();
        close_worker(&mailbox, &mut Some(worker)).unwrap();
        assert_eq!(held(), 0);
        assert_eq!(
            submit(&surviving_handle, pixels.clone())
                .unwrap_err()
                .0
                .kind(),
            io::ErrorKind::BrokenPipe
        );
        assert_eq!(held(), 0);
    }
}
