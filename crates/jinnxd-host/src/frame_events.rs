//! Optional process-wide timestamps for unique guest presentations.
use std::{
    fs::OpenOptions,
    io::{self, BufWriter, Write},
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, SyncSender, TrySendError},
    },
    thread::{self, JoinHandle},
};

const CAPACITY: usize = 8192;
#[derive(Debug)]
enum Message {
    Frame(u64),
    Finish(Completion),
}

/// Bounded delivery from the presentation thread to the file writer.
#[derive(Clone, Debug)]
pub struct FrameEventSink {
    sender: SyncSender<Message>,
    failed: Arc<AtomicBool>,
}
impl FrameEventSink {
    /// Called only after a new guest frame was successfully presented. No file
    /// access, serialization or waiting for the writer occurs on this path.
    pub(crate) fn record(&self) -> io::Result<()> {
        if self.failed.load(Ordering::Acquire) {
            return Err(io::Error::other("frame event stream has failed"));
        }
        let timestamp = monotonic_ns().inspect_err(|_| {
            self.failed.store(true, Ordering::Release);
        })?;
        match self.sender.try_send(Message::Frame(timestamp)) {
            Ok(()) => Ok(()),
            Err(error) => {
                self.failed.store(true, Ordering::Release);
                Err(match error {
                    TrySendError::Full(_) => io::Error::new(
                        io::ErrorKind::WouldBlock,
                        "frame event queue overflow; telemetry is incomplete",
                    ),
                    TrySendError::Disconnected(_) => {
                        io::Error::new(io::ErrorKind::BrokenPipe, "frame event writer disconnected")
                    }
                })
            }
        }
    }
}

/// Owns one optional event file across the application process.
#[derive(Debug)]
pub struct FrameEventWriter {
    sink: FrameEventSink,
    worker: Option<JoinHandle<io::Result<()>>>,
}
/// Whether the application completed its shutdown successfully.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Completion {
    Clean,
    Incomplete,
}

impl FrameEventWriter {
    /// Creates a fresh event file without replacing existing evidence.
    ///
    /// # Errors
    /// Returns file, clock, initial header or worker startup errors.
    pub fn open(path: &Path) -> io::Result<Self> {
        // Never append to or replace another run's evidence.
        let file = OpenOptions::new().write(true).create_new(true).open(path)?;
        Self::with_writer(file)
    }
    fn with_writer(writer: impl Write + Send + 'static) -> io::Result<Self> {
        let clock = clock_name()?;
        // Check clock availability before the runtime starts producing frames.
        monotonic_ns()?;
        let mut writer = BufWriter::with_capacity(64 * 1024, writer);
        writeln!(
            writer,
            "{{\"event\":\"header\",\"version\":1,\"clock\":\"{clock}\",\"source\":\"guest_present\",\"pid\":{}}}",
            std::process::id()
        )?;
        writer.flush()?;
        let (sender, receiver) = mpsc::sync_channel(CAPACITY);
        let failed = Arc::new(AtomicBool::new(false));
        let worker_failed = failed.clone();
        let worker = thread::Builder::new().name("frame-events".into()).spawn(move || {
            let result = (|| {
                let mut frames = 0u64;
                while let Ok(message) = receiver.recv() {
                    match message {
                        Message::Frame(timestamp) => {
                            frames = frames.checked_add(1).ok_or_else(|| io::Error::other("frame count overflow"))?;
                            writeln!(writer, "{{\"event\":\"guest_frame\",\"monotonic_ns\":{timestamp},\"frame\":{frames}}}")?;
                        }
                        Message::Finish(completion) => {
                            let complete = completion == Completion::Clean && !worker_failed.load(Ordering::Acquire);
                            // A false footer is explicit failure evidence. A missing footer
                            // means an interrupted process or a failed writer.
                            writeln!(writer, "{{\"event\":\"footer\",\"frames\":{frames},\"lost_events\":{},\"complete\":{complete}}}", if worker_failed.load(Ordering::Acquire) { "null" } else { "0" })?;
                            writer.flush()?;
                            return if complete { Ok(()) } else { Err(io::Error::other("frame event stream did not finish cleanly")) };
                        }
                    }
                }
                Err(io::Error::other("frame event writer closed without completion"))
            })();
            if result.is_err() { worker_failed.store(true, Ordering::Release); }
            result
        })?;
        Ok(Self {
            sink: FrameEventSink { sender, failed },
            worker: Some(worker),
        })
    }
    /// Returns a producer for guest presentations in any session.
    pub fn sink(&self) -> FrameEventSink {
        self.sink.clone()
    }
    /// Drain pending rows and wait for the final flush. Call after all guest
    /// sessions stop; completion must also reflect application shutdown errors.
    ///
    /// # Errors
    /// Returns an error for incomplete shutdown, writer failure or worker panic.
    pub fn finish(&mut self, completion: Completion) -> io::Result<()> {
        let Some(worker) = self.worker.take() else {
            return Ok(());
        };
        let sent = self.sink.sender.send(Message::Finish(completion));
        let result = worker
            .join()
            .map_err(|_| io::Error::other("frame event writer panicked"))?;
        result?;
        sent.map_err(|_| io::Error::other("frame event writer disconnected"))
    }
}
impl Drop for FrameEventWriter {
    fn drop(&mut self) {
        // Explicit finish reports I/O errors. During unwinding, request an
        // incomplete footer without waiting on file I/O or a full queue.
        if self.worker.is_some()
            && self
                .sink
                .sender
                .try_send(Message::Finish(Completion::Incomplete))
                .is_err()
        {
            self.sink.failed.store(true, Ordering::Release);
        }
    }
}

#[cfg(target_os = "linux")]
fn clock_name() -> io::Result<&'static str> {
    Ok("CLOCK_MONOTONIC")
}
#[cfg(target_os = "linux")]
fn monotonic_ns() -> io::Result<u64> {
    let mut value = std::mem::MaybeUninit::<libc::timespec>::uninit();
    // CLOCK_MONOTONIC is process-independent, matching Python monotonic_ns.
    // SAFETY: value is writable storage for one correctly aligned timespec.
    if unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, value.as_mut_ptr()) } != 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: successful clock_gettime initializes the complete timespec.
    let value = unsafe { value.assume_init() };
    let seconds =
        u64::try_from(value.tv_sec).map_err(|_| io::Error::other("negative monotonic clock"))?;
    seconds
        .checked_mul(1_000_000_000)
        .and_then(|ns| ns.checked_add(value.tv_nsec as u64))
        .ok_or_else(|| io::Error::other("monotonic timestamp overflow"))
}
#[cfg(target_os = "windows")]
fn clock_name() -> io::Result<&'static str> {
    Ok("QueryPerformanceCounter")
}
#[cfg(target_os = "windows")]
fn monotonic_ns() -> io::Result<u64> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn QueryPerformanceCounter(value: *mut i64) -> i32;
        fn QueryPerformanceFrequency(value: *mut i64) -> i32;
    }
    static FREQUENCY: std::sync::OnceLock<i64> = std::sync::OnceLock::new();
    let frequency = *FREQUENCY.get_or_init(|| {
        let mut frequency = 0;
        // SAFETY: frequency points to initialized writable i64 storage.
        if unsafe { QueryPerformanceFrequency(&mut frequency) } == 0 {
            0
        } else {
            frequency
        }
    });
    let mut counter = 0i64;
    // SAFETY: counter points to initialized writable i64 storage.
    if unsafe { QueryPerformanceCounter(&mut counter) } == 0 {
        return Err(io::Error::last_os_error());
    }
    if counter < 0 || frequency <= 0 {
        return Err(io::Error::other("invalid performance counter"));
    }
    u64::try_from(counter as u128 * 1_000_000_000 / frequency as u128)
        .map_err(|_| io::Error::other("performance counter overflow"))
}
#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn clock_name() -> io::Result<&'static str> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "frame event clock is supported on Linux and Windows",
    ))
}
#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn monotonic_ns() -> io::Result<u64> {
    clock_name().map(|_| 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    #[derive(Clone, Default)]
    struct Memory(Arc<Mutex<Vec<u8>>>);
    impl Write for Memory {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    #[test]
    fn frames_are_ordered_and_completion_drains_the_writer() {
        let memory = Memory::default();
        let mut writer = FrameEventWriter::with_writer(memory.clone()).unwrap();
        let sink = writer.sink();
        let before = monotonic_ns().unwrap();
        sink.record().unwrap();
        sink.clone().record().unwrap();
        let after = monotonic_ns().unwrap();
        writer.finish(Completion::Clean).unwrap();
        let bytes = memory.0.lock().unwrap();
        let rows: Vec<serde_json::Value> = std::str::from_utf8(&bytes)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(rows.len(), 4);
        assert_eq!(rows[0]["source"], "guest_present");
        assert_eq!(rows[0]["version"], 1);
        for (index, row) in rows[1..3].iter().enumerate() {
            assert_eq!(row["event"], "guest_frame");
            assert_eq!(row["frame"], index + 1);
            assert!((before..=after).contains(&row["monotonic_ns"].as_u64().unwrap()));
        }
        assert!(
            rows[2]["monotonic_ns"].as_u64().unwrap() >= rows[1]["monotonic_ns"].as_u64().unwrap()
        );
        assert_eq!(rows[3]["frames"], 2);
        assert_eq!(rows[3]["lost_events"], 0);
        assert_eq!(rows[3]["complete"], true);
        assert!(sink.record().is_err());
    }
    #[test]
    fn incomplete_shutdown_is_not_accepted() {
        let memory = Memory::default();
        let mut writer = FrameEventWriter::with_writer(memory.clone()).unwrap();
        writer.sink().record().unwrap();
        assert!(writer.finish(Completion::Incomplete).is_err());
        let bytes = memory.0.lock().unwrap();
        let last: serde_json::Value =
            serde_json::from_str(std::str::from_utf8(&bytes).unwrap().lines().last().unwrap())
                .unwrap();
        assert_eq!(last["complete"], false);
    }
    #[test]
    fn queue_overflow_fails_instead_of_losing_frames_silently() {
        let (sender, _receiver) = mpsc::sync_channel(1);
        let sink = FrameEventSink {
            sender,
            failed: Arc::new(AtomicBool::new(false)),
        };
        sink.record().unwrap();
        assert_eq!(sink.record().unwrap_err().kind(), io::ErrorKind::WouldBlock);
        assert!(sink.record().is_err());
    }
    #[test]
    fn existing_file_is_preserved() {
        let path = std::env::temp_dir().join(format!("jinnxd-frame-events-{}", std::process::id()));
        std::fs::write(&path, b"existing evidence").unwrap();
        assert!(FrameEventWriter::open(&path).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), b"existing evidence");
        std::fs::remove_file(path).unwrap();
    }
    #[test]
    fn final_flush_failure_propagates() {
        struct FailFlush {
            calls: usize,
        }
        impl Write for FailFlush {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                Ok(bytes.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                self.calls += 1;
                if self.calls > 1 {
                    Err(io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        "failed final flush",
                    ))
                } else {
                    Ok(())
                }
            }
        }
        let mut writer = FrameEventWriter::with_writer(FailFlush { calls: 0 }).unwrap();
        writer.sink().record().unwrap();
        assert_eq!(
            writer.finish(Completion::Clean).unwrap_err().kind(),
            io::ErrorKind::PermissionDenied
        );
    }
}
