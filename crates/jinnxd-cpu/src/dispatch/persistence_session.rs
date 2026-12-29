//! Owned disk writer and CPU-selected primary/backup cache paths.
//! The application supplies the games directory, cache info and enablement.
use super::{
    lifecycle::{CpuEngine, Woken, WriterWake},
    load_state::DiskCacheLoadState,
};
use std::{
    io,
    sync::{Arc, Mutex},
    thread::JoinHandle,
    time::{Duration, Instant},
};

mod paths;
pub use paths::{PersistentPaths, PtcCacheInfo};

struct WriterControl {
    wake: Arc<WriterWake>,
    error: Mutex<Option<String>>,
}

/// Retains the engine until periodic writes are joined and the final tail is
/// flushed. The writer itself holds a weak engine reference, so there is no
/// ownership cycle and no worker can become its own final session owner.
pub struct PersistenceSession {
    engine: Arc<CpuEngine>,
    control: Arc<WriterControl>,
    worker: Option<JoinHandle<()>>,
    load_state: DiskCacheLoadState,
}
impl PersistenceSession {
    /// Registers cache paths before the first guest entry. That entry loads the
    /// records and logs rejections; subscribers receive translation progress.
    pub fn start(engine: Arc<CpuEngine>, paths: PersistentPaths) -> io::Result<Self> {
        Self::start_interval(
            engine,
            paths,
            Duration::from_secs(30),
            WriterWake::default(),
        )
    }
    fn start_interval(
        engine: Arc<CpuEngine>,
        paths: PersistentPaths,
        interval: Duration,
        wake: WriterWake,
    ) -> io::Result<Self> {
        let load_state = engine.register_cache_info(paths, Arc::downgrade(&engine))?;
        let control = Arc::new(WriterControl {
            wake: Arc::new(wake),
            error: Mutex::new(None),
        });
        let owned = control.clone();
        let weak = Arc::downgrade(&engine);
        let worker = std::thread::Builder::new()
            .name("Ptc.DiskWriter".into())
            .spawn(move || {
                let mut deadline = Instant::now() + interval;
                loop {
                    let woken = owned.wake.wait(deadline);
                    if woken == Woken::Stopped {
                        return;
                    }
                    let Some(engine) = weak.upgrade() else {
                        return;
                    };
                    // Only a loaded, enabled cache is saved.
                    if !engine.execution_started() {
                        deadline = Instant::now() + interval;
                        continue;
                    }
                    if let Err(error) = engine.wait_startup_flush() {
                        *owned.error.lock().unwrap() = Some(error.to_string());
                    }
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        engine.flush_persistent_state()
                    }));
                    *owned.error.lock().unwrap() = match result {
                        Ok(Ok(())) => None,
                        Ok(Err(error)) => Some(error.to_string()),
                        Err(_) => Some("persistent writer panicked before completing save".into()),
                    };
                    if woken == Woken::Tick {
                        deadline = Instant::now() + interval;
                    }
                }
            })?;
        Ok(Self {
            engine,
            control,
            worker: Some(worker),
            load_state,
        })
    }
    /// The result of the writer's latest periodic save.
    pub fn last_error(&self) -> Option<String> {
        self.control.error.lock().unwrap().clone()
    }
    /// An append already in progress finishes before the writer joins; it
    /// holds about the writer's threshold of units plus those published
    /// while it runs. A compaction stops and keeps the current file. This
    /// method then closes compilation admission, joins translators and
    /// appends the tail.
    pub fn close(&mut self) -> io::Result<()> {
        // A compaction on the writer stops instead of delaying the join.
        self.load_state.close();
        self.engine.stop_compaction();
        self.control.wake.stop();
        let joined = if let Some(worker) = self.worker.take() {
            worker
                .join()
                .map_err(|_| io::Error::other("persistent writer panicked"))
        } else {
            Ok(())
        };
        let startup_flush = self.engine.wait_startup_flush();
        // A process closed before its first guest entry never loaded the
        // records; saving its empty state would replace them.
        let flushed = if self.engine.execution_started() {
            self.engine.shutdown_and_save()
        } else {
            self.engine.shutdown();
            Ok(())
        };
        startup_flush?;
        match (joined, flushed) {
            (Ok(()), result) => result,
            (Err(error), _) => Err(error),
        }
    }
}
impl Drop for PersistenceSession {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
