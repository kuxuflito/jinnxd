//! Translation worker creation and one-time activation.
use super::*;

fn worker_count(options: &CpuOptions) -> usize {
    if options.translate_ahead && options.workers != 0 {
        options.workers.max(2)
    } else {
        options.workers
    }
}

pub(super) fn worker_priorities(processors: usize, options: &CpuOptions) -> Vec<bool> {
    let unbounded = (processors.saturating_sub(6) / 3).max(1);
    let count = worker_count(options);
    let last = if options.translate_ahead {
        count.max(unbounded)
    } else {
        unbounded
    } - 1;
    (0..count)
        .map(|index| index != 0 && index == last)
        .collect()
}

#[cfg_attr(
    target_os = "windows",
    expect(
        unsafe_code,
        reason = "the Windows worker calls SetThreadPriority for its own thread"
    )
)]
// SAFETY: The Windows call changes only this worker thread's scheduling priority.
pub(super) fn set_lowest_priority() -> std::io::Result<()> {
    #[cfg(target_os = "linux")]
    // Only Windows lowers the priority; on Linux the workers keep the default
    // SCHED_OTHER priority.
    let success = true;
    #[cfg(target_os = "windows")]
    let success = unsafe {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_LOWEST,
        };
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST) != 0
    };
    if success {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

impl CpuEngine {
    /// Starts the configured pool once. Failure permanently closes admission; subsequent calls
    /// return the saved startup error rather than retrying. A precompile launch starts none: the
    /// pass replaces the background translation threads.
    pub fn activate_workers(&self) -> std::io::Result<()> {
        if self.precompile_requested.load(Ordering::Acquire) {
            return Ok(());
        }
        self.activate_with(|shared, index| {
            let lowest = self.worker_priorities[index];
            if !lowest || !cfg!(target_os = "windows") {
                return std::thread::Builder::new()
                    .name(format!("CPU.Translator.{index}"))
                    .spawn(move || worker(shared));
            }
            let (ready, started) = std::sync::mpsc::sync_channel(1);
            let handle = std::thread::Builder::new()
                .name(format!("CPU.Translator.{index}"))
                .spawn(move || {
                    let result = set_lowest_priority();
                    let success = result.is_ok();
                    if ready.send(result).is_ok() && success {
                        worker(shared);
                    }
                })?;
            match started
                .recv()
                .map_err(std::io::Error::other)
                .and_then(|result| result)
            {
                Ok(()) => Ok(handle),
                Err(error) => {
                    let _ = handle.join();
                    Err(error)
                }
            }
        })
    }
    pub(super) fn activate_with(
        &self,
        mut spawn: impl FnMut(Arc<Shared>, usize) -> std::io::Result<JoinHandle<()>>,
    ) -> std::io::Result<()> {
        let mut initial_error = None;
        let result = self.worker_start.get_or_init(|| {
            let mut workers = self.workers.lock().unwrap();
            if self.shutdown.load(Ordering::Acquire) {
                return Err((
                    std::io::ErrorKind::BrokenPipe,
                    "CPU engine is closed".into(),
                ));
            }
            let mut error = None;
            for index in 0..self.worker_priorities.len() {
                match spawn(self.shared.clone(), index) {
                    Ok(worker) => workers.push(worker),
                    Err(failure) => {
                        error = Some(failure);
                        break;
                    }
                }
            }
            if error.is_none() && self.shutdown.load(Ordering::Acquire) {
                error = Some(std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "CPU engine is closed",
                ));
            }
            if let Some(error) = error {
                self.close_worker_admission();
                for worker in workers.drain(..) {
                    let _ = worker.join();
                }
                let saved = (error.kind(), error.to_string());
                initial_error = Some(error);
                Err(saved)
            } else {
                Ok(())
            }
        });
        if let Some(error) = initial_error {
            return Err(error);
        }
        match result {
            Err((kind, message)) => Err(std::io::Error::new(*kind, message.clone())),
            Ok(()) if self.shutdown.load(Ordering::Acquire) => Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "CPU engine is closed",
            )),
            Ok(()) => Ok(()),
        }
    }
    pub fn is_shutdown(&self) -> bool {
        self.shutdown.load(Ordering::Acquire)
    }
    pub(super) fn close_worker_admission(&self) {
        self.shutdown.store(true, Ordering::Release);
        self.shared.request_synchronization();
        let mut state = self.shared.state.lock().unwrap();
        state.closed = true;
        state.jobs.drain();
        state.queued_baseline.clear();
        state.queued_optimized.clear();
        self.shared.changed.notify_all();
    }
}
