//! Startup translation of profiled functions: a pool separate from steady rejit work.
use super::*;
use crate::dispatch::{load_state::PtcLoadingState, persistent::ProfileEntry};
use std::{
    sync::atomic::AtomicUsize,
    time::{Duration, Instant},
};
impl CpuEngine {
    pub(super) fn translate_startup_profiles(
        &self,
        pending: VecDeque<ProfileEntry>,
    ) -> std::io::Result<bool> {
        let total = pending.len();
        if total == 0 {
            return Ok(false);
        }
        let processors = std::thread::available_parallelism().map_or(1, usize::from);
        let mut threads = if self.low_power {
            processors / 3
        } else {
            processors
        };
        if threads > 4 && !self.low_power {
            threads -= 1;
        }
        let pending = Mutex::new(pending);
        let translated = AtomicUsize::new(0);
        let completed = (Mutex::new(false), Condvar::new());
        let started = Instant::now();
        log::info!(target: "Ptc", "0 of {total} functions translated | Thread count: {threads}");
        self.load_state.notify(PtcLoadingState::Start, 0, total);
        std::thread::scope(|scope| -> std::io::Result<()> {
            let reporter = std::thread::Builder::new()
                .name("Ptc.ProgressReporter".into())
                .spawn_scoped(scope, || {
                    if let Err(error) = workers::set_lowest_priority() {
                        log::warn!(target: "Ptc", "Progress reporter priority: {error}");
                    }
                    let mut previous = 0;
                    loop {
                        let current = translated.load(Ordering::Acquire);
                        if current != previous {
                            self.load_state
                                .notify(PtcLoadingState::Loading, current, total);
                            previous = current;
                        }
                        let (done, _) = completed
                            .1
                            .wait_timeout_while(
                                completed.0.lock().unwrap(),
                                Duration::from_millis(50),
                                |done| !*done,
                            )
                            .unwrap();
                        if *done {
                            break;
                        }
                    }
                })?;
            let mut workers = Vec::new();
            let mut failure = None;
            for index in 0..threads {
                match std::thread::Builder::new()
                    .name(format!("Ptc.TranslateThread.{index}"))
                    .spawn_scoped(scope, || {
                        loop {
                            if self.shutdown.load(Ordering::Acquire) {
                                break;
                            }
                            let Some(entry) = pending.lock().unwrap().pop_front() else {
                                break;
                            };
                            if self.translate_startup_entry(&entry) {
                                translated.fetch_add(1, Ordering::Release);
                            }
                            if self.shutdown.load(Ordering::Acquire)
                                || !self.load_state.translating()
                            {
                                break;
                            }
                        }
                    }) {
                    Ok(worker) => workers.push(worker),
                    Err(error) => {
                        self.load_state.continue_execution();
                        failure = Some(error);
                        break;
                    }
                }
            }
            for worker in workers {
                if worker.join().is_err() {
                    failure = Some(std::io::Error::other("startup translator panicked"));
                }
            }
            *completed.0.lock().unwrap() = true;
            completed.1.notify_one();
            if reporter.join().is_err() {
                failure = Some(std::io::Error::other("startup progress reporter panicked"));
            }
            failure.map_or(Ok(()), Err)
        })?;
        let count = translated.load(Ordering::Acquire);
        self.load_state
            .notify(PtcLoadingState::Loaded, count, total);
        log::info!(target: "Ptc", "{count} of {total} functions translated in {} seconds | {} functions blacklisted | Thread count: {threads}", started.elapsed().as_secs_f64(), total - count);
        Ok(true)
    }
    /// Profiles hold address, mode and quality; the capture comes from memory.
    fn translate_startup_entry(&self, entry: &ProfileEntry) -> bool {
        let stamp = Stamp::take(&self.shared);
        let limit = capture_limit(entry.tier);
        let captured = match self.shared.provider.capture_for_tier(
            &*self.memory,
            entry.address,
            entry.mode,
            limit,
            entry.tier,
        ) {
            Ok(captured)
                if valid_capture(
                    &*self.shared.provider,
                    &captured.request,
                    entry.address,
                    entry.mode,
                    limit,
                ) =>
            {
                captured
            }
            _ => return self.blacklist_startup_entry(entry),
        };
        if let Some(activity) = self.shared.cache_activity.get() {
            activity.startup_compiles.fetch_add(1, Ordering::Relaxed);
        }
        let code = match compile(&self.shared, &captured, entry.tier, CompileOrigin::Startup) {
            Ok(code) => code,
            Err(_) => return self.blacklist_startup_entry(entry),
        };
        let request = captured.request;
        let (mut state, current) =
            check_current(&self.shared, &*self.memory, &request, stamp.invalidations);
        if state.closed
            || !current
            || !code.call_flags().admitted()
            || self.shared.table.contains(&key_of(&request))
        {
            return false;
        }
        let result = publish(
            &self.shared,
            &mut state,
            request,
            code,
            entry.tier,
            false,
            stamp.notices,
        );
        let store = result
            .as_ref()
            .ok()
            .and_then(|unit| state.store_for_save(&self.shared, unit));
        let retired = std::mem::take(&mut state.retired);
        drop(state);
        if let Ok(unit) = &result {
            persistence::persist_unit(store, unit);
        }
        retire_units(&self.shared, retired);
        match result {
            Ok(_) => true,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => false,
            Err(error) => {
                log::warn!(target: "Ptc", "Translation at {:#x} was not published: {error}", entry.address);
                false
            }
        }
    }
    /// A failed translation stays profiled as high quality and blacklisted, so later sessions skip
    /// it. The summary line reports only the blacklisted count.
    fn blacklist_startup_entry(&self, entry: &ProfileEntry) -> bool {
        self.shared.state.lock().unwrap().set_profile(
            &self.shared,
            (entry.address, entry.mode),
            ProfileEntry {
                tier: CompilationTier::Optimized,
                blacklisted: true,
                ..*entry
            },
        );
        false
    }
}
