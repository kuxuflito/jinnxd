//! The precompile pass: the seed rule, the lock-free worklist and the store workers.
use super::*;
use crossbeam_deque::{Injector, Steal};
use std::{
    collections::HashSet,
    sync::{
        atomic::{AtomicU64, AtomicUsize},
        mpsc::{self, RecvTimeoutError},
    },
    thread,
    time::Instant,
};

/// The pass's seed and closure counts and its duration.
pub(super) struct PassResult {
    pub(super) seeds: usize,
    pub(super) closure: usize,
    pub(super) failed: usize,
    pub(super) skipped: usize,
    /// What the store wrote over the pass.
    pub(super) units: usize,
    pub(super) dropped: usize,
    pub(super) stopped: bool,
    pub(super) compacted: bool,
    pub(super) write_failed: bool,
    pub(super) dictionary: bool,
    pub(super) elapsed: Duration,
}

/// The acceptance filter, against the pass's snapshot of the text ranges, the profile's static code
/// range and its blacklist. Nothing changes those during the pass: the guest does not run, the
/// translation workers are not started and the startup translation has finished.
struct Accept<'a> {
    engine: &'a CpuEngine,
    text: Vec<Range<u64>>,
    static_ranges: Vec<Range<u64>>,
    blacklisted: HashSet<u64>,
}
impl Accept<'_> {
    fn admits(&self, address: u64) -> bool {
        in_text(&self.text, address)
            && self
                .static_ranges
                .iter()
                .any(|range| range.contains(&address))
            && self.engine.memory.fetch_word(address).is_ok()
            && !self
                .engine
                .shared
                .table
                .contains(&(address, ExecutionMode::A64))
            && !self.engine.shared.is_cached(address)
            && !self.blacklisted.contains(&address)
    }
}

/// The addresses already queued. The filter admits only word-aligned text addresses, so one bit per
/// text word holds them.
struct Seen(Vec<(Range<u64>, Box<[AtomicU64]>)>);
impl Seen {
    fn new(text: &[Range<u64>]) -> Self {
        Self(
            text.iter()
                .map(|range| {
                    let words = (range.end - range.start).div_ceil(4);
                    (
                        range.clone(),
                        (0..words.div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
                    )
                })
                .collect(),
        )
    }
    /// Marks `address` as seen; whether it was not seen before.
    fn insert(&self, address: u64) -> bool {
        let (range, bits) = self
            .0
            .iter()
            .find(|(range, _)| range.contains(&address))
            .expect("accepted addresses lie in a text range");
        let word = ((address - range.start) / 4) as usize;
        let bit = 1 << (word % 64);
        bits[word / 64].fetch_or(bit, Ordering::AcqRel) & bit == 0
    }
}

/// The pass's queue, seen set and counters.
struct Worklist {
    queue: Injector<u64>,
    seen: Seen,
    done: AtomicUsize,
    failed: AtomicUsize,
    closure: AtomicUsize,
    total: AtomicUsize,
    active: AtomicUsize,
}
impl Worklist {
    fn pop(&self) -> Option<u64> {
        loop {
            match self.queue.steal() {
                Steal::Success(address) => return Some(address),
                Steal::Empty => return None,
                Steal::Retry => {}
            }
        }
    }
}

impl CpuEngine {
    /// Discovers the seeds, then compiles them and everything their decode exposes into the store
    /// with `static_worker_count` workers. Ends when the worklist is empty and no worker is busy,
    /// or early once the store fails or stops, the engine shuts down or the kernel stops `thread`
    /// (this thread services the kernel's termination interrupt while it waits for the workers).
    /// Then flushes, and compacts unless it ended early.
    pub(super) fn run_precompile(
        &self,
        thread: &GuestThread<'_>,
        entry: u64,
        store: PreparationStore,
    ) -> std::io::Result<PassResult> {
        let started = Instant::now();
        let accept = {
            let state = self.shared.state.lock().unwrap();
            Accept {
                engine: self,
                text: state.text_ranges.clone(),
                static_ranges: state.static_ranges.clone(),
                blacklisted: state
                    .profile
                    .iter()
                    .filter(|(_, entry)| entry.blacklisted)
                    .map(|(address, _)| *address)
                    .collect(),
            }
        };
        let work = Worklist {
            queue: Injector::new(),
            seen: Seen::new(&accept.text),
            done: AtomicUsize::new(0),
            failed: AtomicUsize::new(0),
            closure: AtomicUsize::new(0),
            total: AtomicUsize::new(0),
            active: AtomicUsize::new(0),
        };
        let (mut seeds, mut skipped) = (0, 0);
        for address in discover(&*self.memory, &accept.text, &accept.static_ranges, entry) {
            if accept.admits(address) {
                work.seen.insert(address);
                work.queue.push(address);
                seeds += 1;
            } else {
                skipped += 1;
            }
        }
        work.total.store(seeds, Ordering::Relaxed);
        let control = thread.control;
        // The pass stops when the store failed or was asked to stop, or the context stopped; an
        // engine shutdown requests the store stop before it closes anything.
        let stop = || store.stopped() || control.is_stopped();
        self.load_state
            .notify(PtcLoadingState::Precompiling, 0, seeds);
        let panicked = thread::scope(|scope| -> std::io::Result<bool> {
            let (finish_reporter, reporter_finished) = mpsc::channel::<()>();
            let work = &work;
            let reporter = thread::Builder::new()
                .name("Ptc.PrecompileProgress".into())
                .spawn_scoped(scope, move || {
                    let mut last = None;
                    loop {
                        let current =
                            work.done.load(Ordering::Relaxed) + work.failed.load(Ordering::Relaxed);
                        if last != Some(current) {
                            self.load_state.notify(
                                PtcLoadingState::Precompiling,
                                current,
                                work.total.load(Ordering::Relaxed),
                            );
                            last = Some(current);
                        }
                        if reporter_finished.recv_timeout(Duration::from_millis(50))
                            != Err(RecvTimeoutError::Timeout)
                        {
                            return;
                        }
                    }
                })?;
            // Each worker holds a sender until it returns, so the channel disconnects once all have
            // finished.
            let (running, finished) = mpsc::channel::<()>();
            let mut workers = Vec::new();
            for index in 0..self.static_worker_count() {
                let running = running.clone();
                let (accept, store, stop) = (&accept, &store, &stop);
                workers.push(
                    thread::Builder::new()
                        .name(format!("Ptc.PrecompileWorker.{index}"))
                        .spawn_scoped(scope, move || {
                            let _running = running;
                            self.static_worker(work, accept, store, stop);
                        })?,
                );
            }
            drop(running);
            while finished.recv_timeout(Duration::from_millis(50))
                != Err(RecvTimeoutError::Disconnected)
            {
                thread.check_interrupt();
            }
            let panicked = workers.into_iter().any(|worker| worker.join().is_err());
            drop(finish_reporter);
            reporter
                .join()
                .map_err(|_| std::io::Error::other("precompile progress reporter panicked"))?;
            Ok(panicked)
        })?;
        let stopped = stop();
        let outcome = store.finish(stopped);
        if panicked {
            return Err(std::io::Error::other("static precompile worker panicked"));
        }
        Ok(PassResult {
            seeds,
            closure: work.closure.load(Ordering::Relaxed),
            failed: work.failed.load(Ordering::Relaxed),
            skipped,
            units: outcome.written,
            dropped: outcome.dropped,
            stopped: outcome.stopped,
            compacted: outcome.compacted,
            write_failed: outcome.write_failed,
            dictionary: outcome.dictionary,
            elapsed: started.elapsed(),
        })
    }

    fn static_worker_count(&self) -> usize {
        let count = thread::available_parallelism().map_or(1, usize::from);
        (if self.low_power {
            count / 3
        } else if count > 4 {
            count - 1
        } else {
            count
        })
        .max(1)
    }
    /// One worker of the pass: takes addresses from the worklist until it is empty and no worker is
    /// busy, or the pass stops.
    fn static_worker(
        &self,
        work: &Worklist,
        accept: &Accept<'_>,
        store: &PreparationStore,
        stop: &impl Fn() -> bool,
    ) {
        while !stop() {
            work.active.fetch_add(1, Ordering::AcqRel);
            let Some(address) = work.pop() else {
                // Idle with nothing queued: done once no other worker is busy;
                // a busy one stays counted in `active` until after its enqueues.
                if work.active.fetch_sub(1, Ordering::AcqRel) == 1 && work.queue.is_empty() {
                    break;
                }
                thread::sleep(Duration::from_millis(1));
                continue;
            };
            store.before_unit();
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                self.store_static_unit(address, store)
            }));
            match &result {
                Ok(Err(error)) => {
                    log::debug!(target: "Ptc", "Precompile: unit at 0x{address:X} failed: {error}")
                }
                Err(_) => {
                    log::debug!(target: "Ptc", "Precompile: unit at 0x{address:X} failed: compiler panicked")
                }
                Ok(Ok(_)) => {}
            }
            // A unit that produced no code is data: its decoded exits are noise.
            if let Ok(Ok(Some(exits))) = result {
                work.done.fetch_add(1, Ordering::Relaxed);
                for exit in exits {
                    if accept.admits(exit) && work.seen.insert(exit) {
                        work.queue.push(exit);
                        work.total.fetch_add(1, Ordering::Relaxed);
                        work.closure.fetch_add(1, Ordering::Relaxed);
                    }
                }
            } else {
                work.failed.fetch_add(1, Ordering::Relaxed);
            }
            work.active.fetch_sub(1, Ordering::AcqRel);
        }
    }
    /// Compiles one high-quality unit into the store and returns its decoded exits, or `None` when
    /// it produced no code.
    fn store_static_unit(
        &self,
        address: u64,
        store: &PreparationStore,
    ) -> Result<Option<Vec<u64>>, TranslationError> {
        let Some(crate::dispatch::provider::StaticUnit {
            request,
            artifact,
            call_flags,
            exits,
        }) = self.shared.provider.compile_for_store(
            &*self.memory,
            address,
            ExecutionMode::A64,
            &self.shared.native_bindings,
            &|| retire_call_flags(&self.shared),
        )?
        else {
            return Ok(None);
        };
        if !valid_capture(
            &*self.shared.provider,
            &request,
            address,
            ExecutionMode::A64,
            capture_limit(CompilationTier::Optimized),
        ) {
            return Err(TranslationError(
                "provider returned invalid static capture".into(),
            ));
        }
        if !call_flags.admitted() {
            return Err(TranslationError(
                "call-boundary proof changed before storage".into(),
            ));
        }
        // Rejected records remain counted by the store; a failed store stops the pass.
        store.append(&request, &artifact);
        Ok(Some(exits))
    }
}
