//! One writer and publication lock per title in this process. Payload IO uses
//! independent file handles; the publication lock only protects open/rename/delete.
use super::{
    Counters, HEADER, Record, TEMP, digest,
    index::{Candidate, Index, PrimedSpecialization, Probe},
    record::{self, FileIdentity, Publication, Version},
};
use std::{
    collections::{HashMap, VecDeque},
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, Condvar, Mutex, OnceLock, Weak,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread::JoinHandle,
};

static OWNERS: OnceLock<Mutex<HashMap<PathBuf, OwnerSlot>>> = OnceLock::new();
struct OwnerSlot {
    owner: Weak<Storage>,
    draining: Weak<State>,
}

/// A record as it was read. Removing it leaves any later record of its name.
#[derive(Clone)]
pub(crate) struct Removal {
    pub(super) path: PathBuf,
    pub(super) version: Version,
}
/// A record read without its payload.
pub(super) struct StoredCapture {
    pub key: Vec<u8>,
    pub observed: Removal,
}
struct WriteRecord {
    record: Record,
    path: PathBuf,
    candidate: Option<Candidate>,
    earlier: Option<Removal>,
    counters: Arc<Counters>,
    publication: Publication,
}
/// A record built for the writer queue (`Storage::prepare`), which only
/// queues it.
pub(super) struct PreparedWrite {
    job: Arc<WriteRecord>,
    translated: bool,
}
impl WriteRecord {
    fn bytes(&self) -> usize {
        HEADER + self.record.key.len() + self.record.payload.len()
    }
}
#[derive(Default)]
struct Queue {
    jobs: VecDeque<Arc<WriteRecord>>,
    pending: HashMap<PathBuf, Arc<WriteRecord>>,
    bytes: usize,
    records: usize,
    accepted: u64,
    completed: u64,
    failures: u64,
    closed: bool,
    released: bool,
}
#[derive(Default)]
struct State {
    #[cfg(test)]
    record_reads: AtomicU64,
    base: PathBuf,
    translated: PathBuf,
    writable: AtomicBool,
    lease: Mutex<Option<fs::File>>,
    queue: Mutex<Queue>,
    wake: Condvar,
    publication: Mutex<()>,
    index: Mutex<Index>,
    initialize_index: Mutex<()>,
    #[cfg(test)]
    pause: Mutex<Option<Arc<PauseState>>>,
    skips: SkipLog,
}
/// Skipped optional writes (closed writer, lease held by another process)
/// are logged at the first of each kind and then at each power of two, with
/// the running count, so a burst of writes cannot flood the log.
#[derive(Default)]
struct SkipLog {
    closed: AtomicU64,
    lease: AtomicU64,
}
impl SkipLog {
    /// The running count, when this skip should be logged.
    fn count(counter: &AtomicU64) -> Option<u64> {
        let count = counter.fetch_add(1, Ordering::Relaxed) + 1;
        count.is_power_of_two().then_some(count)
    }
}
pub(super) struct Storage {
    state: Arc<State>,
    translated: PathBuf,
    writer: Mutex<Option<JoinHandle<()>>>,
}
impl Storage {
    #[cfg(test)]
    pub fn pause_writer(&self) -> WriterPause {
        let gate = Arc::new(PauseState::default());
        *self.state.pause.lock().unwrap() = Some(gate.clone());
        WriterPause {
            gate,
            state: Arc::downgrade(&self.state),
        }
    }
    pub fn open(base: &Path, translated: &Path) -> io::Result<Arc<Self>> {
        let mut owners = OWNERS
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        owners
            .retain(|_, slot| slot.owner.strong_count() != 0 || slot.draining.strong_count() != 0);
        // Canonical paths make relative paths and directory aliases share an owner.
        let identity = fs::canonicalize(base)?;
        if let Some(slot) = owners.get(&identity) {
            if let Some(owner) = slot.owner.upgrade() {
                return Ok(owner);
            }
            // Weak<Storage> expires before its destructor finishes joining.
            // Wait for that writer to drain before recovery or a new owner can
            // touch its files. The writer and close path never lock OWNERS.
            if let Some(state) = slot.draining.upgrade() {
                let mut queue = state.queue.lock().unwrap_or_else(|e| e.into_inner());
                while !queue.released {
                    queue = state.wake.wait(queue).unwrap_or_else(|e| e.into_inner());
                }
            }
        }
        let lease_file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(base.join(".writer.lock"))?;
        let lease = match lease_file.try_lock() {
            Ok(()) => Some(lease_file),
            Err(fs::TryLockError::WouldBlock) => None,
            Err(fs::TryLockError::Error(error)) => return Err(error),
        };
        // Only a title's lease holder recovers temporary files. Another
        // process reads immutable records; its writer retries lease admission
        // on later jobs without blocking compilation workers.
        let translated = fs::canonicalize(translated)?;
        if lease.is_some() {
            cleanup_temporaries(base, &translated);
        }
        let writable = lease.is_some();
        let state = Arc::new(State {
            base: identity.clone(),
            translated: translated.clone(),
            writable: AtomicBool::new(writable),
            lease: Mutex::new(lease),
            ..State::default()
        });
        let worker_state = state.clone();
        let writer = std::thread::Builder::new()
            .name("shader-disk-writer".into())
            .spawn(move || write_jobs(worker_state))?;
        let storage = Arc::new(Self {
            state,
            translated,
            writer: Mutex::new(Some(writer)),
        });
        owners.insert(
            identity,
            OwnerSlot {
                owner: Arc::downgrade(&storage),
                draining: Arc::downgrade(&storage.state),
            },
        );
        Ok(storage)
    }
    pub fn open_file(&self, path: &Path) -> io::Result<fs::File> {
        let _publication = self
            .state
            .publication
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let file = fs::File::open(path);
        if file
            .as_ref()
            .is_err_and(|error| error.kind() == io::ErrorKind::NotFound)
            && path.parent() == Some(self.translated.as_path())
            && let Some(name) = path.file_name().and_then(|name| name.to_str())
        {
            self.state
                .index
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(name);
        }
        file
    }
    #[cfg(test)]
    pub fn record_reads(&self) -> u64 {
        self.state.record_reads.load(Ordering::Relaxed)
    }
    pub fn read(&self, path: &Path) -> (Option<Removal>, Option<Record>) {
        #[cfg(test)]
        self.state.record_reads.fetch_add(1, Ordering::Relaxed);
        let pending = self
            .state
            .queue
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pending
            .get(path)
            .cloned();
        if let Some(pending) = pending {
            return (
                Some(Removal {
                    path: path.into(),
                    version: Version::of(&pending.record, pending.publication.clone()),
                }),
                Some(pending.record.clone()),
            );
        }
        let Ok(mut file) = self.open_file(path) else {
            return (None, None);
        };
        let (version, record) = record::read(&mut file);
        let record = record.filter(|record| {
            path.file_stem().and_then(|name| name.to_str()) == Some(digest(&record.key).as_str())
        });
        let observed = version.map(|version| Removal {
            path: path.into(),
            version,
        });
        if record.is_none()
            && let Some(observed) = &observed
        {
            self.remove(observed);
        }
        (observed, record)
    }
    /// A well-formed record's capture; removes a corrupt record.
    pub(super) fn read_capture(&self, path: &Path) -> Option<StoredCapture> {
        let mut file = self.open_file(path).ok()?;
        let (version, key) = record::read_capture(&mut file);
        let version = version?;
        let key = key.filter(|key| {
            path.file_stem().and_then(|name| name.to_str()) == Some(digest(key).as_str())
        });
        let observed = Removal {
            path: path.into(),
            version,
        };
        let Some(key) = key else {
            self.remove(&observed);
            return None;
        };
        Some(StoredCapture { key, observed })
    }
    pub fn remove(&self, observed: &Removal) {
        let _publication = self
            .state
            .publication
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        remove_observed(&self.state, observed);
    }
    /// A record ready for the writer queue: its file name, index candidate
    /// and specialization are made here, by the caller's thread.
    pub(super) fn prepare(
        path: PathBuf,
        record: Record,
        translated: bool,
        earlier: Option<Removal>,
        counters: Arc<Counters>,
        specialization: Option<Arc<jinnxd_shader::SuccessfulSpecialization>>,
    ) -> PreparedWrite {
        let candidate = (translated && record::fits(&record))
            .then(|| Candidate::new(&record.key))
            .flatten()
            .map(|candidate| {
                if let Some(footprint) = specialization {
                    let stamp = Version::of(&record, Arc::new(OnceLock::new()))
                        .content_stamp()
                        .expect("admitted record has a valid header");
                    candidate.with_specialization(stamp, footprint)
                } else {
                    candidate
                }
            });
        PreparedWrite {
            job: Arc::new(WriteRecord {
                record,
                path,
                candidate,
                earlier,
                counters,
                publication: Arc::new(OnceLock::new()),
            }),
            translated,
        }
    }
    /// Admission never waits for disk progress. A closed writer or a record
    /// beyond the format's sizes is skipped and logged; otherwise queue
    /// capacity does not limit admission. A skipped replacement leaves the
    /// record it would have replaced, which the next start translates again.
    pub(super) fn queue(&self, prepared: PreparedWrite) -> bool {
        let PreparedWrite { job, translated } = prepared;
        let bytes = HEADER
            .saturating_add(job.record.key.len())
            .saturating_add(job.record.payload.len());
        let skip = |reason: &str, failure: bool| {
            job.counters.skipped.fetch_add(1, Ordering::Relaxed);
            let key = digest(&job.record.key);
            if failure {
                log::error!(target: "Gpu", "Error writing shader to disk cache. Record {key} ({bytes} bytes) {reason}");
            } else if let Some(count) = SkipLog::count(&self.state.skips.closed) {
                log::warn!(
                    target: "Gpu",
                    "Shader disk cache skipped record {key} ({bytes} bytes): {reason} ({count} skipped so far)"
                );
            }
            false
        };
        if !record::fits(&job.record) {
            return skip("exceeds the record format's u32 sizes", true);
        }
        let mut queue = self.state.queue.lock().unwrap_or_else(|e| e.into_inner());
        if queue.closed {
            drop(queue);
            return skip("the writer is closed", false);
        }
        if translated
            && job.earlier.is_none()
            && queue.pending.get(&job.path).is_some_and(|pending| {
                pending.record.generator == job.record.generator
                    && pending.record.key == job.record.key
                    && pending.record.payload == job.record.payload
            })
        {
            return true;
        }
        queue.pending.insert(job.path.clone(), job.clone());
        queue.bytes += bytes;
        queue.records += 1;
        queue.accepted += 1;
        queue.jobs.push_back(job);
        self.state.wake.notify_one();
        true
    }
    /// Waits for writes admitted before this call. Later admissions do not
    /// extend the barrier. This is an explicit teardown/testing operation.
    pub fn flush(&self) -> io::Result<()> {
        let mut queue = self.state.queue.lock().unwrap_or_else(|e| e.into_inner());
        let through = queue.accepted;
        while queue.completed < through {
            queue = self
                .state
                .wake
                .wait(queue)
                .unwrap_or_else(|e| e.into_inner());
        }
        if queue.failures != 0 {
            return Err(io::Error::other(format!(
                "{} shader cache writes failed",
                queue.failures
            )));
        }
        Ok(())
    }
    #[cfg(test)]
    pub fn pending_records(&self) -> usize {
        self.state
            .queue
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .records
    }
    pub fn close(&self) {
        // The worker owns State, never Storage: closing cannot form an Arc
        // cycle or make the writer join its own thread.
        let mut writer = self.writer.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut queue = self.state.queue.lock().unwrap_or_else(|e| e.into_inner());
            queue.closed = true;
            self.state.wake.notify_all();
        }
        if let Some(writer) = writer.take() {
            let _ = writer.join();
        }
        {
            let _publication = self
                .state
                .publication
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            self.state.writable.store(false, Ordering::Release);
            self.state
                .lease
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take();
        }
        self.state
            .queue
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .released = true;
        self.state.wake.notify_all();
    }
    /// Borrow the candidate's footprint after checking its current publication.
    /// Warm rejected candidates need only the current header, not their payload.
    pub fn specialization<'a>(
        &self,
        candidate: &'a Candidate,
    ) -> Option<&'a Arc<jinnxd_shader::SuccessfulSpecialization>> {
        let successful = candidate.specialization()?;
        let path = self.translated.join(&candidate.name);
        {
            let queue = self.state.queue.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(pending) = queue.pending.get(&path) {
                return pending
                    .candidate
                    .as_ref()
                    .filter(|current| current.same_entry(candidate))
                    .and_then(|current| current.specialization())
                    .filter(|current| current.stamp == successful.stamp)
                    .map(|_| &successful.footprint);
            }
        }
        let mut file = self.open_file(&path).ok()?;
        if record::read_content_stamp(&mut file)? != successful.stamp {
            return None;
        }
        self.state
            .index
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_current(candidate)
            .then_some(&successful.footprint)
    }
    /// Install only on the same live index entry and actual observed publication.
    /// Content equality alone must not let an old reader restore a removed entry.
    pub fn prime(
        &self,
        candidate: &Candidate,
        observed: &Removal,
        footprint: Arc<jinnxd_shader::SuccessfulSpecialization>,
    ) {
        let Some(stamp) = observed.version.content_stamp() else {
            return;
        };
        let _publication = self
            .state
            .publication
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let Ok(mut file) = fs::File::open(&observed.path) else {
            return;
        };
        let Ok(current) = Version::read(&mut file) else {
            return;
        };
        if !observed.version.matches(&current) {
            return;
        }
        if self
            .state
            .queue
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pending
            .contains_key(&observed.path)
        {
            return;
        }
        self.state
            .index
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .prime(candidate, PrimedSpecialization { stamp, footprint });
    }
    pub fn candidates(&self, probe: &mut Probe<'_>) -> Vec<Candidate> {
        if !self
            .state
            .index
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .initialized
        {
            let _initialize = self
                .state
                .initialize_index
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if !self
                .state
                .index
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .initialized
            {
                // Headers and keys are read one at a time. No translated
                // payload or complete capture is retained in the index.
                if let Ok(entries) = fs::read_dir(&self.translated) {
                    for entry in entries.flatten() {
                        if entry
                            .path()
                            .extension()
                            .is_none_or(|extension| extension != "cache")
                        {
                            continue;
                        }
                        let Ok(mut file) = self.open_file(&entry.path()) else {
                            continue;
                        };
                        let Some(key) = record::read_key(&mut file) else {
                            continue;
                        };
                        let Some(candidate) = Candidate::new(&key) else {
                            continue;
                        };
                        if entry.file_name() != candidate.name.as_str() {
                            continue;
                        }
                        // Recheck under publication so a removal while parsing
                        // does not leave a candidate for a vanished record.
                        let _publication = self
                            .state
                            .publication
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        if entry.path().is_file() {
                            self.state
                                .index
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .insert(candidate);
                        }
                    }
                }
                self.state
                    .index
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .initialized = true;
            }
        }
        // Pending records are bounded and readable before publication. Prefer
        // them over persisted records during generator replacement.
        let pending: Vec<_> = self
            .state
            .queue
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pending
            .values()
            .filter_map(|job| job.candidate.clone())
            .collect();
        let mut candidates: Vec<_> = pending
            .into_iter()
            .filter(|candidate| probe.matches(candidate))
            .collect();
        let persisted = self
            .state
            .index
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .candidates(&probe.bucket);
        for candidate in persisted {
            if probe.matches(&candidate)
                && !candidates
                    .iter()
                    .any(|pending| pending.name == candidate.name)
            {
                candidates.push(candidate);
            }
        }
        candidates
    }
}
impl Drop for Storage {
    fn drop(&mut self) {
        self.close();
    }
}

fn remove_observed(state: &State, observed: &Removal) {
    if !state.writable.load(Ordering::Acquire) {
        return;
    }
    // A newer queued version also owns its name even before publication.
    if state
        .queue
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .pending
        .contains_key(&observed.path)
    {
        return;
    }
    let Ok(mut file) = fs::File::open(&observed.path) else {
        return;
    };
    if !Version::read(&mut file)
        .ok()
        .is_some_and(|current| observed.version.matches(&current))
    {
        return;
    }
    drop(file);
    if fs::remove_file(&observed.path).is_ok()
        && observed.path.parent() == Some(state.translated.as_path())
        && let Some(name) = observed.path.file_name().and_then(|name| name.to_str())
    {
        state
            .index
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(name);
    }
}

fn write_jobs(state: Arc<State>) {
    let mut unreadable = state
        .writable
        .load(Ordering::Acquire)
        .then(|| UnreadableBinaries::below(&state.base))
        .flatten();
    loop {
        let job = {
            let mut queue = state.queue.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(job) = queue.jobs.pop_front() {
                    break job;
                }
                if queue.closed {
                    return;
                }
                if let Some(binaries) = &mut unreadable {
                    drop(queue);
                    if !binaries.remove_next() {
                        unreadable = None;
                    }
                    queue = state.queue.lock().unwrap_or_else(|e| e.into_inner());
                    continue;
                }
                queue = state.wake.wait(queue).unwrap_or_else(|e| e.into_inner());
            }
        };
        #[cfg(test)]
        {
            let gate = state.pause.lock().unwrap().clone();
            if let Some(gate) = gate {
                let mut progress = gate.progress.lock().unwrap();
                progress.0 = true;
                gate.wake.notify_all();
                while !progress.1 {
                    progress = gate.wake.wait(progress).unwrap();
                }
            }
        }
        let temporary = job.path.with_file_name(format!(
            ".{}-{}.tmp",
            std::process::id(),
            TEMP.fetch_add(1, Ordering::Relaxed)
        ));
        let mut created = false;
        let mut duplicate = false;
        let result = (|| -> io::Result<bool> {
            if !state.writable.load(Ordering::Acquire) {
                let lease = fs::OpenOptions::new()
                    .read(true)
                    .write(true)
                    .create(true)
                    .truncate(false)
                    .open(state.base.join(".writer.lock"))?;
                match lease.try_lock() {
                    Ok(()) => (),
                    Err(fs::TryLockError::WouldBlock) => return Ok(false),
                    Err(fs::TryLockError::Error(error)) => return Err(error),
                }
                cleanup_temporaries(&state.base, &state.translated);
                unreadable = UnreadableBinaries::below(&state.base);
                *state.lease.lock().unwrap_or_else(|e| e.into_inner()) = Some(lease);
                state.writable.store(true, Ordering::Release);
                // Refresh metadata that the other process may have published
                // while this owner had no lease. No payload scan is needed.
                let _initialize = state
                    .initialize_index
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                state
                    .index
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .initialized = false;
            }
            if job.candidate.is_some()
                && let Ok(mut file) = fs::File::open(&job.path)
            {
                let (_, stored) = record::read(&mut file);
                if stored.is_some_and(|stored| {
                    stored.generator == job.record.generator
                        && stored.key == job.record.key
                        && stored.payload == job.record.payload
                }) {
                    if let Ok(identity) = FileIdentity::capture(file) {
                        let _ = job.publication.set(identity);
                    }
                    if let Some(earlier) = &job.earlier
                        && earlier.path != job.path
                    {
                        let _publication =
                            state.publication.lock().unwrap_or_else(|e| e.into_inner());
                        remove_observed(&state, earlier);
                    }
                    duplicate = true;
                    return Ok(false);
                }
            }
            let bytes = record::encode(&job.record)
                .ok_or_else(|| io::Error::other("shader record too large"))?;
            let mut file = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temporary)?;
            created = true;
            file.write_all(&bytes)?;
            drop(file);
            let _publication = state.publication.lock().unwrap_or_else(|e| e.into_inner());
            fs::rename(&temporary, &job.path)?;
            if let Ok(identity) = fs::File::open(&job.path).and_then(FileIdentity::capture) {
                let _ = job.publication.set(identity);
            }
            if let Some(candidate) = &job.candidate {
                state
                    .index
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(candidate.clone());
            }
            if let Some(earlier) = &job.earlier
                && earlier.path != job.path
            {
                remove_observed(&state, earlier);
            }
            Ok(true)
        })();
        if created {
            let _ = fs::remove_file(&temporary);
        }
        if let Err(error) = &result {
            log::error!(target: "Gpu", "Error writing shader to disk cache. {}: {error}", job.path.display());
            job.counters.errors.fetch_add(1, Ordering::Relaxed);
        } else if matches!(result, Ok(true)) {
            job.counters.writes.fetch_add(1, Ordering::Relaxed);
        } else if !duplicate {
            if let Some(count) = SkipLog::count(&state.skips.lease) {
                log::warn!(
                    target: "Gpu",
                    "Shader disk cache skipped {}: another process owns the cache writer ({count} skipped so far)",
                    job.path.display()
                );
            }
            job.counters.skipped.fetch_add(1, Ordering::Relaxed);
        }
        let mut queue = state.queue.lock().unwrap_or_else(|e| e.into_inner());
        if queue
            .pending
            .get(&job.path)
            .is_some_and(|pending| Arc::ptr_eq(pending, &job))
        {
            queue.pending.remove(&job.path);
        }
        queue.bytes -= job.bytes();
        queue.records -= 1;
        queue.completed += 1;
        queue.failures += u64::from(result.is_err());
        state.wake.notify_all();
    }
}

#[cfg(test)]
#[derive(Default)]
struct PauseState {
    progress: Mutex<(bool, bool)>,
    wake: Condvar,
}
#[cfg(test)]
pub(super) struct WriterPause {
    gate: Arc<PauseState>,
    state: Weak<State>,
}
#[cfg(test)]
impl WriterPause {
    pub fn wait_entered(&self) {
        let progress = self.gate.progress.lock().unwrap();
        let (progress, timeout) = self
            .gate
            .wake
            .wait_timeout_while(progress, std::time::Duration::from_secs(10), |progress| {
                !progress.0
            })
            .unwrap();
        assert!(
            progress.0 && !timeout.timed_out(),
            "writer did not reach pause"
        );
    }
}
#[cfg(test)]
impl Drop for WriterPause {
    fn drop(&mut self) {
        if let Some(state) = self.state.upgrade() {
            *state.pause.lock().unwrap() = None;
        }
        self.gate.progress.lock().unwrap().1 = true;
        self.gate.wake.notify_all();
    }
}

/// Removes abandoned temporaries of the record directory and of the binary
/// directories below `base`.
fn cleanup_temporaries(base: &Path, records: &Path) {
    let mut directories = vec![
        records.to_path_buf(),
        base.join(super::replaced_stages::DIRECTORY),
    ];
    if let Ok(entries) = fs::read_dir(base) {
        directories.extend(
            entries
                .flatten()
                .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_dir()))
                .map(|entry| entry.path().join(super::BINARIES)),
        );
    }
    for directory in directories {
        let Ok(entries) = fs::read_dir(directory) else {
            continue;
        };
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some((pid, serial)) = name
                .to_str()
                .and_then(|name| name.strip_prefix('.'))
                .and_then(|name| name.strip_suffix(".tmp"))
                .and_then(|name| name.split_once('-'))
            else {
                continue;
            };
            let (Ok(_), Ok(_)) = (pid.parse::<u32>(), serial.parse::<u64>()) else {
                continue;
            };
            let _ = fs::remove_file(entry.path());
        }
    }
}

/// The binaries no key matches, removed a file at a time while the writer has
/// no record to write. A title can have tens of thousands, so what is left when
/// the cache closes waits for the next start.
struct UnreadableBinaries {
    /// The entries below the title's directory that are not visited yet.
    drivers: fs::ReadDir,
    /// The driver directory whose binaries go, and those not visited yet.
    driver: Option<(PathBuf, fs::ReadDir)>,
}
impl UnreadableBinaries {
    fn below(base: &Path) -> Option<Self> {
        Some(Self {
            drivers: fs::read_dir(base).ok()?,
            driver: None,
        })
    }
    /// Removes the next file, or the directories a driver's last one leaves
    /// empty. False once nothing is left to visit.
    fn remove_next(&mut self) -> bool {
        let Some((directory, mut binaries)) = self.driver.take().or_else(|| self.next_driver())
        else {
            return false;
        };
        if let Some(Ok(binary)) = binaries.next() {
            let _ = fs::remove_file(binary.path());
            self.driver = Some((directory, binaries));
            return true;
        }
        // An open listing can keep its directory from being removed.
        drop(binaries);
        if fs::remove_dir(directory.join(super::UNREADABLE_BINARIES)).is_ok() {
            // Fails, as it should, where the driver has other records.
            let _ = fs::remove_dir(directory);
        }
        true
    }
    fn next_driver(&mut self) -> Option<(PathBuf, fs::ReadDir)> {
        self.drivers.by_ref().flatten().find_map(|entry| {
            let name = entry.file_name();
            let driver = name.to_str().is_some_and(|name| {
                name.len() == 64 && name.bytes().all(|byte| byte.is_ascii_hexdigit())
            });
            if !driver || !entry.file_type().is_ok_and(|kind| kind.is_dir()) {
                return None;
            }
            let directory = entry.path();
            let binaries = fs::read_dir(directory.join(super::UNREADABLE_BINARIES)).ok()?;
            Some((directory, binaries))
        })
    }
}

#[cfg(test)]
mod skip_log_tests {
    use super::*;

    /// A burst of 1000 skips logs ten warnings, not 1000.
    #[test]
    fn skips_log_the_first_and_then_each_power_of_two() {
        let counter = AtomicU64::new(0);
        let logged: Vec<u64> = (0..1000).filter_map(|_| SkipLog::count(&counter)).collect();
        assert_eq!(logged, [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]);
    }
}
