//! Runtime address index, positional record reads and non-blocking append batches.
use super::{
    COMPACTION_SUFFIX, codec,
    format::{self, Identity, Loaded, Location, Record},
    hash,
};
use jinnxd_memory::GuestMemory;
use rustc_hash::FxHashMap;
use std::{
    fs::{self, File, OpenOptions},
    io::{self, Read},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, MutexGuard, RwLock, TryLockError,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::Instant,
};

const FLUSH_THRESHOLD: usize = 4 << 20;
const BATCH_LIMIT: usize = 64 << 20;
const MERGE_COPY_CHUNK_BYTES: u64 = 1 << 20;
mod compaction;

struct Index {
    entries: FxHashMap<u64, Location>,
    min_start: u64,
    max_end: u64,
    live_bytes: u64,
    dead: usize,
}
impl Default for Index {
    fn default() -> Self {
        Self {
            entries: FxHashMap::default(),
            min_start: u64::MAX,
            max_end: 0,
            live_bytes: 0,
            dead: 0,
        }
    }
}
impl Index {
    fn add(&mut self, address: u64, location: Location) {
        let replace = self.entries.get(&address).is_none_or(|previous| {
            let guest_changed = previous.guest_start == location.guest_start
                && previous.guest_size == location.guest_size
                && previous.hash != location.hash;
            guest_changed || location.high_quality || !previous.high_quality
        });
        if let Some(previous) = self.entries.get(&address) {
            self.dead += 1;
            if replace {
                self.live_bytes -= previous.compressed_length as u64;
            }
        }
        if replace {
            self.insert(address, location);
        }
    }
    fn insert(&mut self, address: u64, location: Location) {
        self.min_start = self.min_start.min(location.guest_start);
        self.max_end = self
            .max_end
            .max(location.guest_start.saturating_add(location.guest_size));
        self.live_bytes += location.compressed_length as u64;
        self.entries.insert(address, location);
    }
    fn remove(&mut self, address: u64) {
        if let Some(location) = self.entries.remove(&address) {
            self.live_bytes -= location.compressed_length as u64;
            self.dead += 1;
        }
    }
}

/// The persistent compiler and memory identities a client can load.
pub fn native_cache_targets(call_flags: bool, debugger: bool) -> Vec<String> {
    crate::x86_64::compiler::cache_target_compatibility(call_flags, debugger)
        .iter()
        .flat_map(|compatibility| {
            [false, true]
                .map(|native_memory| Identity::new(compatibility, native_memory).transfer_key())
        })
        .collect()
}

/// Checks a transferred cache without mapping or executing translated code.
pub fn validate_native_cache(source: &Path, targets: &[String]) -> io::Result<bool> {
    let identity = Identity::stored(source)?;
    if !targets.contains(&identity.transfer_key()) {
        return Ok(false);
    }
    let loaded = format::read_verified(source, &identity, &|| Ok(()))?;
    Ok(!loaded.failed && !loaded.locations.is_empty())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeCacheMerge {
    Merged,
    Unchanged,
    Incompatible,
}

/// Adds missing translation units from an identical native cache format.
/// The caller holds the program's cache ownership through publication.
/// A failed checkpoint discards the staged file.
pub fn merge_native_cache(
    destination: &Path,
    source: &Path,
    check: &dyn Fn() -> io::Result<()>,
) -> io::Result<NativeCacheMerge> {
    check()?;
    let identity = Identity::stored(destination)?;
    if identity != Identity::stored(source)? {
        return Ok(NativeCacheMerge::Incompatible);
    }
    let local = format::read_verified(destination, &identity, check)?;
    let incoming = format::read_verified(source, &identity, check)?;
    let mut local_addresses =
        rustc_hash::FxHashSet::with_capacity_and_hasher(local.locations.len(), Default::default());
    for (address, _) in local.locations {
        check()?;
        local_addresses.insert(address);
    }
    let mut new = Index::default();
    for (address, location) in incoming.locations {
        check()?;
        if !local_addresses.contains(&address) {
            new.add(address, location);
        }
    }
    if new.entries.is_empty() {
        return Ok(NativeCacheMerge::Unchanged);
    }
    let directory = destination
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let staged = copy_to_staged(destination, directory, check)?;
    let mut records = Vec::new();
    let mut bytes = 0;
    let file = File::open(source)?;
    for (address, location) in new.entries {
        check()?;
        if location.compressed_length > format::MAX_TRANSFER_PAYLOAD {
            return Err(super::invalid(
                "native cache payload exceeds the transfer limit",
            ));
        }
        let mut packed = vec![0; location.compressed_length];
        read_at(&file, &mut packed, location.offset)?;
        let payload = codec::decompress(
            &packed,
            location.length,
            location.codec,
            incoming.dictionary.as_ref(),
        )?;
        bytes += payload.len();
        records.push(Record {
            address,
            guest_start: location.guest_start,
            guest_size: location.guest_size,
            hash: location.hash,
            high_quality: location.high_quality,
            code_length: location.code_length,
            relocation_count: location.relocation_count,
            payload,
        });
        if bytes >= FLUSH_THRESHOLD {
            format::append(
                &staged,
                &identity,
                &records,
                codec::SESSION_LEVEL,
                local.dictionary.as_ref(),
                0,
            )?;
            records.clear();
            bytes = 0;
        }
    }
    if !records.is_empty() {
        format::append(
            &staged,
            &identity,
            &records,
            codec::SESSION_LEVEL,
            local.dictionary.as_ref(),
            0,
        )?;
    }
    OpenOptions::new().write(true).open(&staged)?.sync_all()?;
    check()?;
    staged.persist(destination).map_err(|error| error.error)?;
    Ok(NativeCacheMerge::Merged)
}

/// The most units `matching_percentage` compares.
const COMPARED_UNITS: usize = 64;

/// The share of a cache's units that match the code in `memory`, measured on units spread over
/// the cache at `path`; 0 for a cache that `identity` did not write.
pub(in crate::dispatch) fn matching_percentage(
    path: &Path,
    identity: &Identity,
    memory: &dyn GuestMemory,
) -> io::Result<usize> {
    let units = format::read_valid_chunks(path, identity)?.locations;
    let compared = units
        .iter()
        .step_by(units.len().div_ceil(COMPARED_UNITS).max(1));
    let count = compared.len();
    let matching = compared
        .filter(|(_, unit)| {
            let Ok(size) = i32::try_from(unit.guest_size) else {
                return false;
            };
            let mut code = vec![0; size as usize];
            memory.read(unit.guest_start, &mut code).is_ok() && hash(&code) == unit.hash
        })
        .count();
    Ok(matching * 100 / count.max(1))
}

/// Copies `destination` into a new temporary file in `directory` and returns the file's path
/// with no handle of either file left open: the merge appends to the copy through its own
/// handles, which Windows refuses while another handle writes the file, and replaces
/// `destination` with it, which Windows refuses while a handle of `destination` is open.
fn copy_to_staged(
    destination: &Path,
    directory: &Path,
    check: &dyn Fn() -> io::Result<()>,
) -> io::Result<tempfile::TempPath> {
    let mut staged = tempfile::NamedTempFile::new_in(directory)?;
    let mut retained = File::open(destination)?;
    loop {
        check()?;
        if io::copy(
            &mut (&mut retained).take(MERGE_COPY_CHUNK_BYTES),
            &mut staged,
        )? < MERGE_COPY_CHUNK_BYTES
        {
            break;
        }
    }
    Ok(staged.into_temp_path())
}
#[derive(Default)]
struct Batch {
    records: Vec<Record>,
    bytes: usize,
}
struct Handle {
    file: Option<File>,
    dictionary: Option<Arc<[u8]>>,
    generation: u64,
}
struct Writer {
    disposed: bool,
    session_start: Option<Instant>,
    compaction_disabled: bool,
    training_failed: bool,
    last_trained_live_count: usize,
    last_counters: Option<String>,
}
#[derive(Default)]
struct Counters {
    written: AtomicU64,
    chunks_written: AtomicU64,
    dropped: AtomicU64,
    installed: AtomicU64,
    stale: AtomicU64,
    bytes_read: AtomicU64,
    decompress_nanos: AtomicU64,
}
enum ReadPurpose {
    Install,
    Compaction,
}
pub(in crate::dispatch) struct Store {
    path: PathBuf,
    identity: Identity,
    index: Mutex<Index>,
    batch: Mutex<Batch>,
    writer: Mutex<Writer>,
    handle: RwLock<Handle>,
    flush_queued: AtomicBool,
    flush_when_full: AtomicBool,
    stop_requested: AtomicBool,
    /// Whether a write failed: set with the batch locked, read without it.
    failed: AtomicBool,
    write_active: AtomicUsize,
    counters: Counters,
}
impl Store {
    pub(in crate::dispatch) fn load(path: &Path, identity: Identity) -> io::Result<Arc<Self>> {
        let mut compact_path = path.as_os_str().to_owned();
        compact_path.push(COMPACTION_SUFFIX);
        if let Err(error) = fs::remove_file(Path::new(&compact_path))
            && error.kind() != io::ErrorKind::NotFound
        {
            log::warn!(target: "Ptc", "Could not delete '{}' ({error}).", Path::new(&compact_path).display());
        }
        let mut load_error = None;
        let loaded = match format::read(path, &identity, 0) {
            Ok(loaded) => loaded,
            Err(error) => {
                load_error = Some(error);
                Loaded::default()
            }
        };
        let mut index = Index::default();
        for (address, location) in loaded.locations {
            index.add(address, location);
        }
        index.entries.shrink_to_fit();

        let trained = if loaded.dictionary.is_some() {
            index.entries.len()
        } else {
            0
        };
        let file = match File::open(path) {
            Ok(file) => Some(file),
            Err(error) if error.kind() == io::ErrorKind::NotFound => None,
            Err(error) => {
                load_error.get_or_insert(error);
                None
            }
        };
        if let Some(error) = load_error {
            log::warn!(target: "Ptc", "Translation cache '{}' could not be read ({error}); starting empty.", path.display());
        }
        if loaded.failed {
            log::warn!(target: "Ptc", "Translation cache '{}' could not be truncated; not appending to it this session.", path.display());
        }
        log::info!(target: "Ptc", "Translation cache indexed: {} units in {} chunks ({} bytes, {} dead, dictionary: {}).", index.entries.len(), loaded.chunks, loaded.length, index.dead, if loaded.dictionary.is_some() { "yes" } else { "no" });
        Ok(Arc::new(Self {
            path: path.into(),
            identity,
            index: Mutex::new(index),
            batch: Mutex::default(),
            writer: Mutex::new(Writer {
                disposed: false,
                session_start: None,
                compaction_disabled: false,
                training_failed: false,
                last_trained_live_count: trained,
                last_counters: None,
            }),
            handle: RwLock::new(Handle {
                file,
                dictionary: loaded.dictionary,
                generation: 0,
            }),
            flush_queued: AtomicBool::new(false),
            flush_when_full: AtomicBool::new(false),
            stop_requested: AtomicBool::new(false),
            failed: AtomicBool::new(loaded.failed),
            write_active: AtomicUsize::new(0),
            counters: Counters::default(),
        }))
    }
    pub(in crate::dispatch) fn contains(&self, address: u64) -> bool {
        self.index.lock().unwrap().entries.contains_key(&address)
    }
    pub(in crate::dispatch) fn location(&self, address: u64) -> Option<Location> {
        self.index.lock().unwrap().entries.get(&address).cloned()
    }
    pub(in crate::dispatch) fn mark_stale(&self, address: u64, expected: &Location) {
        let mut index = self.index.lock().unwrap();
        if index.entries.get(&address).is_some_and(|current| {
            current.offset == expected.offset && current.generation == expected.generation
        }) {
            index.remove(address);
            self.counters.stale.fetch_add(1, Ordering::Relaxed);
        }
    }
    pub(in crate::dispatch) fn installed(&self) {
        self.counters.installed.fetch_add(1, Ordering::Relaxed);
    }
    pub(in crate::dispatch) fn restore_counts(&self) -> (u64, u64) {
        (
            self.counters.installed.load(Ordering::Relaxed),
            self.counters.stale.load(Ordering::Relaxed),
        )
    }
    pub(in crate::dispatch) fn remove_range(&self, address: u64, size: u64) {
        if size == 0 {
            return;
        }
        let end = address.saturating_add(size);
        let mut index = self.index.lock().unwrap();
        if address >= index.max_end || end <= index.min_start {
            return;
        }
        let overlaps: Vec<_> = index
            .entries
            .iter()
            .filter_map(|(&entry, location)| {
                (location.guest_start < end
                    && address < location.guest_start.saturating_add(location.guest_size))
                .then_some(entry)
            })
            .collect();
        for address in overlaps {
            index.remove(address);
        }
    }
    pub(in crate::dispatch) fn remove_blacklisted(&self, addresses: impl IntoIterator<Item = u64>) {
        let mut index = self.index.lock().unwrap();
        for address in addresses {
            index.remove(address);
        }
    }
    pub(in crate::dispatch) fn read_payload(&self, location: &Location) -> io::Result<Vec<u8>> {
        self.read(location, ReadPurpose::Install)
    }
    fn read_compaction(&self, location: &Location) -> io::Result<Vec<u8>> {
        self.read(location, ReadPurpose::Compaction)
    }
    fn read(&self, location: &Location, purpose: ReadPurpose) -> io::Result<Vec<u8>> {
        let (packed, dictionary) = {
            let handle = self.handle.read().unwrap();
            if location.generation != handle.generation {
                return Err(io::Error::other("translation cache layout changed"));
            }
            let file = handle
                .file
                .as_ref()
                .ok_or_else(|| io::Error::other("translation cache is closed"))?;
            let mut packed = vec![0; location.compressed_length];
            read_at(file, &mut packed, location.offset)?;
            (packed, handle.dictionary.clone())
        };
        let started = Instant::now();
        let result = codec::decompress(
            &packed,
            location.length,
            location.codec,
            dictionary.as_ref(),
        );
        if matches!(purpose, ReadPurpose::Install) {
            self.counters
                .bytes_read
                .fetch_add(packed.len() as u64, Ordering::Relaxed);
            self.counters
                .decompress_nanos
                .fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        result
    }
    pub(super) fn stopped(&self) -> bool {
        self.stop_requested.load(Ordering::Acquire) || self.failed.load(Ordering::Acquire)
    }
    pub(super) fn preparation_counts(&self) -> (u64, u64) {
        (
            self.counters.written.load(Ordering::Relaxed),
            self.counters.dropped.load(Ordering::Relaxed),
        )
    }
    pub(super) fn finish_preparation(
        self: &Arc<Self>,
        written_start: u64,
        dropped_start: u64,
        stopped: bool,
    ) -> super::preparation::PreparationOutcome {
        let stopped = stopped || self.stopped();
        let flush_failed = self.flush().is_err();
        let (written, dropped) = self.preparation_counts();
        let compacted = !stopped && written > written_start && self.compact(true);
        super::preparation::PreparationOutcome {
            stopped,
            write_failed: flush_failed || self.failed.load(Ordering::Acquire),
            compacted,
            dictionary: self.has_dictionary(),
            written: (written - written_start) as usize,
            dropped: (dropped - dropped_start) as usize,
        }
    }
    pub(in crate::dispatch) fn flush_when_full(&self) {
        self.flush_when_full.store(true, Ordering::Release);
    }
    pub(in crate::dispatch) fn try_append(self: &Arc<Self>, record: Record) -> bool {
        let queue = loop {
            let mut batch = self.batch.lock().unwrap();
            if self.failed.load(Ordering::Acquire) {
                self.counters.dropped.fetch_add(1, Ordering::Relaxed);
                return false;
            }
            if batch.bytes.saturating_add(record.payload.len()) > BATCH_LIMIT {
                if !batch.records.is_empty() && self.flush_when_full.load(Ordering::Acquire) {
                    drop(batch);
                    if self.flush().is_err() {
                        self.counters.dropped.fetch_add(1, Ordering::Relaxed);
                        return false;
                    }
                    continue;
                }
                self.counters.dropped.fetch_add(1, Ordering::Relaxed);
                return false;
            }
            self.counters.written.fetch_add(1, Ordering::Relaxed);
            batch.bytes += record.payload.len();
            batch.records.push(record);
            break batch.bytes >= FLUSH_THRESHOLD;
        };
        if queue {
            self.queue_flush();
        }
        true
    }
    // The queued task never waits behind a writer. The lock owner resubmits a
    // pending batch after unlocking; a failed task also checks after clearing
    // its queued bit, covering the unlock/clear race.
    fn queue_flush(self: &Arc<Self>) {
        if self.write_active.load(Ordering::Acquire) != 0
            || self.batch.lock().unwrap().bytes < FLUSH_THRESHOLD
            || self.flush_queued.swap(true, Ordering::AcqRel)
        {
            return;
        }
        let store = self.clone();
        rayon::spawn_fifo(move || {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                match store.writer.try_lock() {
                    Ok(writer) => {
                        let mut writer = WriteGuard::new(&store, writer);
                        store.flush_locked(&mut writer)
                    }
                    Err(TryLockError::WouldBlock) => Ok(()),
                    Err(TryLockError::Poisoned(error)) => {
                        let mut writer = WriteGuard::new(&store, error.into_inner());
                        store.flush_locked(&mut writer)
                    }
                }
            }));
            if result.is_err() {
                store.mark_failed(0, &io::Error::other("translation cache flush panicked"));
            }
            store.flush_queued.store(false, Ordering::Release);
            store.queue_flush();
        });
    }
    fn write(self: &Arc<Self>) -> WriteGuard<'_> {
        self.write_active.fetch_add(1, Ordering::AcqRel);
        WriteGuard {
            store: self,
            writer: Some(
                self.writer
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner),
            ),
        }
    }
    pub(in crate::dispatch) fn mark_session_start(self: &Arc<Self>) {
        self.write().session_start = Some(Instant::now());
    }
    pub(in crate::dispatch) fn log_indexed(&self) {
        let index = self.index.lock().unwrap();
        log::info!(target: "Ptc", "{} cached units indexed ({} dead).", index.entries.len(), index.dead);
    }
    pub(in crate::dispatch) fn flush_above_half_limit(self: &Arc<Self>) -> io::Result<()> {
        if self.batch.lock().unwrap().bytes > BATCH_LIMIT / 2 {
            self.flush()
        } else {
            Ok(())
        }
    }
    fn mark_failed(&self, taken: usize, error: &io::Error) {
        let mut batch = self.batch.lock().unwrap();
        self.counters
            .dropped
            .fetch_add((taken + batch.records.len()) as u64, Ordering::Relaxed);
        self.failed.store(true, Ordering::Release);
        batch.records.clear();
        batch.bytes = 0;
        log::warn!(target: "Ptc", "Translation cache disabled for this session: cannot write '{}' ({error}).", self.path.display());
    }
    pub(in crate::dispatch) fn flush(self: &Arc<Self>) -> io::Result<()> {
        self.flush_locked(&mut self.write())
    }
    fn flush_locked(self: &Arc<Self>, writer: &mut Writer) -> io::Result<()> {
        let (records, failed) = {
            let mut batch = self.batch.lock().unwrap();
            if batch.records.is_empty() {
                return Ok(());
            }
            batch.bytes = 0;
            (
                std::mem::take(&mut batch.records),
                self.failed.load(Ordering::Acquire),
            )
        };
        if writer.disposed || failed {
            self.counters
                .dropped
                .fetch_add(records.len() as u64, Ordering::Relaxed);
            return Ok(());
        }
        let handle = self.handle.read().unwrap();
        let result = format::append(
            &self.path,
            &self.identity,
            &records,
            codec::SESSION_LEVEL,
            handle.dictionary.as_ref(),
            handle.generation,
        );
        drop(handle);
        match result {
            Ok(locations) => {
                self.counters.chunks_written.fetch_add(1, Ordering::Relaxed);
                let mut index = self.index.lock().unwrap();
                for (address, location) in locations {
                    index.add(address, location);
                }
                drop(index);
                if self.handle.read().unwrap().file.is_none() {
                    let mut handle = self.handle.write().unwrap();
                    match File::open(&self.path) {
                        Ok(file) => handle.file = Some(file),
                        Err(error) => {
                            self.mark_failed(records.len(), &error);
                            return Err(error);
                        }
                    }
                }
                Ok(())
            }
            Err(error) => {
                self.mark_failed(records.len(), &error);
                Err(error)
            }
        }
    }
    pub(in crate::dispatch) fn request_stop(&self) {
        self.stop_requested.store(true, Ordering::Release);
    }
    pub(in crate::dispatch) fn close(self: &Arc<Self>) {
        self.request_stop();
        let mut writer = self.write();
        writer.disposed = true;
        self.log_counters(&mut writer);
        self.handle.write().unwrap().file = None;
    }
    fn log_counters(&self, writer: &mut Writer) {
        let counters = &self.counters;
        let (installed, stale) = self.restore_counts();
        let line = format!(
            "Translation cache: {} units written, {} chunks, {} dropped, {} installed, {} stale, {:.1} MB read, {:.1} ms decompressing{}.",
            counters.written.load(Ordering::Relaxed),
            counters.chunks_written.load(Ordering::Relaxed),
            counters.dropped.load(Ordering::Relaxed),
            installed,
            stale,
            counters.bytes_read.load(Ordering::Relaxed) as f64 / (1024.0 * 1024.0),
            counters.decompress_nanos.load(Ordering::Relaxed) as f64 / 1_000_000.0,
            if self.failed.load(Ordering::Acquire) {
                ", write failed"
            } else {
                ""
            }
        );
        if writer.last_counters.as_ref() != Some(&line) {
            log::info!(target: "Ptc", "{line}");
            writer.last_counters = Some(line);
        }
    }
}
struct WriteGuard<'a> {
    store: &'a Arc<Store>,
    writer: Option<MutexGuard<'a, Writer>>,
}
impl<'a> WriteGuard<'a> {
    fn new(store: &'a Arc<Store>, writer: MutexGuard<'a, Writer>) -> Self {
        store.write_active.fetch_add(1, Ordering::AcqRel);
        Self {
            store,
            writer: Some(writer),
        }
    }
}
impl std::ops::Deref for WriteGuard<'_> {
    type Target = Writer;
    fn deref(&self) -> &Writer {
        self.writer.as_ref().unwrap()
    }
}
impl std::ops::DerefMut for WriteGuard<'_> {
    fn deref_mut(&mut self) -> &mut Writer {
        self.writer.as_mut().unwrap()
    }
}
impl Drop for WriteGuard<'_> {
    fn drop(&mut self) {
        drop(self.writer.take());
        self.store.write_active.fetch_sub(1, Ordering::AcqRel);
        self.store.queue_flush();
    }
}
fn read_at(file: &File, bytes: &mut [u8], offset: u64) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(bytes, offset)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut read = 0;
        while read < bytes.len() {
            let count = file.seek_read(&mut bytes[read..], offset + read as u64)?;
            if count == 0 {
                return Err(io::ErrorKind::UnexpectedEof.into());
            }
            read += count;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dispatch::{persistent::format::Record, provider::CompileProvider};
    use std::{sync::mpsc, time::Duration};

    #[test]
    fn native_cache_merge_keeps_local_and_compatible_units() {
        let directory = tempfile::tempdir().unwrap();
        let local = directory.path().join("local.ptc2");
        let other = directory.path().join("other.ptc2");
        let compatibility = crate::x86_64::compiler::OptimizingProvider::default().compatibility();
        let identity = Identity::new(&compatibility, true);
        let record = |address, byte| Record {
            address,
            guest_start: address,
            guest_size: 4,
            hash: [0; 16],
            high_quality: true,
            code_length: 1,
            relocation_count: 0,
            payload: vec![byte],
        };
        format::append(
            &local,
            &identity,
            &[record(0x1000, 7)],
            codec::SESSION_LEVEL,
            None,
            0,
        )
        .unwrap();
        format::append(
            &other,
            &identity,
            &[record(0x1000, 8), record(0x2000, 9)],
            codec::SESSION_LEVEL,
            None,
            0,
        )
        .unwrap();
        assert_eq!(
            merge_native_cache(&local, &other, &|| Ok(())).unwrap(),
            NativeCacheMerge::Merged
        );
        assert_eq!(
            merge_native_cache(&local, &other, &|| Ok(())).unwrap(),
            NativeCacheMerge::Unchanged
        );
        let store = Store::load(&local, identity).unwrap();
        for (address, value) in [(0x1000, 7), (0x2000, 9)] {
            assert_eq!(
                store
                    .read_payload(&store.location(address).unwrap())
                    .unwrap(),
                vec![value]
            );
        }
    }

    #[test]
    fn threshold_flush_releases_workers_and_retains_record_tail() {
        let root =
            std::env::temp_dir().join(format!("jinnxd-store-handoff-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let path = root.join("units.ptc2");
        let identity = Identity::new(
            &crate::x86_64::compiler::OptimizingProvider::default().compatibility(),
            false,
        );
        let store = Store::load(&path, identity.clone()).unwrap();
        let record = |address, length, byte| Record {
            address,
            guest_start: address,
            guest_size: 4,
            hash: [0; 16],
            high_quality: false,
            code_length: length,
            relocation_count: 0,
            payload: vec![byte; length],
        };
        // A compaction owns this same guard while it rewrites the file.
        let writer = store.write();
        // Threshold flushing continues after a compaction stop request.
        store.request_stop();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let (sent, received) = mpsc::channel();
        pool.install(|| {
            assert!(store.try_append(record(0x1000, FLUSH_THRESHOLD, 7)));
            assert!(store.try_append(record(0x2000, FLUSH_THRESHOLD, 9)));
            rayon::spawn_fifo(move || sent.send(()).unwrap());
        });
        received
            .recv_timeout(Duration::from_secs(5))
            .expect("the compute worker must remain available while the writer is held");
        drop(writer);
        let deadline = Instant::now() + Duration::from_secs(5);
        while !store.contains(0x2000) {
            assert!(
                Instant::now() < deadline,
                "pending threshold batch was not handed back to the queue"
            );
            std::thread::yield_now();
        }
        assert!(store.try_append(record(0x3000, 64, 11)));
        store.flush().unwrap();
        store.close();
        let loaded = Store::load(&path, identity).unwrap();
        for (address, length, byte) in [
            (0x1000, FLUSH_THRESHOLD, 7),
            (0x2000, FLUSH_THRESHOLD, 9),
            (0x3000, 64, 11),
        ] {
            let payload = loaded
                .read_payload(&loaded.location(address).unwrap())
                .unwrap();
            assert_eq!(payload.len(), length);
            assert!(payload.iter().all(|&value| value == byte));
        }
        loaded.close();
        fs::remove_dir_all(root).unwrap();
    }
}
