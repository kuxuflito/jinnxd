//! Allocation profiles and title/session lifetime, independent of native block mechanics.
use crate::{Device, Error, Result, graphics::AllocationSettings, memory_pool::Reservation};
use ash::vk;
use std::{
    collections::BTreeMap,
    fs,
    io::Read,
    path::{Path, PathBuf},
    sync::{Arc, Condvar, Mutex, Weak},
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct AllocationProfileKey {
    pub memory_type: u32,
    pub for_buffer: bool,
    pub mapped: bool,
}
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct AllocationProfileUsage {
    pub standard_blocks: usize,
    pub used_standard_bytes: u64,
}

/// One explicitly shared device session, which holds the pools' memory while a title runs
/// (`NativeMemoryPool::hold`) as [`HeldMemory`] says for the device. Host-cached memory is in the
/// kernel's own caching mode, so the profile neither reserves nor holds it.
///
/// Metadata holds no device or strong pool references. The worker retains a participant only
/// while it allocates or returns blocks for it.
pub struct AllocationProfile {
    inner: Arc<Inner>,
    worker: Mutex<Option<JoinHandle<()>>>,
}
/// How a running title holds the memory of the profile's pools, one choice for each device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HeldMemory {
    /// The GPU shares the processor's memory. The kernel changes the caching mode of each page it
    /// hands out or takes back there, about 30 ms for a standard block, in which no draw can be
    /// submitted, so the pools keep their blocks. Nothing is reserved when the title starts, and
    /// the blocks that stayed empty between two requests (`request_unused_release`) go back,
    /// since the rest of the system shares the memory. No profile is read or saved.
    ReturnUnused,
    /// The GPU has its own memory, which the settings ask to hold. The title's start reserves the
    /// blocks its earlier sessions used, read from its profile, and the pools keep every block
    /// until the title ends.
    Reserve,
}
struct DeviceProfileInfo {
    integrated: bool,
    vendor: u32,
    device: u32,
    type_count: u32,
    /// One bit for each memory type a running title holds.
    held_types: u32,
}
struct Inner {
    enabled: bool,
    held_memory: HeldMemory,
    minimum: u64,
    spare_blocks: usize,
    type_count: u32,
    held_types: u32,
    vendor: u32,
    device: u32,
    state: Mutex<State>,
    wake: Condvar,
    file_lock: Mutex<()>,
}
struct State {
    /// The profile file of the running title, or of the whole session when `fixed`.
    path: Option<PathBuf>,
    /// Whether the settings named the file, which then serves every title.
    fixed: bool,
    /// The standard blocks to reserve, less the keys the device refused.
    targets: BTreeMap<AllocationProfileKey, usize>,
    /// Whether the worker has targets to check.
    reserve: bool,
    participants: Vec<Participant>,
    peaks: BTreeMap<AllocationProfileKey, Peak>,
    next_id: u64,
    due: Option<Instant>,
    spares: BTreeMap<(u64, AllocationProfileKey), usize>,
    closed: bool,
    initialized: bool,
}
struct Participant {
    id: u64,
    pool: Weak<crate::graphics::NativeMemoryPool>,
    /// Whether the pool serves buffers; images otherwise.
    for_buffer: bool,
    /// Whether the worker returns the pool's unused blocks (`release_unused_blocks`).
    release_unused: bool,
    usage: BTreeMap<AllocationProfileKey, AllocationProfileUsage>,
}
#[derive(Default)]
struct Peak {
    current_blocks: usize,
    current_bytes: u64,
    bytes: u64,
}
#[derive(Clone)]
pub(crate) struct AllocationProfileRegistration(Arc<Registration>);
struct Registration {
    profile: Arc<AllocationProfile>,
    id: u64,
}
impl std::fmt::Debug for AllocationProfile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AllocationProfile")
            .field("enabled", &self.inner.enabled)
            .field("minimum", &self.inner.minimum)
            .finish_non_exhaustive()
    }
}
impl AllocationProfile {
    pub fn new(device: &Device, settings: &AllocationSettings) -> Result<Arc<Self>> {
        let profile = Self::lazy(device, settings);
        profile.initialize()?;
        Ok(profile)
    }
    /// Snapshot settings/device identity without file I/O, threads or native allocations.
    /// Cache constructors remain infallible; their first registered pool initializes it.
    pub fn lazy(device: &Device, settings: &AllocationSettings) -> Arc<Self> {
        let properties = unsafe {
            device
                .instance
                .raw
                .get_physical_device_properties(device.physical)
        };
        Self::create_lazy(
            settings,
            DeviceProfileInfo {
                integrated: properties.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU,
                vendor: properties.vendor_id,
                device: properties.device_id,
                type_count: device.memory.memory_type_count,
                held_types: (0..device.memory.memory_type_count)
                    .filter(|&memory_type| !device.is_host_cached(memory_type))
                    .fold(0, |types, memory_type| types | 1 << memory_type),
            },
        )
    }
    #[cfg(test)]
    fn create(settings: &AllocationSettings, info: DeviceProfileInfo) -> Result<Arc<Self>> {
        let profile = Self::create_lazy(settings, info);
        profile.initialize()?;
        Ok(profile)
    }
    fn create_lazy(settings: &AllocationSettings, info: DeviceProfileInfo) -> Arc<Self> {
        let DeviceProfileInfo {
            integrated,
            vendor,
            device,
            type_count,
            held_types,
        } = info;
        let explicit = settings
            .preallocation_profile
            .as_ref()
            .filter(|p| !p.as_os_str().is_empty())
            .cloned();
        let enabled = explicit.is_some() || settings.preallocation.unwrap_or(integrated);
        let spare_blocks = settings.spare_blocks.min(i32::MAX as usize);
        let inner = Arc::new(Inner {
            enabled,
            held_memory: match integrated {
                true => HeldMemory::ReturnUnused,
                false => HeldMemory::Reserve,
            },
            minimum: settings.standard_block_bytes(),
            spare_blocks,
            type_count,
            held_types,
            vendor,
            device,
            state: Mutex::new(State {
                fixed: explicit.is_some(),
                path: explicit,
                targets: BTreeMap::new(),
                reserve: false,
                participants: Vec::new(),
                peaks: BTreeMap::new(),
                next_id: 1,
                due: None,
                spares: BTreeMap::new(),
                closed: false,
                initialized: false,
            }),
            wake: Condvar::new(),
            file_lock: Mutex::new(()),
        });
        Arc::new(Self {
            inner,
            worker: Mutex::new(None),
        })
    }
    fn initialize(&self) -> Result<()> {
        let mut worker = self.worker.lock().unwrap_or_else(|e| e.into_inner());
        let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.closed {
            return Err(Error::Unsupported("closed allocation profile session"));
        }
        if state.initialized {
            return Ok(());
        }
        if let Some(path) = &state.path
            && self.inner.held_memory == HeldMemory::Reserve
        {
            state.targets = read_profile(path, self.inner.held_types);
        }
        if self.inner.enabled || self.inner.spare_blocks != 0 {
            let inner = self.inner.clone();
            *worker = Some(
                thread::Builder::new()
                    .name("allocation-profile".into())
                    .spawn(move || save_worker(inner))
                    .map_err(|error| {
                        Error::Message(format!("allocation profile worker startup: {error}"))
                    })?,
            );
        }
        state.initialized = true;
        Ok(())
    }
    pub(crate) fn enabled(&self) -> bool {
        self.inner.enabled
    }
    pub(crate) fn block_size(&self) -> u64 {
        self.inner.minimum
    }
    pub(crate) fn spare_blocks(&self) -> usize {
        self.inner.spare_blocks
    }
    pub(crate) fn validate_device(&self, device: &Device) -> Result<()> {
        let properties = unsafe {
            device
                .instance
                .raw
                .get_physical_device_properties(device.physical)
        };
        if properties.vendor_id != self.inner.vendor
            || properties.device_id != self.inner.device
            || device.memory.memory_type_count != self.inner.type_count
        {
            return Err(Error::Unsupported("allocation profile device identity"));
        }
        Ok(())
    }
    pub fn path(&self) -> Option<PathBuf> {
        self.inner
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .path
            .clone()
    }
    pub(crate) fn register(
        self: &Arc<Self>,
        pool: Weak<crate::graphics::NativeMemoryPool>,
    ) -> Result<AllocationProfileRegistration> {
        let Some(for_buffer) = pool
            .upgrade()
            .map(|pool| pool.class() == crate::graphics::MemoryPoolClass::Buffer)
        else {
            return Err(Error::Unsupported("expired allocation profile participant"));
        };
        self.initialize()?;
        let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.closed {
            return Err(Error::Unsupported("allocation profile closed"));
        }
        let id = state.next_id;
        state.next_id = id
            .checked_add(1)
            .ok_or(Error::Unsupported("allocation profile participant id"))?;
        state.participants.push(Participant {
            id,
            pool,
            for_buffer,
            release_unused: false,
            usage: BTreeMap::new(),
        });
        Ok(AllocationProfileRegistration(Arc::new(Registration {
            profile: self.clone(),
            id,
        })))
    }
    /// Uses the profile file in `directory` for the whole session, unless the settings or an
    /// earlier call named one.
    pub fn use_title_profile(&self, directory: &Path) -> Result<()> {
        if self.start_title(directory)? {
            let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            state.fixed = true;
        }
        Ok(())
    }
    /// Holds the pools' memory for the title whose cache is in `directory` until the returned
    /// owner drops, and reserves the blocks the title used before where the device's
    /// [`HeldMemory`] does. None when the session's profile is fixed, serves another running
    /// title, or is off.
    pub(crate) fn begin_title(self: &Arc<Self>, directory: &Path) -> Result<Option<TitleMemory>> {
        Ok(self
            .start_title(directory)?
            .then(|| TitleMemory(self.clone())))
    }
    /// Takes the profile file in `directory` for the running title; false when the session has
    /// a file already or the profile is off.
    fn start_title(&self, directory: &Path) -> Result<bool> {
        if !self.inner.enabled {
            return Ok(false);
        }
        self.initialize()?;
        let pools = {
            let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.closed || state.path.is_some() {
                return Ok(false);
            }
            let path = directory.join(format!(
                "vulkan_prealloc_{:04x}_{:04x}.txt",
                self.inner.vendor, self.inner.device
            ));
            if self.inner.held_memory == HeldMemory::Reserve {
                state.targets = read_profile(&path, self.inner.held_types);
                log::info!(
                    target: "Gpu",
                    "Reserving {} blocks of {} MiB for this title",
                    state.targets.values().sum::<usize>(),
                    self.inner.minimum >> 20
                );
            }
            state.path = Some(path);
            // The title's own peaks start at what the session holds now.
            for peak in state.peaks.values_mut() {
                peak.bytes = peak.current_bytes;
            }
            state.pools()
        };
        for pool in &pools {
            pool.hold(self.inner.held_memory);
        }
        self.inner.check_reservations();
        // The pools drop without the state's lock, which the last owner of a pool takes.
        drop(pools);
        Ok(true)
    }
    fn end_title(&self) -> Result<()> {
        let saved = self.save();
        let pools = {
            let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            state.path = None;
            state.targets.clear();
            state.reserve = false;
            state.due = None;
            state.pools()
        };
        for pool in pools {
            pool.end_hold();
        }
        saved.map(drop)
    }
    /// Saves the blocks the running title used at most to its profile; zero where the device's
    /// [`HeldMemory`] reads no profile.
    pub fn save(&self) -> Result<usize> {
        save(&self.inner)
    }
    /// Stops the deferred worker and saves while native owners still live.
    pub fn close(&self) -> Result<usize> {
        {
            let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            state.closed = true;
            self.inner.wake.notify_one();
        }
        if let Some(worker) = self.worker.lock().unwrap_or_else(|e| e.into_inner()).take() {
            // A weak participant upgraded by this worker may own the final
            // profile token. Its destruction closes this loop on the same thread.
            if worker.thread().id() != thread::current().id() {
                worker
                    .join()
                    .map_err(|_| Error::Message("allocation profile worker panicked".into()))?;
            }
        }
        self.save()
    }
}
impl Drop for AllocationProfile {
    fn drop(&mut self) {
        if let Err(error) = self.close() {
            eprintln!("allocation profile not saved: {error}");
        }
    }
}
/// The GPU memory of a running title. Dropping it saves what the title used and returns the
/// empty blocks to the device.
pub struct TitleMemory(Arc<AllocationProfile>);
impl Drop for TitleMemory {
    fn drop(&mut self) {
        if let Err(error) = self.0.end_title() {
            log::warn!(target: "Gpu", "Allocation profile not saved: {error}");
        }
    }
}
impl State {
    /// The live participants, which the caller uses without the state's lock.
    fn pools(&self) -> Vec<Arc<crate::graphics::NativeMemoryPool>> {
        self.participants
            .iter()
            .filter_map(|participant| participant.pool.upgrade())
            .collect()
    }
    /// A key whose blocks are below its target, with the first pool of its class: the
    /// session's shared domain registers before any other user of the class. The pool is
    /// upgraded without the state's lock, which the last owner of a pool takes.
    fn next_reservation(
        &self,
    ) -> Option<(
        AllocationProfileKey,
        Weak<crate::graphics::NativeMemoryPool>,
    )> {
        self.targets
            .iter()
            .filter(|&(key, &target)| {
                self.peaks
                    .get(key)
                    .is_none_or(|peak| peak.current_blocks < target)
            })
            .find_map(|(&key, _)| {
                let participant = self.participants.iter().find(|participant| {
                    participant.for_buffer == key.for_buffer && participant.pool.strong_count() > 0
                })?;
                Some((key, participant.pool.clone()))
            })
    }
}
impl Inner {
    /// Has the worker check the reservation targets again, after a pool was held.
    fn check_reservations(&self) {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).reserve = true;
        self.wake.notify_one();
    }
    /// Whether profiles are read and saved, and the profile follows the pools' usage for them.
    fn learns(&self) -> bool {
        self.enabled && self.held_memory == HeldMemory::Reserve
    }
}
impl AllocationProfileRegistration {
    /// Holds the memory of `pool`, the registered one, when a title runs.
    pub(crate) fn hold_while_title_runs(&self, pool: &crate::graphics::NativeMemoryPool) {
        let inner = &self.0.profile.inner;
        let mut state = inner.state.lock().unwrap_or_else(|e| e.into_inner());
        if !inner.enabled || state.path.is_none() {
            return;
        }
        // Under the state's lock, so that the title cannot end in between.
        pool.hold(inner.held_memory);
        state.reserve = true;
        inner.wake.notify_one();
    }
    /// Ends the reservation of blocks for the running title; the profile's live pools.
    pub(crate) fn stop_reserving(&self) -> Vec<Arc<crate::graphics::NativeMemoryPool>> {
        let inner = &self.0.profile.inner;
        let mut state = inner.state.lock().unwrap_or_else(|e| e.into_inner());
        state.targets.clear();
        state.pools()
    }
    /// Has the worker return the blocks of the registered pool that stayed empty since the last
    /// request, where a running title holds memory with [`HeldMemory::ReturnUnused`].
    pub(crate) fn request_unused_release(&self) {
        let inner = &self.0.profile.inner;
        if !inner.enabled || inner.held_memory != HeldMemory::ReturnUnused {
            return;
        }
        let mut state = inner.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.closed || state.path.is_none() {
            return;
        }
        if let Some(participant) = state.participants.iter_mut().find(|p| p.id == self.0.id) {
            participant.release_unused = true;
            inner.wake.notify_one();
        }
    }
    /// Coalesces the latest native spare deficit; zero cancels pending work.
    /// The native owner rechecks its empty count before allocating each block.
    pub(crate) fn request_spares(&self, key: AllocationProfileKey, count: usize) {
        let profile = &self.0.profile;
        if key.memory_type >= profile.inner.type_count {
            return;
        }
        let mut state = profile
            .inner
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if state.closed || !state.participants.iter().any(|p| p.id == self.0.id) {
            return;
        }
        let entry = (self.0.id, key);
        if count == 0 {
            state.spares.remove(&entry);
        } else {
            state.spares.insert(entry, count);
            profile.inner.wake.notify_one();
        }
    }
    pub(crate) fn update(&self, key: AllocationProfileKey, usage: AllocationProfileUsage) {
        let profile = &self.0.profile;
        if !profile.inner.learns() || profile.inner.held_types & (1 << key.memory_type) == 0 {
            return;
        }
        let mut state = profile
            .inner
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let Some(participant) = state.participants.iter_mut().find(|p| p.id == self.0.id) else {
            return;
        };
        let previous = participant.usage.insert(key, usage).unwrap_or_default();
        let peak = state.peaks.entry(key).or_default();
        peak.current_blocks = peak
            .current_blocks
            .saturating_sub(previous.standard_blocks)
            .saturating_add(usage.standard_blocks);
        peak.current_bytes = peak
            .current_bytes
            .saturating_sub(previous.used_standard_bytes)
            .saturating_add(usage.used_standard_bytes);
        let increased = peak.current_bytes > peak.bytes;
        peak.bytes = peak.bytes.max(peak.current_bytes);
        if increased && state.path.is_some() && !state.closed && state.due.is_none() {
            state.due = Some(Instant::now() + Duration::from_secs(3));
            profile.inner.wake.notify_one();
        }
    }
}
impl Drop for Registration {
    fn drop(&mut self) {
        let mut state = self
            .profile
            .inner
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(index) = state.participants.iter().position(|p| p.id == self.id) {
            let participant = state.participants.remove(index);
            state.spares.retain(|(id, _), _| *id != self.id);
            for (key, usage) in participant.usage {
                if let Some(peak) = state.peaks.get_mut(&key) {
                    peak.current_blocks = peak.current_blocks.saturating_sub(usage.standard_blocks);
                    peak.current_bytes =
                        peak.current_bytes.saturating_sub(usage.used_standard_bytes);
                }
            }
        }
    }
}
/// The blocks to reserve for a title that used `used` bytes at most: a tenth more, since the
/// peak differs between sessions and ranges between resources stay free, and one block. The
/// count follows the used bytes alone, so reserving it does not raise what is learned next.
fn learned(used: u64, size: u64) -> usize {
    if used == 0 {
        return 0;
    }
    ((used as f64 * 1.1 / size as f64).ceil() as u64)
        .saturating_add(1)
        .min(i32::MAX as u64) as usize
}
/// The blocks the file at `path` names for each key of the memory types in `held_types`.
fn read_profile(path: &Path, held_types: u32) -> BTreeMap<AllocationProfileKey, usize> {
    let mut profile = BTreeMap::new();
    // A valid profile has at most four entries per native memory type. Guard
    // malformed external files without introducing unbounded startup metadata.
    let Ok(file) = fs::File::open(path) else {
        return profile;
    };
    let mut text = String::new();
    if file
        .take(1024 * 1024 + 1)
        .read_to_string(&mut text)
        .is_err()
        || text.len() > 1024 * 1024
    {
        return profile;
    }
    for line in text.lines() {
        let mut fields = line.split(' ').filter(|s| !s.is_empty());
        let (Some(memory_type), Some(for_buffer), Some(mapped), Some(count), None) = (
            fields.next(),
            fields.next(),
            fields.next(),
            fields.next(),
            fields.next(),
        ) else {
            continue;
        };
        let (Ok(memory_type), Ok(count)) = (
            memory_type.trim().parse::<u32>(),
            count.trim().parse::<i32>(),
        ) else {
            continue;
        };
        if memory_type >= u32::BITS || held_types & (1 << memory_type) == 0 || count <= 0 {
            continue;
        }
        profile.insert(
            AllocationProfileKey {
                memory_type,
                for_buffer: for_buffer == "1",
                mapped: mapped == "1",
            },
            count as usize,
        );
    }
    profile
}
fn save(inner: &Inner) -> Result<usize> {
    let _file = inner.file_lock.lock().unwrap_or_else(|e| e.into_inner());
    let state = inner.state.lock().unwrap_or_else(|e| e.into_inner());
    if !state.initialized || inner.held_memory != HeldMemory::Reserve {
        return Ok(0);
    }
    let Some(path) = state.path.clone() else {
        return Ok(0);
    };
    let session: Vec<_> = state
        .peaks
        .iter()
        .filter_map(|(&key, peak)| {
            let count = learned(peak.bytes, inner.minimum);
            (count != 0).then_some((key, count))
        })
        .collect();
    drop(state);
    let mut profile = read_profile(&path, inner.held_types);
    for (key, count) in session {
        profile
            .entry(key)
            .and_modify(|old| *old = (*old).max(count))
            .or_insert(count);
    }
    let mut text = String::new();
    for (key, count) in &profile {
        use std::fmt::Write;
        writeln!(
            text,
            "{} {} {} {}",
            key.memory_type,
            u8::from(key.for_buffer),
            u8::from(key.mapped),
            count
        )
        .unwrap();
    }
    let mut temporary = path.as_os_str().to_os_string();
    temporary.push(".tmp");
    let temporary = PathBuf::from(temporary);
    fs::write(&temporary, text)
        .and_then(|_| fs::rename(&temporary, &path))
        .map_err(|e| Error::Message(format!("allocation profile {}: {e}", path.display())))?;
    Ok(profile.len())
}
fn save_worker(inner: Arc<Inner>) {
    let mut state = inner.state.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        if state.closed {
            return;
        }
        if state.due.is_some_and(|due| due <= Instant::now()) {
            state.due = None;
            drop(state);
            if let Err(error) = save(&inner) {
                eprintln!("allocation profile not saved: {error}");
            }
            state = inner.state.lock().unwrap_or_else(|e| e.into_inner());
            continue;
        }
        if let Some(((id, key), count)) = state.spares.pop_first() {
            let pool = state
                .participants
                .iter()
                .find(|p| p.id == id)
                .map(|p| p.pool.clone());
            drop(state);
            if let Some(pool) = pool.and_then(|p| p.upgrade())
                && pool.supports_profile_key(key)
                && let Err(error) = pool.preallocate(key, count)
            {
                eprintln!("allocation spare growth stopped: {error}");
            }
            state = inner.state.lock().unwrap_or_else(|e| e.into_inner());
            continue;
        }
        if let Some(participant) = state.participants.iter_mut().find(|p| p.release_unused) {
            participant.release_unused = false;
            let pool = participant.pool.clone();
            drop(state);
            // The blocks drop here, outside every lock, and not on the thread that presents.
            if let Some(pool) = pool.upgrade() {
                pool.release_unused_blocks();
            }
            state = inner.state.lock().unwrap_or_else(|e| e.into_inner());
            continue;
        }
        if state.reserve {
            let Some((key, pool)) = state.next_reservation() else {
                state.reserve = false;
                continue;
            };
            // Cleared while the block is allocated: a pool that is not held yet leaves it so,
            // until holding the pool sets it again (`check_reservations`).
            state.reserve = false;
            drop(state);
            let reserved = pool
                .upgrade()
                .map_or(Ok(Reservation::Made), |pool| pool.reserve_block(key));
            state = inner.state.lock().unwrap_or_else(|e| e.into_inner());
            match reserved {
                Ok(Reservation::Made) => state.reserve = true,
                // A refusal leaves the title to allocate as it needs.
                Ok(Reservation::Refused) => {
                    state.targets.remove(&key);
                    state.reserve = true;
                }
                Ok(Reservation::NotHeld) => {}
                Err(error) => {
                    state.targets.remove(&key);
                    state.reserve = true;
                    log::warn!(target: "Gpu", "Memory reservation stopped: {error}");
                }
            }
            continue;
        }
        state = match state.due {
            None => inner.wake.wait(state).unwrap_or_else(|e| e.into_inner()),
            Some(due) => {
                let Some(wait) = due.checked_duration_since(Instant::now()) else {
                    continue;
                };
                inner
                    .wake
                    .wait_timeout(state, wait)
                    .unwrap_or_else(|e| e.into_inner())
                    .0
            }
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    struct Files(PathBuf);
    impl Files {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!(
                "jinnxd-allocation-profile-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed),
            ));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
    }
    impl Drop for Files {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }
    fn info() -> DeviceProfileInfo {
        DeviceProfileInfo {
            integrated: false,
            vendor: 0x1002,
            device: 0x163f,
            type_count: 2,
            held_types: 0b11,
        }
    }
    #[test]
    fn title_and_explicit_files_preserve_precedence_and_flags() {
        let files = Files::new();
        let settings = AllocationSettings {
            min_block_bytes: 4096,
            preallocation: Some(true),
            ..Default::default()
        };
        let title = AllocationProfile::create(&settings, info()).unwrap();
        title.use_title_profile(&files.0).unwrap();
        let title_path = files.0.join("vulkan_prealloc_1002_163f.txt");
        assert_eq!(title.path(), Some(title_path.clone()));
        assert_eq!(title.save().unwrap(), 0, "an unused title learns nothing");
        assert!(
            title.begin_title(&files.0.join("other")).unwrap().is_none(),
            "a fixed profile serves every title"
        );
        assert_eq!(title.path(), Some(title_path));
        title.close().unwrap();
        let path = files.0.join("explicit.txt");
        fs::write(
            &path,
            "1 1 1 2\n1 1 1 3\n0 false other 4\n9 1 1 5\n0 1 1 -2\nbad\n",
        )
        .unwrap();
        let settings = AllocationSettings {
            min_block_bytes: 4096,
            preallocation: Some(false),
            preallocation_profile: Some(path.clone()),
            ..Default::default()
        };
        let explicit = AllocationProfile::create(&settings, info()).unwrap();
        assert!(
            explicit.enabled(),
            "explicit startup overrides disabled title policy"
        );
        explicit.use_title_profile(&files.0).unwrap();
        assert_eq!(explicit.path(), Some(path.clone()));
        assert_eq!(explicit.close().unwrap(), 2);
        assert_eq!(fs::read_to_string(path).unwrap(), "0 0 0 4\n1 1 1 3\n");
    }
    #[test]
    fn learning_preserves_fractional_rounding_and_existing_history() {
        assert_eq!(learned(0, 4096), 0);
        assert_eq!(learned(3 * 4096, 4096), 5);
        let files = Files::new();
        let path = files.0.join("learned.txt");
        fs::write(&path, "0 0 0 7\n").unwrap();
        let profile = AllocationProfile::create(
            &AllocationSettings {
                min_block_bytes: 4096,
                preallocation_profile: Some(path.clone()),
                ..Default::default()
            },
            info(),
        )
        .unwrap();
        profile.inner.state.lock().unwrap().peaks.insert(
            AllocationProfileKey {
                memory_type: 0,
                for_buffer: false,
                mapped: false,
            },
            Peak {
                bytes: 3 * 4096,
                ..Default::default()
            },
        );
        assert_eq!(profile.save().unwrap(), 1);
        assert_eq!(fs::read_to_string(path).unwrap(), "0 0 0 7\n");
        profile.close().unwrap();
    }
    #[test]
    fn final_owner_closes_its_own_worker_without_a_cycle() {
        use std::sync::mpsc;
        let profile = AllocationProfile::create_lazy(
            &AllocationSettings {
                preallocation: Some(false),
                ..Default::default()
            },
            info(),
        );
        assert!(profile.worker.lock().unwrap().is_none());
        let weak = Arc::downgrade(&profile);
        let (release, gate) = mpsc::channel();
        let (completed, observe) = mpsc::channel();
        let owner = profile.clone();
        let worker = thread::spawn(move || {
            gate.recv_timeout(Duration::from_secs(5)).unwrap();
            drop(owner);
            completed.send(()).unwrap();
        });
        *profile.worker.lock().unwrap() = Some(worker);
        drop(profile);
        release.send(()).unwrap();
        observe.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(weak.upgrade().is_none());
    }
}
