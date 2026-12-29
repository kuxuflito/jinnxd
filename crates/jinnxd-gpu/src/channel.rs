mod host;
mod schedule;
mod semaphore;
use crate::command::{Flow, Parked, SyncpointWait, Wait};
use crate::semaphore::{SemaphoreAcquire, Width};
use crate::synchronization::{
    CounterOrdering, CounterOrderingOwner, SyncpointError, SyncpointManager, SyncpointWaiter,
};
use crate::{
    ChannelClasses, CommandStream, CommandWords, Engine, Entry, GpuAddressSpace, MacroCall,
    MapError, PhysicalMemory,
};
use jinnxd_common::host_time::HostInstant;
use jinnxd_kernel::RetainedProcessMemory;
use schedule::Schedule;
pub(crate) use semaphore::{FifoSemaphore, ReleaseOrder, run_semaphore};
use std::{
    collections::{BTreeMap, TryReserveError},
    fmt,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicI32, AtomicU64, AtomicUsize, Ordering},
    },
    time::Duration,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ChannelId(pub u64);
#[derive(Debug)]
pub enum ChannelError {
    Closed,
    InvalidChannel,
    /// Host memory for queued commands or channel metadata could not be
    /// allocated.
    Allocation(TryReserveError),
    InvalidRegister(u32),
    UnsupportedObject(u32),
    UnboundSubchannel(u8),
    /// A Host semaphore method jinnxd does not perform: the semaphore
    /// address, the method's value and why.
    UnsupportedSemaphore {
        address: u64,
        operation: u32,
        reason: crate::semaphore::Unsupported,
    },
    /// A Host method that has no Switch 2 Host operation, or whose operation
    /// a user channel cannot perform: the method's byte offset and value.
    UnsupportedHostMethod {
        method: u32,
        value: u32,
    },
    Memory(MapError),
    /// A write through a device address, at this GPU address, to a page
    /// guest DRAM held no data for, when every page of the process's pool
    /// held another page's writes.
    AddressPoolFull {
        address: u64,
    },
    Syncpoint(SyncpointError),
    Native(Arc<jinnxd_vulkan::Error>),
    Engine(&'static str),
    Backend(Box<dyn std::error::Error + Send + Sync>),
    /// The installed host driver's executor could not complete its work.
    HostDriver(crate::HostDriverFailure),
}
impl fmt::Display for ChannelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::HostDriver(error) => write!(f, "GPU host driver: {error}"),
            _ => write!(f, "GPU channel: {self:?}"),
        }
    }
}
impl std::error::Error for ChannelError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::HostDriver(error) => Some(error),
            Self::Backend(error) => Some(error.as_ref()),
            _ => None,
        }
    }
}
impl From<TryReserveError> for ChannelError {
    fn from(e: TryReserveError) -> Self {
        Self::Allocation(e)
    }
}
impl From<MapError> for ChannelError {
    fn from(e: MapError) -> Self {
        Self::Memory(e)
    }
}
impl From<SyncpointError> for ChannelError {
    fn from(e: SyncpointError) -> Self {
        Self::Syncpoint(e)
    }
}
pub(crate) struct ChannelAddressSpace {
    pub writer: Arc<Mutex<GpuAddressSpace>>,
    pub reader: GpuAddressSpace,
}
impl ChannelAddressSpace {
    pub(crate) fn new(writer: Arc<Mutex<GpuAddressSpace>>) -> Self {
        let reader = writer.lock().unwrap().read_view();
        Self { writer, reader }
    }
}
impl Clone for ChannelAddressSpace {
    fn clone(&self) -> Self {
        Self {
            writer: self.writer.clone(),
            reader: self.reader.read_view(),
        }
    }
}

/// The channel's live address-space binding, replaced by `bind_address_space`.
pub(crate) struct ChannelBinding {
    pub(crate) memory: RetainedProcessMemory,
    destruction: Arc<AtomicU64>,
    dispatch_generation: Arc<AtomicU64>,
    space: Mutex<ChannelAddressSpace>,
    /// Counts replacements, so the GPU thread keeps its view until one happens.
    generation: AtomicU64,
}
impl ChannelBinding {
    fn new(
        space: ChannelAddressSpace,
        memory: RetainedProcessMemory,
        destruction: Arc<AtomicU64>,
        dispatch_generation: Arc<AtomicU64>,
    ) -> Self {
        Self {
            memory,
            destruction,
            dispatch_generation,
            space: Mutex::new(space),
            generation: AtomicU64::new(0),
        }
    }
    pub(crate) fn is_destroyed(&self) -> bool {
        let generation = self.destruction.load(Ordering::Acquire);
        generation != 0 && generation <= self.dispatch_generation.load(Ordering::Acquire)
    }
    pub(crate) fn current(&self) -> ChannelAddressSpace {
        self.space.lock().unwrap().clone()
    }
    pub(crate) fn read_view(&self) -> GpuAddressSpace {
        self.space.lock().unwrap().reader.read_view()
    }
    /// The bound address space's writer handle.
    pub(crate) fn writer(&self) -> Arc<Mutex<GpuAddressSpace>> {
        self.space.lock().unwrap().writer.clone()
    }
    pub(crate) fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }
    fn replace(&self, space: ChannelAddressSpace) {
        let mut current = self.space.lock().unwrap();
        *current = space;
        self.generation.fetch_add(1, Ordering::Release);
    }
}

/// Wakes the queue owner while every channel with work is parked: syncpoint
/// callbacks, semaphore releases, submissions, interrupts and channel closes
/// signal it, and shutdown closes it. It also holds the memory acquires
/// being evaluated, which every release and payload report of their value
/// checks.
#[derive(Default)]
pub(crate) struct WaitEvent {
    /// Signalled since the last wait; closed.
    state: Mutex<(bool, bool)>,
    signal: Condvar,
    /// Semaphore releases published so far.
    releases: AtomicU64,
    /// The memory acquire of each channel from its first read until it
    /// ends; releases publish on the back and counter threads. Lock order:
    /// this lock, then the memory tracker's; publishers take it only after
    /// their memory write.
    watches: Mutex<Vec<AcquireWatch>>,
    /// The length of `watches`, which the owner checks between buffers
    /// without the lock.
    watched: AtomicUsize,
}
/// A naturally aligned value a release or payload report stored atomically.
#[derive(Clone, Copy)]
pub(crate) struct PublishedValue {
    /// The CPU address of the value.
    pub(crate) address: u64,
    pub(crate) width: Width,
    pub(crate) replaced: u64,
    pub(crate) written: u64,
}
/// A memory acquire that releases of its value check, and the record of
/// the value's CPU address while the acquire waits.
///
/// The console's Host retries an acquire until its value meets it, and an
/// engine performs a release once the work before it completes, so a value
/// stays in memory for at least the GPU time of the work between it and the
/// next release, and a waiting channel polls it there. jinnxd publishes a
/// release when the back reaches it: a front drain, or counter reports that
/// complete together, publish several in a row, so a value can be replaced
/// before the owner reads the acquire again. Each release and payload report
/// therefore checks the value it wrote and the value it replaced. The
/// written value was in memory after the watch began; the replaced one was
/// there until this store, unless the store raced the start of the watch.
/// Either way only a value that was in memory meets the acquire.
struct AcquireWatch {
    channel: ChannelId,
    /// The CPU address of the value.
    address: u64,
    acquire: SemaphoreAcquire,
    met: bool,
    /// Write tracking of the value at `address` while the channel is
    /// parked, so that a CPU write signals the owner.
    tracking: Option<jinnxd_memory::RegionHandle>,
}
impl WaitEvent {
    pub(crate) fn signal(&self) {
        self.state.lock().unwrap().0 = true;
        self.signal.notify_all();
    }
    /// Counts a published release or payload report and signals. With the
    /// value it stored, it marks met each watched acquire of that address
    /// that the replaced or the written value meets; an acquire wider than
    /// the store reads bytes it did not write and is not checked. A store
    /// without a value, unaligned, is not checked against watched acquires;
    /// their reads still see it.
    pub(crate) fn published(&self, value: Option<PublishedValue>) {
        if let Some(value) = value {
            for watch in self.watches.lock().unwrap().iter_mut() {
                let SemaphoreAcquire {
                    payload,
                    width,
                    condition,
                    ..
                } = watch.acquire;
                if watch.address == value.address
                    && !watch.met
                    && width.bytes() <= value.width.bytes()
                {
                    watch.met = condition.is_met(width, value.replaced, payload)
                        || condition.is_met(width, value.written, payload);
                }
            }
        }
        self.releases.fetch_add(1, Ordering::Release);
        self.signal();
    }
    /// Starts checking the acquire of `channel` of the value at CPU address
    /// `address` against releases, replacing the channel's earlier acquire.
    fn watch(
        &self,
        channel: ChannelId,
        address: u64,
        acquire: SemaphoreAcquire,
    ) -> Result<(), TryReserveError> {
        let mut watches = self.watches.lock().unwrap();
        let watch = AcquireWatch {
            channel,
            address,
            acquire,
            met: false,
            tracking: None,
        };
        match watches.iter_mut().find(|watch| watch.channel == channel) {
            Some(existing) => *existing = watch,
            None => {
                watches.try_reserve(1)?;
                watches.push(watch);
                self.watched.store(watches.len(), Ordering::Relaxed);
            }
        }
        Ok(())
    }
    /// Whether the acquire of `channel` is met: `read`, the result of a read
    /// of its value, says so or a release met it. The watch of a met
    /// acquire ends.
    fn met(&self, channel: ChannelId, read: bool) -> bool {
        let mut watches = self.watches.lock().unwrap();
        let watched = watches.iter().position(|watch| watch.channel == channel);
        let released = watched.is_some_and(|index| watches[index].met);
        if let Some(index) = watched.filter(|_| read || released) {
            watches.swap_remove(index);
            self.watched.store(watches.len(), Ordering::Relaxed);
        }
        read || released
    }
    fn has_watches(&self) -> bool {
        self.watched.load(Ordering::Relaxed) != 0
    }
    /// Ends the acquires of channels `keep` rejects.
    fn retain_watches(&self, mut keep: impl FnMut(ChannelId) -> bool) {
        let mut watches = self.watches.lock().unwrap();
        watches.retain(|watch| keep(watch.channel));
        self.watched.store(watches.len(), Ordering::Relaxed);
    }
    fn releases(&self) -> u64 {
        self.releases.load(Ordering::Acquire)
    }
    fn close(&self) {
        self.state.lock().unwrap().1 = true;
        self.signal.notify_all();
    }
    /// Waits for the next signal, or for `timeout` when there is one,
    /// returning at once after shutdown.
    fn wait(&self, timeout: Option<Duration>) {
        let state = self.state.lock().unwrap();
        let pending = |state: &mut (bool, bool)| !state.0 && !state.1;
        let mut state = match timeout {
            Some(timeout) => {
                self.signal
                    .wait_timeout_while(state, timeout, pending)
                    .unwrap()
                    .0
            }
            None => self.signal.wait_while(state, pending).unwrap(),
        };
        state.0 = false;
    }
}

#[derive(Clone)]
pub struct ChannelContext {
    pub id: ChannelId,
    pub memory: RetainedProcessMemory,
    /// Binding captured with this context. New memory operations use the live reader.
    pub address_space: Arc<Mutex<GpuAddressSpace>>,
    pub syncpoints: SyncpointManager,
    pub(crate) counters: CounterOrdering,
    pub reports: crate::GuestCounterReports,
    pub sequence: Arc<AtomicI32>,
    epoch: HostInstant,
    fast_gpu_time: Arc<AtomicBool>,
    pub(crate) errors: Arc<Mutex<Option<ChannelError>>>,
    /// The queue owner's wait event, which every semaphore release signals
    /// so that parked acquires are evaluated again.
    pub(crate) wait_event: Arc<WaitEvent>,
    /// The back's order of semaphore writes between render queues, on the
    /// back's copy of the context when the renderer has a compute queue.
    pub(crate) release_order: Option<Arc<semaphore::ReleaseOrder>>,
    /// The render queue of the channel's work, on the back's copy of the
    /// context: the graphics queue for the first channel opened, the
    /// compute queue for later ones when the renderer has one.
    pub(crate) render_queue: jinnxd_vulkan::GpuQueue,
    // The live reader shares the page table without taking its writer lock.
    // The binding lock is released before memory operations or callbacks.
    binding: Arc<ChannelBinding>,
    destruction: Arc<AtomicU64>,
}
impl ChannelContext {
    pub fn is_destroyed(&self) -> bool {
        self.binding.is_destroyed()
    }
    pub fn current_address_space(&self) -> Arc<Mutex<GpuAddressSpace>> {
        self.binding.writer()
    }
    pub(crate) fn read_view(&self) -> GpuAddressSpace {
        self.binding.read_view()
    }
    pub(crate) fn current_binding(&self) -> ChannelAddressSpace {
        self.binding.current()
    }
    pub(crate) fn live_binding(&self) -> Arc<ChannelBinding> {
        self.binding.clone()
    }
    /// The channel's back writes the semaphore or report at GPU address
    /// `address` of `space`.
    pub(crate) fn semaphore_written(&self, space: &GpuAddressSpace, address: u64) {
        let Some(order) = &self.release_order else {
            return;
        };
        // An address that does not translate writes nothing an acquire reads.
        let Ok(address) = space.translate(address) else {
            return;
        };
        if let Err(error) = order.written(address, self.render_queue) {
            self.record_error(ChannelError::Backend(Box::new(error)));
        }
    }
    /// Starts checking the memory `acquire` of the channel, whose value
    /// `space` maps, against the releases published from now on (see
    /// `AcquireWatch`). It precedes the acquire's first read.
    pub(crate) fn watch_acquire(
        &self,
        space: &GpuAddressSpace,
        acquire: SemaphoreAcquire,
    ) -> Result<(), ChannelError> {
        if let Some((address, _)) = acquire.memory_range() {
            self.wait_event
                .watch(self.id, space.translate(address)?, acquire)?;
        }
        Ok(())
    }
    /// Whether `acquire` is met: its value, read through `space`, meets it,
    /// or, for an acquire of memory, a release since `watch_acquire` did.
    pub(crate) fn acquire_met(
        &self,
        space: &GpuAddressSpace,
        acquire: SemaphoreAcquire,
    ) -> Result<bool, ChannelError> {
        let read = acquire.is_met(&self.memory, space, &self.syncpoints)?;
        if acquire.memory_range().is_none() {
            return Ok(read);
        }
        Ok(self.wait_event.met(self.id, read))
    }
    pub(crate) fn record_error(&self, error: ChannelError) {
        *self.errors.lock().unwrap() = Some(error);
    }
    pub fn advance_sequence(&self) {
        self.sequence.fetch_add(1, Ordering::AcqRel);
    }
    pub fn timestamp(&self) -> u64 {
        let ns = self.epoch.elapsed().as_nanos() as u64;
        timestamp_ticks(ns, self.fast_gpu_time.load(Ordering::Relaxed))
    }
}
/// A queue entry, with words captured at submission when requested.
pub(crate) struct CommandBuffer {
    entry: Entry,
    words: Option<Vec<u32>>,
    /// The word after the FIFO wait that parked the buffer.
    resume: Option<u32>,
    /// The acquire that parked the buffer; none for a syncpoint wait.
    parked_by: Option<SemaphoreAcquire>,
    /// Set once the buffer waited for a fetch sync, after which the back
    /// has applied every Host write its fetch must see: whether its read
    /// flushes tracking, as the front decided before it parked the buffer.
    synced_flush: Option<bool>,
    /// The buffer's place in submission order across channels, which the
    /// schedule sets when it queues the buffer.
    order: u64,
}
impl CommandBuffer {
    /// Whether the buffer is the rest of a parked one.
    pub(crate) fn is_resumed(&self) -> bool {
        self.resume.is_some()
    }
    /// Whether the read of a buffer that waited for a fetch sync flushes
    /// tracking, as decided before it parked; `None` when it did not wait.
    pub(crate) fn synced_flush(&self) -> Option<bool> {
        self.synced_flush
    }
    /// Parks the buffer, before the words it fetches run, until the back
    /// has applied the records before ring position `position`, which end
    /// with the fetch sync that publishes the Host writes its fetch must
    /// see. `flush` is whether its read then flushes tracking.
    pub(crate) fn park_for_fetch(self, position: u64, flush: bool) -> ParkedBuffer {
        ParkedBuffer {
            buffer: Self {
                synced_flush: Some(flush),
                ..self
            },
            wait: Wait::FetchSync(position),
        }
    }
    /// The GPU address and byte size of the buffer's words when they are
    /// read as it runs: it is, or follows, a GPFIFO entry with the sync
    /// flag, or a channel that fetches at dispatch submitted it, or it
    /// resumes after a semaphore acquire. Its fetch follows the Host
    /// processing of the work before it.
    pub(crate) fn fetched_range(&self) -> Option<(u64, u64)> {
        self.words
            .is_none()
            .then_some((self.entry.address, u64::from(self.entry.word_count) * 4))
    }
}
/// What the front does next in a pass.
pub(crate) enum Next {
    /// Runs a buffer of the channel, or the rest of a parked one.
    Buffer(ChannelId, CommandBuffer),
    /// Waits until the back has applied every record before the ring
    /// position: every channel with work is parked, and one waits for that
    /// fetch sync.
    WaitForBack(u64),
}
/// A buffer stopped by a FIFO wait, to be resumed after it.
pub(crate) struct ParkedBuffer {
    buffer: CommandBuffer,
    wait: Wait,
}
/// When a channel reads the words of the GPFIFO entries submitted before
/// the first entry with the sync flag; later entries are always read as
/// they run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EntryFetch {
    /// At submission, the Switch 1 driver's contract.
    Submission,
    /// As the channel runs them. Switch 2 programs write a command buffer
    /// after they submit it, and release a semaphore that an acquire before
    /// the buffer waits on.
    Dispatch,
}
struct Channel {
    context: ChannelContext,
    syncpoint: u32,
    fetch: EntryFetch,
}
struct State {
    channels: BTreeMap<ChannelId, Arc<Mutex<Channel>>>,
    next_channel: u64,
    schedule: Schedule,
    /// Submissions and interrupts set this flag; a queue wait clears it.
    signaled: bool,
    closed: bool,
}
struct Shared {
    state: Mutex<State>,
    /// Physical memory registered by process memory owner.
    physical_memory: Mutex<Vec<Arc<PhysicalMemory>>>,
    wake: Condvar,
    interrupt: AtomicBool,
    syncpoints: SyncpointManager,
    counters: CounterOrdering,
    sequence: Arc<AtomicI32>,
    dispatch_generation: Arc<AtomicU64>,
    reports: crate::GuestCounterReports,
    epoch: HostInstant,
    fast_gpu_time: Arc<AtomicBool>,
    errors: Arc<Mutex<Option<ChannelError>>>,
    events: Arc<WaitEvent>,
    /// The host driver's executor until the back takes it.
    host_driver: Mutex<Option<crate::host_driver::InstalledDriver>>,
    /// The host driver queued work since the back last ran its executor.
    host_driver_wake: Arc<HostDriverWake>,
    /// The game is stopping ([`GpuRuntime::stop_host_driver`]).
    host_driver_stopping: Arc<AtomicBool>,
}
/// How a host driver's threads tell `GPU.Back` to run the executor: a flag the back takes when
/// no record of the front waits, and the back's thread, which a wake unparks.
#[derive(Default)]
pub(crate) struct HostDriverWake {
    work: AtomicBool,
    back: std::sync::OnceLock<std::thread::Thread>,
}
impl HostDriverWake {
    fn wake(&self) {
        self.work.store(true, Ordering::Release);
        if let Some(back) = self.back.get() {
            back.unpark();
        }
    }
    /// Makes the calling thread the one a wake unparks, before it first looks for work.
    pub(crate) fn register_back(&self) {
        self.back.get_or_init(std::thread::current);
    }
    /// Whether work arrived that the back has not taken.
    pub(crate) fn pending(&self) -> bool {
        self.work.load(Ordering::Acquire)
    }
    /// Takes the work that arrived: a wake after this sets the flag again.
    pub(crate) fn take(&self) -> bool {
        self.work.swap(false, Ordering::AcqRel)
    }
}
/// Packet state and FIFO registers retained with a channel on the GPU thread.
pub(crate) struct ChannelProcessor {
    stream: CommandStream,
    fifo: [u32; 0x60],
}
impl ChannelProcessor {
    pub(crate) fn new(architecture: crate::GpuArchitecture) -> Self {
        Self {
            stream: CommandStream::new(architecture),
            fifo: [0; 0x60],
        }
    }
    /// Whether `buffer` is read as it runs and all its words call one
    /// macro of the compute class, which can take them unread.
    pub(crate) fn feeds_macro(&self, buffer: &CommandBuffer) -> bool {
        !buffer.is_resumed()
            && buffer.words.is_none()
            && self.stream.feeds_macro(buffer.entry.word_count)
    }
    /// Sends the words of `buffer`, which `feeds_macro` admitted, to their
    /// macro unread.
    pub(crate) fn process_unread(
        &mut self,
        context: &ChannelContext,
        buffer: &CommandBuffer,
        classes: impl FifoClasses,
    ) -> Result<(), ChannelError> {
        let entry = buffer.entry;
        let mut classes = FifoClass {
            classes,
            registers: &mut self.fifo,
            context,
            architecture: self.stream.architecture(),
            host_words: false,
        };
        self.stream
            .process_unread(entry.address, entry.word_count, &mut classes)
    }
    /// Processes one buffer, or the rest of a parked one. Words not captured
    /// at submission are read in place when contiguous, or copied through
    /// `space` into reusable scratch, with tracking flushes when `flush`
    /// is set. A buffer parked by a syncpoint wait comes back with its words
    /// captured when it parks, so words after the wait are read then rather
    /// than after the wait ends; the Switch 1 push buffer fetch reads ahead
    /// in the same way. A buffer parked by a semaphore acquire comes back
    /// without them and reads them again once the acquire succeeds: a
    /// Switch 2 program writes the words after an acquire before it releases
    /// the semaphore.
    #[inline]
    pub(crate) fn process(
        &mut self,
        context: &ChannelContext,
        space: &GpuAddressSpace,
        buffer: &CommandBuffer,
        flush: bool,
        scratch: &mut Vec<u32>,
        classes: impl FifoClasses,
    ) -> Result<Option<ParkedBuffer>, ChannelError> {
        let entry = buffer.entry;
        let words = match &buffer.words {
            Some(words) => CommandWords::from(&words[..]),
            None => {
                let view = context.memory.device_view();
                let size = entry.word_count as usize * 4;
                match space.contiguous_bytes(&view, entry.address, size, flush)? {
                    Some(bytes) => CommandWords::in_place(bytes),
                    None => {
                        fetch(context, space, entry, flush, scratch)?;
                        CommandWords::from(&scratch[..])
                    }
                }
            }
        };
        let mut classes = classes;
        let start = match buffer.resume {
            Some(resume) => {
                classes.wait_ended(buffer.parked_by)?;
                resume as usize
            }
            None => 0,
        };
        let mut classes = FifoClass {
            classes,
            registers: &mut self.fifo,
            context,
            architecture: self.stream.architecture(),
            host_words: entry.address == HOST_WORDS_ADDRESS,
        };
        let Some(Parked { resume, wait }) =
            self.stream
                .process(entry.address, words, start, &mut classes)?
        else {
            return Ok(None);
        };
        let captured = buffer.words.is_some();
        Ok(Some(park(
            entry,
            buffer.order,
            words,
            captured,
            resume,
            wait,
        )?))
    }
}
/// The rest of a buffer that a wait parked. After a syncpoint wait, or with
/// words captured at submission, it runs from its words as they are now;
/// after a semaphore acquire it reads the guest's words again.
#[cold]
#[inline(never)]
fn park(
    entry: Entry,
    order: u64,
    words: CommandWords<'_>,
    captured: bool,
    resume: usize,
    wait: Wait,
) -> Result<ParkedBuffer, ChannelError> {
    let words = if captured || matches!(wait, Wait::Syncpoint(_)) {
        let mut owned = Vec::new();
        owned.try_reserve_exact(words.len())?;
        owned.resize(words.len(), 0);
        words.read_into(bytemuck::cast_slice_mut(&mut owned));
        Some(owned)
    } else {
        None
    };
    let parked_by = match wait {
        Wait::Semaphore(acquire) => Some(acquire),
        Wait::Syncpoint(_) | Wait::FetchSync(_) => None,
    };
    Ok(ParkedBuffer {
        buffer: CommandBuffer {
            entry,
            words,
            resume: Some(u32::try_from(resume).expect("a buffer has at most u32::MAX words")),
            parked_by,
            synced_flush: None,
            order,
        },
        wait,
    })
}
/// Producers enqueue captured command buffers; one native owner dispatches
/// without retaining the admission lock or a process-policy guard around
/// engine calls.
///
/// There is no fixed channel or queue capacity. Blocking a submitter for
/// queue space could deadlock when the queue head needs a later submission
/// or Host1x work submitted through the same NV server thread. Queue allocation
/// failure is returned to the caller.
#[derive(Clone)]
pub struct GpuRuntime {
    shared: Arc<Shared>,
}
impl GpuRuntime {
    /// A runtime and its queue's one consumer, which the GPU thread's
    /// executor owns.
    pub fn new() -> (Self, QueueOwner) {
        Self::new_with_counter_ordering(CounterOrderingOwner::default())
    }
    fn new_with_counter_ordering(counter_thread: CounterOrderingOwner) -> (Self, QueueOwner) {
        let counters = (*counter_thread).clone();
        let errors = Arc::new(Mutex::new(None));
        let (reports, report_consumers) =
            crate::GuestCounterReports::new(counters.clone(), errors.clone());
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                channels: BTreeMap::new(),
                next_channel: 1,
                schedule: Schedule::default(),
                signaled: false,
                closed: false,
            }),
            physical_memory: Mutex::new(Vec::new()),
            wake: Condvar::new(),
            interrupt: AtomicBool::new(false),
            syncpoints: SyncpointManager::default(),
            counters,
            sequence: Arc::new(AtomicI32::new(0)),
            dispatch_generation: Arc::new(AtomicU64::new(0)),
            reports,
            epoch: HostInstant::now(),
            fast_gpu_time: Arc::new(AtomicBool::new(true)),
            errors,
            events: Arc::default(),
            host_driver: Mutex::new(None),
            host_driver_wake: Arc::default(),
            host_driver_stopping: Arc::default(),
        });
        (
            Self {
                shared: shared.clone(),
            },
            QueueOwner {
                shared,
                counter_thread,
                report_consumers,
                waiters: Vec::new(),
                acquires: AcquireChecks::default(),
            },
        )
    }
    /// Gives the back the executor of the host driver of the process whose memory is
    /// `memory`; it runs from the next `host_driver_work` on.
    pub fn install_host_driver(
        &self,
        executor: Box<dyn crate::HostDriverExecutor>,
        memory: jinnxd_kernel::RetainedProcessMemory,
    ) {
        *self.shared.host_driver.lock().unwrap() = Some((executor, memory));
    }
    /// The host driver queued work: the back runs its executor once no record of the front
    /// waits. The executor's work depends on no record of the front: the front's channels
    /// order their work against the host driver's only through syncpoints, whose increments
    /// wake the executor themselves.
    pub fn host_driver_work(&self) {
        self.shared.host_driver_wake.wake();
    }
    /// A weak wake callback for a host driver's completion worker. Retaining it does not
    /// keep the runtime or an executor waiting to be taken by the back alive.
    pub fn host_driver_waker(&self) -> impl Fn() + Send + Sync + 'static {
        let shared = Arc::downgrade(&self.shared);
        move || {
            if let Some(shared) = shared.upgrade() {
                Self { shared }.host_driver_work();
            }
        }
    }
    /// The game is stopping: the host driver runs and submits nothing more. A loading game can
    /// leave seconds of work, which its end would otherwise wait for.
    pub fn stop_host_driver(&self) {
        self.shared
            .host_driver_stopping
            .store(true, Ordering::Release);
    }
    /// Set once the game is stopping, for the host driver's submissions.
    pub fn host_driver_stopping(&self) -> Arc<AtomicBool> {
        self.shared.host_driver_stopping.clone()
    }
    pub(crate) fn host_driver_wake(&self) -> Arc<HostDriverWake> {
        self.shared.host_driver_wake.clone()
    }
    pub(crate) fn take_host_driver(&self) -> Option<crate::host_driver::InstalledDriver> {
        self.shared.host_driver.lock().unwrap().take()
    }
    /// Wakes the queue owner's wait for a parked channel without ending a
    /// run in progress.
    pub fn wake(&self) {
        self.shared.events.signal();
    }
    pub(crate) fn sequence(&self) -> Arc<AtomicI32> {
        self.shared.sequence.clone()
    }
    pub fn syncpoints(&self) -> &SyncpointManager {
        &self.shared.syncpoints
    }
    /// Sets the rate of the timestamps the emulated GPU reports.
    pub fn set_gpu_time(&self, time: GpuTime) {
        self.shared
            .fast_gpu_time
            .store(time == GpuTime::Fast, Ordering::Relaxed);
    }
    /// Opens a channel on an allocated syncpoint, or on syncpoint 0 when
    /// allocation is exhausted, that reads its entries as `fetch` says.
    /// Closing a channel on 0 releases no syncpoint.
    pub fn open_channel(
        &self,
        memory: RetainedProcessMemory,
        fetch: EntryFetch,
    ) -> Result<ChannelId, ChannelError> {
        let mut state = self.shared.state.lock().unwrap();
        if state.closed {
            return Err(ChannelError::Closed);
        }
        let id = ChannelId(state.next_channel);
        state.next_channel += 1;
        state.schedule.open(id)?;
        let syncpoint = match self.shared.syncpoints.allocate(false) {
            Err(SyncpointError::Exhausted) => 0,
            result => result?,
        };
        let maps = Arc::new(Mutex::new(GpuAddressSpace::default()));
        let destruction = Arc::new(AtomicU64::new(0));
        let binding = Arc::new(ChannelBinding::new(
            ChannelAddressSpace::new(maps.clone()),
            memory.clone(),
            destruction.clone(),
            self.shared.dispatch_generation.clone(),
        ));
        state.channels.insert(
            id,
            Arc::new(Mutex::new(Channel {
                context: ChannelContext {
                    id,
                    memory,
                    address_space: maps,
                    syncpoints: self.shared.syncpoints.clone(),
                    counters: self.shared.counters.clone(),
                    reports: self.shared.reports.clone(),
                    sequence: self.shared.sequence.clone(),
                    epoch: self.shared.epoch,
                    fast_gpu_time: self.shared.fast_gpu_time.clone(),
                    errors: self.shared.errors.clone(),
                    wait_event: self.shared.events.clone(),
                    release_order: None,
                    render_queue: jinnxd_vulkan::GpuQueue::Graphics,
                    binding,
                    destruction,
                },
                syncpoint,
                fetch,
            })),
        );
        Ok(id)
    }
    fn channel(&self, id: ChannelId) -> Result<Arc<Mutex<Channel>>, ChannelError> {
        self.shared
            .state
            .lock()
            .unwrap()
            .channels
            .get(&id)
            .cloned()
            .ok_or_else(|| ChannelError::InvalidChannel)
    }
    pub fn channel_context(&self, id: ChannelId) -> Result<ChannelContext, ChannelError> {
        Ok(self.channel(id)?.lock().unwrap().context.clone())
    }
    /// The number of buffers of channels other than `id` that could run now,
    /// queued on channels that are not parked.
    pub(crate) fn runnable_for_other_channels(&self, id: ChannelId) -> usize {
        self.shared
            .state
            .lock()
            .unwrap()
            .schedule
            .runnable_except(id)
    }
    pub fn channel_syncpoint(&self, id: ChannelId) -> Result<u32, ChannelError> {
        Ok(self.channel(id)?.lock().unwrap().syncpoint)
    }
    pub fn bind_address_space(
        &self,
        id: ChannelId,
        space: Arc<Mutex<GpuAddressSpace>>,
    ) -> Result<(), ChannelError> {
        let owner = self.channel(id)?;
        let context = owner.lock().unwrap().context.clone();
        // Compare and reuse one observed pair; another publisher may replace
        // the live binding immediately after this snapshot is selected.
        let current = context.current_binding();
        let binding = if Arc::ptr_eq(&current.writer, &space) {
            current
        } else {
            ChannelAddressSpace::new(space.clone())
        };
        // The read view carries the physical memory, so the prune does not
        // wait for a mapping writer.
        let physical = binding.reader.physical().cloned();
        let mut channel = owner.lock().unwrap();
        channel.context.binding.replace(binding);
        channel.context.address_space = space.clone();
        drop(channel);
        if let Some(physical) = physical {
            physical.queue_prune();
        }
        Ok(())
    }
    /// Reuses physical memory for the same owner, or registers it on first use.
    pub(crate) fn register_process(&self, memory: &RetainedProcessMemory) -> Arc<PhysicalMemory> {
        let mut registry = self.shared.physical_memory.lock().unwrap();
        if let Some(physical) = registry
            .iter()
            .find(|physical| physical.memory().same_memory_owner(memory))
        {
            return physical.clone();
        }
        let physical = PhysicalMemory::new(memory.clone());
        registry.push(physical.clone());
        physical
    }
    /// Removes and disposes the physical memory registered for this owner.
    pub(crate) fn unregister_process(&self, memory: &RetainedProcessMemory) {
        let removed = {
            let mut registry = self.shared.physical_memory.lock().unwrap();
            registry
                .iter()
                .position(|physical| physical.memory().same_memory_owner(memory))
                .map(|index| registry.remove(index))
        };
        if let Some(physical) = removed {
            physical.dispose();
        }
    }
    /// Creates an address space sharing the process's registered physical
    /// memory, for the channels of a guest of `architecture`.
    pub fn create_address_space(
        &self,
        memory: &RetainedProcessMemory,
        architecture: crate::GpuArchitecture,
    ) -> Arc<Mutex<GpuAddressSpace>> {
        Arc::new(Mutex::new(GpuAddressSpace::new(
            self.register_process(memory),
            architecture,
        )))
    }
    /// Maps the range, then invalidates counter reports for the changed mappings.
    pub fn map_address_space(
        &self,
        space: &Arc<Mutex<GpuAddressSpace>>,
        gpu: u64,
        cpu: u64,
        size: u64,
        kind: crate::MappingKind,
    ) -> Result<(), ChannelError> {
        space.lock().unwrap().map(gpu, cpu, size, kind)?;
        self.shared.reports.invalidate_for_space(space, gpu, size);
        Ok(())
    }
    /// Unmaps the range, then invalidates counter reports for the changed mappings.
    pub fn unmap_address_space(
        &self,
        space: &Arc<Mutex<GpuAddressSpace>>,
        gpu: u64,
        size: u64,
    ) -> Result<(), ChannelError> {
        space.lock().unwrap().unmap(gpu, size)?;
        self.shared.reports.invalidate_for_space(space, gpu, size);
        Ok(())
    }
    /// Ends the sparse reservation that is exactly the range and unmaps it,
    /// then invalidates counter reports for the changed mappings.
    pub fn release_sparse_address_space(
        &self,
        space: &Arc<Mutex<GpuAddressSpace>>,
        gpu: u64,
        size: u64,
    ) -> Result<(), ChannelError> {
        space.lock().unwrap().release_sparse(gpu, size)?;
        self.shared.reports.invalidate_for_space(space, gpu, size);
        Ok(())
    }
    pub fn close_channel(&self, id: ChannelId) -> Result<(), ChannelError> {
        let mut state = self.shared.state.lock().unwrap();
        let channel = state
            .channels
            .remove(&id)
            .ok_or_else(|| ChannelError::InvalidChannel)?;
        let channel = channel.lock().unwrap();
        channel.context.destruction.store(
            self.shared
                .dispatch_generation
                .load(Ordering::Acquire)
                .saturating_add(1),
            Ordering::Release,
        );
        // Syncpoint 0 is the exhaustion fallback, not an allocated reservation.
        let released = match channel.syncpoint {
            0 => Ok(()),
            point => self.shared.syncpoints.release(point),
        };
        drop(channel);
        drop(state);
        // A parked buffer of the channel is dropped by the next pass.
        self.wake();
        released.map_err(ChannelError::from)
    }
    pub fn submit_gpfifo(&self, id: ChannelId, entries: &[u64]) -> Result<(), ChannelError> {
        self.submit_gpfifo_with_host(id, &[], entries, &[], 0)
            .map(drop)
    }
    pub fn enqueue_host_commands(&self, id: ChannelId, words: &[u32]) -> Result<(), ChannelError> {
        self.submit_gpfifo_with_host(id, words, &[], &[], 0)
            .map(drop)
    }
    /// Queues host words around the guest entries and reserves `increments`
    /// on the channel's syncpoint, returning its new maximum (the fence).
    /// Preparation precedes publication. Any error leaves the entire
    /// before/guest/after sequence unqueued and reserves nothing. The
    /// reservation is made under the queue lock before publication, so the
    /// queue owner cannot run this submission's increments before they are
    /// reserved.
    pub fn submit_gpfifo_with_host(
        &self,
        id: ChannelId,
        before: &[u32],
        entries: &[u64],
        after: &[u32],
        increments: u32,
    ) -> Result<u32, ChannelError> {
        self.submit_gpfifo_with_host_words(
            id,
            before,
            entries.iter().copied().map(Ok),
            after,
            increments,
        )
    }
    /// Reads descriptor words as queue entries are prepared, without an
    /// intermediate payload allocation. A read error publishes no commands.
    pub fn submit_gpfifo_with_host_words<E: From<ChannelError>>(
        &self,
        id: ChannelId,
        before: &[u32],
        entries: impl ExactSizeIterator<Item = Result<u64, E>>,
        after: &[u32],
        increments: u32,
    ) -> Result<u32, E> {
        let (context, entry_fetch) = {
            let channel = self.channel(id)?;
            let channel = channel.lock().unwrap();
            (channel.context.clone(), channel.fetch)
        };
        let count =
            entries.len() + usize::from(!before.is_empty()) + usize::from(!after.is_empty());
        let mut prepared = Vec::new();
        prepared
            .try_reserve_exact(count)
            .map_err(ChannelError::from)?;
        let host = |words: &[u32]| -> Result<CommandBuffer, ChannelError> {
            let mut owned = Vec::new();
            owned.try_reserve_exact(words.len())?;
            owned.extend_from_slice(words);
            Ok(CommandBuffer {
                entry: Entry {
                    address: HOST_WORDS_ADDRESS,
                    word_count: words.len() as u32,
                    wait: false,
                    snapshot_now: true,
                },
                words: Some(owned),
                resume: None,
                parked_by: None,
                synced_flush: None,
                order: 0,
            })
        };
        if !before.is_empty() {
            prepared.push(host(before)?)
        }
        let mut before_wait = true;
        for word in entries {
            let entry = crate::submission::decode_entry(word?, &mut before_wait);
            let words = if entry.snapshot_now && entry_fetch == EntryFetch::Submission {
                let mut words = Vec::new();
                fetch(&context, &context.read_view(), entry, true, &mut words)?;
                Some(words)
            } else {
                None
            };
            prepared.push(CommandBuffer {
                entry,
                words,
                resume: None,
                parked_by: None,
                synced_flush: None,
                order: 0,
            });
        }
        if !after.is_empty() {
            prepared.push(host(after)?)
        }
        let mut state = self.shared.state.lock().unwrap();
        if state.closed {
            return Err(ChannelError::Closed.into());
        }
        let Some(channel) = state.channels.get(&id) else {
            return Err(ChannelError::InvalidChannel.into());
        };
        let point = channel.lock().unwrap().syncpoint;
        let queue = state
            .schedule
            .reserve(id, count)
            .map_err(ChannelError::from)?;
        let fence = self
            .shared
            .syncpoints
            .reserve(point, increments)
            .map_err(ChannelError::from)?;
        queue.append(prepared.into_iter());
        state.signaled = true;
        drop(state);
        self.shared.wake.notify_all();
        self.wake();
        Ok(fence)
    }
    /// Ends the current run at the next buffer boundary, or while every
    /// channel with work is parked, and wakes the queue owner.
    pub fn interrupt(&self) {
        self.shared.interrupt.store(true, Ordering::Release);
        self.shared.state.lock().unwrap().signaled = true;
        self.shared.wake.notify_all();
        self.wake();
    }
    /// Returns whether commands are queued or parked, waiting up to
    /// `timeout` for a submission or interrupt when there are none.
    pub fn wait_for_commands(&self, timeout: Duration) -> bool {
        let state = self.shared.state.lock().unwrap();
        if state.schedule.has_work() {
            return true;
        }
        let (mut state, _) = self
            .shared
            .wake
            .wait_timeout_while(state, timeout, |s| !s.signaled && !s.closed)
            .unwrap();
        state.signaled = false;
        state.schedule.has_work()
    }
    /// Cancel queued work. An executing buffer completes before the queue
    /// owner releases its resources.
    pub fn shutdown(&self) {
        self.shared.counters.shutdown();
        self.shared.reports.cancel_all();
        let mut state = self.shared.state.lock().unwrap();
        state.closed = true;
        state.schedule.clear();
        self.shared.wake.notify_all();
        self.shared.events.close();
    }
}
/// The runtime's sole queue consumer, created by `GpuRuntime::new`. Taking
/// buffers requires an exclusive borrow of this owner.
pub struct QueueOwner {
    shared: Arc<Shared>,
    report_consumers: crate::counter_reports::CounterConsumers,
    counter_thread: CounterOrderingOwner,
    /// The syncpoint waiters of parked channels while the owner waits for
    /// one of them; kept to reuse the allocation.
    waiters: Vec<SyncpointWaiter>,
    acquires: AcquireChecks,
}
/// The memory acquires of parked channels. They are read outside the queue
/// lock: a tracked read may wait for the back, which takes that lock.
struct AcquireChecks {
    /// The acquires being read, with their channels' bindings; kept to
    /// reuse the allocation.
    pending: Vec<(ChannelId, SemaphoreAcquire, Arc<ChannelBinding>)>,
    /// The acquires that succeeded.
    met: Vec<ChannelId>,
    /// The acquires whose read failed.
    failed: Vec<ChannelId>,
    /// The release count at the last read, and when it ran; `None` reads
    /// at the next chance.
    last: Option<(u64, HostInstant)>,
    /// How long the owner waits before reading again when no release or
    /// CPU write signals it: a shader's write reaches guest memory only when
    /// a tracked read flushes it. It doubles while the acquires stay unmet.
    retry: Duration,
}
/// The shortest and longest wait between reads of unmet acquires.
const ACQUIRE_RETRY: (Duration, Duration) = (Duration::from_micros(50), Duration::from_millis(1));
impl Default for AcquireChecks {
    fn default() -> Self {
        Self {
            pending: Vec::new(),
            met: Vec::new(),
            failed: Vec::new(),
            last: None,
            retry: ACQUIRE_RETRY.0,
        }
    }
}
impl AcquireChecks {
    /// Whether to read the acquires: a release was published since the last
    /// read, or the retry interval passed.
    fn due(&self, releases: u64) -> bool {
        self.last.is_none_or(|(read, at)| {
            read != releases || HostInstant::now().duration_since(at) >= self.retry
        })
    }
    /// Reads the pending acquires, which `collect` filled under the lock,
    /// and ends the watches of acquires no longer pending or whose read
    /// failed. Fills `met` and `failed`, adjusts the retry interval and
    /// returns the first failed read's error.
    #[cold]
    fn read(&mut self, shared: &Shared) -> Result<(), ChannelError> {
        self.last = Some((shared.events.releases(), HostInstant::now()));
        self.met.clear();
        self.failed.clear();
        let mut error = None;
        for (channel, acquire, binding) in &self.pending {
            match read_tracked(
                *channel,
                *acquire,
                binding,
                &shared.events,
                &shared.syncpoints,
            ) {
                Ok(read) if shared.events.met(*channel, read) => self.met.push(*channel),
                Ok(_) => {}
                Err(failure) => {
                    self.failed.push(*channel);
                    error.get_or_insert(failure);
                }
            }
        }
        let Self {
            pending, failed, ..
        } = self;
        shared.events.retain_watches(|channel| {
            pending.iter().any(|(parked, ..)| *parked == channel) && !failed.contains(&channel)
        });
        pending.clear();
        self.retry = if self.met.is_empty() {
            (self.retry * 2).min(ACQUIRE_RETRY.1)
        } else {
            ACQUIRE_RETRY.0
        };
        error.map_or(Ok(()), Err)
    }
}
/// Whether the memory acquire of parked `channel` is met. Write tracking of
/// its value is armed on the acquire's watch first: a CPU write after the
/// read then signals the owner's wait event. The watch and its tracking move
/// when the value's CPU address does.
fn read_tracked(
    channel: ChannelId,
    acquire: SemaphoreAcquire,
    binding: &ChannelBinding,
    events: &Arc<WaitEvent>,
    syncpoints: &SyncpointManager,
) -> Result<bool, ChannelError> {
    let space = binding.read_view();
    if let crate::semaphore::AcquireTarget::Memory(gpu) = acquire.target {
        let address = space.translate(gpu)?;
        let mut watches = events.watches.lock().unwrap();
        // The front watched the acquire before it parked the channel.
        if let Some(watch) = watches.iter_mut().find(|watch| watch.channel == channel) {
            track(watch, address, binding, events)?;
        }
    }
    acquire.is_met(&binding.memory, &space, syncpoints)
}
/// Arms write tracking of the value at CPU address `address` on `watch`,
/// or rearms it after a CPU write.
fn track(
    watch: &mut AcquireWatch,
    address: u64,
    binding: &ChannelBinding,
    events: &Arc<WaitEvent>,
) -> Result<(), ChannelError> {
    if let Some(region) = &watch.tracking
        && watch.address == address
    {
        if region.dirty() {
            region.reprotect(false).map_err(MapError::Backing)?;
        }
        return Ok(());
    }
    watch.address = address;
    watch.tracking = None;
    let region = binding
        .memory
        .begin_tracking(
            address,
            u64::from(watch.acquire.width.bytes()),
            crate::tracking_ids::UNOWNED_RESOURCE,
            jinnxd_memory::RegionFlags::NONE,
        )
        .map_err(MapError::Backing)?;
    // Weak: the wait event holds the region.
    let events = Arc::downgrade(events);
    region.register_dirty_event(Arc::new(move || {
        if let Some(events) = events.upgrade() {
            events.signal();
        }
    }));
    region.reprotect(false).map_err(MapError::Backing)?;
    watch.tracking = Some(region);
    Ok(())
}
impl Drop for QueueOwner {
    fn drop(&mut self) {
        self.join_counters();
    }
}
impl QueueOwner {
    pub(crate) fn bind_counter_renderer(
        &mut self,
        renderer: &jinnxd_vulkan::gal::ThreadedRenderer,
    ) -> Result<(), ChannelError> {
        renderer
            .bind_counter_events(self.shared.reports.events())
            .map_err(|error| ChannelError::Backend(Box::new(error)))?;
        self.shared
            .reports
            .bind_renderer(renderer.counter_context());
        Ok(())
    }
    pub(crate) fn join_counters(&mut self) {
        self.shared.counters.shutdown();
        self.shared.reports.cancel_all();
        self.report_consumers.join();
        self.counter_thread.join();
    }
    /// The runtime whose queue this consumes.
    pub(crate) fn runtime(&self) -> GpuRuntime {
        GpuRuntime {
            shared: self.shared.clone(),
        }
    }
    /// Advances the destruction generation for a new pass, drops the queues
    /// of channels it destroys and takes any asynchronous error before
    /// processing buffers. `close_channel` reads the generation under the
    /// same lock, so every buffer handed out in the pass belongs to a channel
    /// that is not destroyed in it.
    pub(crate) fn begin_dispatch(&mut self) -> Result<(), ChannelError> {
        {
            let mut state = self.shared.state.lock().unwrap();
            self.shared
                .dispatch_generation
                .fetch_add(1, Ordering::AcqRel);
            let State {
                channels, schedule, ..
            } = &mut *state;
            schedule.drop_closed(channels);
        }
        match self.shared.errors.lock().unwrap().take() {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }
    /// The next buffer of the pass, or the rest of a parked one, as the
    /// schedule selects it; `consumed` is the ring position before which
    /// the back has applied every record. While every channel with work is
    /// parked, waits for a wait to end or new work, or, when a channel waits
    /// for a fetch sync, has the caller wait for the back; memory acquires
    /// are read again after each release or CPU write of their value and at
    /// the retry interval. `None` when nothing is queued, an interrupt ends
    /// the pass or a parked channel was closed.
    ///
    /// # Errors
    ///
    /// The error of an acquire whose read failed. Its parked buffer is
    /// dropped; the other acquires keep their result.
    pub(crate) fn next_buffer(
        &mut self,
        mut consumed: impl FnMut() -> u64,
    ) -> Result<Option<Next>, ChannelError> {
        let Self {
            shared,
            waiters,
            acquires,
            ..
        } = self;
        loop {
            let mut state = shared.state.lock().unwrap();
            if shared.interrupt.swap(false, Ordering::AcqRel) {
                return Ok(None);
            }
            let read = if state.schedule.has_parked() {
                state
                    .schedule
                    .unpark_ready(&shared.syncpoints, &mut consumed);
                acquires.due(shared.events.releases())
                    && collect_acquires(&state, acquires, &shared.events)
            } else {
                // The tracking of acquires that ended without a read goes.
                shared.events.has_watches() && collect_acquires(&state, acquires, &shared.events)
            };
            if read {
                drop(state);
                let result = acquires.read(shared);
                state = shared.state.lock().unwrap();
                for &channel in &acquires.met {
                    state.schedule.unpark(channel);
                }
                for &channel in &acquires.failed {
                    state.schedule.fail(channel);
                }
                result?;
            }
            if let Some((channel, buffer)) = state.schedule.next() {
                return Ok(Some(Next::Buffer(channel, buffer)));
            }
            if !state.schedule.has_parked() {
                shared.interrupt.store(false, Ordering::Release);
                return Ok(None);
            }
            // The back reaches the position without the front: waiting for
            // it ends the earliest fetch sync, and the waits read after it
            // see what the back applied meanwhile.
            if let Some(position) = state.schedule.first_fetch_sync() {
                return Ok(Some(Next::WaitForBack(position)));
            }
            if !register_parked_waiters(shared, &state, waiters) {
                // A parked channel was closed: the next pass drops it.
                return Ok(None);
            }
            let timeout = state
                .schedule
                .memory_acquires()
                .next()
                .map(|_| acquires.retry);
            drop(state);
            shared.events.wait(timeout);
            waiters.clear();
            // Whatever woke the owner, the acquires are read again.
            acquires.last = None;
        }
    }
    /// Returns a buffer that a FIFO wait stopped to the head of its
    /// channel's queue, where it waits until the wait can end, and reserves
    /// room for the waiter or the read that wakes the owner for it. After
    /// shutdown the buffer is dropped with the rest of the queue.
    pub(crate) fn park(
        &mut self,
        channel: ChannelId,
        parked: ParkedBuffer,
    ) -> Result<(), ChannelError> {
        let mut state = self.shared.state.lock().unwrap();
        if state.closed {
            return Ok(());
        }
        let waiters = state.schedule.parked_count() + 1;
        self.waiters
            .try_reserve(waiters.saturating_sub(self.waiters.len()))?;
        let AcquireChecks {
            pending,
            met,
            failed,
            ..
        } = &mut self.acquires;
        pending.try_reserve(waiters.saturating_sub(pending.len()))?;
        met.try_reserve(waiters.saturating_sub(met.len()))?;
        failed.try_reserve(waiters.saturating_sub(failed.len()))?;
        state.schedule.park(channel, parked.buffer, parked.wait);
        // A new acquire is read at the next chance.
        self.acquires.last = None;
        Ok(())
    }
}
/// Collects the memory acquires of parked channels and their bindings;
/// false when there are none and no acquire is watched. A closed channel's
/// acquire is left out: the next pass drops its queue.
#[cold]
fn collect_acquires(state: &State, acquires: &mut AcquireChecks, events: &WaitEvent) -> bool {
    acquires.pending.clear();
    for (channel, acquire) in state.schedule.memory_acquires() {
        if let Some(owner) = state.channels.get(&channel) {
            let binding = owner.lock().unwrap().context.live_binding();
            // `park` reserved room for every parked channel.
            acquires.pending.push((channel, acquire, binding));
        }
    }
    !acquires.pending.is_empty() || events.has_watches()
}
/// Registers a waiter that wakes the queue owner for each parked channel and
/// returns false when a parked channel is closed.
#[cold]
fn register_parked_waiters(
    shared: &Shared,
    state: &State,
    waiters: &mut Vec<SyncpointWaiter>,
) -> bool {
    for (wait, closed) in state.schedule.parked_waits(&state.channels) {
        if closed {
            waiters.clear();
            return false;
        }
        let read = "a parked wait's syncpoint was read when it parked";
        // An acquire of a syncpoint is read again at the increment after the
        // value it is checked against here. An increment since the schedule
        // checked it may already meet it: the owner then reads it at once.
        let (id, threshold) = match wait {
            Wait::Syncpoint(wait) => (wait.id, wait.threshold),
            Wait::Semaphore(acquire) => match acquire.target {
                crate::semaphore::AcquireTarget::Syncpoint(id) => {
                    let value = shared.syncpoints.value(id).expect(read);
                    if acquire
                        .condition
                        .is_met(acquire.width, value.into(), acquire.payload)
                    {
                        shared.events.signal();
                        continue;
                    }
                    (id, value.wrapping_add(1))
                }
                crate::semaphore::AcquireTarget::Memory(_) => continue,
            },
            // The caller waits for the back before any waiter is registered.
            Wait::FetchSync(_) => continue,
        };
        let events = shared.events.clone();
        let waiter = shared
            .syncpoints
            .register(id, threshold, move || events.signal())
            .expect(read);
        // `park` reserved room for one waiter per parked channel.
        waiters.extend(waiter);
    }
    true
}
/// Copies entry words into reusable scratch for a submission snapshot or
/// a range that cannot be read contiguously.
fn fetch(
    context: &ChannelContext,
    space: &GpuAddressSpace,
    entry: Entry,
    tracked: bool,
    words: &mut Vec<u32>,
) -> Result<(), ChannelError> {
    let count = entry.word_count as usize;
    words.clear();
    words.try_reserve_exact(count)?;
    words.resize(count, 0u32);
    // Guest command words are little-endian, as the x86-64 host.
    let data: &mut [u8] = bytemuck::cast_slice_mut(words);
    let view = context.memory.device_view();
    if tracked {
        space.read_tracked(&view, entry.address, data)?
    } else {
        space.read_untracked(&view, entry.address, data)?
    }
    Ok(())
}
/// The classes behind the FIFO class: the channel's engine classes, and the
/// FIFO operations that take effect after the work before them.
pub(crate) trait FifoClasses: ChannelClasses {
    /// Lets the work before the current method take effect, so that its
    /// syncpoint increments are visible.
    fn drain(&mut self) -> Result<(), ChannelError>;
    /// Ends a FIFO syncpoint wait whose threshold is reached, or the semaphore
    /// acquire `acquire` that succeeded.
    fn wait_ended(&mut self, acquire: Option<SemaphoreAcquire>) -> Result<(), ChannelError>;
    /// Increments syncpoint `id` (FIFO method 0x74).
    fn syncpoint_increment(&mut self, id: u32) -> Result<(), ChannelError>;
    /// Runs a FIFO semaphore release, or a Switch 1 semaphore operation.
    fn semaphore(&mut self, semaphore: FifoSemaphore) -> Result<(), ChannelError>;
    /// Whether a Host acquire succeeds once the Host writes before it, and
    /// the work whose writes it may read, have taken effect.
    fn acquire_met(&mut self, acquire: SemaphoreAcquire) -> Result<bool, ChannelError>;
    /// A Host wait-for-idle (method 0x78): the engine work before it ends
    /// before later methods run.
    fn host_wait_for_idle(&mut self);
}
/// The Host's wait-for-idle method.
const HOST_WAIT_FOR_IDLE: u32 = 0x78;
/// The FIFO class of the channel whose buffer is processed: it keeps its
/// registers and syncpoint waits, and every other method goes to the
/// channel's classes.
struct FifoClass<'a, C> {
    classes: C,
    registers: &'a mut [u32; 0x60],
    architecture: crate::GpuArchitecture,
    context: &'a ChannelContext,
    /// The buffer holds jinnxd's host words, not a program's entry.
    host_words: bool,
}
/// The entry address of a buffer of host words, which no GPFIFO entry
/// holds: entry addresses have 40 bits.
const HOST_WORDS_ADDRESS: u64 = u64::MAX;
/// The FIFO syncpoint methods: jinnxd's driver words on both GPUs, and the
/// program's on a Switch 1 GPU.
const SYNCPOINT_A: u32 = 0x70;
const SYNCPOINT_B: u32 = 0x74;
const SYNCPOINT_INCREMENT: u32 = 1;
impl<C: FifoClasses> FifoClass<'_, C> {
    /// Stores a FIFO register and runs its syncpoint wait, syncpoint
    /// increment or semaphore operation; the Switch 2 Host runs its own
    /// method table.
    #[cold]
    #[inline(never)]
    fn write_register(&mut self, offset: u32, value: u32) -> Result<Flow, ChannelError> {
        if offset & 3 != 0 || offset >= 0x180 {
            return Err(ChannelError::InvalidRegister(offset));
        }
        self.registers[(offset / 4) as usize] = value;
        if self.architecture == crate::GpuArchitecture::Ampere {
            return self.write_ampere_host(offset, value);
        }
        match offset {
            SYNCPOINT_B => return self.syncpoint(value),
            HOST_WAIT_FOR_IDLE => self.classes.host_wait_for_idle(),
            semaphore::SEMAPHORE_D => self
                .classes
                .semaphore(FifoSemaphore::legacy(self.registers, value))?,
            _ => {}
        }
        Ok(Flow::Continue)
    }
    /// Runs a `SYNCPOINTB` wait or increment.
    fn syncpoint(&mut self, value: u32) -> Result<Flow, ChannelError> {
        let id = (value >> 8) & 0xfff;
        if value & SYNCPOINT_INCREMENT != 0 {
            self.classes.syncpoint_increment(id)?;
            return Ok(Flow::Continue);
        }
        let wait = SyncpointWait {
            id,
            threshold: self.registers[(SYNCPOINT_A / 4) as usize],
        };
        let reached = |context: &ChannelContext| -> Result<bool, ChannelError> {
            Ok(crate::synchronization::syncpoint_reached(
                context.syncpoints.value(wait.id)?,
                wait.threshold,
            ))
        };
        if !reached(self.context)? {
            // An increment before the wait may not have run yet.
            self.classes.drain()?;
            if !reached(self.context)? {
                return Ok(Flow::Park(Wait::Syncpoint(wait)));
            }
        }
        self.classes.wait_ended(None)?;
        Ok(Flow::Continue)
    }
    /// Runs a Host acquire, parking the channel after it until it succeeds.
    fn acquire(&mut self, acquire: SemaphoreAcquire) -> Result<Flow, ChannelError> {
        if !self.classes.acquire_met(acquire)? {
            return Ok(Flow::Park(Wait::Semaphore(acquire)));
        }
        self.classes.wait_ended(Some(acquire))?;
        Ok(Flow::Continue)
    }
}
impl<C: FifoClasses> ChannelClasses for FifoClass<'_, C> {
    #[inline(always)]
    fn write(&mut self, engine: Engine, byte_offset: u32, value: u32) -> Result<(), ChannelError> {
        self.classes.write(engine, byte_offset, value)
    }
    #[inline(always)]
    fn call_macro(&mut self, call: MacroCall) -> Result<(), ChannelError> {
        self.classes.call_macro(call)
    }
    #[inline(always)]
    fn load_inline_data(
        &mut self,
        engine: Engine,
        words: CommandWords<'_>,
    ) -> Result<(), ChannelError> {
        self.classes.load_inline_data(engine, words)
    }
    #[inline(always)]
    fn constant_buffer_update(&mut self, words: CommandWords<'_>) -> Result<(), ChannelError> {
        self.classes.constant_buffer_update(words)
    }
    #[inline(always)]
    fn flush_ubo_dirty(&mut self) -> Result<(), ChannelError> {
        self.classes.flush_ubo_dirty()
    }
}
impl<C: FifoClasses> crate::StreamClasses for FifoClass<'_, C> {
    #[inline(always)]
    fn write_fifo(&mut self, byte_offset: u32, value: u32) -> Result<Flow, ChannelError> {
        if byte_offset < 0x100 && byte_offset != 0x50 {
            return self.write_register(byte_offset, value);
        }
        self.classes
            .write(Engine::Fifo, byte_offset, value)
            .map(|()| Flow::Continue)
    }
}
/// Ends a FIFO wait, when it ends at once or when the parked buffer
/// resumes: the work after it is a new GPU sequence.
pub(crate) fn end_wait(context: &ChannelContext) {
    context.advance_sequence();
}
/// Increments syncpoint `id` for FIFO method 0x74, behind pending counter
/// reports when they must order. Returns whether the increment is held
/// behind them.
pub(crate) fn increment_syncpoint(context: &ChannelContext, id: u32) -> Result<bool, ChannelError> {
    context.syncpoints.value(id)?;
    let held = if context.counters.must_order() {
        let sync = context.syncpoints.clone();
        context.counters.signal(move || {
            sync.increment(id).expect("validated syncpoint id");
        })
    } else {
        context.syncpoints.increment(id)?;
        false
    };
    context.advance_sequence();
    Ok(held)
}

/// The rate of the timestamps a game reads back with its GPU reports (the `graphics.gpu_time`
/// setting). A game that sizes its rendering by the GPU time between two reports renders at its
/// largest size with `Fast`, and with `Real` at the size the host GPU's speed leads it to, as
/// on the console.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GpuTime {
    /// A [`FAST_GPU_TIME_DIVISOR`]th of the console's rate.
    #[default]
    Fast,
    /// The console's rate.
    Real,
}

/// How many times slower than the console's timestamp rate the timestamps of fast GPU time run.
/// Games that size their rendering by the GPU time they read then see short spans.
pub const FAST_GPU_TIME_DIVISOR: u64 = 256;

fn timestamp_ticks(nanoseconds: u64, fast: bool) -> u64 {
    // Compute 384/625 ticks per nanosecond without overflowing nanoseconds * 384.
    let ticks = (nanoseconds / 625).wrapping_mul(384) + (nanoseconds % 625) * 384 / 625;
    if fast {
        ticks / FAST_GPU_TIME_DIVISOR
    } else {
        ticks
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn timestamp_scaling_uses_effective_fast_gpu_time() {
        let (runtime, _) = GpuRuntime::new();
        assert!(runtime.shared.fast_gpu_time.load(Ordering::Relaxed));
        assert_eq!(timestamp_ticks(625_000, true), 1500);
        runtime.set_gpu_time(GpuTime::Real);
        assert!(!runtime.shared.fast_gpu_time.load(Ordering::Relaxed));
        assert_eq!(timestamp_ticks(625_000, false), 384_000);
        assert_eq!(timestamp_ticks(624, false), 383);
    }
}

#[cfg(test)]
#[path = "../tests/unit/channels.rs"]
mod channels_tests;

#[cfg(test)]
#[path = "../tests/unit/channel_queries.rs"]
mod channel_queries_tests;

#[cfg(test)]
#[path = "../tests/unit/native_router_graphics.rs"]
mod native_router_graphics_tests;

#[cfg(test)]
#[path = "../tests/unit/native_router_compute.rs"]
mod native_router_compute_tests;

#[cfg(test)]
#[path = "../tests/unit/native_router_ampere.rs"]
mod native_router_ampere_tests;
