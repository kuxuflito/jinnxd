//! The GAL command stream. Sends on the bound GPU thread go to the
//! ring. Sends from other threads, and sends made while a GPU-thread send is
//! building its command, go to the foreign queue; each foreign command runs
//! before the ring position that was next when it was queued.
use super::{
    command::{ColdCommand, Command},
    pacing::{ProducerPacing, parse_cap},
    ring::{self, CLOSED, Padded, Producer, QUEUE_COUNT, Ring, SLEEPING},
    span_pool::{SpanRef, SpanTarget, Spans},
};
use crate::Device;
use jinnxd_common::precise_sleep::SpinWait;
use std::{
    cell::{Cell, RefCell},
    collections::VecDeque,
    mem::MaybeUninit,
    ops::ControlFlow,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread::{self, Thread},
    time::Duration,
};

thread_local! {
    /// The stream whose ring producer this thread is.
    static PRODUCER_OF: Cell<u64> = const { Cell::new(0) };
    /// The binding of that stream, which ends when this thread exits.
    static BINDING: RefCell<Option<Binding>> = const { RefCell::new(None) };
}
static NEXT_STREAM: AtomicU64 = AtomicU64::new(1);
const OPEN: u64 = u64::MAX;

/// A command and its owned parts, as the foreign queue holds it.
pub(super) enum Queued {
    Command(Command),
    Cold(ColdCommand),
}
struct Foreign {
    /// The ring position this command runs before.
    tag: u64,
    command: Queued,
}
/// A command the render thread executes.
pub(super) enum Item<'a> {
    Command(&'a Command, Spans<'a>),
    Cold(ColdCommand),
}

struct ProducerCell(Producer);
// SAFETY: only the thread whose `PRODUCER_OF` marker is the stream's id
// reaches the producer (`Stream::producer`). `bind_producer` sets that marker
// on the bound GPU thread only, and binds another thread only after the
// bound one exited: the exiting thread clears the binding under its lock,
// and the next thread takes it under the same lock, so the producer's state
// passes from one thread to the next. Stream ids are never reused.
unsafe impl Sync for ProducerCell {}

/// The GPU thread bound to a stream; none until a thread binds and after the
/// bound thread exits.
type GpuThreadSlot = Arc<Mutex<Option<Thread>>>;
/// A thread's binding to a stream, held in its thread-local storage. Its
/// drop, when the thread exits or binds another stream, frees the stream for
/// the next GPU thread.
struct Binding(GpuThreadSlot);
impl Drop for Binding {
    fn drop(&mut self) {
        *self.0.lock().unwrap() = None;
    }
}

pub(super) struct Stream {
    ring: Ring,
    /// Written on every send, so kept off the lines the render thread reads.
    producer: Padded<ProducerCell>,
    id: u64,
    gpu_thread: GpuThreadSlot,
    /// The outstanding count from which a ring send checks pacing and the
    /// queue bound.
    room_limit: u64,
    pub(super) pacing: ProducerPacing,
    foreign: Mutex<VecDeque<Foreign>>,
    /// The foreign queue holds commands; written under its lock.
    foreign_pending: AtomicBool,
    /// Work other than commands asks the render thread to poll.
    kicked: AtomicBool,
    consumer: OnceLock<Thread>,
    /// The render thread's spin before it sleeps, bound once.
    spin: SpinWait,
    /// Whether the render thread spins before it sleeps; cleared for an owner whose sends
    /// arrive far apart, so that a spin would find nothing.
    spins: AtomicBool,
    /// The published count when the stream closed; `OPEN` until then.
    closed_at: AtomicU64,
    reader_taken: AtomicBool,
}

/// The render thread's position in its stream.
pub(super) struct Reader {
    stream: u64,
    position: u64,
    available: u64,
    closed_at: Option<u64>,
    foreign: VecDeque<Foreign>,
}

impl Stream {
    pub(super) fn new(cap: u64) -> Self {
        let pacing = ProducerPacing::new(cap);
        Self {
            ring: Ring::new(),
            producer: Padded(ProducerCell(Producer::default())),
            id: NEXT_STREAM.fetch_add(1, Ordering::Relaxed),
            gpu_thread: Arc::default(),
            room_limit: pacing.limit(QUEUE_COUNT - 1),
            pacing,
            foreign: Mutex::default(),
            foreign_pending: AtomicBool::new(false),
            kicked: AtomicBool::new(false),
            consumer: OnceLock::new(),
            spin: SpinWait::default(),
            spins: AtomicBool::new(true),
            closed_at: AtomicU64::new(OPEN),
            reader_taken: AtomicBool::new(false),
        }
    }
    /// The stream's one reader.
    pub(super) fn reader(&self) -> Reader {
        assert!(!self.reader_taken.swap(true, Ordering::Relaxed));
        Reader {
            stream: self.id,
            position: 0,
            available: 0,
            closed_at: None,
            foreign: VecDeque::new(),
        }
    }

    /// Makes the calling thread the GPU thread, the ring's producer, until
    /// it exits.
    pub(super) fn bind_producer(&self) {
        let current = thread::current();
        {
            let mut bound = self.gpu_thread.lock().unwrap();
            if let Some(bound) = &*bound {
                assert_eq!(bound.id(), current.id());
                return;
            }
            *bound = Some(current);
        }
        let binding = Binding(self.gpu_thread.clone());
        BINDING.with(|slot| drop(slot.replace(Some(binding))));
        PRODUCER_OF.with(|stream| stream.set(self.id));
    }
    pub(super) fn is_gpu_thread(&self) -> bool {
        PRODUCER_OF.with(Cell::get) == self.id
    }
    /// Whether a GPU thread is bound: one bound and not yet exited.
    pub(super) fn has_gpu_thread(&self) -> bool {
        self.gpu_thread.lock().unwrap().is_some()
    }
    fn wake_producer(&self) {
        if let Some(producer) = &*self.gpu_thread.lock().unwrap() {
            producer.unpark();
        }
    }
    #[inline]
    fn producer(&self) -> Option<&Producer> {
        if PRODUCER_OF.with(Cell::get) != self.id {
            return None;
        }
        let producer = &self.producer.0.0;
        (!producer.building.get()).then_some(producer)
    }

    pub(super) fn send(&self, command: Command) -> crate::Result<()> {
        match self.producer() {
            Some(producer) => {
                self.make_room(producer)?;
                self.published(producer, self.ring.publish(producer, command))
            }
            None => self.send_foreign(Queued::Command(command)),
        }
    }
    pub(super) fn send_cold(&self, command: ColdCommand) -> crate::Result<()> {
        match self.producer() {
            Some(producer) => {
                self.make_room(producer)?;
                self.published(producer, self.ring.publish_cold(producer, command))
            }
            None => self.send_foreign(Queued::Cold(command)),
        }
    }
    /// Sends `command` through the foreign queue, which never waits, for a
    /// sender holding a lock the render thread may need. It still runs
    /// before every command sent after it.
    pub(super) fn send_without_waiting(&self, command: ColdCommand) -> crate::Result<()> {
        self.send_foreign(Queued::Cold(command))
    }
    /// Sends the command `build` makes around `count` values that `fill`
    /// writes: into the arena on the GPU thread when they fit, otherwise
    /// into a block the command carries.
    ///
    /// SAFETY: when `fill` returns `Ok`, it has initialized every value.
    pub(super) unsafe fn send_span<T: Copy, E: From<crate::Error>>(
        &self,
        count: usize,
        fill: impl FnOnce(&mut [MaybeUninit<T>]) -> Result<(), E>,
        build: impl FnOnce(SpanRef<T>) -> Command,
    ) -> Result<(), E> {
        let producer = self.producer();
        if let Some(producer) = producer {
            self.make_room(producer)?;
        }
        let mut target =
            SpanTarget::<T>::new(producer.map(|p| (&self.ring.arena, &p.arena)), count);
        {
            let _building = producer.map(Building::new);
            fill(target.values())?;
        }
        let (span, block) = target.finish();
        let command = build(span);
        match (producer, block) {
            (Some(producer), None) => {
                self.published(producer, self.ring.publish(producer, command))?
            }
            (Some(producer), Some(spans)) => self.published(
                producer,
                self.ring
                    .publish_cold(producer, ColdCommand::Spilled { command, spans }),
            )?,
            (None, None) => self.send_foreign(Queued::Command(command))?,
            (None, Some(spans)) => {
                self.send_foreign(Queued::Cold(ColdCommand::Spilled { command, spans }))?
            }
        }
        Ok(())
    }
    /// Waits for room for one command: pacing at the cap, then the queue
    /// bound.
    #[inline]
    fn make_room(&self, producer: &Producer) -> crate::Result<()> {
        if producer.is_closed() {
            return Err(closed());
        }
        if producer.outstanding() >= self.room_limit {
            self.wait_for_room(producer)?;
        }
        Ok(())
    }
    #[cold]
    #[inline(never)]
    fn wait_for_room(&self, producer: &Producer) -> crate::Result<()> {
        let outstanding = || {
            if self.is_closed() {
                0
            } else {
                self.ring.reload(producer)
            }
        };
        self.pacing
            .wait(outstanding, || producer.consumed(), &producer.bypass_until);
        if self.ring.reload(producer) < QUEUE_COUNT - 1 {
            return Ok(());
        }
        jinnxd_common::blocked_time::while_blocked(|| {
            while self.ring.reload(producer) >= QUEUE_COUNT - 1 {
                if self.is_closed() {
                    return Err(closed());
                }
                thread::sleep(Duration::from_millis(1));
            }
            Ok(())
        })
    }
    /// The end of a ring send, given the published word before it.
    #[inline]
    fn published(&self, producer: &Producer, word: u64) -> crate::Result<()> {
        if word & (SLEEPING | CLOSED) != 0 {
            return self.after_flags(producer, word);
        }
        Ok(())
    }
    #[cold]
    #[inline(never)]
    fn after_flags(&self, producer: &Producer, word: u64) -> crate::Result<()> {
        if word & CLOSED != 0 {
            drop(self.ring.reclaim_after_close(producer));
            return Err(closed());
        }
        self.wake_consumer();
        Ok(())
    }
    #[cold]
    fn send_foreign(&self, command: Queued) -> crate::Result<()> {
        {
            let mut queue = self.foreign.lock().unwrap();
            // Read under the lock: a reader that saw `CLOSED` and then drained
            // the queue has seen every command queued before the close.
            let word = self.ring.published();
            if word & CLOSED != 0 {
                return Err(closed());
            }
            queue.push_back(Foreign {
                tag: ring::count(word),
                command,
            });
            self.foreign_pending.store(true, Ordering::SeqCst);
        }
        if self.ring.is_sleeping() {
            self.wake_consumer();
        }
        Ok(())
    }
    /// Asks the render thread to poll for work other than commands.
    pub(super) fn kick(&self) {
        self.kicked.store(true, Ordering::SeqCst);
        if self.ring.is_sleeping() {
            self.wake_consumer();
        }
    }
    fn wake_consumer(&self) {
        self.ring.clear_sleeping();
        if let Some(consumer) = self.consumer.get() {
            consumer.unpark();
        }
    }

    pub(super) fn is_closed(&self) -> bool {
        self.ring.published() & CLOSED != 0
    }
    /// Takes no more commands; those sent before still run.
    pub(super) fn close(&self) {
        let word = self.ring.close();
        if word & CLOSED == 0 {
            self.closed_at.store(ring::count(word), Ordering::Release);
        }
        self.kick();
    }
    fn closed_at(&self) -> u64 {
        loop {
            let closed_at = self.closed_at.load(Ordering::Acquire);
            if closed_at != OPEN {
                return closed_at;
            }
            // The closer stores the count right after setting the flag.
            thread::yield_now();
        }
    }

    /// Binds the render thread, which a send wakes once it sleeps.
    pub(super) fn begin_poll(&self) {
        let current = thread::current();
        let bound = self.consumer.get_or_init(|| current.clone());
        assert_eq!(bound.id(), current.id());
        if self.ring.is_sleeping() {
            self.ring.clear_sleeping();
        }
    }
    /// Executes commands in order until empty or `each` requests a yield.
    /// A yielded ring command releases its spans and queue slot before return.
    pub(super) fn drain(
        &self,
        reader: &mut Reader,
        mut each: impl FnMut(Item<'_>) -> ControlFlow<()>,
    ) -> ControlFlow<()> {
        assert_eq!(reader.stream, self.id);
        while self.load(reader) {
            loop {
                while reader
                    .foreign
                    .front()
                    .is_some_and(|foreign| foreign.tag <= reader.position)
                {
                    match reader.foreign.pop_front().unwrap().command {
                        Queued::Command(command) => each(Item::Command(&command, Spans::NONE)),
                        Queued::Cold(command) => each(Item::Cold(command)),
                    }?;
                }
                if reader.position == reader.available {
                    break;
                }
                let position = reader.position;
                reader.position += 1;
                // SAFETY: `position` is below the published count this reader
                // loaded and was not completed.
                let command = unsafe { self.ring.command(position) };
                let span_end = command.arena_end();
                let progress = if let Command::Cold = command {
                    // SAFETY: as above; the reader takes each payload once.
                    each(Item::Cold(unsafe { self.ring.take_cold(position) }))
                } else {
                    each(Item::Command(command, self.ring.arena.spans()))
                };
                if let Some(end) = span_end {
                    self.ring.arena.release(end);
                }
                self.ring.complete(reader.position);
                self.pacing
                    .consumed(reader.available - reader.position, || self.wake_producer());
                progress?;
            }
        }
        ControlFlow::Continue(())
    }
    /// Loads the published count and the foreign queue; returns whether
    /// anything is ready to run.
    fn load(&self, reader: &mut Reader) -> bool {
        let word = self.ring.published();
        reader.available = ring::count(word);
        let closed = word & CLOSED != 0;
        if closed {
            let closed_at = self.closed_at();
            reader.closed_at = Some(closed_at);
            reader.available = closed_at;
        }
        if closed || self.foreign_pending.load(Ordering::Acquire) {
            let mut queue = self.foreign.lock().unwrap();
            if reader.foreign.is_empty() {
                std::mem::swap(&mut *queue, &mut reader.foreign);
            } else {
                reader.foreign.extend(queue.drain(..));
            }
            self.foreign_pending.store(false, Ordering::Relaxed);
        }
        reader.position < reader.available
            || reader
                .foreign
                .front()
                .is_some_and(|foreign| foreign.tag <= reader.available)
    }
    /// Spins after a drain leaves the stream empty, without setting `SLEEPING`,
    /// so concurrent sends make no wake call. Returns whether work arrived;
    /// on `false` the caller goes on to `try_sleep`.
    pub(super) fn spin_for_work(&self, reader: &Reader) -> bool {
        self.spins.load(Ordering::Relaxed) && self.spin.spin_before_wait(|| self.has_work(reader))
    }
    /// Makes the render thread sleep as soon as the stream is empty.
    pub(super) fn sleep_when_empty(&self) {
        self.spins.store(false, Ordering::Relaxed);
    }
    /// Makes the render thread spin for more commands before it sleeps, as in a new stream.
    pub(super) fn spin_when_empty(&self) {
        self.spins.store(true, Ordering::Relaxed);
    }
    /// Whether commands, a close, foreign commands or a kick wait. A kick
    /// seen here is consumed.
    fn has_work(&self, reader: &Reader) -> bool {
        let word = self.ring.published();
        ring::count(word) != reader.position
            || !reader.foreign.is_empty()
            || word & CLOSED != 0
            || self.foreign_pending.load(Ordering::Acquire)
            || (self.kicked.load(Ordering::Relaxed) && self.kicked.swap(false, Ordering::SeqCst))
    }
    /// Marks the render thread as going to sleep unless work arrived;
    /// returns whether it may park (option C: the producer's `fetch_add`
    /// returns this flag).
    pub(super) fn try_sleep(&self, reader: &Reader) -> bool {
        let word = self.ring.set_sleeping();
        let idle = ring::count(word) == reader.position
            && reader.foreign.is_empty()
            && word & CLOSED == 0
            && !self.kicked.swap(false, Ordering::SeqCst)
            && !self.foreign_pending.load(Ordering::SeqCst);
        if !idle {
            self.ring.clear_sleeping();
        }
        idle
    }
    /// Whether every command sent before the close ran.
    pub(super) fn finished(&self, reader: &Reader) -> bool {
        reader.closed_at == Some(reader.position) && reader.foreign.is_empty()
    }
    /// Closes the stream and drops what is still queued.
    pub(super) fn discard(&self, reader: &mut Reader) {
        self.close();
        while !self.finished(reader) {
            let progress = self.drain(reader, |item| {
                drop(item);
                ControlFlow::Continue(())
            });
            assert!(progress.is_continue(), "discard callback yielded");
        }
    }
}

/// Routes sends made while the producer builds a command to the foreign
/// queue, until it drops.
struct Building<'a>(&'a Cell<bool>);
impl<'a> Building<'a> {
    fn new(producer: &'a Producer) -> Self {
        producer.building.set(true);
        Self(&producer.building)
    }
}
impl Drop for Building<'_> {
    fn drop(&mut self) {
        self.0.set(false);
    }
}

#[cold]
fn closed() -> crate::Error {
    crate::Error::Unsupported("GAL renderer closed")
}

pub(super) struct Shared {
    pub(super) device: Arc<Device>,
    pub(super) stream: Stream,
    pub(super) buffers: super::resources::BufferMap,
    pub(super) ids: super::resources::Ids,
    pub(super) frame: super::window::FramePermit,
    pub(super) sync: super::sync::SyncManager,
    pub(super) initial_counter_events: Arc<super::CounterQueueEvents>,
    /// The counter events of the producer's guest; a retired producer leaves
    /// none.
    pub(super) bound_counter_events: Mutex<Option<Arc<super::CounterQueueEvents>>>,
    /// Set while a `GalProducer` exists. `RenderLoop::retire_producer` mints
    /// the next one only after the previous one dropped.
    pub(super) producer_live: AtomicBool,
}
/// The render thread's end of a renderer's stream.
pub(super) struct Consumer {
    pub(super) shared: Arc<Shared>,
    reader: Reader,
}
pub(super) fn channel(device: Arc<Device>) -> (Arc<Shared>, Consumer) {
    // Off unless the variable sets a cap; see `pacing` for why.
    let cap = parse_cap(
        std::env::var("JINNXD_GAL_QUEUE_CAP").ok().as_deref(),
        QUEUE_COUNT,
    );
    let stream = Stream::new(cap);
    let reader = stream.reader();
    let shared = Arc::new(Shared {
        device,
        stream,
        buffers: Default::default(),
        ids: Default::default(),
        frame: super::window::FramePermit::default(),
        sync: super::sync::SyncManager::default(),
        initial_counter_events: Arc::default(),
        bound_counter_events: Mutex::new(None),
        producer_live: AtomicBool::new(false),
    });
    (shared.clone(), Consumer { shared, reader })
}
impl Shared {
    pub(super) fn is_gpu_thread(&self) -> bool {
        self.stream.is_gpu_thread()
    }
    pub(super) fn bind_gpu(&self) {
        self.stream.bind_producer();
    }
    #[inline]
    pub(super) fn send(&self, command: Command) -> crate::Result<()> {
        self.stream.send(command)
    }
    pub(super) fn send_cold(&self, command: ColdCommand) -> crate::Result<()> {
        self.stream.send_cold(command)
    }
    pub(super) fn send_without_waiting(&self, command: ColdCommand) -> crate::Result<()> {
        self.stream.send_without_waiting(command)
    }
    /// Sends `build`'s command with a copy of `values` as its span.
    pub(super) fn send_copy<T: Copy>(
        &self,
        values: &[T],
        build: impl FnOnce(SpanRef<T>) -> Command,
    ) -> crate::Result<()> {
        self.send_values(values.len(), values.iter().copied(), build)
    }
    /// Sends `build`'s command with the `count` values of `values` as its
    /// span.
    pub(super) fn send_values<T: Copy>(
        &self,
        count: usize,
        values: impl IntoIterator<Item = T>,
        build: impl FnOnce(SpanRef<T>) -> Command,
    ) -> crate::Result<()> {
        let fill = |target: &mut [std::mem::MaybeUninit<T>]| {
            let mut written = 0;
            for (slot, value) in target.iter_mut().zip(values) {
                slot.write(value);
                written += 1;
            }
            assert_eq!(written, count, "GAL span values");
            Ok(())
        };
        // SAFETY: `fill` returns only after writing all `count` values.
        unsafe { self.stream.send_span(count, fill, build) }
    }
    /// Queues the deletion of `id`; the render thread recycles the id when
    /// it runs the deletion.
    pub(super) fn release<K: super::resources::Released>(
        &self,
        id: super::ids::ResourceId<K>,
    ) -> crate::Result<()> {
        self.send(K::delete(id))
    }
    /// Returns the index of `id`, whose deletion the render thread ran, to
    /// its allocator.
    pub(super) fn recycle<K: super::resources::Released>(&self, id: super::ids::ResourceId<K>) {
        K::ids(&self.ids).recycle(id);
    }
    pub(super) fn kick(&self) {
        self.stream.kick();
    }
    pub(super) fn is_closed(&self) -> bool {
        self.stream.is_closed()
    }
    pub(super) fn close(&self) {
        self.stream.close();
        self.counter_events().close();
        self.frame.close();
        self.sync.close();
    }
    pub(super) fn counter_events(&self) -> Arc<super::CounterQueueEvents> {
        self.bound_counter_events
            .lock()
            .unwrap()
            .clone()
            .unwrap_or_else(|| self.initial_counter_events.clone())
    }
}
impl Consumer {
    pub(super) fn begin_poll(&self) {
        self.shared.stream.begin_poll();
    }
    pub(super) fn drain(
        &mut self,
        each: impl FnMut(Item<'_>) -> ControlFlow<()>,
    ) -> ControlFlow<()> {
        self.shared.stream.drain(&mut self.reader, each)
    }
    pub(super) fn spin_for_work(&self) -> bool {
        self.shared.stream.spin_for_work(&self.reader)
    }
    pub(super) fn try_sleep(&self) -> bool {
        self.shared.stream.try_sleep(&self.reader)
    }
    pub(super) fn finished(&self) -> bool {
        self.shared.stream.finished(&self.reader)
    }
}
impl Drop for Consumer {
    fn drop(&mut self) {
        self.shared.close();
        self.shared.stream.discard(&mut self.reader);
    }
}

#[cfg(test)]
mod tests;
