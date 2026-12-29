//! The bound GPU thread writes plain-data commands into ring slots; the
//! render thread reads them in order.
use super::{
    command::{ColdCommand, Command},
    span_pool::{Arena, ArenaCursor, SPAN_POOL_BYTES},
};
use std::{
    cell::{Cell, UnsafeCell},
    mem::MaybeUninit,
    sync::atomic::{AtomicU64, Ordering},
};

/// The producer waits while one less than this many commands are outstanding.
pub(super) const QUEUE_COUNT: u64 = 10000;
const CAPACITY: usize = 16384;
const _: () = assert!(CAPACITY.is_power_of_two() && QUEUE_COUNT < CAPACITY as u64);
/// The published word holds the count of published commands above these
/// two flags.
const COUNT_UNIT: u64 = 1 << 2;
/// The render thread is about to park, or parked, until a producer wakes it.
pub(super) const SLEEPING: u64 = 1;
/// The ring takes no more commands; those published before it still run.
pub(super) const CLOSED: u64 = 2;

pub(super) fn count(word: u64) -> u64 {
    word >> 2
}

#[repr(align(64))]
struct Slot(UnsafeCell<MaybeUninit<Command>>);

/// One `T` per ring position, with a length the compiler knows.
fn slots<T>(new: impl FnMut() -> T) -> Box<[T; CAPACITY]> {
    let slots: Box<[T]> = std::iter::repeat_with(new).take(CAPACITY).collect();
    slots.try_into().unwrap_or_else(|_| unreachable!())
}

/// Keeps a word written by one side off the cache lines of the other.
#[repr(align(128))]
pub(super) struct Padded<T>(pub(super) T);

/// SAFETY invariant: the slot of position `p` (`p mod CAPACITY`) and its
/// cold slot belong to the producer until its `fetch_add` on `published`
/// covers `p`, and then to the consumer until it stores `consumed > p`. The
/// producer writes position `p` only while `p - consumed < QUEUE_COUNT - 1`,
/// below `CAPACITY`, so it never writes a slot the consumer owns. A cold slot
/// holds a value exactly when its slot holds `Command::Cold` at a published
/// position that nobody has taken: the consumer takes it once, or, for a
/// position published after `CLOSED`, which the consumer never reads, the
/// producer takes it back.
pub(super) struct Ring {
    slots: Box<[Slot; CAPACITY]>,
    cold: Box<[UnsafeCell<MaybeUninit<ColdCommand>>; CAPACITY]>,
    published: Padded<AtomicU64>,
    consumed: Padded<AtomicU64>,
    pub(super) arena: Arena,
}
// SAFETY: see the invariant at `Ring`; each slot has one owner at a time,
// ownership moves through the release/acquire pairs on the two words, and
// the commands it holds are `Send`.
unsafe impl Sync for Ring {}

/// The producer's side of the ring, which only the bound GPU thread uses.
#[derive(Default)]
pub(super) struct Producer {
    head: Cell<u64>,
    /// The consumed position the producer last loaded.
    consumed: Cell<u64>,
    /// Where its spans go in the arena.
    pub(super) arena: ArenaCursor,
    /// A send is building its command; sends made meanwhile take the
    /// foreign queue.
    pub(super) building: Cell<bool>,
    /// The producer saw `CLOSED`.
    closed: Cell<bool>,
    /// Pacing is suspended until the consumer reaches this position.
    pub(super) bypass_until: Cell<u64>,
}
impl Producer {
    pub(super) fn is_closed(&self) -> bool {
        self.closed.get()
    }
    /// The consumed position the producer last loaded.
    pub(super) fn consumed(&self) -> u64 {
        self.consumed.get()
    }
    /// Outstanding commands as of the producer's last consumed load.
    #[inline]
    pub(super) fn outstanding(&self) -> u64 {
        self.head.get() - self.consumed.get()
    }
}

impl Ring {
    pub(super) fn new() -> Self {
        Self {
            slots: slots(|| Slot(UnsafeCell::new(MaybeUninit::uninit()))),
            cold: slots(|| UnsafeCell::new(MaybeUninit::uninit())),
            published: Padded(AtomicU64::new(0)),
            consumed: Padded(AtomicU64::new(0)),
            arena: Arena::new(SPAN_POOL_BYTES),
        }
    }
    fn index(position: u64) -> usize {
        position as usize & (CAPACITY - 1)
    }

    /// Loads the consumed position into the producer's view and returns the
    /// outstanding count.
    pub(super) fn reload(&self, producer: &Producer) -> u64 {
        producer
            .consumed
            .set(self.consumed.0.load(Ordering::Acquire));
        producer.outstanding()
    }
    /// Writes `command` at the producer's head and publishes it. Returns the
    /// published word before it. The caller has checked that fewer than
    /// `QUEUE_COUNT - 1` commands are outstanding.
    #[inline]
    pub(super) fn publish(&self, producer: &Producer, command: Command) -> u64 {
        let head = producer.head.get();
        debug_assert!(head - producer.consumed.get() < QUEUE_COUNT - 1);
        // SAFETY: the head position is unpublished, so its slot is the
        // producer's (see `Ring`).
        unsafe { (*self.slots[Self::index(head)].0.get()).write(command) };
        self.advance(producer, head)
    }
    /// `publish` of a cold command, whose payload goes to the cold slot.
    pub(super) fn publish_cold(&self, producer: &Producer, command: ColdCommand) -> u64 {
        let head = producer.head.get();
        debug_assert!(head - producer.consumed.get() < QUEUE_COUNT - 1);
        let index = Self::index(head);
        // SAFETY: as in `publish`; the cold slot of the unpublished head is
        // empty and the producer's.
        unsafe {
            (*self.cold[index].get()).write(command);
            (*self.slots[index].0.get()).write(Command::Cold);
        }
        self.advance(producer, head)
    }
    #[inline]
    fn advance(&self, producer: &Producer, head: u64) -> u64 {
        let word = self.published.0.fetch_add(COUNT_UNIT, Ordering::Release);
        producer.head.set(head + 1);
        word
    }
    /// After the producer published a command at or after `CLOSED`: the
    /// consumer never reads it, so a cold payload comes back to be dropped.
    #[cold]
    pub(super) fn reclaim_after_close(&self, producer: &Producer) -> Option<ColdCommand> {
        producer.closed.set(true);
        let index = Self::index(producer.head.get() - 1);
        // SAFETY: the position was published after `CLOSED`; the consumer
        // never reads it, so it stays the producer's (see `Ring`). The slot
        // was written by `publish` or `publish_cold` just before.
        unsafe {
            matches!(
                (*self.slots[index].0.get()).assume_init_ref(),
                Command::Cold
            )
            .then(|| (*self.cold[index].get()).assume_init_read())
        }
    }

    /// The published word, with the commands it covers visible.
    pub(super) fn published(&self) -> u64 {
        self.published.0.load(Ordering::Acquire)
    }
    /// The command at `position`.
    ///
    /// SAFETY: `position` is published and the caller is the consumer, which
    /// has not completed it.
    pub(super) unsafe fn command(&self, position: u64) -> &Command {
        // SAFETY: see the function contract and `Ring`.
        unsafe { (*self.slots[Self::index(position)].0.get()).assume_init_ref() }
    }
    /// The cold payload of the cold command at `position`, moved out.
    ///
    /// SAFETY: as for `command`, the command at `position` is `Command::Cold`,
    /// and its payload has not been taken.
    pub(super) unsafe fn take_cold(&self, position: u64) -> ColdCommand {
        // SAFETY: see the function contract and `Ring`.
        unsafe { (*self.cold[Self::index(position)].get()).assume_init_read() }
    }
    /// Returns the slots before `position` to the producer.
    pub(super) fn complete(&self, position: u64) {
        self.consumed.0.store(position, Ordering::Release);
    }

    /// Marks the consumer as going to sleep; returns the word before.
    pub(super) fn set_sleeping(&self) -> u64 {
        self.published.0.fetch_or(SLEEPING, Ordering::SeqCst)
    }
    pub(super) fn clear_sleeping(&self) {
        self.published.0.fetch_and(!SLEEPING, Ordering::Relaxed);
    }
    pub(super) fn is_sleeping(&self) -> bool {
        self.published.0.load(Ordering::SeqCst) & SLEEPING != 0
    }
    /// Sets `CLOSED`; returns the word before.
    pub(super) fn close(&self) -> u64 {
        self.published.0.fetch_or(CLOSED, Ordering::AcqRel)
    }
}
