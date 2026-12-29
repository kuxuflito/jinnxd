//! The command buffer event waits the CPU can signal, one per queue, from the point at which
//! the console's GPU reaches them. A queue runs its commands in order, so its GPU compares a
//! wait's event word only once every earlier wait of the queue has passed and every earlier
//! event release of the queue has written its word. A CPU value stored before that point
//! cannot release the wait on the console; one stored after it can, for as long as it stays.
//!
//! A wait is published at that point. When the queue has no wait or event release pending at
//! the submission and none comes before the wait in its batch, the point is the submission:
//! the console's GPU reaches such a wait without waiting on anything. The submitting thread
//! publishes it, so a value the CPU stores before the executor reaches the wait meets it.
//! Otherwise the executor publishes the wait at its first look. A CPU signal that satisfies a
//! published wait records its value in the wait's slot, and the queue resumes with it however
//! many stores come before the executor looks again.
//!
//! The publishing thread fences between publishing a wait and the read of the word that
//! follows it, and a CPU signal fences between storing the word and looking for published
//! waits. When the submitting thread publishes, the executor reads the word after it takes the
//! submission, whose publication follows the fence; this relies on the fence ordering the
//! publication before the submission for every thread, as the host's full barrier does. So
//! either the read sees the store or the signal finds the wait.
use super::submissions::MAX_QUEUES;
use crate::event::{self, Acquire};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// The state bits that hold the value of the first CPU signal that met the wait.
const WORD_MASK: u64 = u32::MAX as u64;
/// The slot holds a published wait.
const PUBLISHED: u64 = 1 << 32;
/// A CPU signal met the published wait; the word holds its value.
const MET: u64 = 1 << 33;
/// Each publication takes a new generation, so a signal that read an earlier publication's
/// wait cannot record a value on a later one.
const GENERATION_SHIFT: u32 = 34;
const MASK_WORD_BITS: usize = u64::BITS as usize;

/// One queue's published wait. The thread that publishes it writes its fields: the submitting
/// thread while the queue has no wait or event release pending, the executor otherwise. The
/// executor, or a failed submission, withdraws it; signals only set `MET` on a published state.
#[derive(Default)]
struct Slot {
    /// Generation, `MET`, `PUBLISHED` and the met value; see the constants above.
    state: AtomicU64,
    address: AtomicU64,
    mode: AtomicU64,
    value: AtomicU32,
}

/// The published waits, one slot per queue, and the queues with a published wait.
pub(crate) struct PublishedWaits {
    slots: Box<[Slot]>,
    published: [AtomicU64; MAX_QUEUES / MASK_WORD_BITS],
}
impl Default for PublishedWaits {
    fn default() -> Self {
        Self {
            slots: (0..MAX_QUEUES).map(|_| Slot::default()).collect(),
            published: Default::default(),
        }
    }
}
impl PublishedWaits {
    /// Publishes `queue`'s wait before the event word is read for it.
    pub(crate) fn publish(&self, queue: usize, acquire: Acquire) {
        let slot = &self.slots[queue];
        let generation = (slot.state.load(Ordering::Relaxed) >> GENERATION_SHIFT).wrapping_add(1);
        slot.address
            .store(acquire.storage.address, Ordering::Relaxed);
        slot.mode.store(acquire.mode, Ordering::Relaxed);
        slot.value.store(acquire.value, Ordering::Relaxed);
        slot.state.store(
            generation << GENERATION_SHIFT | PUBLISHED,
            Ordering::Release,
        );
        self.published[queue / MASK_WORD_BITS]
            .fetch_or(1 << (queue % MASK_WORD_BITS), Ordering::Release);
        // Pairs with the fence after a CPU signal's store: the read of the word follows.
        std::sync::atomic::fence(Ordering::SeqCst);
    }
    /// The value a CPU signal stored that meets `queue`'s published wait.
    pub(super) fn met(&self, queue: usize) -> Option<u32> {
        let state = self.slots[queue].state.load(Ordering::Acquire);
        (state & MET != 0).then_some((state & WORD_MASK) as u32)
    }
    /// Withdraws `queue`'s wait once it is satisfied, or when its submission fails. A queue
    /// ends with no wait published: finalizing it waits for its work.
    pub(super) fn withdraw(&self, queue: usize) {
        let slot = &self.slots[queue];
        let generation = slot.state.load(Ordering::Relaxed) >> GENERATION_SHIFT;
        slot.state.store(
            generation.wrapping_add(1) << GENERATION_SHIFT,
            Ordering::Relaxed,
        );
        self.published[queue / MASK_WORD_BITS]
            .fetch_and(!(1 << (queue % MASK_WORD_BITS)), Ordering::Relaxed);
    }
    /// Whether any queue has a published wait; a CPU signal's only cost while none has.
    pub(crate) fn any_published(&self) -> bool {
        self.published
            .iter()
            .any(|queues| queues.load(Ordering::Relaxed) != 0)
    }
    /// Records `word`, which the CPU stored to the event word at `address`, on each published
    /// wait it satisfies that no earlier signal met. The caller fences between its store and
    /// this call.
    pub(crate) fn meet(&self, address: u64, word: u32) {
        for (index, published) in self.published.iter().enumerate() {
            // The slot's state load pairs with the publication; the mask only selects slots.
            let mut queues = published.load(Ordering::Relaxed);
            while queues != 0 {
                let queue = index * MASK_WORD_BITS + queues.trailing_zeros() as usize;
                queues &= queues - 1;
                self.slots[queue].meet(address, word);
            }
        }
    }
}
impl Slot {
    /// Records `word` when it satisfies the published wait that no signal met yet.
    fn meet(&self, address: u64, word: u32) {
        let state = self.state.load(Ordering::Acquire);
        let satisfied = state & (PUBLISHED | MET) == PUBLISHED
            && self.address.load(Ordering::Relaxed) == address
            && event::satisfies(
                self.mode.load(Ordering::Relaxed),
                self.value.load(Ordering::Relaxed),
                word,
            );
        if satisfied
            && self
                .state
                .compare_exchange(
                    state,
                    state | MET | u64::from(word),
                    // Pairs with the executor's load of the met value: the CPU's stores before
                    // the signal are visible to the image refresh that follows.
                    Ordering::Release,
                    Ordering::Relaxed,
                )
                .is_err()
        {
            // The race is lost: the wait was withdrawn, republished or already met, and the
            // fields read above may belong to another publication.
        }
    }
}
