//! The vectors a command buffer records into and a finished recording holds, and the storage of
//! a buffer's finished recordings coming back for its next ones.
use super::{Callee, MAX_HELD_PER_CONTENT, Position, Recording, recording_capacity};
use crate::guest::Result;
use std::sync::{Arc, Mutex};

/// A command buffer's current recording, or a finished recording's contents: the records of its
/// commands (`record::Command`), the data they copied, its plan and what it calls.
#[derive(Default)]
pub(crate) struct Storage {
    pub(crate) words: Vec<u64>,
    pub(crate) data: Vec<u8>,
    pub(crate) plan: Vec<Position>,
    /// What the recording calls, in call order.
    pub(crate) callees: Vec<Callee>,
}
/// The lengths of a storage's vectors.
pub(super) struct Contents {
    words: usize,
    data: usize,
    plan: usize,
    callees: usize,
}
impl Contents {
    pub(super) fn bytes(&self) -> usize {
        bytes(self.words, self.data, self.plan, self.callees)
    }
}
/// The bytes of vectors of these lengths or capacities.
fn bytes(words: usize, data: usize, plan: usize, callees: usize) -> usize {
    words * size_of::<u64>() + data + plan * size_of::<Position>() + callees * size_of::<Callee>()
}

impl Storage {
    pub(super) fn contents(&self) -> Contents {
        Contents {
            words: self.words.len(),
            data: self.data.len(),
            plan: self.plan.len(),
            callees: self.callees.len(),
        }
    }
    /// The bytes the vectors hold.
    pub(super) fn held(&self) -> usize {
        bytes(
            self.words.capacity(),
            self.data.capacity(),
            self.plan.capacity(),
            self.callees.capacity(),
        )
    }
    /// Whether every vector has room for `contents`.
    pub(super) fn holds(&self, contents: &Contents) -> bool {
        self.words.capacity() >= contents.words
            && self.data.capacity() >= contents.data
            && self.plan.capacity() >= contents.plan
            && self.callees.capacity() >= contents.callees
    }
    /// Empties the vectors, keeping their capacity.
    pub(super) fn clear(&mut self) {
        self.words.clear();
        self.data.clear();
        self.plan.clear();
        self.callees.clear();
    }
    /// Makes room in the empty vectors for `contents`.
    #[cold]
    #[inline(never)]
    pub(super) fn reserve(&mut self, contents: &Contents) -> Result {
        self.words
            .try_reserve(contents.words)
            .and(self.data.try_reserve(contents.data))
            .and(self.plan.try_reserve(contents.plan))
            .and(self.callees.try_reserve(contents.callees))
            .map_err(|_| recording_capacity())
    }
}

/// The most finished recordings' storage a command buffer keeps for its next recordings: the
/// recordings the executor still holds while the buffer records the next frame, and a few more.
const RETURNED_RECORDINGS: usize = 4;
/// How many of its latest recordings a command buffer sizes its storage by: enough for a frame
/// that records one large pass and many small ones into one buffer to keep the large vectors.
const RECENT_RECORDINGS: usize = 16;

/// The sizes of a command buffer's latest recordings, which bound the storage it keeps.
#[derive(Clone, Copy, Default)]
pub(super) struct Recent {
    bytes: [usize; RECENT_RECORDINGS],
    next: usize,
}
impl Recent {
    /// Notes a finished recording of `bytes` and returns the largest of the latest recordings.
    pub(super) fn note(&mut self, bytes: usize) -> usize {
        self.bytes[self.next] = bytes;
        self.next = (self.next + 1) % RECENT_RECORDINGS;
        self.bytes.into_iter().max().unwrap_or(bytes)
    }
}

/// The emptied recordings of a command buffer whose last holder let go of them, for its next
/// recordings. A finished recording's last reference drops on whichever thread holds it last:
/// the executor once it ran it, or the game thread when a later recording replaces it. So the
/// return is shared state: a mutex taken once per returned recording and once or twice per
/// finished recording, never per recorded command. A returned recording names no home, so the
/// set holds no reference to itself.
#[derive(Default)]
pub(super) struct Returned(Mutex<Vec<Arc<Recording>>>);
/// Where a storage returning to a full or free set goes.
enum Slot {
    Free,
    /// In place of the entry at this index, which holds more.
    Replacing(usize),
    Refused,
}
impl Returned {
    /// Keeps `recording`, emptied and held by nothing else, in a free slot or in place of the
    /// largest entry when that holds more; returns what the set does not keep, to drop.
    pub(super) fn give(&self, recording: Arc<Recording>) -> Option<Arc<Recording>> {
        let mut returned = self.lock();
        match slot(&returned, recording.storage.held()) {
            Slot::Free => {
                returned.push(recording);
                None
            }
            Slot::Replacing(index) => Some(std::mem::replace(&mut returned[index], recording)),
            Slot::Refused => Some(recording),
        }
    }
    /// Keeps `storage`, emptied, as `give` keeps a recording; returns what the set does not keep,
    /// to drop. A replaced entry's recording takes the storage in place.
    pub(super) fn give_storage(&self, storage: Storage) -> Option<Storage> {
        let mut returned = self.lock();
        match slot(&returned, storage.held()) {
            Slot::Free => {
                returned.push(Arc::new(Recording::returned(storage)));
                None
            }
            Slot::Replacing(index) => {
                let entry = Arc::get_mut(&mut returned[index])
                    .expect("a returned recording is held by nothing else");
                Some(std::mem::replace(&mut entry.storage, storage))
            }
            Slot::Refused => Some(storage),
        }
    }
    /// The returned recording whose storage holds `contents` in the fewest bytes, at most
    /// `MAX_HELD_PER_CONTENT` times theirs; and, to drop, the largest entry when it holds more
    /// than `largest` bytes.
    pub(super) fn take(
        &self,
        contents: &Contents,
        largest: usize,
    ) -> (Option<Arc<Recording>>, Option<Arc<Recording>>) {
        let limit = contents.bytes() * MAX_HELD_PER_CONTENT;
        let mut returned = self.lock();
        let fitting = (0..returned.len())
            .filter(|&index| {
                let storage = &returned[index].storage;
                storage.holds(contents) && storage.held() <= limit
            })
            .min_by_key(|&index| returned[index].storage.held());
        let taken = fitting.map(|index| returned.swap_remove(index));
        let oversized = (0..returned.len())
            .max_by_key(|&index| returned[index].storage.held())
            .filter(|&index| returned[index].storage.held() > largest);
        (taken, oversized.map(|index| returned.swap_remove(index)))
    }
    fn lock(&self) -> std::sync::MutexGuard<'_, Vec<Arc<Recording>>> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}
/// Where a storage of `held` bytes returning to `returned` goes.
fn slot(returned: &[Arc<Recording>], held: usize) -> Slot {
    if returned.len() < RETURNED_RECORDINGS {
        return Slot::Free;
    }
    let largest = (0..returned.len()).max_by_key(|&index| returned[index].storage.held());
    match largest {
        Some(index) if returned[index].storage.held() > held => Slot::Replacing(index),
        _ => Slot::Refused,
    }
}
