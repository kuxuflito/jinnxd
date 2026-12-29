//! The saves whose storage may lack GPU writes behind no protection, and the event releases that
//! show such writes to the CPU.
//!
//! When `nvnEventGetValue` returns the value of a release that follows GPU writes to a texture,
//! one CPU access to the texture's storage finds their texels. Two kinds of storage have no
//! protection that would save them at that access: that of an image on write-backs, whose texels
//! follow with the end of the epoch, and that of a save that ran before the writes were submitted.
//! Protecting them at the release would make every frame fault, also in a game that waits for a
//! fence. So the call that reads the event's word protects them (`OpenSaves::protect_released`).
//!
//! It protects only the storage that lacks writes the releases that ran follow: frame N-1's event
//! does not make the game wait for frame N. The game's values cannot tell the releases apart, as
//! it can use one twice. The GPU therefore writes a number of the driver's own before each
//! release's word (`DriverRecorder::release_event`), and the part that holds the release tells
//! which writes precede it. A thread that sees the word sees that number or a later one.
//!
//! A save lists itself after it cleared its protection and before it first reads the timeline. A
//! poll makes the release's part count as submitted and then reads the list: it either finds the
//! save, or the save reads a timeline that includes the release. The executor removes a save once
//! the storage holds every GPU write or is protected again. It alone removes them, so the ones it
//! takes a copy of keep their places while it works on them without the lock.
//!
//! A game that reads the word through a mapping of the event's pool finds the texels only once
//! the executor handed the epoch over or wrote them back.
use super::loads::SentPart;
use crate::host_driver::HostDriverError;
use jinnxd_vulkan::driver::{DriverRange, DriverRecorder, Parts};
use smallvec::SmallVec;
use std::{
    collections::VecDeque,
    sync::{
        Arc, Mutex, MutexGuard, OnceLock, PoisonError, Weak,
        atomic::{AtomicBool, AtomicU32, Ordering},
    },
};

/// The saves worked on at once without an allocation.
const SAVES_IN_PLACE: usize = 8;

/// The save of a surface or of a run of mapped pages, as `OpenSaves` lists it.
pub(super) trait OpenSave: Send + Sync {
    /// Whether the save is listed. It changes only under the list's lock.
    fn listed(&self) -> &AtomicBool;
    /// Whether the executor protected the storage since the last save began.
    fn is_armed(&self) -> bool;
    /// Whether tracked storage lacks a recorded GPU write.
    fn lacks_writes(&self) -> bool;
    /// The executor protects the storage again if a save left out writes and no write-back
    /// brings them.
    fn protect_incomplete(self: Arc<Self>) -> Result<(), HostDriverError>;
    /// Has the next CPU access save the GPU writes of the parts through timeline value `through`
    /// if the storage lacks one of them. The storage does not count as armed: this protects its
    /// regions one after the other, and the executor must not leave out one still open.
    fn protect_through(self: Arc<Self>, through: u64) -> Result<(), HostDriverError>;
}

/// An event release sent to the recorder.
struct Release {
    number: u32,
    /// The part whose commands write the number.
    part: SentPart,
}

#[derive(Default)]
struct Open {
    saves: Vec<Weak<dyn OpenSave>>,
    /// The releases since the newest one that ran, and that one, in order.
    releases: VecDeque<Release>,
    /// The number of the newest release.
    newest: u32,
}

/// The saves whose storage may lack GPU writes behind no protection. The executor, saves on guest
/// threads and event polls share it.
#[derive(Default)]
pub struct OpenSaves {
    /// The driver's timeline, from the executor's start. It ends with the executor.
    parts: OnceLock<Weak<Parts>>,
    /// Held only to change or copy the lists: no other lock is taken in it.
    open: Mutex<Open>,
    /// Held by a poll while it protects the storage, so that a second one returns no value before
    /// that.
    polling: Mutex<()>,
    /// The number of the newest release whose writes a poll protected.
    protected: AtomicU32,
}

impl OpenSaves {
    fn lock(&self) -> MutexGuard<'_, Open> {
        self.open.lock().unwrap_or_else(PoisonError::into_inner)
    }
    /// The executor started with the timeline `parts`.
    pub fn start(&self, parts: &Arc<Parts>) {
        let first = self.parts.set(Arc::downgrade(parts));
        debug_assert!(first.is_ok(), "the executor starts once");
    }
    /// Lists `save` unless it is listed.
    pub(super) fn list<T: OpenSave + 'static>(&self, save: &Arc<T>) {
        let mut open = self.lock();
        if !save.listed().swap(true, Ordering::Relaxed) {
            let save: Weak<T> = Arc::downgrade(save);
            open.saves.push(save);
        }
    }
    /// Removes `save`, on the executor.
    pub(super) fn unlist(&self, save: &impl OpenSave) {
        let mut open = self.lock();
        if save.listed().swap(false, Ordering::Relaxed) {
            open.saves
                .retain(|listed| !std::ptr::addr_eq(listed.as_ptr(), save));
        }
    }
    /// The listed saves by place; none for one that ended. The caller drops them without the
    /// lock: the last owner of a save ends its image and its tracking.
    fn listed(&self) -> SmallVec<[Option<Arc<dyn OpenSave>>; SAVES_IN_PLACE]> {
        self.lock().saves.iter().map(Weak::upgrade).collect()
    }
    /// Protects the storage of the saves that left out writes again, so that the CPU's next
    /// access saves them. The executor calls it after each hand-over, before the guest can see a
    /// fence of the epoch.
    ///
    /// # Errors
    /// Returns the memory error when the storage cannot be protected.
    pub fn protect_incomplete(&self) -> Result<(), HostDriverError> {
        let listed = self.listed();
        if listed.is_empty() {
            return Ok(());
        }
        let mut lacking = SmallVec::<[bool; SAVES_IN_PLACE]>::with_capacity(listed.len());
        for save in &listed {
            let Some(save) = save else {
                lacking.push(false);
                continue;
            };
            save.clone().protect_incomplete()?;
            lacking.push(save.lacks_writes());
        }
        let mut worked_on = listed.iter().zip(lacking);
        self.lock().saves.retain(|_| {
            // Saves listed since follow those worked on.
            let Some((save, lacks_writes)) = worked_on.next() else {
                return true;
            };
            let Some(save) = save else {
                return false;
            };
            // An access can have ended the protection since.
            let stays = lacks_writes && !save.is_armed();
            save.listed().store(stays, Ordering::Relaxed);
            stays
        });
        Ok(())
    }
    /// Records an event release: the GPU writes `value` into the event's `word`. The caller sent
    /// the writes before it (`UnsentWrites::send`).
    pub fn release(&self, recorder: &mut DriverRecorder, word: &DriverRange, value: u32) {
        let part = SentPart::unsent();
        let publish = part.publisher();
        let ran = recorder.parts().release_number();
        let number = {
            let mut open = self.lock();
            let mut releases = open.releases.iter();
            let kept = releases.position(|release| !is_before(release.number, ran));
            let ended = kept.unwrap_or(open.releases.len());
            open.releases.drain(..ended);
            open.newest = open.newest.wrapping_add(1);
            let number = open.newest;
            open.releases.push_back(Release { number, part });
            number
        };
        recorder.release_event(word, (value, number), publish);
    }
    /// The timeline value of the part that holds release `number`; none when the list dropped it
    /// for a later one that ran.
    fn part_of(&self, number: u32) -> Option<u64> {
        let open = self.lock();
        let mut releases = open.releases.iter();
        releases
            .find(|release| release.number == number)?
            .part
            .value()
    }
    /// Has the CPU's next access to each storage save the GPU writes that precede the releases
    /// that ran, where the storage lacks one behind no protection. Call it on a guest thread that
    /// holds no lock, between its read of an event's word and its use of the value.
    ///
    /// # Errors
    /// Returns the memory error when the storage cannot be protected.
    pub fn protect_released(&self) -> Result<(), HostDriverError> {
        let Some(parts) = self.parts.get().and_then(Weak::upgrade) else {
            return Ok(());
        };
        let is_protected = |number| !is_before(self.protected.load(Ordering::Acquire), number);
        if is_protected(parts.release_number()) {
            return Ok(());
        }
        let _polling = self.polling.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            let number = parts.release_number();
            if is_protected(number) {
                return Ok(());
            }
            let Some(through) = self.part_of(number) else {
                continue;
            };
            parts.began(through);
            for save in self.listed().into_iter().flatten() {
                save.protect_through(through)?;
            }
            self.protected.store(number, Ordering::Release);
            return Ok(());
        }
    }
}

/// Whether release `number` precedes release `other`. Those in flight span fewer than 2^31
/// numbers, so they compare by their wrapping difference.
fn is_before(number: u32, other: u32) -> bool {
    number.wrapping_sub(other).cast_signed() < 0
}
