//! The loads of an image that its GPU has not completed.
//!
//! A guest thread saves an image as the last submitted part leaves it, while the executor may
//! have sent loads that no submitted part holds yet. The bytes such a load gives the image are
//! newer in the storage than in the image, and a new image has no texels at all before its first
//! load. The move of a page into a shared tile is a load too: the storage took the page before. A
//! save therefore writes none of the bytes of a load not yet submitted and stays incomplete. It
//! writes every other byte, because the game may have waited for the GPU writes there. Once the
//! load is submitted, a save waits for its part.
//!
//! A copy from another image of the same storage gives the image bytes of a GPU write that the
//! storage may lack as well. A save writes the bytes of a copy not yet submitted: the image holds
//! an older write there, which the game may have waited for, and the other image's newer write
//! outranks it once a save can read that write. A submitted copy is waited for like a load.
//!
//! The gate of a load names a part, not an epoch, because an event releases the CPU inside an
//! epoch. The recorder thread, which ends parts, publishes the part of each load through an
//! atomic; the executor and the guest threads share the log under a lock no other lock is taken
//! in.
use super::{
    GuestImage,
    spans::{Spans, within},
};
use jinnxd_vulkan::driver::{DriverRecorder, PartState, Parts};
use std::{
    ops::Range,
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicU64, Ordering},
    },
};

/// The timeline value of the part that holds commands sent to the recorder, once the recorder
/// thread reached them. Counted because the recorder thread stores it.
#[derive(Clone)]
pub(super) struct SentPart(Arc<AtomicU64>);
impl SentPart {
    /// Above every part's value, so that commands not yet reached count as not submitted.
    const UNREACHED: u64 = u64::MAX;
    pub(super) fn unsent() -> Self {
        Self(Arc::new(AtomicU64::new(Self::UNREACHED)))
    }
    /// The part of the last command sent to `recorder` so far.
    pub(super) fn of_last_command(recorder: &mut DriverRecorder) -> Self {
        let part = Self::unsent();
        part.publish(recorder);
        part
    }
    /// The part is that of the last command sent to `recorder` so far.
    pub(super) fn publish(&self, recorder: &mut DriverRecorder) {
        recorder.publish_part(self.publisher());
    }
    /// What gives the part its timeline value, on the recorder thread.
    pub(super) fn publisher(&self) -> impl FnOnce(u64) + Send + use<> {
        let part = self.0.clone();
        move |value| part.store(value, Ordering::Release)
    }
    /// The part's timeline value, once the recorder thread reached its commands.
    pub(super) fn value(&self) -> Option<u64> {
        let value = self.0.load(Ordering::Acquire);
        (value != Self::UNREACHED).then_some(value)
    }
    pub(super) fn is_same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
    /// The part's timeline value and how far the part got.
    pub(super) fn state(&self, parts: &Parts) -> (u64, PartState) {
        let value = self.0.load(Ordering::Acquire);
        (value, parts.state(value))
    }
}

/// Where a load takes the image's bytes from.
#[derive(Clone, Copy, PartialEq, Eq)]
enum LoadSource {
    Storage,
    /// Another image of the same storage, which holds a newer GPU write.
    Image,
}

/// Bytes of the storage and the part that gives them to the image.
struct Load {
    /// Apart and in ascending order.
    bytes: Spans,
    source: LoadSource,
    part: SentPart,
}

/// The loads not known to be complete, and complete ones not yet removed.
#[derive(Default)]
struct Log {
    loads: Vec<Load>,
    /// The number of loads at which the next one removes the complete ones: twice those the last
    /// removal left, so that removals cost each load a constant share.
    remove_at: usize,
}

/// The loads of an image, shared by the image and its saves.
#[derive(Default)]
pub(super) struct ImageLoads(Mutex<Log>);

/// What the loads over a range of an image's bytes mean for a save of them.
pub(super) struct LoadsOver {
    /// The bytes that loads not yet submitted read, which the save leaves as they are.
    pub(super) pending: Spans,
    /// The newest submitted part with a load, which the save waits for; zero when all completed.
    pub(super) part: u64,
}

impl ImageLoads {
    /// The fewest loads a removal looks through.
    const REMOVED_FROM: usize = 16;
    fn lock(&self) -> MutexGuard<'_, Log> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
    fn begin(&self, bytes: Spans, source: LoadSource, parts: &Parts) -> SentPart {
        let mut log = self.lock();
        if log.loads.len() >= log.remove_at.max(Self::REMOVED_FROM) {
            log.loads
                .retain(|load| load.part.state(parts).1 != PartState::Completed);
            log.remove_at = 2 * log.loads.len();
        }
        let part = SentPart::unsent();
        log.loads.push(Load {
            bytes,
            source,
            part: part.clone(),
        });
        part
    }
    pub(super) fn over(&self, bytes: &Range<u64>, parts: &Parts) -> LoadsOver {
        let mut over = LoadsOver {
            pending: Spans::new(),
            part: 0,
        };
        for load in &self.lock().loads {
            let shared = within(bytes, &load.bytes);
            if shared.is_empty() {
                continue;
            }
            match load.part.state(parts) {
                (_, PartState::Unsubmitted) => {
                    if load.source == LoadSource::Storage {
                        over.pending.extend(shared);
                    }
                }
                (part, PartState::Submitted) => over.part = over.part.max(part),
                (_, PartState::Completed) => {}
            }
        }
        over
    }
}

/// A load the executor began, whose bytes saves leave as they are until `sent` and the
/// submission of the part that holds the load. An error between its begin and `sent` fails the
/// driver, so no later save misses it.
#[must_use = "the bytes of a load that is never sent are never saved"]
pub struct PendingLoad(SentPart);
impl PendingLoad {
    /// The commands of the load were all sent to `recorder`.
    pub fn sent(self, recorder: &mut DriverRecorder) {
        self.0.publish(recorder);
    }
}

impl GuestImage {
    /// Begins a load of `bytes` of the image's storage. Call it before reading the bytes for
    /// the snapshot of the image's save and before sending the load's commands.
    pub fn begin_load(&self, bytes: Range<u64>, recorder: &DriverRecorder) -> PendingLoad {
        self.begin_loads(smallvec::smallvec![bytes], recorder)
    }
    /// `begin_load` for several ranges, apart and in ascending order.
    pub(super) fn begin_loads(&self, bytes: Spans, recorder: &DriverRecorder) -> PendingLoad {
        PendingLoad(
            self.loads
                .begin(bytes, LoadSource::Storage, recorder.parts()),
        )
    }
    /// Begins a copy of `bytes` from another image of the same storage. Call it before sending
    /// the copy's commands.
    pub(super) fn begin_copy(&self, bytes: Range<u64>, recorder: &DriverRecorder) -> PendingLoad {
        let bytes = smallvec::smallvec![bytes];
        PendingLoad(self.loads.begin(bytes, LoadSource::Image, recorder.parts()))
    }
    /// `begin_load` for the whole storage.
    pub(super) fn begin_whole_load(&self, recorder: &DriverRecorder) -> PendingLoad {
        self.begin_load(0..self.layout.guest_size() as u64, recorder)
    }
    /// Whether the commands that give the image its first texels are still to come.
    pub fn awaits_first_texels(&self) -> bool {
        self.first_load.is_some()
    }
    /// The commands that give the image its first texels, a deferred load or writes of every
    /// texel in its place, were sent to `recorder`.
    pub fn first_texels_sent(&mut self, recorder: &mut DriverRecorder) {
        if let Some(load) = self.first_load.take() {
            load.sent(recorder);
        }
    }
}
