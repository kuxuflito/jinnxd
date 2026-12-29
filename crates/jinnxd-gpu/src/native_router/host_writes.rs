//! The guest memory writes of Host methods that may not have landed yet.
//! The console's Host finishes processing a pushbuffer segment (its own
//! methods executed, engine methods sent) before it fetches a GPFIFO entry
//! with the sync flag, so such a fetch sees these writes: FIFO semaphore
//! writes, and every write before a method that waits until the engine is
//! idle (a wait-for-idle, SET_REF or a semaphore release with its wait for
//! idle enabled), complete in memory. Before a fetch that one of them may
//! reach, the front has the back publish its work with a strict host sync,
//! so that the fetch's tracked read waits for that work on the host GPU and
//! writes back what it wrote. A semaphore write lands when the back applies
//! it; the work before a wait for idle lands only once the back applies a
//! fetch sync after it, since applying the wait publishes nothing. A fetch
//! at the start of a buffer parks its channel until the back has applied
//! that sync, and the front runs other channels meanwhile; a fetch inside a
//! buffer, of words a macro reads, drains the ring.
//!
//! A semaphore write held behind counter reports takes place after the back
//! applied its record, when the reports complete; a fetch in between reads
//! the words as they were.
use crate::GpuAddressSpace;
use std::ops::Range;

/// The bytes a FIFO semaphore operation may write: a four-word structure.
const SEMAPHORE_BYTES: u64 = 16;
/// Semaphore ranges the front keeps before they count as a write anywhere,
/// which bounds the list when no buffer's words are read at run time.
const SEMAPHORE_RANGES: usize = 64;

#[derive(Default)]
pub(super) struct HostWrites {
    /// The ring position after the latest record that may write any guest
    /// memory: a method that waits for idle, or a semaphore whose CPU range
    /// is unknown.
    any: Option<u64>,
    /// The CPU ranges of FIFO semaphore writes, each with the ring position
    /// after its record; the allocation is kept.
    semaphores: Vec<(Range<u64>, u64)>,
    /// The ring position after the first fetch sync the front pushed after
    /// `any`, which publishes its work once the back applies it.
    fetch_sync: Option<u64>,
}

impl HostWrites {
    /// A method that waits until the engine is idle ends before ring
    /// position `position`.
    pub(super) fn wait_for_idle(&mut self, position: u64) {
        self.write_anywhere(position);
    }
    /// A write that may reach any guest memory ends before ring position
    /// `position`; only a fetch sync pushed after it publishes it.
    fn write_anywhere(&mut self, position: u64) {
        self.any = Some(position);
        self.fetch_sync = None;
    }
    /// A fetch sync, which publishes the work of every record before it,
    /// ends before ring position `position`.
    pub(super) fn fetch_sync(&mut self, position: u64) {
        if self.any.is_some() && self.fetch_sync.is_none() {
            self.fetch_sync = Some(position);
        }
    }
    /// A FIFO semaphore operation at GPU address `address` of `space` ends
    /// before ring position `position`; `consumed` is the ring position
    /// before which the back has applied every record.
    #[cold]
    pub(super) fn semaphore(
        &mut self,
        space: &GpuAddressSpace,
        address: u64,
        position: u64,
        consumed: impl FnOnce() -> u64,
    ) {
        if self.semaphores.len() == SEMAPHORE_RANGES {
            self.forget(consumed());
            if self.semaphores.len() == SEMAPHORE_RANGES {
                self.semaphores.clear();
                self.write_anywhere(position);
                return;
            }
        }
        let last = address.saturating_add(SEMAPHORE_BYTES - 1);
        match (space.translate(address), space.translate(last)) {
            (Ok(start), Ok(end)) if end == start + SEMAPHORE_BYTES - 1 => {
                self.semaphores.push((start..end + 1, position));
            }
            // An unmapped address fails the write on the back; a structure
            // across discontiguous pages may write either.
            _ => self.write_anywhere(position),
        }
    }
    /// Whether a write that has not landed may reach the `size` bytes at GPU
    /// address `address` of `space`; `consumed` is the ring position before
    /// which the back has applied every record. Writes that have landed are
    /// forgotten.
    #[inline]
    pub(super) fn may_reach(
        &mut self,
        space: &GpuAddressSpace,
        address: u64,
        size: u64,
        consumed: impl FnOnce() -> u64,
    ) -> bool {
        if self.any.is_none() && self.semaphores.is_empty() {
            return false;
        }
        self.reaches(space, address, size, consumed())
    }
    #[cold]
    #[inline(never)]
    fn reaches(&mut self, space: &GpuAddressSpace, address: u64, size: u64, consumed: u64) -> bool {
        self.forget(consumed);
        self.any.is_some()
            || self
                .semaphores
                .iter()
                .any(|(range, _)| space.maps_into(address, size, range))
    }
    /// Forgets the writes that have landed: the semaphore writes before
    /// ring position `consumed`, which the back has applied, and a write that
    /// may reach any memory before an applied fetch sync.
    fn forget(&mut self, consumed: u64) {
        if self.fetch_sync.is_some_and(|position| position <= consumed) {
            self.any = None;
            self.fetch_sync = None;
        }
        self.semaphores.retain(|&(_, position)| position > consumed);
    }
}
