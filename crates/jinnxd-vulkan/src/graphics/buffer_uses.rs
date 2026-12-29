//! Buffer use tracking: for each command buffer slot, one bit per page
//! used and one per page written, set and tested a word at a time.
use crate::{
    GpuQueue, Result,
    resources::{CommandBufferUse, SlotUses},
};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicPtr, AtomicU64, Ordering},
};

/// Bytes represented by each bitmap bit.
const GRANULARITY: u64 = 4096;

/// Whether a command buffer reads or writes a bound buffer range.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Access {
    Read,
    Write,
}

/// The bitmaps of one command pool's slots. Render, presentation and
/// background queues have separate pools, so a buffer keeps one node per
/// pool that used it, linked without a lock.
struct PoolBits {
    uses: Arc<SlotUses>,
    /// The lease generation each slot's bits belong to; bits of a released
    /// lease are stale and cleared when the slot records again.
    generations: Box<[AtomicU64]>,
    /// Per slot, the used words followed by the written words.
    bits: Box<[AtomicU64]>,
    next: AtomicPtr<PoolBits>,
}

/// Command buffers record uses from the render and background threads,
/// so bitmap words are atomic.
pub(super) struct BufferUses {
    /// Bitmap words per slot and kind (used or written).
    words: usize,
    pools: AtomicPtr<PoolBits>,
    /// Nodes of dropped pools, unlinked when another pool first uses the
    /// buffer. A walk may still be on them, so they are freed with the
    /// buffer; the lock orders the unlinking threads.
    unlinked: Mutex<Vec<*mut PoolBits>>,
}
// SAFETY: `PoolBits` nodes are immutable after publication apart from their
// atomics, and are freed only by `Drop`, which has exclusive access.
unsafe impl Send for BufferUses {}
// SAFETY: as for `Send`.
unsafe impl Sync for BufferUses {}

impl BufferUses {
    /// Tracking for a buffer of `size` bytes.
    pub(super) fn new(size: u64) -> Self {
        Self {
            words: size.div_ceil(GRANULARITY).div_ceil(64).max(1) as usize,
            pools: AtomicPtr::new(std::ptr::null_mut()),
            unlinked: Mutex::new(Vec::new()),
        }
    }
    /// Records a read use of the range by `command`.
    pub(super) fn record(&self, command: &CommandBufferUse, offset: u64, size: u64) -> Result<()> {
        self.add(command, offset, size, false)
    }
    /// Records a write use of the range by `command`.
    pub(super) fn record_write(
        &self,
        command: &CommandBufferUse,
        offset: u64,
        size: u64,
    ) -> Result<()> {
        self.add(command, offset, size, true)
    }
    /// Whether any unreleased command buffer has an overlapping write.
    pub(super) fn write_in_use(&self, offset: u64, size: u64) -> bool {
        self.any_live(offset, size, true)
    }
    /// Whether any unreleased command buffer has an overlapping use,
    /// including an open recording.
    pub(super) fn in_use(&self, offset: u64, size: u64) -> bool {
        self.any_live(offset, size, false)
    }
    /// Whether `command` has an overlapping use in its current slot lease.
    pub(super) fn rented(&self, command: &CommandBufferUse, offset: u64, size: u64) -> bool {
        let Some(pages) = self.pages(offset, size) else {
            return false;
        };
        self.nodes()
            .find(|node| node.uses.id() == command.slot_uses().id())
            .is_some_and(|node| {
                node.generations[command.slot()].load(Ordering::Acquire) == command.generation()
                    && self.overlaps(node, command.slot(), false, pages)
            })
    }
    /// Waits for submitted command buffers using pages of the range. A use
    /// without a fence is recording or has been released since its liveness
    /// was read; neither is waited for.
    pub(super) fn wait(&self, offset: u64, size: u64) -> Result<()> {
        self.wait_live(offset, size, false)
    }
    /// Waits for submitted command buffers writing pages of the range, as
    /// `wait` does for every use.
    pub(super) fn wait_writes(&self, offset: u64, size: u64) -> Result<()> {
        self.wait_live(offset, size, true)
    }
    fn wait_live(&self, offset: u64, size: u64, write: bool) -> Result<()> {
        let Some(pages) = self.pages(offset, size) else {
            return Ok(());
        };
        for node in self.nodes() {
            for slot in 0..node.uses.len() {
                let generation = node.generations[slot].load(Ordering::Acquire);
                if node.uses.live(slot, generation)
                    && self.overlaps(node, slot, write, pages.clone())
                    && let Some(fence) = node.uses.fence(slot, generation)
                {
                    fence.wait()?;
                }
            }
        }
        Ok(())
    }

    fn add(&self, command: &CommandBufferUse, offset: u64, size: u64, write: bool) -> Result<()> {
        let Some(pages) = self.pages(offset, size) else {
            return Ok(());
        };
        let node = self.node(command.slot_uses());
        let slot = command.slot();
        let base = slot * 2 * self.words;
        // A slot records for one lease at a time; its first use of the lease
        // clears bits left by a released lease.
        if node.generations[slot].load(Ordering::Acquire) != command.generation() {
            for word in &node.bits[base..base + 2 * self.words] {
                word.store(0, Ordering::Relaxed);
            }
            node.generations[slot].store(command.generation(), Ordering::Release);
        }
        for (index, mask) in masks(pages.clone()) {
            node.bits[base + index].fetch_or(mask, Ordering::Relaxed);
            if write {
                node.bits[base + self.words + index].fetch_or(mask, Ordering::Relaxed);
            }
        }
        self.follow_other_queue(command, pages, write)
    }
    /// Orders `command` after the unfinished uses of the pages by command
    /// buffers of the other queue: a read after their writes, a write after
    /// any use. A recording of either queue waits for the other queue's
    /// timeline value on the GPU; a recording without a queue timeline, or a
    /// use without one, waits on the CPU. Without a compute queue every pool
    /// submits to the graphics queue, in its order, and nothing is walked.
    fn follow_other_queue(
        &self,
        command: &CommandBufferUse,
        pages: std::ops::Range<u64>,
        write: bool,
    ) -> Result<()> {
        if !command.slot_uses().two_queues() {
            return Ok(());
        }
        let queue = command.slot_uses().queue();
        let compute = |queue: Option<GpuQueue>| queue == Some(GpuQueue::Compute);
        for node in self.nodes() {
            if compute(node.uses.queue()) == compute(queue) {
                continue;
            }
            for slot in 0..node.uses.len() {
                let generation = node.generations[slot].load(Ordering::Acquire);
                if !node.uses.live(slot, generation)
                    || !self.overlaps(node, slot, !write, pages.clone())
                {
                    continue;
                }
                // A use without a fence was released since its liveness was
                // read, or belongs to another thread's open recording, which
                // nothing orders against this one on the CPU. The render
                // thread records both queues and submits one queue's open
                // recording, fence included, before the other queue records
                // (`Renderer::enter_queue`). A background thread, whose pools
                // follow the compute queue's uses, submits its recording
                // before it returns, and reaches the render thread's work
                // only through a sync wait, after which that work is
                // finished. A use the guest ordered before this one
                // therefore has its fence or is no longer live.
                let Some(fence) = node.uses.fence(slot, generation) else {
                    continue;
                };
                if fence.ready()? {
                    continue;
                }
                match (queue, fence.timeline()) {
                    (Some(queue), Some((other, value))) if other != queue => {
                        command.follow_other_queue(value)
                    }
                    _ => fence.wait()?,
                }
            }
        }
        Ok(())
    }
    fn any_live(&self, offset: u64, size: u64, write: bool) -> bool {
        let Some(pages) = self.pages(offset, size) else {
            return false;
        };
        self.nodes().any(|node| {
            (0..node.uses.len()).any(|slot| {
                node.uses
                    .live(slot, node.generations[slot].load(Ordering::Acquire))
                    && self.overlaps(node, slot, write, pages.clone())
            })
        })
    }
    fn overlaps(
        &self,
        node: &PoolBits,
        slot: usize,
        write: bool,
        pages: std::ops::Range<u64>,
    ) -> bool {
        let base = slot * 2 * self.words + if write { self.words } else { 0 };
        masks(pages)
            .any(|(index, mask)| node.bits[base + index].load(Ordering::Relaxed) & mask != 0)
    }
    /// The pages `offset..offset + size` covers, clamped to the bitmap's
    /// capacity; `None` for an empty range.
    fn pages(&self, offset: u64, size: u64) -> Option<std::ops::Range<u64>> {
        let limit = self.words as u64 * 64;
        let start = offset / GRANULARITY;
        let end = (offset.saturating_add(size).saturating_sub(1) / GRANULARITY + 1).min(limit);
        (size != 0 && start < end).then_some(start..end)
    }
    fn nodes(&self) -> impl Iterator<Item = &PoolBits> {
        let mut next = self.pools.load(Ordering::Acquire);
        std::iter::from_fn(move || {
            // SAFETY: published nodes stay valid until `Drop`.
            let node = unsafe { next.as_ref()? };
            next = node.next.load(Ordering::Acquire);
            Some(node)
        })
    }
    /// The bitmaps of `uses`' pool, added on its first use of this buffer.
    fn node(&self, uses: &Arc<SlotUses>) -> &PoolBits {
        if let Some(node) = self.nodes().find(|node| node.uses.id() == uses.id()) {
            return node;
        }
        self.unlink_dropped_pools();
        let slots = uses.len();
        let node = Box::into_raw(Box::new(PoolBits {
            uses: uses.clone(),
            generations: (0..slots).map(|_| AtomicU64::new(0)).collect(),
            bits: (0..slots * 2 * self.words)
                .map(|_| AtomicU64::new(0))
                .collect(),
            next: AtomicPtr::new(std::ptr::null_mut()),
        }));
        let mut head = self.pools.load(Ordering::Acquire);
        loop {
            // SAFETY: `node` is unpublished and owned here.
            unsafe { (*node).next.store(head, Ordering::Relaxed) };
            match self
                .pools
                .compare_exchange(head, node, Ordering::AcqRel, Ordering::Acquire)
            {
                // SAFETY: published nodes stay valid until `Drop`.
                Ok(_) => return unsafe { &*node },
                Err(current) => {
                    head = current;
                    // Another thread may have added the same pool meanwhile.
                    let mut scan = head;
                    // SAFETY: published nodes stay valid until `Drop`.
                    while let Some(existing) = unsafe { scan.as_ref() } {
                        if existing.uses.id() == uses.id() {
                            // SAFETY: `node` was never published.
                            drop(unsafe { Box::from_raw(node) });
                            return existing;
                        }
                        scan = existing.next.load(Ordering::Acquire);
                    }
                }
            }
        }
    }
    /// Takes the nodes of pools that are dropped and have no unreleased use
    /// out of the list. Nodes are added only at the head, so a node's
    /// predecessor stays its predecessor while the lock is held.
    fn unlink_dropped_pools(&self) {
        let mut unlinked = self.unlinked.lock().unwrap();
        let mut previous: Option<&PoolBits> = None;
        let mut next = self.pools.load(Ordering::Acquire);
        // SAFETY: published nodes stay valid until `Drop`.
        while let Some(node) = unsafe { next.as_ref() } {
            let after = node.next.load(Ordering::Acquire);
            // A node that stays: one in use, one without room in the list
            // of unlinked nodes, or the head when a node was added before
            // it meanwhile.
            let removed = node.uses.dropped()
                && unlinked.try_reserve(1).is_ok()
                && match previous {
                    Some(previous) => {
                        previous.next.store(after, Ordering::Release);
                        true
                    }
                    None => self
                        .pools
                        .compare_exchange(next, after, Ordering::AcqRel, Ordering::Acquire)
                        .is_ok(),
                };
            if removed {
                unlinked.push(next);
            } else {
                previous = Some(node);
            }
            next = after;
        }
    }
}
impl Drop for BufferUses {
    fn drop(&mut self) {
        let mut next = *self.pools.get_mut();
        while !next.is_null() {
            // SAFETY: `Drop` has exclusive access; each node was leaked from
            // a `Box` once and is either linked or unlinked.
            let node = unsafe { Box::from_raw(next) };
            next = node.next.load(Ordering::Relaxed);
        }
        for node in self.unlinked.get_mut().unwrap().drain(..) {
            // SAFETY: as above.
            drop(unsafe { Box::from_raw(node) });
        }
    }
}

/// The words of `pages` with the mask of their pages in each.
fn masks(pages: std::ops::Range<u64>) -> impl Iterator<Item = (usize, u64)> {
    let first = pages.start / 64;
    let last = (pages.end - 1) / 64;
    (first..=last).map(move |word| {
        let low = if word == first { pages.start % 64 } else { 0 };
        let high = if word == last {
            (pages.end - 1) % 64
        } else {
            63
        };
        let mask = (u64::MAX >> (63 - high)) & (u64::MAX << low);
        (word as usize, mask)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn buffer_uses_require_overlapping_pages_and_same_command() {
        let uses = BufferUses::new(1 << 20);
        let command = CommandBufferUse::default();
        let other = CommandBufferUse::default();
        uses.record(&command, GRANULARITY, GRANULARITY).unwrap();
        uses.record(&command, 3 * GRANULARITY, 16).unwrap();
        uses.record_write(&command, 70 * GRANULARITY, 64 * GRANULARITY)
            .unwrap();
        assert!(uses.rented(&command, GRANULARITY, 1));
        assert!(uses.rented(&command, 4 * GRANULARITY - 1, 1));
        assert!(!uses.rented(&command, 2 * GRANULARITY, GRANULARITY));
        assert!(!uses.rented(&command, 0, GRANULARITY));
        assert!(!uses.rented(&other, GRANULARITY, 1));
        // A write across a word boundary sets both words and no others.
        assert!(uses.write_in_use(133 * GRANULARITY, 1));
        assert!(!uses.write_in_use(134 * GRANULARITY, 1));
        assert!(!uses.write_in_use(69 * GRANULARITY, GRANULARITY));
        assert!(!uses.write_in_use(GRANULARITY, 1));
    }
    #[test]
    fn released_command_buffers_do_not_block_later_cpu_access() {
        let uses = BufferUses::new(1 << 20);
        let command = CommandBufferUse::default();
        uses.record(&command, 0, 32).unwrap();
        assert!(uses.in_use(16, 32));
        assert!(!uses.in_use(GRANULARITY, 16));
        drop(command);
        assert!(!uses.in_use(0, 32));
        uses.wait(0, 32).unwrap();
    }
    #[test]
    #[ignore = "requires Vulkan"]
    fn a_dropped_pool_leaves_the_buffer_once_another_pool_uses_it() {
        let instance = crate::Instance::new(&[], false).unwrap();
        let (device, _queue) = crate::Device::headless(&instance).unwrap();
        let uses = BufferUses::new(1 << 20);
        let first = crate::resources::Commands::light(&device).unwrap();
        let kept = crate::resources::Commands::light(&device).unwrap();
        uses.record(first.command_use(), 0, 16).unwrap();
        uses.record(kept.command_use(), 0, 16).unwrap();
        drop(first);
        let second = crate::resources::Commands::light(&device).unwrap();
        uses.record(second.command_use(), GRANULARITY, 16).unwrap();
        assert_eq!(uses.nodes().count(), 2);
        assert!(uses.rented(kept.command_use(), 0, 1));
        assert!(uses.rented(second.command_use(), GRANULARITY, 1));
    }
}
