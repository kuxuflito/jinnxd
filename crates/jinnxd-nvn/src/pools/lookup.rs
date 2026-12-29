//! The pool that holds an address.
use super::{HostPools, PoolRanges};
use crate::memory::ADDRESS_SPACE_SIZE;
use std::ops::Range;

impl HostPools {
    /// The pool whose storage holds `size` bytes at `address`, among the pools the running
    /// submission saw. The page index names the newest pool over the page. The submission's
    /// ranges answer instead when that pool was initialized after the submission, when the
    /// range runs past that pool's end, or when no pool is over the page: an address in the
    /// virtual window, storage of a pool the GPU does not see, or a page a released pool left.
    #[inline]
    pub(super) fn containing(&self, address: u64, size: u64) -> Option<u32> {
        let end = address.checked_add(size)?;
        if let Some(id) = self.pool_pages.get(address).and_then(|page| page.pool)
            && let Some(pool) = self.pools.get(id as usize).and_then(Option::as_ref)
            && pool.initialized <= self.ranges.initialized
            && end <= pool.storage + pool.size
        {
            return Some(id);
        }
        self.containing_in_ranges(address, end)
    }

    /// The pool of the submission's ranges with the latest start whose storage holds
    /// `address..end`; none for an address above all pool storage, such as a virtual one.
    #[cold]
    fn containing_in_ranges(&self, address: u64, end: u64) -> Option<u32> {
        if address >= ADDRESS_SPACE_SIZE {
            return None;
        }
        let PoolRanges { ranges, reach, .. } = &self.ranges;
        let at = ranges.partition_point(|&(start, ..)| start <= address);
        ranges[..at]
            .iter()
            .zip(&reach[..at])
            .rev()
            .take_while(|&(_, &reach)| end <= reach)
            .find(|&(&(_, bound, _), _)| end <= bound)
            .map(|(&(.., id), _)| id)
    }

    /// A live pool whose storage holds `range`.
    pub(super) fn pool_covering(&self, range: Range<u64>) -> Option<u32> {
        self.live_pools
            .overlapping(range.clone())
            .filter(|pool| pool.start <= range.start && range.end <= pool.end)
            .map(|pool| pool.id)
            .min()
    }
}
