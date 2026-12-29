//! Packed mapping state and managed tracking protection, two bits per page.
use super::Permission;
use crate::{PAGE_BITS, PAGE_MASK, PAGE_SIZE};
use std::{
    ops::Range,
    sync::atomic::{AtomicU64, Ordering},
};

/// Each page owns two bits of the table, from bit `page << PAGE_PAIR_BITS`.
pub(crate) const PAGE_PAIR_BITS: u32 = 1;
/// The pages of one u64 page table entry, as a shift.
pub(crate) const WORD_PAGE_BITS: u32 = u64::BITS.trailing_zeros() - PAGE_PAIR_BITS;
/// The bit of a page's pair that is set while writes to the page are tracked.
pub(crate) const WRITE_TRACKED_BIT: u32 = 1;
// Generated code finds a page's write-tracked bit by shifting the address right so that the
// pair's low bits are address bits, then setting them all: the bit must be the pair's highest.
const _: () = assert!(WRITE_TRACKED_BIT == (1 << PAGE_PAIR_BITS) - 1);
const PAGES_PER_PTE: u64 = 1 << WORD_PAGE_BITS;
const PTE_PAGE_MASK: u64 = PAGES_PER_PTE - 1;
/// First bit of each table entry set.
const BLOCK_MAPPED_MASK: u64 = 0x5555_5555_5555_5555;

/// Both bits of one page entry.
const ENTRY_MASK: u64 = 3;
const MAPPED: u64 = 1;
const WRITE_TRACKED: u64 = 1 << WRITE_TRACKED_BIT;
const READ_WRITE_TRACKED: u64 = 3;
const MAPPED_REPLICATED: u64 = BLOCK_MAPPED_MASK;
const WRITE_TRACKED_REPLICATED: u64 = 0xaaaa_aaaa_aaaa_aaaa;
const READ_WRITE_TRACKED_REPLICATED: u64 = u64::MAX;

/// Outcome of the combined mapping and tracking check of a managed access.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ManagedAccess {
    Untracked,
    Tracked,
    Unmapped,
}

/// Page range of one access, split into its first and last table entries.
struct PageBlockRange {
    start_mask: u64,
    end_mask: u64,
    first: usize,
    last: usize,
}
impl PageBlockRange {
    fn new(page_start: u64, page_end: u64) -> Self {
        Self {
            start_mask: u64::MAX << ((page_start & PTE_PAGE_MASK) << 1),
            // A range ending on a word boundary keeps the whole last word;
            // the wrapping shift by 64 is a shift by 0.
            end_mask: u64::MAX.wrapping_shr(64 - ((page_end & PTE_PAGE_MASK) << 1) as u32),
            first: (page_start >> WORD_PAGE_BITS) as usize,
            last: ((page_end - 1) >> WORD_PAGE_BITS) as usize,
        }
    }

    /// Visits every entry of the range with the mask of its pages in range.
    fn for_each(&self, mut visit: impl FnMut(usize, u64) -> bool) {
        let mut mask = self.start_mask;
        for index in self.first..=self.last {
            if index == self.last {
                mask &= self.end_mask;
            }
            if !visit(index, mask) {
                return;
            }
            mask = u64::MAX;
        }
    }
}

/// Page bitmap of mapped state and tracking protection for managed accesses,
/// which do not use host page protection. Offsets are relative to the owning
/// tracker's base address.
pub(crate) struct ManagedPageFlags {
    page_bitmap: Box<[AtomicU64]>,
}
impl ManagedPageFlags {
    pub(super) fn new(size: u64) -> Self {
        // A power of two of words, so generated code bounds a word index with a mask.
        let words = size
            .div_ceil(PAGE_SIZE)
            .div_ceil(PAGES_PER_PTE)
            .next_power_of_two() as usize;
        // SAFETY: zero is a valid AtomicU64 and the unmapped state of every page.
        let page_bitmap = unsafe { Box::<[AtomicU64]>::new_zeroed_slice(words).assume_init() };
        Self { page_bitmap }
    }

    /// Returns the first page and the page count of a range. The count does
    /// not differentiate between mapped and unmapped pages.
    fn pages(offset: u64, size: u64) -> (u64, u64) {
        let start = offset & !PAGE_MASK;
        let span = (offset - start + size + PAGE_MASK) & !PAGE_MASK;
        (start >> PAGE_BITS, span / PAGE_SIZE)
    }

    fn entry(&self, page: u64) -> (&AtomicU64, u64) {
        (
            &self.page_bitmap[(page >> WORD_PAGE_BITS) as usize],
            (page & PTE_PAGE_MASK) << PAGE_PAIR_BITS,
        )
    }

    /// The address of the table, a bit string with bit
    /// `(page << PAGE_PAIR_BITS) + WRITE_TRACKED_BIT` set while the page is write-tracked.
    pub(crate) fn table(&self) -> usize {
        self.page_bitmap.as_ptr() as usize
    }

    /// The mask that bounds a word index of [`Self::table`].
    pub(crate) fn word_mask(&self) -> u64 {
        self.page_bitmap.len() as u64 - 1
    }

    pub(super) fn is_mapped(&self, offset: u64) -> bool {
        let (word, bit) = self.entry(offset >> PAGE_BITS);
        (word.load(Ordering::Acquire) >> bit) & ENTRY_MASK != 0
    }

    pub(super) fn is_range_mapped(&self, offset: u64, size: u64) -> bool {
        let (page_start, pages) = Self::pages(offset, size);
        match pages {
            0 => return true,
            1 => return self.is_mapped(offset),
            _ => {}
        }
        // A page is mapped when either bit of its entry is set: OR the word
        // with itself shifted down by one and check the first bit of each entry.
        let mut mapped = true;
        PageBlockRange::new(page_start, page_start + pages).for_each(|index, mask| {
            let mask = mask & BLOCK_MAPPED_MASK;
            let pte = self.page_bitmap[index].load(Ordering::Acquire);
            mapped = (pte | (pte >> 1)) & mask == mask;
            mapped
        });
        mapped
    }

    /// Sets the managed tracking protection of the mapped pages in a range.
    /// Protection is inverted on software pages, since the default value is 0.
    pub(super) fn tracking_reprotect(&self, offset: u64, size: u64, protection: Permission) {
        let (page_start, pages) = Self::pages(offset, size);
        match pages {
            0 => return,
            1 => return self.reprotect_page(page_start, protection),
            _ => {}
        }
        let tag = match protection {
            Permission::ReadWrite => MAPPED_REPLICATED,
            Permission::Read => WRITE_TRACKED_REPLICATED,
            Permission::None => READ_WRITE_TRACKED_REPLICATED,
        };
        PageBlockRange::new(page_start, page_start + pages).for_each(|index, mask| {
            // Change the protection of all 2-bit entries that are mapped.
            let _previous =
                self.page_bitmap[index].fetch_update(Ordering::AcqRel, Ordering::Acquire, |pte| {
                    let mut mapped = pte | (pte >> 1);
                    mapped |= (mapped & BLOCK_MAPPED_MASK) << 1;
                    mapped &= mask;
                    Some((pte & !mapped) | (tag & mapped))
                });
            true
        });
    }

    fn reprotect_page(&self, page: u64, protection: Permission) {
        let tag = match protection {
            Permission::ReadWrite => MAPPED,
            Permission::Read => WRITE_TRACKED,
            Permission::None => READ_WRITE_TRACKED,
        };
        let (word, bit) = self.entry(page);
        let tag_mask = ENTRY_MASK << bit;
        // Unmapped entries keep their state; mapping reapplies protection.
        let _previous = word.fetch_update(Ordering::AcqRel, Ordering::Acquire, |pte| {
            (pte & tag_mask != 0).then_some((pte & !tag_mask) | (tag << bit))
        });
    }

    /// Checks that a range is mapped and whether the access must signal
    /// tracking, in one pass. A range pass stops at the first tracked word.
    pub(super) fn signal_memory_tracking(
        &self,
        offset: u64,
        size: u64,
        write: bool,
    ) -> ManagedAccess {
        let (page_start, pages) = Self::pages(offset, size);
        match pages {
            0 => ManagedAccess::Untracked,
            1 => self.signal_page(page_start, write),
            _ => self.signal_range(page_start, page_start + pages, write),
        }
    }

    fn signal_page(&self, page: u64, write: bool) -> ManagedAccess {
        let tag = if write {
            WRITE_TRACKED
        } else {
            READ_WRITE_TRACKED
        };
        let (word, bit) = self.entry(page);
        match (word.load(Ordering::Acquire) >> bit) & ENTRY_MASK {
            0 => ManagedAccess::Unmapped,
            state if state >= tag => ManagedAccess::Tracked,
            _ => ManagedAccess::Untracked,
        }
    }

    fn signal_range(&self, page_start: u64, page_end: u64, write: bool) -> ManagedAccess {
        let mut access = ManagedAccess::Untracked;
        PageBlockRange::new(page_start, page_end).for_each(|index, mask| {
            let pte = self.page_bitmap[index].load(Ordering::Acquire);
            let mapped_mask = mask & BLOCK_MAPPED_MASK;
            if (pte | (pte >> 1)) & mapped_mask != mapped_mask {
                access = ManagedAccess::Unmapped;
                return false;
            }
            let pte = pte & mask;
            // Writes trigger any tracking. Reads trigger only when both bits
            // are set on any page.
            if pte & WRITE_TRACKED_REPLICATED != 0
                && (write || pte & (pte >> 1) & BLOCK_MAPPED_MASK != 0)
            {
                access = ManagedAccess::Tracked;
                return false;
            }
            true
        });
        access
    }

    /// Marks the unmapped pages of a range as mapped. Pages that are already
    /// mapped keep their tracking protection.
    pub(super) fn add_mapping(&self, offset: u64, size: u64) {
        let (page_start, pages) = Self::pages(offset, size);
        if pages == 0 {
            return;
        }
        PageBlockRange::new(page_start, page_start + pages).for_each(|index, mask| {
            let _previous =
                self.page_bitmap[index].fetch_update(Ordering::AcqRel, Ordering::Acquire, |pte| {
                    let mut mapped = pte | (pte >> 1);
                    mapped |= (mapped & BLOCK_MAPPED_MASK) << 1;
                    // Everything outside the range counts as mapped, thus unchanged.
                    mapped |= !mask;
                    Some((pte & mapped) | (BLOCK_MAPPED_MASK & !mapped))
                });
            true
        });
    }

    pub(super) fn remove_mapping(&self, offset: u64, size: u64) {
        let (page_start, pages) = Self::pages(offset, size);
        if pages == 0 {
            return;
        }
        PageBlockRange::new(page_start, page_start + pages).for_each(|index, mask| {
            self.page_bitmap[index].fetch_and(!mask, Ordering::AcqRel);
            true
        });
    }

    /// Visits each maximal run of mapped pages as a byte offset range.
    pub(crate) fn for_each_mapped_run(&self, mut visit: impl FnMut(Range<u64>)) {
        let mut run: Option<Range<u64>> = None;
        let extend = |page: u64, count: u64, run: &mut Option<Range<u64>>| {
            let range = page << PAGE_BITS..(page + count) << PAGE_BITS;
            match run {
                Some(run) => run.end = range.end,
                None => *run = Some(range),
            }
        };
        for (index, word) in self.page_bitmap.iter().enumerate() {
            let pte = word.load(Ordering::Acquire);
            let mapped = (pte | (pte >> 1)) & BLOCK_MAPPED_MASK;
            let first_page = index as u64 * PAGES_PER_PTE;
            if mapped == BLOCK_MAPPED_MASK {
                extend(first_page, PAGES_PER_PTE, &mut run);
                continue;
            }
            if mapped == 0 {
                if let Some(run) = run.take() {
                    visit(run);
                }
                continue;
            }
            for entry in 0..PAGES_PER_PTE {
                if mapped & (1 << (entry << 1)) != 0 {
                    extend(first_page + entry, 1, &mut run);
                } else if let Some(run) = run.take() {
                    visit(run);
                }
            }
        }
        if let Some(run) = run {
            visit(run);
        }
    }
}
