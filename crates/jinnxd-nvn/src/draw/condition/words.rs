//! The operand words conditions compared, each with a completion, by 4 KiB page. Condition
//! addresses are multiples of four, and an operand's storage address keeps that alignment:
//! physical spans keep the address, and virtual mappings move whole mapping units. A word belongs
//! to the page of its first byte, so a word can reach into the next page.
use std::ops::Range;

/// The bytes of a page of words.
const PAGE_BYTES: u64 = 4096;
/// Word addresses are multiples of this.
const WORD_ALIGNMENT: u64 = 4;
/// The word addresses of a page.
const SLOTS: usize = (PAGE_BYTES / WORD_ALIGNMENT) as usize;
const SLOTS_PER_MASK: usize = u64::BITS as usize;
/// The shift from a byte address to its 2 MiB superpage, which `superpage_mask` sets a bit for.
const SUPERPAGE_BITS: u32 = 21;
/// The most superpages a write checks against `superpage_mask` before it searches the pages.
const MAX_CHECKED_SUPERPAGES: u64 = 4;

/// The completions of the words, by word address.
pub(super) struct WordCompletions {
    /// The pages that hold words, by page number. Reports and conditions touch about a dozen.
    pages: Vec<WordPage>,
    /// The index in `pages` of the page found last: reports arrive in address order.
    last: usize,
    /// The lowest and highest word address, which a write outside skips.
    lowest: u64,
    highest: u64,
    /// One bit per 2 MiB superpage, modulo 64, set for each superpage that holds a word.
    superpage_mask: u64,
}
struct WordPage {
    number: u64,
    /// The slots that hold a word.
    occupied: [u64; SLOTS / SLOTS_PER_MASK],
    completions: Box<[u64; SLOTS]>,
}
impl Default for WordCompletions {
    fn default() -> Self {
        Self {
            pages: Vec::new(),
            last: 0,
            lowest: u64::MAX,
            highest: 0,
            superpage_mask: 0,
        }
    }
}
impl WordCompletions {
    /// The completion of the word at `address`; a word seen first takes `initial()`.
    pub(super) fn get_or_insert(&mut self, address: u64, initial: impl FnOnce() -> u64) -> u64 {
        debug_assert!(address.is_multiple_of(WORD_ALIGNMENT));
        let number = address / PAGE_BYTES;
        let index = self.page_at_or_after(number);
        if self
            .pages
            .get(index)
            .is_none_or(|page| page.number != number)
        {
            self.insert_page(index, number);
        }
        let page = &mut self.pages[index];
        let slot = slot_of(address % PAGE_BYTES);
        if page.holds(slot) {
            return page.completions[slot];
        }
        let completion = initial();
        page.occupied[slot / SLOTS_PER_MASK] |= 1 << (slot % SLOTS_PER_MASK);
        page.completions[slot] = completion;
        self.lowest = self.lowest.min(address);
        self.highest = self.highest.max(address);
        self.superpage_mask |= superpage_bit(address >> SUPERPAGE_BITS);
        completion
    }
    /// Sets `completion` on every word whose address lies in `addresses`.
    pub(super) fn mark(&mut self, addresses: Range<u64>, completion: u64) {
        if self.superpage_mask == 0
            || addresses.start >= addresses.end
            || addresses.end <= self.lowest
            || self.highest < addresses.start
        {
            return;
        }
        let first_super = addresses.start >> SUPERPAGE_BITS;
        let last_super = (addresses.end - 1) >> SUPERPAGE_BITS;
        if last_super - first_super < MAX_CHECKED_SUPERPAGES {
            let mut mask = superpage_bit(first_super);
            let mut superpage = first_super;
            while superpage < last_super {
                superpage += 1;
                mask |= superpage_bit(superpage);
            }
            if (mask & self.superpage_mask) == 0 {
                return;
            }
        }
        let last_number = (addresses.end - 1) / PAGE_BYTES;
        let mut index = self.page_at_or_after(addresses.start / PAGE_BYTES);
        while let Some(page) = self.pages.get_mut(index)
            && page.number <= last_number
        {
            let base = page.number * PAGE_BYTES;
            let first = slot_of(addresses.start.saturating_sub(base));
            let end = slot_of((addresses.end - base).min(PAGE_BYTES));
            page.mark(first..end, completion);
            index += 1;
        }
    }
    /// The index of the first page numbered `number` or above.
    fn page_at_or_after(&mut self, number: u64) -> usize {
        if self
            .pages
            .get(self.last)
            .is_some_and(|page| page.number == number)
        {
            return self.last;
        }
        let index = self.pages.partition_point(|page| page.number < number);
        self.last = index;
        index
    }
    #[cold]
    fn insert_page(&mut self, index: usize, number: u64) {
        self.pages.insert(
            index,
            WordPage {
                number,
                occupied: [0; SLOTS / SLOTS_PER_MASK],
                completions: Box::new([0; SLOTS]),
            },
        );
    }
}
impl WordPage {
    fn holds(&self, slot: usize) -> bool {
        self.occupied[slot / SLOTS_PER_MASK] & 1 << (slot % SLOTS_PER_MASK) != 0
    }
    /// Sets `completion` on the words in `slots`.
    fn mark(&mut self, slots: Range<usize>, completion: u64) {
        let mut mask_index = slots.start / SLOTS_PER_MASK;
        while mask_index * SLOTS_PER_MASK < slots.end {
            let mask_start = mask_index * SLOTS_PER_MASK;
            let from = slots.start.saturating_sub(mask_start);
            let to = (slots.end - mask_start).min(SLOTS_PER_MASK);
            let mut words = self.occupied[mask_index] & bits(from..to);
            while words != 0 {
                self.completions[mask_start + words.trailing_zeros() as usize] = completion;
                words &= words - 1;
            }
            mask_index += 1;
        }
    }
}
/// The slot of the first word address at or after `offset` into a page.
fn slot_of(offset: u64) -> usize {
    offset.div_ceil(WORD_ALIGNMENT) as usize
}
/// The bit of `superpage_mask` for 2 MiB superpage `superpage`.
#[inline]
fn superpage_bit(superpage: u64) -> u64 {
    const GOLDEN_RATIO_64: u64 = 0x9E37_79B9_7F4A_7C15;
    1u64 << (superpage.wrapping_mul(GOLDEN_RATIO_64) >> 58)
}
/// The bits `range` of a mask, for `range` within `0..=64`.
fn bits(range: Range<usize>) -> u64 {
    let below_end = if range.end == SLOTS_PER_MASK {
        u64::MAX
    } else {
        (1 << range.end) - 1
    };
    below_end & !((1 << range.start) - 1)
}
