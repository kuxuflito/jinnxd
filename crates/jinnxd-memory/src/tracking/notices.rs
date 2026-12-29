//! Write notices: pages whose CPU writes are reported by setting a bit instead of by a fault.
//!
//! A notice page stays write-protected in the guest view and write-tracked in the page flags,
//! so a writer that does not know of notices takes the tracking event as for any tracked page.
//! A writer that does performs the noticed store:
//!
//! 1. it checks that every page of its range is a notice page, and otherwise takes the event;
//! 2. it announces the store on each page, then checks again;
//! 3. it stores through the always-writable mirror;
//! 4. it marks each page written, then marks the page's group when the group is unmarked;
//!    a store that marks a group marks the group's summary bit when it is unmarked, and one
//!    that marks a summary bit marks the summary's top bit when it is unmarked;
//! 5. it checks the notice bits again, and when a notice ended it takes the tracking event for
//!    its range, whose bytes are in memory.
//!
//! An owner takes the written marks of its pages and then reads the pages: a store that lands
//! after the read marks its page after the take, so the owner's next take finds it.
//!
//! Notices end when a region's protection changes, for any owner: the notice bit is cleared
//! after the protection call and before the owner reads the page. A store whose check saw the
//! bit set and whose bytes land after that read makes its second check after the landing, its
//! locked marks ordering the two, so it finds the bit clear and takes the event, which reaches
//! every owner on the page as a fault would. A page whose notice was set again in between is a
//! notice page of owners that take written marks, and the store's mark, set after its bytes
//! landed, is found by their next take. An owner that ends notices to keep the GPU's write of
//! a page, the resident arm, also takes the page's announcements after clearing the bit: a
//! writer whose check saw the bit announced before the check, so the arm finds every store
//! that can still land, and keeps its bytes by a snapshot.
//!
//! The summary and top levels let an owner find every marked group of the space in time
//! proportional to the marked groups: a group mark implies its summary and top marks, except
//! while [`WriteNotices::marked_groups`] clears and restores them.
//!
//! The tables are bit strings indexed by page of the tracker's space, shared by the tracker,
//! guest threads and generated code, which addresses them through `NativeMemoryView`.
use super::page_flags::PAGE_PAIR_BITS;
use crate::{PAGE_BITS, PAGE_SIZE};
use std::{
    ops::Range,
    sync::atomic::{AtomicU64, Ordering},
};

/// The bit of a page's pair in the notice table that is set while the page is a notice page.
pub(crate) const NOTICE_BIT: u32 = 0;
/// The bit of a page's pair in the notice table that a noticed store sets to announce itself.
pub(crate) const ANNOUNCED_BIT: u32 = 1;
/// The marks of the level below that one mark of a level covers, as a shift.
pub(crate) const LEVEL_BITS: u32 = 6;
/// The levels above the written marks: groups, group summary, summary top.
pub(crate) const LEVELS: usize = 3;
/// The pages of one written-table word, which one group bit covers.
const GROUP_PAGES: u64 = 1 << LEVEL_BITS;
/// The bytes of guest memory one group bit covers.
pub(super) const WRITTEN_GROUP_BYTES: u64 = GROUP_PAGES * PAGE_SIZE;
/// Bit 0 of every page's pair in a word.
const PAIR_LOW_BITS: u64 = u64::MAX / 3;
/// The notice bit of every page's pair in a notice-table word.
const NOTICE_BITS: u64 = PAIR_LOW_BITS << NOTICE_BIT;
/// The announcement bit of every page's pair in a notice-table word.
const ANNOUNCED_BITS: u64 = PAIR_LOW_BITS << ANNOUNCED_BIT;
/// The pages of one notice-table word.
const NOTICE_WORD_PAGES: u64 = 64 >> PAGE_PAIR_BITS;

pub(crate) struct WriteNotices {
    /// Two bits a page, from bit `page << PAGE_PAIR_BITS`: `NOTICE_BIT` is set while the page
    /// is a notice page, `ANNOUNCED_BIT` while a noticed store announced a write the owner has
    /// not taken.
    notices: Box<[AtomicU64]>,
    /// One bit a page, set by a noticed store once its bytes are in memory.
    written: Box<[AtomicU64]>,
    /// One bit a word of `written`, set while the word may hold a set bit.
    groups: Box<[AtomicU64]>,
    /// One bit a word of `groups`, set while the word may hold a set bit.
    summary: Box<[AtomicU64]>,
    /// One bit a word of `summary`, set while the word may hold a set bit.
    top: Box<[AtomicU64]>,
}

/// Zeroed atomic words, enough for `bits` bits.
fn zeroed(bits: u64) -> Box<[AtomicU64]> {
    let words = bits.div_ceil(64) as usize;
    // SAFETY: zero is a valid AtomicU64 and the empty state of every bit.
    unsafe { Box::<[AtomicU64]>::new_zeroed_slice(words).assume_init() }
}

/// The words of a bit string covering bits `bits`, each with the mask of its bits in range.
fn words(bits: Range<u64>) -> impl Iterator<Item = (usize, u64)> {
    let mut cursor = bits.start;
    std::iter::from_fn(move || {
        if cursor >= bits.end {
            return None;
        }
        let word = cursor / 64;
        let end = bits.end.min((word + 1) * 64);
        let mask = (u64::MAX << (cursor % 64)) & (u64::MAX >> (64 - (end - word * 64)));
        cursor = end;
        Some((word as usize, mask))
    })
}

/// Sets bit `bit` of `level` when it is clear; true when this call set it.
fn mark_unmarked(level: &[AtomicU64], bit: u64) -> bool {
    let (word, mask) = ((bit / 64) as usize, 1u64 << (bit % 64));
    level[word].load(Ordering::SeqCst) & mask == 0
        && level[word].fetch_or(mask, Ordering::SeqCst) & mask == 0
}

/// Calls `visit` with the bit index of every set bit of `bits`, the bits of word `word`.
fn each_bit(word: usize, mut bits: u64, mut visit: impl FnMut(u64)) {
    while bits != 0 {
        visit(word as u64 * 64 + u64::from(bits.trailing_zeros()));
        bits &= bits - 1;
    }
}

impl WriteNotices {
    pub(super) fn new(size: u64) -> Self {
        let pages = size.div_ceil(PAGE_SIZE);
        let groups = pages.div_ceil(GROUP_PAGES);
        let group_words = groups.div_ceil(64);
        Self {
            notices: zeroed(pages << PAGE_PAIR_BITS),
            written: zeroed(pages),
            groups: zeroed(groups),
            summary: zeroed(group_words),
            top: zeroed(group_words.div_ceil(64)),
        }
    }

    /// The pages of `size` bytes at `offset`.
    pub(super) fn pages(offset: u64, size: u64) -> Range<u64> {
        offset >> PAGE_BITS..(offset + size).div_ceil(PAGE_SIZE)
    }

    /// Makes `pages` notice pages, or ends their notices.
    pub(super) fn set(&self, pages: Range<u64>, notice: bool) {
        for (word, mask) in words(pages.start << PAGE_PAIR_BITS..pages.end << PAGE_PAIR_BITS) {
            let mask = mask & NOTICE_BITS;
            if notice {
                self.notices[word].fetch_or(mask, Ordering::SeqCst);
            } else {
                self.notices[word].fetch_and(!mask, Ordering::SeqCst);
            }
        }
    }

    /// Whether every page of `pages`, a range inside the space, is a notice page.
    pub(super) fn all_notice(&self, pages: Range<u64>) -> bool {
        words(pages.start << PAGE_PAIR_BITS..pages.end << PAGE_PAIR_BITS).all(|(word, mask)| {
            let mask = mask & NOTICE_BITS;
            self.notices[word].load(Ordering::SeqCst) & mask == mask
        })
    }

    /// Whether `page` is a notice page; false for a page outside the space.
    pub(crate) fn is_notice(&self, page: u64) -> bool {
        self.notices
            .get((page / NOTICE_WORD_PAGES) as usize)
            .is_some_and(|word| {
                word.load(Ordering::SeqCst)
                    >> (((page % NOTICE_WORD_PAGES) << PAGE_PAIR_BITS) + u64::from(NOTICE_BIT))
                    & 1
                    != 0
            })
    }

    /// Steps 1 and 2 of a noticed store of `pages`: true when the writer may store through the
    /// mirror and must then call [`Self::stored`]; false when it takes the tracking event.
    pub(super) fn begin_store(&self, pages: Range<u64>) -> bool {
        if !self.all_notice(pages.clone()) {
            return false;
        }
        for (word, mask) in words(pages.start << PAGE_PAIR_BITS..pages.end << PAGE_PAIR_BITS) {
            self.notices[word].fetch_or(mask & ANNOUNCED_BITS, Ordering::SeqCst);
        }
        self.all_notice(pages)
    }

    /// Steps 4 and 5 of a noticed store: marks `pages`, whose bytes are in memory, written,
    /// then checks that they are still notice pages. False when a notice ended: the writer
    /// takes the tracking event for its bytes, which are in memory.
    pub(super) fn stored(&self, pages: Range<u64>) -> bool {
        for (word, mask) in words(pages.clone()) {
            self.written[word].fetch_or(mask, Ordering::SeqCst);
            // Each level's bit is marked by the store that marked the level below it.
            let mut bit = word as u64;
            for level in self.levels() {
                if !mark_unmarked(level, bit) {
                    break;
                }
                bit >>= LEVEL_BITS;
            }
        }
        self.all_notice(pages)
    }

    /// Clears the written marks of `pages` and calls `visit` with each page that had one. The
    /// owner reads a visited page after this returns.
    pub(super) fn take_written(&self, pages: Range<u64>, mut visit: impl FnMut(u64)) {
        let groups = pages.start / GROUP_PAGES..pages.end.div_ceil(GROUP_PAGES);
        for (group_word, group_mask) in words(groups) {
            let marked = self.groups[group_word].load(Ordering::SeqCst) & group_mask;
            each_bit(group_word, marked, |group| {
                let word = group as usize;
                let group_bit = 1u64 << (group % 64);
                self.groups[group_word].fetch_and(!group_bit, Ordering::SeqCst);
                let first = (group * GROUP_PAGES).max(pages.start);
                let last = ((group + 1) * GROUP_PAGES).min(pages.end);
                let mask = words(first..last).next().map_or(0, |(_, mask)| mask);
                let previous = self.written[word].fetch_and(!mask, Ordering::SeqCst);
                // Marks outside the range stay, and so does their group mark.
                if previous & !mask != 0 {
                    self.groups[group_word].fetch_or(group_bit, Ordering::SeqCst);
                }
                each_bit(word, previous & mask, &mut visit);
            });
        }
    }

    /// Clears the announcements of `pages` and calls `visit` with each page that had one.
    pub(super) fn take_announced(&self, pages: Range<u64>, mut visit: impl FnMut(u64)) {
        for (word, mask) in words(pages.start << PAGE_PAIR_BITS..pages.end << PAGE_PAIR_BITS) {
            let mask = mask & ANNOUNCED_BITS;
            let previous = self.notices[word].fetch_and(!mask, Ordering::SeqCst) & mask;
            each_bit(word, previous, |bit| visit(bit >> PAGE_PAIR_BITS));
        }
    }

    /// Calls `visit` with the first page of each group of the space that may hold written
    /// marks, in time proportional to the marked groups. It clears the summary and top marks
    /// it finds and restores those whose words still hold marks, so one owner scans at a time
    /// and runs no [`Self::take_written`] during the scan.
    pub(super) fn marked_groups(&self, mut visit: impl FnMut(u64)) {
        for (top_word, top) in self.top.iter().enumerate() {
            if top.load(Ordering::SeqCst) == 0 {
                continue;
            }
            let marked_summaries = top.swap(0, Ordering::SeqCst);
            each_bit(top_word, marked_summaries, |summary_word| {
                let summary = &self.summary[summary_word as usize];
                let marked_group_words = summary.swap(0, Ordering::SeqCst);
                each_bit(summary_word as usize, marked_group_words, |group_word| {
                    let groups = self.groups[group_word as usize].load(Ordering::SeqCst);
                    if groups != 0 {
                        summary.fetch_or(1 << (group_word % 64), Ordering::SeqCst);
                        each_bit(group_word as usize, groups, |group| {
                            visit(group * GROUP_PAGES)
                        });
                    }
                });
                if summary.load(Ordering::SeqCst) != 0 {
                    top.fetch_or(1 << (summary_word % 64), Ordering::SeqCst);
                }
            });
        }
    }

    /// Calls `visit` with the first page of each group of `pages` that may hold written marks.
    pub(super) fn written_groups(&self, pages: Range<u64>, mut visit: impl FnMut(u64)) {
        let groups = pages.start / GROUP_PAGES..pages.end.div_ceil(GROUP_PAGES);
        for (group_word, group_mask) in words(groups) {
            let marked = self.groups[group_word].load(Ordering::SeqCst) & group_mask;
            each_bit(group_word, marked, |group| visit(group * GROUP_PAGES));
        }
    }

    /// The levels above the written marks, lowest first.
    fn levels(&self) -> [&[AtomicU64]; LEVELS] {
        [&self.groups, &self.summary, &self.top]
    }

    /// The addresses of the tables for generated code: notices, written pages, and the levels
    /// above them, lowest first.
    pub(crate) fn tables(&self) -> (usize, usize, [usize; LEVELS]) {
        (
            self.notices.as_ptr() as usize,
            self.written.as_ptr() as usize,
            self.levels().map(|level| level.as_ptr() as usize),
        )
    }
}
