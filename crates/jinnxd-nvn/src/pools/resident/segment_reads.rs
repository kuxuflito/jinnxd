//! The segment units that draws read through address segments in the open epoch.
use super::UNIT_BYTES;
use std::ops::Range;

/// Units the read map holds one bit each for; unit `u` takes bit `u % READ_MAP_UNITS`, so a
/// run of units is a run of bits that wraps at most once. With 64 KiB units the map wraps
/// every 4 GiB of guest addresses, wider than the ranges pools occupy together, so two units
/// share a bit only when their pools lie a multiple of 4 GiB apart. Clearing it touches only
/// the words an epoch set.
const READ_MAP_UNITS: u64 = 1 << 16;
const READ_MAP_WORDS: usize = (READ_MAP_UNITS / u64::BITS as u64) as usize;

pub(super) struct SegmentReads {
    /// The epoch the map describes.
    epoch: u64,
    /// Whether a range of the virtual pools' window was read in `epoch`.
    virtual_window: bool,
    /// One bit per unit, by unit number modulo `READ_MAP_UNITS`.
    words: Box<[u64]>,
    /// The words that may hold set bits.
    touched: Range<usize>,
}

impl SegmentReads {
    pub(super) fn new() -> Self {
        Self {
            epoch: 0,
            virtual_window: false,
            words: vec![0; READ_MAP_WORDS].into_boxed_slice(),
            touched: 0..0,
        }
    }

    /// Marks `(start, size)` as read in `epoch`.
    pub(super) fn record(&mut self, start: u64, size: u64, epoch: u64) {
        if self.epoch != epoch {
            self.epoch = epoch;
            self.virtual_window = false;
            self.words[self.touched.clone()].fill(0);
            self.touched = 0..0;
        }
        if super::super::virtual_pools::WINDOW.contains(&start) {
            self.virtual_window = true;
            return;
        }
        let words = &mut self.words;
        let touched = &mut self.touched;
        let mut mark_word = |word: usize, mask: u64| {
            if words[word] & mask != mask {
                words[word] |= mask;
                *touched = if touched.start == touched.end {
                    word..word + 1
                } else {
                    touched.start.min(word)..touched.end.max(word + 1)
                };
            }
        };
        let last = start.saturating_add(size.max(1)) - 1;
        let first_unit = start / UNIT_BYTES;
        let last_unit = last / UNIT_BYTES;
        if first_unit == last_unit {
            let bit = first_unit % READ_MAP_UNITS;
            let word = (bit / u64::BITS as u64) as usize;
            let mask = 1u64 << (bit % u64::BITS as u64);
            mark_word(word, mask);
            return;
        }
        for_each_word(start, size, |word, mask| {
            mark_word(word, mask);
            false
        });
    }

    /// Whether `(start, size)` may have been read in `epoch`.
    pub(super) fn read_in_epoch(&self, start: u64, size: u64, epoch: u64) -> bool {
        self.epoch == epoch
            && (self.virtual_window
                || for_each_word(start, size, |word, mask| self.words[word] & mask != 0))
    }
}

/// Calls `visit` with each word of the map that `(start, size)` reaches and the mask of its
/// bits there, until `visit` returns true; true when it did. An empty range reaches the unit of
/// `start`.
fn for_each_word(start: u64, size: u64, mut visit: impl FnMut(usize, u64) -> bool) -> bool {
    let end = start.saturating_add(size.max(1));
    let first_unit = start / UNIT_BYTES;
    let units = (end - 1) / UNIT_BYTES - first_unit + 1;
    if units >= READ_MAP_UNITS {
        return (0..READ_MAP_WORDS).any(|word| visit(word, u64::MAX));
    }
    let first_bit = first_unit % READ_MAP_UNITS;
    let end_bit = first_bit + units;
    if end_bit <= READ_MAP_UNITS {
        bit_run_words(first_bit..end_bit, &mut visit)
    } else {
        bit_run_words(first_bit..READ_MAP_UNITS, &mut visit)
            || bit_run_words(0..end_bit - READ_MAP_UNITS, &mut visit)
    }
}

/// Calls `visit` with each word that bits `bits`, a nonempty run inside the map, reach and the
/// mask of the run's bits in it, until `visit` returns true.
fn bit_run_words(bits: Range<u64>, visit: &mut impl FnMut(usize, u64) -> bool) -> bool {
    let first_word = (bits.start / u64::BITS as u64) as usize;
    let last_word = ((bits.end - 1) / u64::BITS as u64) as usize;
    let first_mask = u64::MAX << (bits.start % u64::BITS as u64);
    let last_mask = u64::MAX >> (u64::BITS as u64 - 1 - (bits.end - 1) % u64::BITS as u64);
    if first_word == last_word {
        return visit(first_word, first_mask & last_mask);
    }
    visit(first_word, first_mask)
        || (first_word + 1..last_word).any(|word| visit(word, u64::MAX))
        || visit(last_word, last_mask)
}
