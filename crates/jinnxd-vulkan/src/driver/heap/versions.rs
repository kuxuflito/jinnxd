//! Descriptors a previously bound heap version needs before it can be reused.
use crate::Result;
use std::ops::Range;

/// One bit covers a block of 64 consecutive descriptors. A 131,372-slot heap uses 33 words.
const BLOCK: usize = 64;
const BITS: usize = u64::BITS as usize;

pub(super) struct HeapVersion<T> {
    pub(super) inner: T,
    /// The timeline value of the part that last bound the version, zero before the first.
    pub(super) last_used: u64,
    pub(super) changed_blocks: Box<[u64]>,
}

impl<T> HeapVersion<T> {
    pub(super) fn new(inner: T, count: u32) -> Self {
        Self {
            inner,
            last_used: 0,
            changed_blocks: vec![0; (count as usize).div_ceil(BLOCK * BITS)].into_boxed_slice(),
        }
    }
    pub(super) fn mark(&mut self, range: &Range<usize>) {
        for block in range.start / BLOCK..range.end.div_ceil(BLOCK) {
            self.changed_blocks[block / BITS] |= 1 << (block % BITS);
        }
    }

    /// Writes the changed blocks of the first `len` descriptors with `write`, adjacent ones in
    /// one run, and clears them; stops at the first write that fails.
    pub(super) fn drain_blocks(
        changed_blocks: &mut [u64],
        len: usize,
        mut write: impl FnMut(Range<usize>) -> Result<()>,
    ) -> Result<()> {
        for (word_index, word) in changed_blocks.iter_mut().enumerate() {
            let mut bits = std::mem::take(word);
            while bits != 0 {
                let first = bits.trailing_zeros() as usize;
                let count = (bits >> first).trailing_ones() as usize;
                let start = (word_index * BITS + first) * BLOCK;
                write(start..(start + count * BLOCK).min(len))?;
                bits &= !(u64::MAX >> (BITS - count) << first);
            }
        }
        Ok(())
    }
}
