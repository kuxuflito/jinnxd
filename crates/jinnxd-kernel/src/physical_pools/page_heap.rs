use super::{PreparationError, SHIFTS};
use std::ops::Range;

// Each summary word covers 64 words below it. A bitmap indexed by usize
// cannot need more layers than the number of six-bit groups in that index.
const MAX_DEPTH: usize = usize::BITS.div_ceil(6) as usize;

#[derive(Default)]
struct Block {
    base: u64,
    depth: usize,
    offsets: [usize; MAX_DEPTH + 1],
}

impl Block {
    fn initialize(
        address: u64,
        end: u64,
        shift: u32,
        align_shift: u32,
        storage_size: &mut usize,
    ) -> Result<Self, PreparationError> {
        let groups = ((end - 1) >> align_shift) - (address >> align_shift) + 1;
        let bits = groups
            .checked_mul(1 << (align_shift - shift))
            .ok_or(PreparationError::SizeOverflow)?;
        let bits = usize::try_from(bits).map_err(|_| PreparationError::SizeOverflow)?;
        let mut block = Self {
            base: address & !((1 << align_shift) - 1),
            ..Self::default()
        };
        let mut count = bits.div_ceil(64);
        loop {
            block.offsets[block.depth] = *storage_size;
            *storage_size = storage_size
                .checked_add(count)
                .ok_or(PreparationError::SizeOverflow)?;
            block.depth += 1;
            if count == 1 {
                break;
            }
            count = count.div_ceil(64);
        }
        block.offsets[block.depth] = *storage_size;
        Ok(block)
    }

    fn find(&self, words: &[u64], from_back: bool) -> Option<usize> {
        let mut offset = 0;
        for depth in (0..self.depth).rev() {
            let word = words[self.offsets[depth] + offset];
            if word == 0 {
                return None;
            }
            let bit = if from_back {
                63 - word.leading_zeros()
            } else {
                word.trailing_zeros()
            };
            offset = offset * 64 + bit as usize;
        }
        Some(offset)
    }

    fn set(&self, words: &mut [u64], mut offset: usize) -> bool {
        for depth in 0..self.depth {
            let index = self.offsets[depth] + offset / 64;
            let mask = 1 << (offset % 64);
            let old = words[index];
            if depth == 0 && old & mask != 0 {
                return false;
            }
            words[index] = old | mask;
            if old != 0 {
                break;
            }
            offset /= 64;
        }
        true
    }

    fn clear_word(&self, words: &mut [u64], index: usize, mask: u64) {
        let mut offset = index;
        let index = self.offsets[0] + index;
        let next = words[index] & !mask;
        words[index] = next;
        if next != 0 {
            return;
        }
        for depth in 1..self.depth {
            let index = self.offsets[depth] + offset / 64;
            let next = words[index] & !(1 << (offset % 64));
            words[index] = next;
            if next != 0 {
                break;
            }
            offset /= 64;
        }
    }

    fn clear(&self, words: &mut [u64], offset: usize) {
        self.clear_word(words, offset / 64, 1 << (offset % 64));
    }

    fn clear_siblings(&self, words: &mut [u64], offset: usize, count: usize) -> bool {
        // The heap's class differences are at most five bits, so an aligned
        // sibling group fits in a single 64-bit word.
        debug_assert!(count <= 32 && offset.is_multiple_of(count));
        let mask = ((1u64 << count) - 1) << (offset % 64);
        if words[self.offsets[0] + offset / 64] & mask != mask {
            return false;
        }
        self.clear_word(words, offset / 64, mask);
        true
    }
}

/// Free physical blocks, with summary bits for nonempty words at each class.
/// All storage is allocated at construction; splitting and retirement only
/// update existing words while the region's mutex is held.
pub(super) struct PageHeap {
    blocks: [Block; SHIFTS.len()],
    words: Vec<u64>,
}

impl PageHeap {
    pub(super) fn new(address: u64, end: u64) -> Result<Self, PreparationError> {
        let mut blocks = std::array::from_fn(|_| Block::default());
        let mut storage_size = 0;
        for (level, block) in blocks.iter_mut().enumerate() {
            let shift = SHIFTS[level];
            let align_shift = SHIFTS.get(level + 1).copied().unwrap_or(shift);
            *block = Block::initialize(address, end, shift, align_shift, &mut storage_size)?;
        }
        let mut words = Vec::new();
        words.try_reserve_exact(storage_size)?;
        words.resize(storage_size, 0);
        Ok(Self { blocks, words })
    }

    pub(super) fn allocate_block(&mut self, level: usize, from_back: bool) -> Option<u64> {
        for (source, &shift) in SHIFTS.iter().enumerate().skip(level) {
            let block = &self.blocks[source];
            if let Some(offset) = block.find(&self.words, from_back) {
                block.clear(&mut self.words, offset);
                let address = block.base + ((offset as u64) << shift);
                if source != level {
                    self.free(address + (1 << SHIFTS[level])..address + (1 << shift));
                }
                return Some(address);
            }
        }
        None
    }

    pub(super) fn free(&mut self, range: Range<u64>) {
        let mut address = range.start;
        while address < range.end {
            let level = SHIFTS
                .iter()
                .rposition(|shift| {
                    let size = 1u64 << shift;
                    address & (size - 1) == 0 && size <= range.end - address
                })
                .expect("page aligned physical range");
            self.free_block(address, level);
            address += 1 << SHIFTS[level];
        }
    }

    fn free_block(&mut self, mut address: u64, mut level: usize) {
        loop {
            let block = &self.blocks[level];
            let offset = ((address - block.base) >> SHIFTS[level]) as usize;
            if !block.set(&mut self.words, offset) || level == SHIFTS.len() - 1 {
                break;
            }
            let siblings = 1usize << (SHIFTS[level + 1] - SHIFTS[level]);
            let first = offset & !(siblings - 1);
            if !block.clear_siblings(&mut self.words, first, siblings) {
                break;
            }
            address = block.base + ((first as u64) << SHIFTS[level]);
            level += 1;
        }
    }
}
