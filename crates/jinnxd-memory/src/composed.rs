//! Ranges of guest backings laid out back to back in one host address range.

use crate::{FixedMemory, GuestBacking, GuestMemoryError, Protection};
use std::ops::Range;

/// Ranges of guest backings mapped back to back into one reservation, which a device imports as
/// one host pointer. Each view shows its backing's pages, so writes through either address reach
/// the same storage; the views keep their backings' storage mapped until the pages drop.
pub struct ComposedPages(FixedMemory);

// SAFETY: The reservation and its views are complete when `new` returns, and no method changes
// them afterwards; a shared reference exposes only the reservation's address.
unsafe impl Sync for ComposedPages {}

impl ComposedPages {
    /// Maps `ranges`, page-aligned ranges of their backings, back to back from the start of a
    /// new reservation of `size` bytes, which they fill.
    ///
    /// # Errors
    /// When the ranges do not fill `size`, a range is unaligned or outside its backing, or the
    /// host refuses the reservation or a view.
    pub fn new<'a>(
        size: usize,
        ranges: impl IntoIterator<Item = (&'a GuestBacking, Range<u64>)>,
    ) -> Result<Self, GuestMemoryError> {
        let mut memory = FixedMemory::new(size).map_err(GuestMemoryError::Host)?;
        let mut offset: usize = 0;
        for (backing, range) in ranges {
            let end = range
                .end
                .checked_sub(range.start)
                .and_then(|length| usize::try_from(length).ok())
                .and_then(|length| offset.checked_add(length))
                .filter(|&end| end <= size)
                .ok_or(GuestMemoryError::OutOfRange)?;
            let length = end - offset;
            memory
                .map(
                    offset,
                    backing.shared(),
                    range.start as usize,
                    length,
                    Protection::ReadWrite,
                )
                .map_err(GuestMemoryError::Host)?;
            offset = end;
        }
        if offset != size {
            return Err(GuestMemoryError::OutOfRange);
        }
        Ok(Self(memory))
    }

    /// The start of the composed pages.
    pub fn as_ptr(&self) -> *mut u8 {
        self.0.as_ptr()
    }
}

#[cfg(test)]
mod tests {
    use super::ComposedPages;
    use crate::{GuestBacking, PAGE_SIZE};

    #[test]
    fn composed_pages_share_bytes_with_their_backings() {
        let first = GuestBacking::new(4 * PAGE_SIZE as usize).unwrap();
        let second = GuestBacking::new(4 * PAGE_SIZE as usize).unwrap();
        let ranges = [
            (&first, PAGE_SIZE..2 * PAGE_SIZE),
            (&second, 3 * PAGE_SIZE..4 * PAGE_SIZE),
        ];
        let composed = ComposedPages::new(2 * PAGE_SIZE as usize, ranges).unwrap();
        first.write(PAGE_SIZE + 8, &[1, 2, 3, 4]).unwrap();
        let mut read = [0; 4];
        // SAFETY: The composed pages are mapped and no other access runs during the test.
        unsafe {
            std::ptr::copy_nonoverlapping(composed.as_ptr().add(8), read.as_mut_ptr(), 4);
            std::ptr::copy_nonoverlapping(
                [5, 6, 7, 8].as_ptr(),
                composed.as_ptr().add(PAGE_SIZE as usize + 16),
                4,
            );
        }
        assert_eq!(read, [1, 2, 3, 4]);
        second.read(3 * PAGE_SIZE + 16, &mut read).unwrap();
        assert_eq!(read, [5, 6, 7, 8]);
    }
}
