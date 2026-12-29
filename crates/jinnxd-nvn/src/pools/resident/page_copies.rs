//! What a chunk's save keeps of the guest bytes of its pages with an unsaved GPU write: a
//! snapshot, the last bytes guest memory and the chunk had in common, and the bytes a texture's
//! save wrote since, which are newer than the page's unsaved GPU writes.
use jinnxd_gpu::for_each_difference;
use jinnxd_memory::PAGE_SIZE;
use std::ops::Range;

pub(super) const PAGE_BYTES: usize = PAGE_SIZE as usize;

/// At most one `T` for each page of a chunk, in slots kept for reuse.
pub(super) struct PageSlots<T> {
    /// Per page, one plus the index of its slot; zero for none.
    slot_of: Vec<u32>,
    slots: Vec<T>,
    /// The slots, as in `slot_of`, that no page holds.
    free: Vec<u32>,
}

impl<T: Copy> PageSlots<T> {
    pub(super) fn new(pages: usize) -> Self {
        Self {
            slot_of: vec![0; pages],
            slots: Vec::new(),
            free: Vec::new(),
        }
    }

    pub(super) fn holds(&self, page: usize) -> bool {
        self.slot_of[page] != 0
    }

    pub(super) fn get(&self, page: usize) -> Option<&T> {
        let index = self.slot_of[page].checked_sub(1)?;
        Some(&self.slots[index as usize])
    }

    pub(super) fn get_mut(&mut self, page: usize) -> Option<&mut T> {
        let index = self.slot_of[page].checked_sub(1)?;
        Some(&mut self.slots[index as usize])
    }

    /// Gives `page` the value `value` and returns its place.
    pub(super) fn insert(&mut self, page: usize, value: &T) -> &mut T {
        let mut slot = self.slot_of[page];
        if slot == 0 {
            slot = self.free.pop().unwrap_or(0);
        }
        if slot == 0 {
            self.slots.push(*value);
            slot =
                u32::try_from(self.slots.len()).expect("a chunk holds fewer pages than u32::MAX");
        } else {
            self.slots[slot as usize - 1] = *value;
        }
        self.slot_of[page] = slot;
        &mut self.slots[slot as usize - 1]
    }

    pub(super) fn release(&mut self, page: usize) {
        let slot = std::mem::take(&mut self.slot_of[page]);
        if slot != 0 {
            self.free.push(slot);
        }
    }
}

/// Bytes of a page, one bit each.
#[derive(Clone, Copy)]
pub(super) struct ByteMask([u64; PAGE_BYTES / 64]);

impl ByteMask {
    const NONE: Self = Self([0; PAGE_BYTES / 64]);

    fn add(&mut self, bytes: Range<usize>) {
        let mut at = bytes.start;
        while at < bytes.end {
            let bit = at % 64;
            let count = (64 - bit).min(bytes.end - at);
            self.0[at / 64] |= (u64::MAX >> (64 - count)) << bit;
            at += count;
        }
    }

    fn holds(&self, at: usize) -> bool {
        self.0[at / 64] >> (at % 64) & 1 != 0
    }

    fn for_each(&self, mut each: impl FnMut(usize)) {
        for (index, &word) in self.0.iter().enumerate() {
            let mut bits = word;
            while bits != 0 {
                each(index * 64 + bits.trailing_zeros() as usize);
                bits &= bits - 1;
            }
        }
    }
}

/// The snapshots of a chunk's pages and the bytes texture saves wrote into them. Only a page with
/// an unsaved GPU write has either.
pub(super) struct PageCopies {
    snapshots: PageSlots<[u8; PAGE_BYTES]>,
    /// The bytes a texture's save wrote that the chunk may lack. No unsaved GPU write of the page
    /// is newer than one of them.
    texels: PageSlots<ByteMask>,
}

impl PageCopies {
    pub(super) fn new(pages: usize) -> Self {
        Self {
            snapshots: PageSlots::new(pages),
            texels: PageSlots::new(pages),
        }
    }

    pub(super) fn has_snapshot(&self, page: usize) -> bool {
        self.snapshots.holds(page)
    }

    /// Makes `guest`, the bytes guest memory holds, the snapshot of `page`.
    pub(super) fn take_snapshot(&mut self, page: usize, guest: &[u8; PAGE_BYTES]) {
        self.snapshots.insert(page, guest);
    }

    /// The chunk takes every byte of `guest`, the bytes guest memory holds, which become the
    /// snapshot of `page`.
    pub(super) fn upload_whole(&mut self, page: usize, guest: &[u8; PAGE_BYTES]) {
        self.take_snapshot(page, guest);
        self.texels.release(page);
    }

    /// A texture's save writes the bytes `texels` of `page`.
    pub(super) fn add_texels(&mut self, page: usize, texels: Range<usize>) {
        if !self.texels.holds(page) {
            self.texels.insert(page, &ByteMask::NONE);
        }
        let mask = self.texels.get_mut(page).expect("the page has a mask");
        mask.add(texels);
    }

    /// Calls `each` with the runs of bytes of `guest`, the bytes guest memory holds of `page`,
    /// that the chunk lacks: those that differ from the snapshot and the texels. The chunk takes
    /// them, so a snapshot becomes `guest` and the texels end. False when the page has neither,
    /// so nothing tells what the chunk lacks. A page with texels and no snapshot takes the texels
    /// alone: where an address store left the CPU access to the page (a write published once it
    /// retired), CPU bytes beside them are not told apart and the GPU's replace them.
    pub(super) fn take_changes(
        &mut self,
        page: usize,
        guest: &[u8; PAGE_BYTES],
        each: impl FnMut(Range<usize>),
    ) -> bool {
        let texels = self.texels.get(page);
        let snapshot = self.snapshots.get_mut(page);
        if texels.is_none() && snapshot.is_none() {
            return false;
        }
        let mut common = snapshot.as_deref().copied().unwrap_or(*guest);
        if let Some(texels) = texels {
            texels.for_each(|at| common[at] = !guest[at]);
        }
        for_each_difference::<1>(guest, &common, each);
        if let Some(snapshot) = snapshot {
            *snapshot = *guest;
        }
        self.texels.release(page);
        true
    }

    /// Whether a save of `page` has bytes of guest memory to keep.
    pub(super) fn has_copy(&self, page: usize) -> bool {
        self.snapshots.holds(page) || self.texels.holds(page)
    }

    /// Puts into `saved`, the chunk's bytes of `page`, those of `guest`, the bytes guest memory
    /// holds, that are newer: those that differ from the snapshot and the texels. The snapshot
    /// takes the chunk's bytes elsewhere, so it stays common to both while a later GPU write
    /// remains.
    pub(super) fn keep_newer(
        &mut self,
        page: usize,
        guest: &[u8; PAGE_BYTES],
        saved: &mut [u8; PAGE_BYTES],
    ) {
        let mut snapshot = self.snapshots.get_mut(page);
        if let Some(texels) = self.texels.get(page) {
            texels.for_each(|at| {
                saved[at] = guest[at];
                if let Some(snapshot) = &mut snapshot {
                    snapshot[at] = guest[at];
                }
            });
        }
        let Some(snapshot) = snapshot else {
            return;
        };
        for ((saved, common), &guest) in saved.iter_mut().zip(snapshot).zip(guest) {
            if guest == *common {
                *common = *saved;
            } else {
                *saved = guest;
            }
        }
    }

    /// Guest memory takes `word`, the chunk's bytes at `at` of `page`, unless a texture's save
    /// wrote there since. True when it does.
    pub(super) fn save_word(&mut self, page: usize, at: usize, word: &[u8]) -> bool {
        let mut bytes = at..at + word.len();
        if let Some(texels) = self.texels.get(page)
            && bytes.any(|at| texels.holds(at))
        {
            return false;
        }
        if let Some(snapshot) = self.snapshots.get_mut(page) {
            snapshot[at..at + word.len()].copy_from_slice(word);
        }
        true
    }

    /// The page's GPU writes are saved.
    pub(super) fn release(&mut self, page: usize) {
        self.snapshots.release(page);
        self.texels.release(page);
    }
}
