//! Decoded compressed files of open archives, held in memory up to a byte capacity.
use crate::Result;
use std::collections::BTreeMap;

/// An open archive's identity and a file node in it.
pub(super) type Key = (u64, u32);

/// The end of the recency list.
const END: usize = usize::MAX;

/// Evicts the least recently used file first. Entries live in an arena of slots linked by
/// index from newest to oldest, so a hit relinks its slot without allocating.
pub(super) struct MemoryCache {
    capacity: u64,
    used: u64,
    slots: Vec<Slot>,
    free: Vec<usize>,
    index: BTreeMap<Key, usize>,
    newest: usize,
    oldest: usize,
}
struct Slot {
    key: Key,
    bytes: Box<[u8]>,
    newer: usize,
    older: usize,
}
impl MemoryCache {
    pub(super) const fn new(capacity: u64) -> Self {
        Self {
            capacity,
            used: 0,
            slots: Vec::new(),
            free: Vec::new(),
            index: BTreeMap::new(),
            newest: END,
            oldest: END,
        }
    }

    /// Returns the decoded bytes of `key`. On a miss it evicts until `size` more bytes fit,
    /// then stores what `decode` returns; `decode` returns exactly `size` bytes, and `size`
    /// is at most the capacity.
    pub(super) fn get_or_decode(
        &mut self,
        key: Key,
        size: u64,
        decode: impl FnOnce() -> Result<Box<[u8]>>,
    ) -> Result<&[u8]> {
        let slot = match self.index.get(&key) {
            Some(&slot) => {
                self.unlink(slot);
                slot
            }
            None => {
                while self.used + size > self.capacity && self.oldest != END {
                    self.evict(self.oldest);
                }
                let bytes = decode()?;
                self.used += bytes.len() as u64;
                let slot = self.store(key, bytes);
                self.index.insert(key, slot);
                slot
            }
        };
        self.link_newest(slot);
        Ok(&self.slots[slot].bytes)
    }

    /// Drops every file; the recovery after a reader panicked with the cache locked.
    pub(super) fn clear(&mut self) {
        *self = Self::new(self.capacity);
    }

    /// Drops every file of a closed archive.
    pub(super) fn remove_archive(&mut self, archive: u64) {
        while let Some(&slot) = self
            .index
            .range((archive, 0)..=(archive, u32::MAX))
            .next()
            .map(|(_, slot)| slot)
        {
            self.evict(slot);
        }
    }

    fn store(&mut self, key: Key, bytes: Box<[u8]>) -> usize {
        let slot = Slot {
            key,
            bytes,
            newer: END,
            older: END,
        };
        if let Some(index) = self.free.pop() {
            self.slots[index] = slot;
            index
        } else {
            self.slots.push(slot);
            self.slots.len() - 1
        }
    }
    fn evict(&mut self, slot: usize) {
        self.unlink(slot);
        let entry = &mut self.slots[slot];
        self.index.remove(&entry.key);
        self.used -= entry.bytes.len() as u64;
        entry.bytes = Box::default();
        self.free.push(slot);
    }
    fn unlink(&mut self, slot: usize) {
        let Slot { newer, older, .. } = self.slots[slot];
        match newer {
            END => self.newest = older,
            newer => self.slots[newer].older = older,
        }
        match older {
            END => self.oldest = newer,
            older => self.slots[older].newer = newer,
        }
    }
    fn link_newest(&mut self, slot: usize) {
        self.slots[slot].newer = END;
        self.slots[slot].older = self.newest;
        match self.newest {
            END => self.oldest = slot,
            newest => self.slots[newest].newer = slot,
        }
        self.newest = slot;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eviction_keeps_the_recent_within_capacity_and_frees_closed() {
        let mut cache = MemoryCache::new(8);
        let mut decoded = Vec::new();
        let mut read = |cache: &mut MemoryCache, node: u32| {
            cache
                .get_or_decode((0, node), 3, || {
                    decoded.push(node);
                    Ok(vec![node as u8; 3].into_boxed_slice())
                })
                .unwrap()
                .to_vec()
        };
        read(&mut cache, 1);
        read(&mut cache, 2);
        // Reading 1 again makes 2 the least recently used, so 3 evicts 2.
        assert_eq!(read(&mut cache, 1), [1; 3]);
        read(&mut cache, 3);
        assert!(cache.used <= cache.capacity);
        assert_eq!(read(&mut cache, 1), [1; 3]);
        assert_eq!(read(&mut cache, 2), [2; 3]);
        assert_eq!(decoded, [1, 2, 3, 2]);
        assert!(cache.used <= cache.capacity);
        cache
            .get_or_decode((1, 1), 2, || Ok(vec![9; 2].into_boxed_slice()))
            .unwrap();
        // Closing archive 0 frees its files and keeps the other archive's.
        cache.remove_archive(0);
        assert_eq!(cache.used, 2);
        assert_eq!(cache.index.keys().copied().collect::<Vec<_>>(), [(1, 1)]);
    }
}
