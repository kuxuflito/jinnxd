//! The recorder's caches scoped to the open part: the values of the descriptor sets it already
//! wrote, found by the set's layout, number and contents, and the hasher of its per-part maps.
use smallvec::SmallVec;
use std::{
    collections::HashMap,
    hash::{BuildHasherDefault, Hasher},
};

/// The odd multiplier of the hasher's multiply-xor steps: 2^64 divided by the golden ratio.
const MULTIPLIER: u64 = 0x9e37_79b9_7f4a_7c15;

/// A multiply-xor hasher for keys of handles, addresses and set contents the recorder itself
/// builds, which no guest chooses to collide.
#[derive(Default)]
pub(super) struct WordHasher(u64);
impl Hasher for WordHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.write_u64(u64::from(byte));
        }
    }
    #[inline]
    fn write_u64(&mut self, word: u64) {
        self.0 = (self.0 ^ word).wrapping_mul(MULTIPLIER);
    }
    #[inline]
    fn write_u32(&mut self, word: u32) {
        self.write_u64(u64::from(word));
    }
    #[inline]
    fn write_i32(&mut self, word: i32) {
        self.write_u32(word as u32);
    }
    #[inline]
    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 32)
    }
}
/// A map hashed with [`WordHasher`].
pub(super) type WordMap<K, V> = HashMap<K, V, BuildHasherDefault<WordHasher>>;

/// One cached set: its layout and number, its contents' words in `PartSetCache::words`, and
/// its value.
struct Entry<V> {
    layout: u64,
    set: u32,
    start: u32,
    len: u32,
    value: V,
}

/// The values of the descriptor sets the open part wrote, by the set's layout, its number and
/// the words of its contents, so a draw whose set matches one reuses it instead of writing it
/// again.
pub(super) struct PartSetCache<V> {
    words: Vec<[u64; 3]>,
    entries: Vec<Entry<V>>,
    buckets: WordMap<u64, SmallVec<[u32; 2]>>,
}
impl<V> Default for PartSetCache<V> {
    fn default() -> Self {
        Self {
            words: Vec::new(),
            entries: Vec::new(),
            buckets: WordMap::default(),
        }
    }
}
impl<V: Copy> PartSetCache<V> {
    pub(super) fn clear(&mut self) {
        self.words.clear();
        self.entries.clear();
        self.buckets.clear();
    }
    /// The hash of set `set` of `layout` with contents `key`, for [`Self::get`] and
    /// [`Self::insert`].
    #[inline]
    pub(super) fn hash(layout: u64, set: u32, key: &[[u64; 3]]) -> u64 {
        let mut hasher = WordHasher::default();
        hasher.write_u64(layout ^ u64::from(set));
        for &[first, second, third] in key {
            hasher.write_u64(first);
            hasher.write_u64(second);
            hasher.write_u64(third);
        }
        hasher.finish()
    }
    /// The value of set `set` of `layout` with contents `key`, whose hash is `hash`.
    #[inline]
    pub(super) fn get(&self, layout: u64, set: u32, key: &[[u64; 3]], hash: u64) -> Option<V> {
        let bucket = self.buckets.get(&hash)?;
        bucket.iter().find_map(|&index| {
            let entry = &self.entries[index as usize];
            let words = &self.words[entry.start as usize..(entry.start + entry.len) as usize];
            (entry.layout == layout && entry.set == set && words == key).then_some(entry.value)
        })
    }
    /// Caches `value` for set `set` of `layout` with contents `key`, whose hash is `hash`.
    pub(super) fn insert(
        &mut self,
        (layout, set): (u64, u32),
        key: &[[u64; 3]],
        hash: u64,
        value: V,
    ) {
        let start = self.words.len() as u32;
        self.words.extend_from_slice(key);
        let index = self.entries.len() as u32;
        self.entries.push(Entry {
            layout,
            set,
            start,
            len: key.len() as u32,
            value,
        });
        self.buckets.entry(hash).or_default().push(index);
    }
}
