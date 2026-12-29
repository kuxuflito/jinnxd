//! Guest code tables partitioned by code size. A lookup reads the guest code
//! at a GPU address only as far as the sizes in the table need, and continues
//! one hash from a shorter size to a longer one.
use crate::GpuAddressSpace;
use crate::shader_capture::ProgramLayout;
use jinnxd_kernel::DeviceMemoryView;
use smallvec::SmallVec;
use std::sync::Arc;

/// A prefix hash whose whole-word state can extend to a longer prefix.
#[derive(Clone, Copy)]
struct HashState {
    hash: u64,
    /// The bytes hashed so far: the last length in whole words.
    start: usize,
}
impl HashState {
    const MULTIPLIER: u64 = 0x8803_55f2_1e6d_1965;
    fn new() -> Self {
        Self { hash: 23, start: 0 }
    }
    fn calc(data: &[u8]) -> u32 {
        let mut state = Self::new();
        state.extend(data);
        state.finish(data)
    }
    /// Hashes the whole words of `data` past those already hashed.
    fn extend(&mut self, data: &[u8]) {
        for word in data[self.start..].chunks_exact(8) {
            self.hash ^= mix(u64::from_le_bytes(word.try_into().unwrap()));
            self.hash = self.hash.wrapping_mul(Self::MULTIPLIER);
        }
        self.start = data.len() & !7;
    }
    /// Mixes the trailing bytes of `data` into a copy of the whole-word state.
    fn finish(&self, data: &[u8]) -> u32 {
        let mut hash = self.hash;
        let remainder = data.len() & 7;
        if remainder != 0 {
            let first = data.len() - remainder;
            // Tail shifts use the absolute byte index minus the remainder length;
            // `wrapping_shl` reduces each shift modulo 64.
            let tail = data[first..]
                .iter()
                .zip(first..)
                .fold(0u64, |tail, (&byte, index)| {
                    let shift = (index as i64 - remainder as i64) * 8;
                    tail | u64::from(byte).wrapping_shl(shift as u32)
                });
            hash ^= mix(tail);
            hash = hash.wrapping_mul(Self::MULTIPLIER);
        }
        hash = mix(hash);
        hash.wrapping_sub(hash >> 32) as u32
    }
}
fn mix(mut hash: u64) -> u64 {
    hash ^= hash >> 23;
    hash = hash.wrapping_mul(0x2127_599b_f432_5c37);
    hash ^ (hash >> 47)
}

/// Guest code at a GPU address, read for the longest size probed so far,
/// with the hash state of each probed size.
pub(crate) struct ShaderCodeAccessor<'a> {
    maps: &'a GpuAddressSpace,
    memory: &'a DeviceMemoryView<'a>,
    address: u64,
    /// Where the stored bytes lie in guest memory.
    layout: ProgramLayout,
    /// Guest code is copied: a slice over memory that guest threads write is
    /// a data race in Rust.
    data: Vec<u8>,
    /// Hash states by hashed length, ascending.
    hashes: SmallVec<[(usize, HashState); 8]>,
}
impl<'a> ShaderCodeAccessor<'a> {
    pub(crate) fn new(
        maps: &'a GpuAddressSpace,
        memory: &'a DeviceMemoryView<'a>,
        address: u64,
        layout: ProgramLayout,
    ) -> Self {
        Self {
            maps,
            memory,
            address,
            layout,
            data: Vec::new(),
            hashes: SmallVec::new(),
        }
    }
    /// The first `length` bytes and their hash, or `None` if any byte is unmapped.
    fn span_and_hash(&mut self, length: usize) -> Option<(&[u8], u32)> {
        if self.data.len() < length {
            let read = self.data.len();
            self.data.resize(length, 0);
            let unreadable = self
                .layout
                .guest_ranges(self.address, length)
                .into_iter()
                .any(|(guest, range)| {
                    self.maps
                        .read_untracked(self.memory, guest, &mut self.data[range])
                        .is_err()
                });
            if unreadable {
                self.data.truncate(read);
                return None;
            }
        }
        let data = &self.data[..length];
        let shorter = self.hashes.partition_point(|(hashed, _)| *hashed < length);
        let mut state = shorter
            .checked_sub(1)
            .map_or_else(HashState::new, |index| self.hashes[index].1);
        state.extend(data);
        let hashed = length & !7;
        match self
            .hashes
            .binary_search_by_key(&hashed, |(hashed, _)| *hashed)
        {
            Ok(index) => self.hashes[index].1 = state,
            Err(index) => self.hashes.insert(index, (hashed, state)),
        }
        Some((data, state.finish(data)))
    }
}

/// Stored code with its item, or a prefix of a longer entry's code.
enum EntryItem<T> {
    Full(T),
    Partial(usize),
}
struct Entry<T> {
    hash: u32,
    data: Arc<[u8]>,
    item: EntryItem<T>,
}
impl<T> Entry<T> {
    fn data(&self) -> &[u8] {
        match self.item {
            EntryItem::Full(_) => &self.data,
            EntryItem::Partial(size) => &self.data[..size],
        }
    }
}
enum Search<'a, T> {
    NotFound,
    Partial,
    Full(&'a T),
}
/// Code of one size and prefixes of longer code, in a power-of-two bucket array.
struct PartitionHashTable<T> {
    buckets: Vec<SmallVec<[Entry<T>; 1]>>,
    count: usize,
}
impl<T> Default for PartitionHashTable<T> {
    fn default() -> Self {
        Self {
            buckets: Vec::new(),
            count: 0,
        }
    }
}
impl<T> PartitionHashTable<T> {
    /// A matching partial keeps its kind and returns no item.
    fn get_or_add(
        &mut self,
        data: &Arc<[u8]>,
        hash: u32,
        item: impl FnOnce() -> T,
    ) -> Option<&mut T> {
        let (bucket, index) = match self.position(hash, data) {
            Some(position) => position,
            None => self.add(Entry {
                hash,
                data: data.clone(),
                item: EntryItem::Full(item()),
            }),
        };
        match &mut self.buckets[bucket][index].item {
            EntryItem::Full(item) => Some(item),
            EntryItem::Partial(_) => None,
        }
    }
    /// Adds the first `size` bytes of `owner`, unless an entry holds them.
    fn add_partial(&mut self, owner: &Arc<[u8]>, hash: u32, size: usize) {
        if self.position(hash, &owner[..size]).is_none() {
            self.add(Entry {
                hash,
                data: owner.clone(),
                item: EntryItem::Partial(size),
            });
        }
    }
    /// Adds the prefix of each full entry to a smaller-size table.
    fn fill_partials(&self, partition: &mut Self, size: usize) {
        for entry in self.buckets.iter().flatten() {
            if let EntryItem::Full(_) = entry.item {
                partition.add_partial(&entry.data, HashState::calc(&entry.data[..size]), size);
            }
        }
    }
    fn search(&self, accessor: &mut ShaderCodeAccessor, size: usize) -> Search<'_, T> {
        if self.count == 0 {
            return Search::NotFound;
        }
        let Some((data, hash)) = accessor.span_and_hash(size) else {
            return Search::NotFound;
        };
        match self.position(hash, data) {
            None => Search::NotFound,
            Some((bucket, index)) => match &self.buckets[bucket][index].item {
                EntryItem::Full(item) => Search::Full(item),
                EntryItem::Partial(_) => Search::Partial,
            },
        }
    }
    fn position(&self, hash: u32, data: &[u8]) -> Option<(usize, usize)> {
        if self.count == 0 {
            return None;
        }
        let bucket = self.bucket(hash);
        self.buckets[bucket]
            .iter()
            .position(|entry| entry.hash == hash && entry.data() == data)
            .map(|index| (bucket, index))
    }
    /// The bucket count is the largest power of two not above the entry count.
    fn add(&mut self, entry: Entry<T>) -> (usize, usize) {
        self.count += 1;
        let buckets = 1 << self.count.ilog2();
        if buckets != self.buckets.len() {
            self.rebuild(buckets);
        }
        let bucket = self.bucket(entry.hash);
        self.buckets[bucket].push(entry);
        (bucket, self.buckets[bucket].len() - 1)
    }
    fn rebuild(&mut self, count: usize) {
        let mut buckets: Vec<SmallVec<[Entry<T>; 1]>> =
            (0..count).map(|_| SmallVec::new()).collect();
        for entry in self.buckets.drain(..).flatten() {
            buckets[entry.hash as usize & (count - 1)].push(entry);
        }
        self.buckets = buckets;
    }
    fn bucket(&self, hash: u32) -> usize {
        hash as usize & (self.buckets.len() - 1)
    }
}

struct Partition<T> {
    size: usize,
    table: PartitionHashTable<T>,
}
/// One table per stored code size, ascending. Each table also holds prefixes
/// of longer code, so lookup binary-searches the sizes against guest code of
/// unknown length.
pub(crate) struct PartitionedHashTable<T> {
    partitions: Vec<Partition<T>>,
}
impl<T> Default for PartitionedHashTable<T> {
    fn default() -> Self {
        Self {
            partitions: Vec::new(),
        }
    }
}
impl<T> PartitionedHashTable<T> {
    /// Returns the item stored for `data`, or adds the result of `item()`.
    pub(crate) fn get_or_add(
        &mut self,
        data: &Arc<[u8]>,
        item: impl FnOnce() -> T,
    ) -> Option<&mut T> {
        let index = self
            .partitions
            .partition_point(|partition| partition.size < data.len());
        if self
            .partitions
            .get(index)
            .is_none_or(|partition| partition.size != data.len())
        {
            let mut partition = Partition {
                size: data.len(),
                table: PartitionHashTable::default(),
            };
            for longer in &self.partitions[index..] {
                longer
                    .table
                    .fill_partials(&mut partition.table, partition.size);
            }
            self.partitions.insert(index, partition);
        }
        let mut hash = HashState::new();
        for shorter in &mut self.partitions[..index] {
            let prefix = &data[..shorter.size];
            hash.extend(prefix);
            shorter
                .table
                .add_partial(data, hash.finish(prefix), shorter.size);
        }
        hash.extend(data);
        let hash = hash.finish(data);
        self.partitions[index].table.get_or_add(data, hash, item)
    }
    /// The item whose stored code matches the prefix at the accessor's address.
    pub(crate) fn try_find(&self, accessor: &mut ShaderCodeAccessor) -> Option<&T> {
        let (mut left, mut right) = (0, self.partitions.len());
        while left != right {
            let index = left + (right - left) / 2;
            let partition = &self.partitions[index];
            match partition.table.search(accessor, partition.size) {
                Search::Full(item) => return Some(item),
                Search::NotFound => right = index,
                Search::Partial => left = index + 1,
            }
        }
        None
    }
}

/// Programs translated from the same guest code, each with its own
/// specialization state.
pub(crate) struct ShaderSpecializationList<P>(Vec<Arc<P>>);
impl<P> Default for ShaderSpecializationList<P> {
    fn default() -> Self {
        Self(Vec::new())
    }
}
impl<P> ShaderSpecializationList<P> {
    pub(crate) fn add(&mut self, program: Arc<P>) {
        self.0.push(program);
    }
    /// The first program whose specialization state matches.
    pub(crate) fn find<E>(
        &self,
        mut matches: impl FnMut(&P) -> Result<bool, E>,
    ) -> Result<Option<Arc<P>>, E> {
        for program in &self.0 {
            if matches(program)? {
                return Ok(Some(program.clone()));
            }
        }
        Ok(None)
    }
}

#[cfg(test)]
#[path = "../tests/unit/shader_hash_table.rs"]
mod tests;
