use jinnxd_shader::DiscoveryInput;
use std::{
    collections::{HashMap, HashSet, hash_map::RandomState},
    hash::{BuildHasher, DefaultHasher, Hasher},
    sync::Arc,
};

pub(super) struct Capture<'a> {
    pub header: Option<&'a [u64; jinnxd_shader::GRAPHICS_HEADER_WORDS]>,
    pub discovery: &'a DiscoveryInput,
}
/// Visits the code words at `words` that the capture holds no copy of, read through `query`;
/// false when there is no query or a read fails.
fn query_words<E>(
    query: Option<&dyn jinnxd_shader::StageInputQueries<AccessError = E>>,
    words: std::ops::Range<usize>,
    visit: &mut impl FnMut(u64),
) -> bool {
    if words.is_empty() {
        return true;
    }
    let Some(query) = query else {
        return false;
    };
    for word in words {
        let Ok(value) = query.code_word(word as u64 * 8) else {
            return false;
        };
        visit(value);
    }
    true
}

impl Capture<'_> {
    fn visit_with<E>(
        &self,
        start: usize,
        end: usize,
        query: Option<&dyn jinnxd_shader::StageInputQueries<AccessError = E>>,
        mut visit: impl FnMut(u64),
    ) -> bool {
        let header = self.header.map_or(&[][..], |header| &header[..]);
        for &word in &header[start.min(header.len())..end.min(header.len())] {
            visit(word);
        }
        let start = start.saturating_sub(header.len());
        let end = end.saturating_sub(header.len());
        let mut next = start;
        for (offset, word) in self.discovery.captured_code_words(start, end) {
            if !query_words(query, next..offset, &mut visit) {
                return false;
            }
            visit(word);
            next = offset + 1;
        }
        query_words(query, next..end, &mut visit)
    }
    fn matches_prefix_with<E>(
        &self,
        code: &Code,
        length: usize,
        query: Option<&dyn jinnxd_shader::StageInputQueries<AccessError = E>>,
    ) -> bool {
        let header = self.header.map_or(&[][..], |header| &header[..]);
        let retained_header = code.header.as_ref().map_or(&[][..], |header| &header[..]);
        if header.len() != retained_header.len()
            || header[..length.min(header.len())]
                != retained_header[..length.min(retained_header.len())]
        {
            return false;
        }
        let count = length.saturating_sub(header.len());
        let words = self.discovery.shared_code_words();
        let contiguous = count.min(words.len());
        if code.words[..contiguous] != words[..contiguous] {
            return false;
        }
        if contiguous == count {
            return true;
        }
        let mut sparse = self
            .discovery
            .captured_code_words(contiguous, count)
            .peekable();
        for index in contiguous..count {
            let word = if sparse.peek().is_some_and(|&(offset, _)| offset == index) {
                sparse.next().unwrap().1
            } else if let Some(q) = query
                && let Ok(word) = q.code_word(index as u64 * 8)
            {
                word
            } else {
                return false;
            };
            if word != code.words[index] {
                return false;
            }
        }
        true
    }
    pub fn owned(&self) -> Arc<Code> {
        Arc::new(Code {
            header: self.header.copied(),
            words: self.discovery.shared_code_words().clone(),
        })
    }
}
pub(super) struct Code {
    header: Option<[u64; jinnxd_shader::GRAPHICS_HEADER_WORDS]>,
    words: Arc<[u64]>,
}
impl Code {
    fn len(&self) -> usize {
        self.words.len() + self.header.map_or(0, |_| 10)
    }
    fn word(&self, index: usize) -> u64 {
        if let Some(header) = &self.header {
            if index < 10 {
                return header[index];
            }
            self.words[index - 10]
        } else {
            self.words[index]
        }
    }
    fn prefix_eq(&self, other: &Self, length: usize) -> bool {
        let header = self.header.as_ref().map_or(&[][..], |header| &header[..]);
        let other_header = other.header.as_ref().map_or(&[][..], |header| &header[..]);
        header.len() == other_header.len()
            && header[..length.min(header.len())] == other_header[..length.min(other_header.len())]
            && self.words[..length.saturating_sub(header.len())]
                == other.words[..length.saturating_sub(header.len())]
    }
    fn hash(&self, length: usize, hashes: &RandomState) -> u64 {
        let mut hash = hashes.build_hasher();
        for i in 0..length {
            hash.write_u64(self.word(i));
        }
        hash.finish()
    }
}
struct Entry {
    code: Arc<Code>,
    full: Option<usize>,
    // Only explicit bounded retention needs to replace a partial's owner.
    owners: Option<HashSet<usize>>,
}
struct Partition {
    length: usize,
    full_count: usize,
    buckets: HashMap<u64, Vec<Entry>>,
}
impl Partition {
    fn add(&mut self, code: &Arc<Code>, id: usize, hash: u64, bounded: bool) {
        let full = code.len() == self.length;
        let entries = self.buckets.entry(hash).or_default();
        if let Some(entry) = entries
            .iter_mut()
            .find(|entry| entry.code.prefix_eq(code, self.length))
        {
            if let Some(owners) = &mut entry.owners {
                owners.insert(id);
            }
            if full && entry.full.is_none() {
                entry.full = Some(id);
                self.full_count += 1;
            }
        } else {
            entries.push(Entry {
                code: code.clone(),
                full: full.then_some(id),
                owners: bounded.then(|| HashSet::from([id])),
            });
            self.full_count += usize::from(full);
        }
    }
}
struct RetainedCode {
    code: Arc<Code>,
    references: usize,
}
/// Size partitions contain full code and shared partial prefixes.
/// Probes follow one binary search; equal prefixes share one bucket entry.
#[derive(Default)]
pub(super) struct CodeIndex {
    partitions: Vec<Partition>,
    codes: HashMap<usize, RetainedCode>,
    next_id: usize,
    #[cfg(test)]
    probes: std::cell::Cell<usize>,
    #[cfg(test)]
    hashed_words: std::cell::Cell<usize>,
}
impl CodeIndex {
    pub fn is_empty(&self) -> bool {
        self.codes.is_empty()
    }
    pub fn insert(&mut self, code: Arc<Code>, hashes: &RandomState, bounded: bool) -> usize {
        let length = code.len();
        let index = self
            .partitions
            .partition_point(|partition| partition.length < length);
        if self
            .partitions
            .get(index)
            .is_some_and(|partition| partition.length == length)
        {
            let hash = code.hash(length, hashes);
            if let Some(id) = self.partitions[index]
                .buckets
                .get(&hash)
                .and_then(|entries| {
                    entries
                        .iter()
                        .find(|entry| entry.full.is_some() && entry.code.prefix_eq(&code, length))
                        .and_then(|entry| entry.full)
                })
            {
                self.codes.get_mut(&id).unwrap().references += 1;
                return id;
            }
        } else {
            let mut partition = Partition {
                length,
                full_count: 0,
                buckets: HashMap::new(),
            };
            for (&id, retained) in &self.codes {
                if retained.code.len() > length {
                    partition.add(
                        &retained.code,
                        id,
                        retained.code.hash(length, hashes),
                        bounded,
                    );
                }
            }
            self.partitions.insert(index, partition);
        }
        self.next_id += 1;
        let id = self.next_id;
        let mut hash = hashes.build_hasher();
        let mut consumed = 0;
        for partition in &mut self.partitions[..=index] {
            for i in consumed..partition.length {
                hash.write_u64(code.word(i));
            }
            consumed = partition.length;
            partition.add(&code, id, hash.finish(), bounded);
        }
        self.codes.insert(
            id,
            RetainedCode {
                code,
                references: 1,
            },
        );
        id
    }
    pub(super) fn find_with<E>(
        &self,
        capture: &Capture<'_>,
        hashes: &RandomState,
        query: Option<&dyn jinnxd_shader::StageInputQueries<AccessError = E>>,
    ) -> Option<usize> {
        // A binary search makes at most usize::BITS probes. Keep hash progress
        // on the stack; no candidate or code arrays are allocated on a hit.
        let mut states: [Option<(usize, DefaultHasher)>; usize::BITS as usize] =
            std::array::from_fn(|_| None);
        let mut state_count = 0;
        let (mut left, mut right) = (0, self.partitions.len());
        while left < right {
            #[cfg(test)]
            self.probes.set(self.probes.get() + 1);
            let index = left + (right - left) / 2;
            let partition = &self.partitions[index];
            let previous = states[..state_count]
                .iter()
                .flatten()
                .filter(|(length, _)| *length < partition.length)
                .max_by_key(|(length, _)| *length);
            let (start, mut hash) = previous.map_or_else(
                || (0, hashes.build_hasher()),
                |(length, hash)| (*length, hash.clone()),
            );
            if !capture.visit_with(start, partition.length, query, |word| {
                hash.write_u64(word);
                #[cfg(test)]
                self.hashed_words.set(self.hashed_words.get() + 1);
            }) {
                right = index;
                continue;
            }
            let fingerprint = hash.finish();
            states[state_count] = Some((partition.length, hash));
            state_count += 1;
            let matching = partition.buckets.get(&fingerprint).and_then(|entries| {
                entries
                    .iter()
                    .find(|entry| capture.matches_prefix_with(&entry.code, partition.length, query))
            });
            match matching {
                Some(Entry { full: Some(id), .. }) => return Some(*id),
                Some(_) => left = index + 1,
                None => right = index,
            }
        }
        None
    }
    pub fn remove(&mut self, id: usize, hashes: &RandomState) {
        let retained = self.codes.get_mut(&id).unwrap();
        retained.references -= 1;
        if retained.references != 0 {
            return;
        }
        let code = retained.code.clone();
        let mut hash = hashes.build_hasher();
        let mut consumed = 0;
        for partition in &mut self.partitions {
            if partition.length > code.len() {
                break;
            }
            for i in consumed..partition.length {
                hash.write_u64(code.word(i));
            }
            consumed = partition.length;
            let fingerprint = hash.finish();
            let entries = partition.buckets.get_mut(&fingerprint).unwrap();
            let index = entries
                .iter()
                .position(|entry| entry.code.prefix_eq(&code, partition.length))
                .unwrap();
            let entry = &mut entries[index];
            let owners = entry
                .owners
                .as_mut()
                .expect("only bounded caches evict code");
            owners.remove(&id);
            if entry.full == Some(id) {
                entry.full = None;
                partition.full_count -= 1;
            }
            if let Some(&owner) = owners.iter().next() {
                if Arc::ptr_eq(&entry.code, &code) {
                    entry.code = self.codes[&owner].code.clone();
                }
            } else {
                entries.swap_remove(index);
            }
            if entries.is_empty() {
                partition.buckets.remove(&fingerprint);
            }
        }
        self.partitions
            .retain(|partition| partition.full_count != 0);
        self.codes.remove(&id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jinnxd_shader::{ComputeState, ResourceCapture, StageCapture, TransformFeedback};
    fn code(words: &[u64]) -> Arc<Code> {
        Arc::new(Code {
            header: None,
            words: words.into(),
        })
    }
    fn find(index: &CodeIndex, words: &[u64], hashes: &RandomState) -> Option<usize> {
        let resources = ResourceCapture::capture(
            0,
            false,
            &[None; 18],
            0,
            0,
            &[],
            TransformFeedback::Disabled,
        )
        .unwrap();
        let stage = StageCapture::compute(
            jinnxd_shader::ShaderIsa::Maxwell,
            words,
            &[],
            ComputeState {
                local_size: [1; 3],
                local_memory_bytes: 0,
                shared_memory_bytes: 0,
            },
            resources,
        )
        .unwrap();
        index.find_with::<std::convert::Infallible>(
            &Capture {
                header: None,
                discovery: stage.discovery(),
            },
            hashes,
            None,
        )
    }
    #[test]
    fn code_lengths_use_binary_partitions_and_ignore_suffixes() {
        let hashes = RandomState::new();
        let mut index = CodeIndex::default();
        let mut ids = Vec::new();
        for length in 1..=64 {
            let words = vec![length as u64; length];
            ids.push(index.insert(code(&words), &hashes, false));
        }
        for length in 1..=64 {
            let mut words = vec![length as u64; length];
            words.extend([999; 64]);
            let before = index.probes.get();
            let hashed = index.hashed_words.get();
            assert_eq!(find(&index, &words, &hashes), Some(ids[length - 1]));
            assert!(index.probes.get() - before <= 7);
            assert!(index.hashed_words.get() - hashed <= 128);
        }
        assert_eq!(find(&index, &[999; 128], &hashes), None);
    }
    #[test]
    fn full_prefix_promotes_partial_and_eviction_replaces_owner() {
        let hashes = RandomState::new();
        let mut index = CodeIndex::default();
        let first = code(&[1, 2, 3, 4]);
        let weak = Arc::downgrade(&first);
        let first_id = index.insert(first, &hashes, true);
        let short_id = index.insert(code(&[1, 2]), &hashes, true);
        let second_id = index.insert(code(&[1, 2, 3, 5]), &hashes, true);
        assert_eq!(find(&index, &[1, 2], &hashes), Some(short_id));
        index.remove(first_id, &hashes);
        assert!(
            weak.upgrade().is_none(),
            "partial retained the evicted full owner"
        );
        index.remove(short_id, &hashes);
        assert_eq!(find(&index, &[1, 2, 3, 5, 99], &hashes), Some(second_id));
        assert_eq!(find(&index, &[1, 2, 3, 4], &hashes), None);
        index.remove(second_id, &hashes);
        assert!(index.is_empty());
        assert!(index.partitions.is_empty());
    }
    #[test]
    fn fingerprint_collision_does_not_select_unrelated_code() {
        let hashes = RandomState::new();
        let mut index = CodeIndex::default();
        index.insert(code(&[1, 2]), &hashes, false);
        let partition = &mut index.partitions[0];
        let entries = partition
            .buckets
            .remove(&code(&[1, 2]).hash(2, &hashes))
            .unwrap();
        partition
            .buckets
            .insert(code(&[3, 4]).hash(2, &hashes), entries);
        assert_eq!(find(&index, &[3, 4], &hashes), None);
    }
}
