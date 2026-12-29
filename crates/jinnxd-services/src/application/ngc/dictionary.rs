//! Compile patterns and decode SDK tries into native transition and failure arrays.
//! Serialized rank/select accelerators are consumed; their queries use Rust slices.
use super::NgcError;
use std::collections::{BTreeMap, BTreeSet};
const DATA_ACCESS: NgcError = NgcError::Result(146 | (102 << 9));
#[derive(Clone, Debug)]
pub(super) struct Dictionary {
    transitions: Vec<u64>,
    stride: u32,
    words: Sparse,
    lengths: Vec<i32>,
    suffixes: Sparse,
    suffix_ids: Vec<i32>,
    parents: Vec<usize>,
}
impl Dictionary {
    pub(super) fn from_patterns(patterns: BTreeSet<Vec<u8>>) -> Self {
        let mut prefixes = BTreeSet::new();
        prefixes.insert(Vec::new());
        for pattern in &patterns {
            for length in 1..=pattern.len() {
                prefixes.insert(pattern[..length].to_vec());
            }
        }
        let mut prefixes: Vec<_> = prefixes.into_iter().collect();
        // Node IDs follow incoming transition order: byte, then prefix-parent ID.
        prefixes.sort_unstable_by(|left, right| left.iter().rev().cmp(right.iter().rev()));
        let indices: BTreeMap<_, _> = prefixes
            .iter()
            .enumerate()
            .map(|(index, prefix)| (prefix.as_slice(), index))
            .collect();
        let stride = u32::try_from(prefixes.len()).expect("bundled dictionary fits in u32");
        let mut transitions = Vec::with_capacity(prefixes.len() - 1);
        let mut parents = vec![0; prefixes.len()];
        let mut words = Vec::new();
        let mut lengths = Vec::new();
        let mut suffixes = Vec::new();
        let mut suffix_ids = Vec::new();
        for (index, prefix) in prefixes.iter().enumerate().skip(1) {
            let (&byte, parent) = prefix.split_last().unwrap();
            transitions.push(u64::from(stride) * u64::from(byte) + indices[parent] as u64);
            if patterns.contains(prefix) {
                words.push(index as u64);
                lengths.push(i32::try_from(prefix.len()).expect("bundled pattern fits in i32"));
            }
            // Fallback parents are proper suffix states, not prefix parents.
            for start in 1..prefix.len() {
                if let Some(&suffix) = indices.get(&prefix[start..]) {
                    parents[index] = suffix;
                    break;
                }
            }
            for start in 1..prefix.len() {
                if patterns.contains(&prefix[start..]) {
                    suffixes.push(index as u64);
                    suffix_ids.push(indices[&prefix[start..]] as i32);
                    break;
                }
            }
        }
        Self {
            transitions,
            stride,
            words: Sparse { keys: words },
            lengths,
            suffixes: Sparse { keys: suffixes },
            suffix_ids,
            parents,
        }
    }
    pub(super) fn import(bytes: &[u8]) -> Result<Self, NgcError> {
        let mut r = Reader { bytes, position: 0 };
        let lengths = r.compressed()?;
        let words = r.sparse()?;
        let suffix_ids = r.compressed()?;
        let suffixes = r.sparse()?;
        let stride = r.u32()?;
        let transitions = r.sparse()?.keys;
        let topology = r.parentheses(0)?;
        r.select()?;
        let mut stack = Vec::new();
        let mut parents = Vec::new();
        for open in topology {
            if open {
                let id = parents.len();
                parents.push(stack.last().copied().unwrap_or(0));
                stack.push(id);
            } else if stack.pop().is_none() {
                return Err(DATA_ACCESS);
            }
        }
        if !stack.is_empty() || parents.len() != transitions.len() + 1 || stride == 0 {
            return Err(DATA_ACCESS);
        }
        if words.keys.len() > lengths.len() || suffixes.keys.len() > suffix_ids.len() {
            return Err(DATA_ACCESS);
        }
        Ok(Self {
            transitions,
            stride,
            words,
            lengths,
            suffixes,
            suffix_ids,
            parents,
        })
    }
    pub(super) fn matches(&self, text: &[u8]) -> Vec<(usize, usize)> {
        let mut matches = Vec::new();
        self.scan(text, |start, end| {
            matches.push((start, end));
            true
        });
        matches
    }
    fn advance(&self, mut node: usize, byte: u8) -> Option<usize> {
        loop {
            let key = u64::from(self.stride) * u64::from(byte) + node as u64;
            let rank = Sparse::rank(&self.transitions, key);
            if rank != 0 && self.transitions.get(rank - 1) == Some(&key) && key != 0 {
                return Some(rank);
            }
            if node == 0 {
                return Some(0);
            }
            let parent = self.parents[node];
            if parent == node {
                return None;
            }
            node = parent;
        }
    }
    fn report(
        &self,
        node: usize,
        end: usize,
        callback: &mut impl FnMut(usize, usize) -> bool,
    ) -> bool {
        let mut current = node;
        if let Some(word) = self.words.index(current as u64)
            && let Some(&length) = self.lengths.get(word)
            && length >= 0
            && length as usize <= end
            && !callback(end - length as usize, end)
        {
            return false;
        }
        for _ in 0..self.suffix_ids.len() {
            let Some(suffix) = self.suffixes.index(current as u64) else {
                break;
            };
            let Some(&id) = self.suffix_ids.get(suffix) else {
                return false;
            };
            let Ok(id) = usize::try_from(id) else {
                return false;
            };
            current = id;
            let length = self
                .words
                .index(id as u64)
                .and_then(|i| self.lengths.get(i))
                .copied()
                .unwrap_or(0);
            if length >= 0 && length as usize <= end && !callback(end - length as usize, end) {
                return false;
            }
        }
        true
    }
    pub(super) fn scan(&self, text: &[u8], mut callback: impl FnMut(usize, usize) -> bool) {
        let mut node = 0;
        for (index, &byte) in text.iter().enumerate() {
            let Some(next) = self.advance(node, byte) else {
                return;
            };
            node = next;
            if node != 0 && !self.report(node, index + 1, &mut callback) {
                return;
            }
        }
    }
    pub(super) fn scan_mut(
        &self,
        text: &mut [u8],
        mut callback: impl FnMut(&mut [u8], usize, usize) -> bool,
    ) {
        let mut node = 0;
        for index in 0..text.len() {
            let Some(next) = self.advance(node, text[index]) else {
                return;
            };
            node = next;
            if node != 0
                && !self.report(node, index + 1, &mut |start, end| {
                    callback(text, start, end)
                })
            {
                return;
            }
        }
    }
    pub(super) fn contains(&self, text: &[u8]) -> bool {
        let mut found = false;
        self.scan(text, |_, _| {
            found = true;
            false
        });
        found
    }
}
#[derive(Clone, Debug)]
struct Sparse {
    keys: Vec<u64>,
}
impl Sparse {
    fn rank(keys: &[u64], key: u64) -> usize {
        keys.partition_point(|&entry| entry <= key)
    }
    fn index(&self, key: u64) -> Option<usize> {
        let rank = Self::rank(&self.keys, key);
        (rank != 0 && self.keys.get(rank - 1) == Some(&key)).then_some(rank.wrapping_sub(1))
    }
}
pub(super) struct Reader<'a> {
    pub(super) bytes: &'a [u8],
    pub(super) position: usize,
}
impl<'a> Reader<'a> {
    pub(super) fn take(&mut self, count: usize) -> Result<&'a [u8], NgcError> {
        let end = self.position.checked_add(count).ok_or(DATA_ACCESS)?;
        let bytes = self.bytes.get(self.position..end).ok_or(DATA_ACCESS)?;
        self.position = end;
        Ok(bytes)
    }
    fn byte(&mut self) -> Result<u8, NgcError> {
        Ok(self.take(1)?[0])
    }
    pub(super) fn u32(&mut self) -> Result<u32, NgcError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, NgcError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn signed_length(&mut self) -> Result<usize, NgcError> {
        usize::try_from(self.u32()? as i32)
            .map_err(|_| NgcError::native("negative SDK allocation length"))
    }
    fn array(&mut self) -> Result<Vec<u32>, NgcError> {
        let n = self.signed_length()?;
        self.words(n)
    }
    fn words(&mut self, n: usize) -> Result<Vec<u32>, NgcError> {
        Ok(self
            .take(n.checked_mul(4).ok_or(DATA_ACCESS)?)?
            .chunks_exact(4)
            .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
            .collect())
    }
    fn bits(&mut self) -> Result<Vec<bool>, NgcError> {
        let length = self.u32()? as usize;
        let words = self.words(length.div_ceil(32))?;
        Ok((0..length)
            .map(|i| words[i / 32] & (1 << (i % 32)) != 0)
            .collect())
    }
    fn rank(&mut self, length: usize) -> Result<(), NgcError> {
        if length != 0 {
            self.take((length / 256 + 1) * 4 + length / 32 + 1)?;
        }
        Ok(())
    }
    fn set(&mut self) -> Result<Vec<bool>, NgcError> {
        let bits = self.bits()?;
        self.rank(bits.len())?;
        Ok(bits)
    }
    fn select(&mut self) -> Result<(), NgcError> {
        self.array()?;
        let a = self.bits()?;
        let b = self.bits()?;
        self.rank(a.len())?;
        self.rank(b.len())?;
        Ok(())
    }
    fn sparse(&mut self) -> Result<Sparse, NgcError> {
        let _range_count = self.u64()?;
        let _start = self.u64()?;
        let _end = self.u64()?;
        let count = self.u32()? as usize;
        let width = self.u32()?;
        if width > 32 {
            return Err(DATA_ACCESS);
        }
        let low = self.array()?;
        let high = self.set()?;
        self.select()?;
        let positions: Vec<_> = high
            .iter()
            .enumerate()
            .filter_map(|(i, &bit)| bit.then_some(i))
            .collect();
        if count > positions.len() {
            return Err(DATA_ACCESS);
        }
        let mut keys = Vec::with_capacity(count);
        for (i, &position) in positions.iter().take(count).enumerate() {
            let bit = i.checked_mul(width as usize).ok_or(DATA_ACCESS)?;
            let value = if width == 0 {
                0
            } else {
                let mut value = u64::from(*low.get(bit / 32).ok_or(DATA_ACCESS)?);
                if bit % 32 + width as usize > 32 {
                    value |= u64::from(*low.get(bit / 32 + 1).ok_or(DATA_ACCESS)?) << 32;
                }
                (value >> (bit % 32)) & (u64::from(u32::MAX) >> (32 - width))
            };
            let upper = position.checked_sub(i).ok_or(DATA_ACCESS)? as u64;
            keys.push((upper << width) + value);
        }
        if keys.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(DATA_ACCESS);
        }
        Ok(Sparse { keys })
    }
    fn compressed(&mut self) -> Result<Vec<i32>, NgcError> {
        let ranges = self.array()?;
        let fields = self.array()?;
        let tail = self.byte()? as usize;
        if ranges.len() % 2 != 0 || tail > 64 {
            return Err(DATA_ACCESS);
        }
        let mut values = Vec::new();
        for pair in ranges.chunks_exact(2) {
            let base = pair[1] as i32;
            let start = (pair[0] & 0x7ffffff) as usize;
            let width = (pair[0] >> 27) + 1;
            for i in 0..64 {
                let offset = i * width as usize;
                let index = start + offset / 32;
                let mut bits = u64::from(*fields.get(index).ok_or(DATA_ACCESS)?);
                if offset % 32 + width as usize > 32 {
                    bits |= u64::from(*fields.get(index + 1).ok_or(DATA_ACCESS)?) << 32;
                }
                // A width-32 field contributes only its base; encoded bits are ignored.
                let raw = if width == 32 {
                    0
                } else {
                    ((bits >> (offset % 32)) as u32) & ((1u32 << width) - 1)
                };
                let signed = ((raw << (32 - width)) as i32) >> (32 - width);
                values.push(base.wrapping_add(signed));
            }
        }
        values.extend(self.words(tail)?.into_iter().map(|n| n as i32));
        Ok(values)
    }
    fn parentheses(&mut self, depth: usize) -> Result<Vec<bool>, NgcError> {
        if depth > 64 {
            return Err(DATA_ACCESS);
        }
        let bits = self.set()?;
        if self.byte()? != 0 {
            self.sparse()?;
            self.parentheses(depth + 1)?;
        }
        Ok(bits)
    }
}
pub(super) fn similar_table(bytes: &[u8]) -> Result<BTreeMap<Vec<u8>, Vec<u8>>, NgcError> {
    let mut r = Reader { bytes, position: 0 };
    let similar = r.u32()? as i32;
    let canonical = r.u32()? as i32;
    let count = r.signed_length()?;
    let lengths = || -> Result<(usize, usize), NgcError> {
        Ok((
            usize::try_from(similar)
                .map_err(|_| NgcError::native("negative similar string length"))?,
            usize::try_from(canonical)
                .map_err(|_| NgcError::native("negative canonical string length"))?,
        ))
    };
    let mut table = BTreeMap::new();
    for _ in 0..count {
        let (similar, canonical) = lengths()?;
        let key = r.take(similar)?.to_vec();
        let value = r.take(canonical)?.to_vec();
        table.insert(key, value);
    }
    Ok(table)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn imported_trie_matches_known_word_at_nonzero_offset() {
        let trie = Dictionary::import(&crate::application::ngc::fixture::bad()).unwrap();
        assert_eq!(trie.matches(b"not bad here"), vec![(4, 7)]);
    }
    #[test]
    fn truncated_dictionary_is_rejected_before_matching() {
        assert_eq!(
            Dictionary::import(&[0, 0, 0]).unwrap_err(),
            NgcError::Result(146 | (102 << 9))
        );
    }
}
#[cfg(test)]
mod packed_tests {
    use super::*;
    #[test]
    fn packed_signed_values_cross_words_and_keep_uncompressed_tail() {
        let mut bytes = Vec::new();
        for value in [2u32, 4 << 27, 40, 10] {
            bytes.extend(value.to_le_bytes());
        }
        let mut fields = [0u32; 10];
        for index in 0..64 {
            let raw = (((index % 5) as i32) - 2) as u32 & 31;
            let bit = index * 5;
            fields[bit / 32] |= raw << (bit % 32);
            if bit % 32 > 27 {
                fields[bit / 32 + 1] |= raw >> (32 - bit % 32);
            }
        }
        for value in fields {
            bytes.extend(value.to_le_bytes());
        }
        bytes.push(1);
        bytes.extend(333i32.to_le_bytes());
        let decoded = Reader {
            bytes: &bytes,
            position: 0,
        }
        .compressed()
        .unwrap();
        assert_eq!(decoded.len(), 65);
        assert_eq!(decoded[0], 38);
        assert_eq!(decoded[6], 39);
        assert_eq!(decoded[63], 41);
        assert_eq!(decoded[64], 333);
    }
}
