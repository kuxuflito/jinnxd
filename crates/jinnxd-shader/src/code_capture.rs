use crate::Stage;
use std::collections::BTreeMap;

/// Decoder inputs captured by the GPU state owner. This is only discovery
/// state; resource and host specialization captures are required for lowering.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq, Eq, Hash)]
pub struct DiscoveryInput {
    words: std::sync::Arc<[u64]>,
    /// The compiler constant bank, [`crate::COMPILER_CONSTANT_BANK`].
    cb1: std::sync::Arc<[u8]>,
    stage: Stage,
    recoverable_reads: bool,
    vertex_a: bool,
    extra_cb1: BTreeMap<u32, u32>,
    extra_code: BTreeMap<u64, u64>,
}
impl DiscoveryInput {
    pub(super) fn stage(&self) -> Stage {
        self.stage
    }

    pub(super) fn recorded(&self, words: std::sync::Arc<[u64]>, cb1: &BTreeMap<u32, u32>) -> Self {
        Self {
            words,
            cb1: [].into(),
            stage: self.stage,
            recoverable_reads: self.recoverable_reads,
            vertex_a: self.vertex_a,
            extra_cb1: cb1.clone(),
            extra_code: BTreeMap::new(),
        }
    }
    pub(super) fn recorded_failure(
        &self,
        complete: Option<std::sync::Arc<[u64]>>,
        code: &BTreeMap<u64, u64>,
        cb1: &BTreeMap<u32, u32>,
    ) -> Self {
        let mut value = self.clone();
        if let Some(words) = complete {
            value.words = words;
            value.extra_code.clear();
        }
        value.extra_code.extend(code);
        value.extra_cb1.extend(cb1);
        value
    }
    /// Captured contiguous code, before any sparse discovery extensions.
    pub fn code_words(&self) -> &[u64] {
        &self.words
    }
    /// Captured contiguous constant-buffer bytes used by discovery.
    pub fn constant_buffer_bytes(&self) -> &[u8] {
        &self.cb1
    }
    pub fn extra_code_words(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.extra_code
            .iter()
            .map(|(&offset, &word)| (offset, word))
    }

    /// Cache comparisons prefer the contiguous capture, then sparse extensions.
    pub fn captured_code_word(&self, offset: u64) -> Option<u64> {
        if !offset.is_multiple_of(8) {
            return None;
        }
        self.words
            .get(usize::try_from(offset / 8).ok()?)
            .copied()
            .or_else(|| self.extra_code.get(&offset).copied())
    }
    /// Captured words in address order, with the contiguous capture taking precedence.
    pub fn captured_code_words(
        &self,
        start: usize,
        end: usize,
    ) -> impl Iterator<Item = (usize, u64)> + '_ {
        let split = self.words.len();
        let first = start.min(split);
        let last = end.min(split);
        self.words[first..last]
            .iter()
            .copied()
            .enumerate()
            .map(move |(i, word)| (first + i, word))
            .chain(
                self.extra_code
                    .range((start.max(split) as u64 * 8)..(end.max(split) as u64 * 8))
                    .map(|(&offset, &word)| ((offset / 8) as usize, word)),
            )
    }
    pub fn shared_code_words(&self) -> &std::sync::Arc<[u64]> {
        &self.words
    }
    pub(super) fn require_code_range(
        &self,
        bytes: u64,
    ) -> Result<Option<CodeRange>, DiscoveryError> {
        let end = usize::try_from(bytes / 8).map_err(|_| DiscoveryError::MissingCode(bytes))?;
        let mut next = self.words.len().min(end);
        for (offset, _) in self.captured_code_words(next, end) {
            if offset != next {
                break;
            }
            next += 1;
        }
        if next == end {
            return Ok(None);
        }
        if !self.recoverable_reads {
            return Err(DiscoveryError::MissingCode(next as u64 * 8));
        }
        Ok(Some(CodeRange {
            stage: self.stage,
            vertex_a: self.vertex_a,
            size: bytes,
        }))
    }
    pub(super) fn with_complete_code(mut self, words: std::sync::Arc<[u64]>) -> Self {
        self.words = words;
        self.extra_code.clear();
        self
    }
    pub(super) fn dense_specialization_only(self, code_bytes: u64, cb1_offsets: &[u32]) -> Self {
        let mut result = self.specialization_only(code_bytes, cb1_offsets);
        let count = (code_bytes / 8) as usize;
        if result.words.len() == count {
            result.extra_code.clear();
            return result;
        }
        let words = result
            .captured_code_words(0, count)
            .map(|(_, word)| word)
            .collect();
        result.with_complete_code(words)
    }
    pub(super) fn specialization_only(mut self, code_bytes: u64, cb1_offsets: &[u32]) -> Self {
        let code = usize::try_from(code_bytes.div_ceil(8))
            .unwrap_or(usize::MAX)
            .min(self.words.len());
        if code != self.words.len() {
            self.words = std::sync::Arc::from(&self.words[..code]);
        }
        self.extra_code.retain(|&offset, _| offset < code_bytes);
        self.extra_cb1 = cb1_offsets
            .iter()
            .filter_map(|&offset| self.cb1_value(offset).map(|word| (offset, word)))
            .collect();
        self.cb1 = std::sync::Arc::from([]);
        self
    }
    /// Keeps all captured code and every captured cb1 word as compared reads,
    /// for a capture whose discovery failed and so did not report its reads.
    /// Discovery reads cb1 for indirect branch tables, so cb1 stays part of
    /// the identity.
    pub(super) fn all_reads(self) -> Self {
        let mut offsets: Vec<u32> = (0..self.cb1.len() as u32 / 4)
            .map(|word| word * 4)
            .collect();
        offsets.extend(self.extra_cb1.keys().copied());
        offsets.sort_unstable();
        offsets.dedup();
        self.specialization_only(u64::MAX, &offsets)
    }
    fn cb1_value(&self, offset: u32) -> Option<u32> {
        self.extra_cb1.get(&offset).copied().or_else(|| {
            self.cb1
                .get(offset as usize..offset as usize + 4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        })
    }
    /// The cb1 words recorded as compared reads, by byte offset.
    pub(super) fn compared_cb1(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.extra_cb1.iter().map(|(&offset, &word)| (offset, word))
    }
    pub(super) fn specialization_cb1(&self, offsets: &[u32]) -> Vec<(u32, Option<u32>)> {
        let mut offsets: Vec<_> = offsets
            .iter()
            .copied()
            .chain(self.extra_cb1.keys().copied())
            .collect();
        offsets.sort_unstable();
        offsets.dedup();
        offsets
            .into_iter()
            .map(|offset| (offset, self.cb1_value(offset)))
            .collect()
    }
    pub(super) fn matches_cb1_values(&self, values: &[(u32, Option<u32>)]) -> bool {
        values
            .iter()
            .all(|&(offset, value)| self.cb1_value(offset) == value)
    }
    pub(super) fn matches_canonical(&self, other: &Self) -> bool {
        self.matches_specialization(other, self.words.len() as u64 * 8, &[])
    }
    fn matches_specialization(&self, other: &Self, code_bytes: u64, cb1_offsets: &[u32]) -> bool {
        let count = usize::try_from(code_bytes / 8)
            .unwrap_or(usize::MAX)
            .min(self.words.len());
        if other.words.get(..count) != self.words.get(..count) {
            return false;
        }
        if self
            .extra_code
            .iter()
            .any(|(&offset, &word)| other.captured_code_word(offset) != Some(word))
        {
            return false;
        }
        self.matches_cb1(other, cb1_offsets)
    }
    /// Compare the constant-buffer words used by a compiled specialization.
    pub(crate) fn matches_cb1(&self, other: &Self, cb1_offsets: &[u32]) -> bool {
        self.matches_cb1_with(other, cb1_offsets, |_| None)
    }
    /// Like [`Self::matches_cb1`], resolving words absent from `other`'s initial
    /// capture through `resolve_cb1`.
    pub fn matches_cb1_with(
        &self,
        other: &Self,
        cb1_offsets: &[u32],
        mut resolve_cb1: impl FnMut(u32) -> Option<u32>,
    ) -> bool {
        let mut other_word = |offset| other.cb1_value(offset).or_else(|| resolve_cb1(offset));
        if cb1_offsets
            .iter()
            .any(|&offset| self.cb1_value(offset) != other_word(offset))
        {
            return false;
        }
        !self
            .extra_cb1
            .iter()
            .any(|(&offset, &word)| other_word(offset) != Some(word))
    }
    pub(super) fn capture(words: &[u64], cb1: &[u8], stage: Stage) -> Self {
        Self {
            words: words.into(),
            cb1: cb1.into(),
            stage,
            recoverable_reads: false,
            vertex_a: false,
            extra_cb1: BTreeMap::new(),
            extra_code: BTreeMap::new(),
        }
    }
    pub(super) fn input_bytes(&self) -> Option<usize> {
        self.words
            .len()
            .checked_mul(size_of::<u64>())?
            .checked_add(self.cb1.len())?
            .checked_add(self.extra_cb1.len().checked_mul(size_of::<(u32, u32)>())?)?
            .checked_add(self.extra_code.len().checked_mul(size_of::<(u64, u64)>())?)?
            .checked_add(size_of::<Self>())
    }
    pub(super) fn read_word(&self, address: u64) -> Result<u64, DiscoveryError> {
        if !address.is_multiple_of(8) {
            return Err(DiscoveryError::UnalignedTarget(address));
        }
        usize::try_from(address / 8)
            .ok()
            .and_then(|i| self.words.get(i))
            .copied()
            .or_else(|| self.extra_code.get(&address).copied())
            .ok_or({
                if self.recoverable_reads {
                    DiscoveryError::RequiredCodeWord {
                        stage: self.stage,
                        vertex_a: self.vertex_a,
                        offset: address,
                    }
                } else {
                    DiscoveryError::MissingCode(address)
                }
            })
    }
    pub(super) fn cb1(&self, offset: u32) -> Result<u32, DiscoveryError> {
        if let Some(&word) = self.extra_cb1.get(&offset) {
            return Ok(word);
        }
        let offset_usize = offset as usize;
        self.cb1
            .get(offset_usize..offset_usize + 4)
            .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
            .ok_or({
                if self.recoverable_reads {
                    DiscoveryError::RequiredCb1Word {
                        stage: self.stage,
                        offset,
                        size: 4,
                    }
                } else {
                    DiscoveryError::MissingCb1 { offset, size: 4 }
                }
            })
    }
    pub(super) fn vertex_a(mut self) -> Self {
        self.vertex_a = true;
        self
    }
    pub(super) fn recoverable(mut self, enabled: bool) -> Self {
        self.recoverable_reads = enabled;
        self
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CodeRange {
    pub stage: Stage,
    pub vertex_a: bool,
    /// Complete code extent, excluding the graphics header.
    pub size: u64,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DiscoveryError {
    InputAccess,
    RequiredCodeRanges(Vec<CodeRange>),
    RequiredCodeWord {
        stage: Stage,
        vertex_a: bool,
        offset: u64,
    },
    MissingCode(u64),
    MissingCb1 {
        offset: u32,
        size: u32,
    },
    RequiredCb1Word {
        stage: Stage,
        offset: u32,
        size: u32,
    },
    UnalignedTarget(u64),
    JumpTableTooLarge(u32),
}
impl std::fmt::Display for DiscoveryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "incomplete shader discovery: {self:?}")
    }
}
impl std::error::Error for DiscoveryError {}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_reads_keeps_cb1_in_the_compared_identity() {
        let a = DiscoveryInput::capture(&[1, 2], &[1, 0, 0, 0, 2, 0, 0, 0], Stage::Vertex);
        let b = DiscoveryInput::capture(&[1, 2], &[1, 0, 0, 0, 3, 0, 0, 0], Stage::Vertex);
        assert!(a.clone().all_reads().matches_canonical(&a));
        assert!(!a.clone().all_reads().matches_canonical(&b));
    }
}
