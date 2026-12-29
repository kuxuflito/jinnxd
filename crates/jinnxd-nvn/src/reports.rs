//! The reports in flight that render conditions compare, by process address: the last report
//! each address received in command order, until the completion after it retires and pool
//! memory holds its bytes, which the GPU writes there.

/// Slots of the direct-mapped table. Reports are 16 bytes apart, so a run of consecutive
/// reports takes consecutive slots.
const SLOTS: usize = 4096;
/// Slots a word of the occupancy bitmap covers.
const SLOTS_PER_WORD: usize = u64::BITS as usize;
pub(crate) const REPORT_BYTES: u64 = 16;
/// Bytes of the value word a condition compares.
const VALUE_BYTES: u64 = 8;
/// The end of a chain of displaced entries.
const NO_ENTRY: u32 = u32::MAX;

/// What a report wrote to its value word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReportWord {
    /// A value the executor knew when it ran the report.
    Known(u64),
    /// The total of the counter report with this number, which the GPU counts.
    Counter(u64),
}
#[derive(Clone, Copy)]
struct Entry {
    address: u64,
    /// The report's number (`executor::Reports`).
    report: u64,
    word: ReportWord,
}

/// Entries whose slot a report to another address took while they were in flight, in the
/// order they were displaced, each chained to the next older entry of its slot.
struct Displaced {
    /// Each entry and the index in `entries` of the next older entry of its slot, or
    /// `NO_ENTRY`.
    entries: Vec<(Entry, u32)>,
    /// The index in `entries` of each slot's newest entry, or `NO_ENTRY`.
    newest: Box<[u32]>,
}
impl Displaced {
    fn push(&mut self, entry: Entry) {
        let newest = &mut self.newest[slot(entry.address)];
        self.entries.push((entry, *newest));
        *newest = (self.entries.len() - 1) as u32;
    }
    /// The newest displaced entry at `address`, which holds its latest report among them:
    /// one address's entries are displaced in report order.
    fn newest_at(&self, address: u64) -> Option<&Entry> {
        let mut index = self.newest[slot(address)];
        while index != NO_ENTRY {
            let (entry, older) = &self.entries[index as usize];
            if entry.address == address {
                return Some(entry);
            }
            index = *older;
        }
        None
    }
    /// Keeps the entries `keep` accepts, and rebuilds the chains if any were removed.
    fn retain(&mut self, mut keep: impl FnMut(&Entry) -> bool) {
        let count = self.entries.len();
        let newest = &mut self.newest;
        self.entries.retain(|(entry, _)| {
            let kept = keep(entry);
            if !kept {
                newest[slot(entry.address)] = NO_ENTRY;
            }
            kept
        });
        if self.entries.len() == count {
            return;
        }
        for (entry, _) in &self.entries {
            self.newest[slot(entry.address)] = NO_ENTRY;
        }
        for (index, (entry, older)) in self.entries.iter_mut().enumerate() {
            let newest = &mut self.newest[slot(entry.address)];
            *older = *newest;
            *newest = index as u32;
        }
    }
}

pub(crate) struct ReportRegistry {
    table: Box<[Option<Entry>]>,
    /// One bit a table slot, set while the slot holds an entry: a write over a wide span visits
    /// the occupied slots only.
    occupied: Box<[u64]>,
    displaced: Displaced,
    /// The addresses of the reports in flight span `start..end`; writes outside it change no
    /// entry. The span empties when every report completed.
    start: u64,
    end: u64,
    /// Reports before this one have completed: pool memory holds their bytes.
    completed: u64,
    /// The number after the last report inserted.
    issued: u64,
}
impl Default for ReportRegistry {
    fn default() -> Self {
        Self {
            table: vec![None; SLOTS].into_boxed_slice(),
            occupied: vec![0; SLOTS / SLOTS_PER_WORD].into_boxed_slice(),
            displaced: Displaced {
                entries: Vec::new(),
                newest: vec![NO_ENTRY; SLOTS].into_boxed_slice(),
            },
            start: u64::MAX,
            end: 0,
            completed: 0,
            issued: 0,
        }
    }
}
fn slot(address: u64) -> usize {
    (address / REPORT_BYTES) as usize % SLOTS
}
/// The table slots an access to `start..end` visits, as occupancy words and the mask of the
/// visited slots in each: once a ring of slots, every slot.
fn slot_words(start: u64, end: u64) -> impl Iterator<Item = (usize, u64)> {
    let first = start.saturating_sub(REPORT_BYTES - 1) / REPORT_BYTES;
    let count = (end.div_ceil(REPORT_BYTES) - first).min(SLOTS as u64) as usize;
    let begin = first as usize % SLOTS;
    let wrapped = (begin + count).saturating_sub(SLOTS);
    words_of(begin, begin + count - wrapped).chain(words_of(0, wrapped))
}
/// The occupancy words of slots `begin..end` and the mask of those slots in each.
fn words_of(begin: usize, end: usize) -> impl Iterator<Item = (usize, u64)> {
    (begin / SLOTS_PER_WORD..end.div_ceil(SLOTS_PER_WORD)).map(move |word| {
        let base = word * SLOTS_PER_WORD;
        let low = begin.saturating_sub(base);
        let high = (end - base).min(SLOTS_PER_WORD);
        let mask = (u64::MAX << low) & (u64::MAX >> (SLOTS_PER_WORD - high));
        (word, mask)
    })
}
impl ReportRegistry {
    /// Report `report` writes `word` at `address`.
    pub(crate) fn insert(&mut self, address: u64, report: u64, word: ReportWord) {
        let index = slot(address);
        self.occupied[index / SLOTS_PER_WORD] |= 1 << (index % SLOTS_PER_WORD);
        let entry = &mut self.table[index];
        if let Some(previous) = *entry
            && previous.address != address
            && previous.report >= self.completed
        {
            self.displaced.push(previous);
        }
        *entry = Some(Entry {
            address,
            report,
            word,
        });
        self.start = self.start.min(address);
        self.end = self.end.max(address + REPORT_BYTES);
        self.issued = self.issued.max(report + 1);
    }
    /// The reports before `end` completed; the displaced entries before it are dropped.
    pub(crate) fn complete(&mut self, end: u64) {
        if end <= self.completed {
            return;
        }
        self.completed = end;
        self.displaced.retain(|entry| entry.report >= end);
        if end >= self.issued {
            (self.start, self.end) = (u64::MAX, 0);
        }
    }
    /// The value word of the last report at `address`, if that report has not completed.
    pub(crate) fn in_flight(&self, address: u64) -> Option<ReportWord> {
        let completed = self.completed;
        if let Some(entry) = self.table[slot(address)]
            && entry.address == address
        {
            return (entry.report >= completed).then_some(entry.word);
        }
        self.displaced
            .newest_at(address)
            .filter(|entry| entry.report >= completed)
            .map(|entry| entry.word)
    }
    /// A GPU write other than a report covers `address..address + size`: the value words
    /// it overlaps hold the writer's bytes from now on. True when it overlaps any byte of a
    /// report in flight, whose bytes the GPU writes before the write's. The completed entries
    /// it meets leave the table, which no lookup returns.
    pub(crate) fn overwritten(&mut self, address: u64, size: u64) -> bool {
        let Some((start, end)) = self.within_span(address, size) else {
            return false;
        };
        let completed = self.completed;
        let mut in_flight = false;
        let mut overlaps = |entry: &Entry| {
            let report = entry.address < end && start < entry.address + REPORT_BYTES;
            in_flight |= report && entry.report >= completed;
            report && start < entry.address + VALUE_BYTES
        };
        for (word, mask) in slot_words(start, end) {
            let mut bits = self.occupied[word] & mask;
            while bits != 0 {
                let bit = bits.trailing_zeros();
                bits &= bits - 1;
                let entry = &mut self.table[word * SLOTS_PER_WORD + bit as usize];
                if entry.is_some_and(|entry| entry.report < completed || overlaps(&entry)) {
                    *entry = None;
                    self.occupied[word] &= !(1 << bit);
                }
            }
        }
        self.displaced.retain(|entry| !overlaps(entry));
        in_flight
    }
    /// A GPU transfer reads `address..address + size`: true when it overlaps any byte of a
    /// report in flight, which the read must see.
    pub(crate) fn read_in_flight(&self, address: u64, size: u64) -> bool {
        let Some((start, end)) = self.within_span(address, size) else {
            return false;
        };
        let completed = self.completed;
        let in_flight = |entry: &Entry| {
            entry.report >= completed && entry.address < end && start < entry.address + REPORT_BYTES
        };
        slot_words(start, end).any(|(word, mask)| {
            let mut bits = self.occupied[word] & mask;
            while bits != 0 {
                let index = word * SLOTS_PER_WORD + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                if self.table[index].as_ref().is_some_and(in_flight) {
                    return true;
                }
            }
            false
        }) || self
            .displaced
            .entries
            .iter()
            .any(|(entry, _)| in_flight(entry))
    }
    /// The part of `address..address + size` inside the span of the reports in flight.
    fn within_span(&self, address: u64, size: u64) -> Option<(u64, u64)> {
        let start = address.max(self.start);
        let end = address.saturating_add(size).min(self.end);
        (start < end).then_some((start, end))
    }
}
