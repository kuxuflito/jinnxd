//! Render conditions: `SetRenderEnableConditional` compares the 64-bit words at an address and
//! 16 bytes after it. The executor decides a condition itself when both words are values: what
//! a report in flight wrote, or a word in pool storage once the GPU writes recorded over it
//! have finished, read as the emulated GPU reads it. A counter report in flight leaves the
//! decision to the recorder's query predicates. A word with GPU writes in flight leaves it to
//! the recorder's comparison, which reads the word from the pool's buffer after the GPU work
//! before it, and which may read it before the epoch's first command when only earlier epochs
//! write it (`WordWriters`). Bind refuses a device without conditional rendering.
use super::DrawState;
use crate::{
    pools::{HostPools, PoolSpan},
    reports::ReportWord,
    unsupported::unsupported,
    virtual_pools,
};
use jinnxd_gpu::{HostDriverContext, HostDriverError};
use jinnxd_vulkan::driver::{ConditionWord, DriverComparison, DriverOperands, WordWriters};
use words::WordCompletions;

mod words;

const ENTRY: &str = "nvnCommandBufferSetRenderEnableConditional";
/// The second operand's offset from the first.
const SECOND_OPERAND: u64 = 16;
/// Bytes of one operand word.
const OPERAND_BYTES: u64 = 8;
/// Entries in the cache of recently resolved physical condition operand spans.
const CONDITION_SPAN_CACHE_LEN: usize = 8;

#[derive(Clone, Copy)]
struct CachedConditionSpans {
    address: u64,
    spans: [PoolSpan; 2],
}

/// The recently resolved physical `[first, second]` operand spans of
/// `SetRenderEnableConditional`, invalidated on every `HostPools::generation()` change.
#[derive(Default)]
struct ConditionSpanCache {
    generation: u64,
    len: usize,
    entries: [Option<CachedConditionSpans>; CONDITION_SPAN_CACHE_LEN],
}

impl ConditionSpanCache {
    fn resolve(
        &mut self,
        address: u64,
        pools: &HostPools,
    ) -> Result<[PoolSpan; 2], HostDriverError> {
        let generation = pools.generation();
        if self.generation != generation {
            self.generation = generation;
            self.len = 0;
        }
        if let Some(index) = self.entries[..self.len]
            .iter()
            .position(|entry| entry.is_some_and(|entry| entry.address == address))
        {
            let spans = self.entries[index].expect("occupied cache slot").spans;
            if index != 0 {
                self.entries[..=index].rotate_right(1);
            }
            return Ok(spans);
        }
        let second_address = address + SECOND_OPERAND;
        let first = pools.resolve_range((address, OPERAND_BYTES), 1, ENTRY)?;
        let second = pools.resolve_range((second_address, OPERAND_BYTES), 1, ENTRY)?;
        let spans = [first, second];
        // Virtual spans depend on composite views and imported windows in addition to pool
        // generation, so only physical spans cache under `pools.generation()`.
        if !virtual_pools::WINDOW.contains(&address)
            && !virtual_pools::WINDOW.contains(&second_address)
        {
            let new_len = (self.len + 1).min(CONDITION_SPAN_CACHE_LEN);
            if new_len > 1 {
                self.entries.copy_within(0..new_len - 1, 1);
            }
            self.entries[0] = Some(CachedConditionSpans { address, spans });
            self.len = new_len;
        }
        Ok(spans)
    }
}

/// How the draws and bound-target clears of a consecutive gated run record.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum Resolution {
    /// The run's first consumer decides.
    #[default]
    Unresolved,
    Draws,
    Skips,
    /// The recorder gates them on the GPU until the run ends.
    Recorder,
}
/// The value of one operand word.
#[derive(Clone, Copy)]
enum Operand {
    /// A value a report in flight wrote.
    Value(u64),
    /// A counter report in flight, by number.
    Counter(u64),
    /// The word at this address of pool memory, and the epochs that write it.
    Memory(PoolSpan, WordWriters),
}
/// Where the GPU writes recorded over an operand word stand.
enum WordWrites {
    /// They finished.
    Retired,
    /// They belong to issued completions, whose epochs precede the open one.
    Issued,
    /// The open completion may hold some.
    Open,
}

/// The words in pool memory that conditions compared, by address, each with the completion
/// after which the GPU writes recorded over it have finished.
#[derive(Default)]
pub(crate) struct OperandWrites {
    words: WordCompletions,
    /// The completion after which the device-address stores recorded so far have finished.
    address_stores: u64,
    /// The completion after which the device-address stores recorded before the game's last
    /// indirect-data barrier or wait have finished: those an indirect parameter read is
    /// ordered after.
    ordered_address_stores: u64,
    /// The last completion issued and the last retired.
    issued: u64,
    retired: u64,
    /// The storage departures of the host images when the last completion was issued.
    departures: u64,
    /// The recently resolved physical condition operand spans.
    span_cache: ConditionSpanCache,
}
impl OperandWrites {
    /// Completion `completion` was issued when the host images had `departures` storage
    /// departures: the commands recorded next belong to the one after.
    pub(crate) fn issued(&mut self, completion: u64, departures: u64) {
        self.issued = completion;
        self.departures = departures;
    }
    /// The commands of completion `completion` and those before it finished on the GPU.
    pub(crate) fn retired(&mut self, completion: u64) {
        self.retired = completion;
    }
    /// A GPU write recorded now covers `address..address + size`.
    pub(super) fn written(&mut self, address: u64, size: u64) {
        // Words that start up to seven bytes before `address` reach into the range.
        let first = address.saturating_sub(OPERAND_BYTES - 1);
        self.words
            .mark(first..address.saturating_add(size), self.issued + 1);
    }
    /// A shader recorded now stores through device addresses, which can cover any word.
    fn address_stores(&mut self) {
        self.address_stores = self.issued + 1;
    }
    /// The game's indirect-data barrier or wait orders the device-address stores recorded so
    /// far before later indirect parameter reads.
    pub(crate) fn order_address_stores(&mut self) {
        self.ordered_address_stores = self.address_stores;
    }
    /// Whether the device-address stores the game ordered before indirect parameter reads
    /// finished on the GPU. Stores recorded since the last indirect-data barrier or wait have
    /// no order against those reads (`groups::sync::barrier`).
    pub(super) fn ordered_address_stores_retired(&self) -> bool {
        self.ordered_address_stores <= self.retired
    }
    /// Where the GPU writes recorded over the word at `address` stand. A word seen first takes
    /// its initial write completion from `initial_written`: in-flight pool writes and
    /// overlapping native surfaces.
    fn writes(&mut self, address: u64, initial_written: impl FnOnce(u64) -> u64) -> WordWrites {
        let open = self.issued + 1;
        let written = self.words.get_or_insert(address, || initial_written(open));
        let last = written.max(self.address_stores);
        if last <= self.retired {
            WordWrites::Retired
        } else if last <= self.issued {
            WordWrites::Issued
        } else {
            WordWrites::Open
        }
    }
}

impl DrawState {
    /// Whether the next draw or bound-target clear runs. A render condition is decided at the
    /// first consumer of a consecutive gated run; the renderer gates the run when the
    /// executor cannot decide it.
    pub(crate) fn render_allowed(
        &mut self,
        context: &mut HostDriverContext<'_>,
    ) -> Result<bool, HostDriverError> {
        if !self.queue.render_enabled {
            return Ok(false);
        }
        let Some((address, comparison)) = self.queue.render_condition else {
            return Ok(true);
        };
        if self.queue.resolution == Resolution::Unresolved {
            self.queue.resolution = self.resolve(address, comparison, context)?;
        }
        Ok(self.queue.resolution != Resolution::Skips)
    }
    fn resolve(
        &mut self,
        address: u64,
        comparison: DriverComparison,
        context: &mut HostDriverContext<'_>,
    ) -> Result<Resolution, HostDriverError> {
        if !address.is_multiple_of(4) {
            return Err(unsupported(
                ENTRY,
                "a conditional address not aligned to four bytes",
            ));
        }
        let [first, second] = self
            .operand_writes
            .span_cache
            .resolve(address, &self.pools)?;
        self.queue.condition_storage = Some([first, second]);
        let operands = match (self.operand(first)?, self.operand(second)?) {
            (Operand::Value(first), Operand::Value(second)) => {
                let draws = match comparison {
                    DriverComparison::Equal => first == second,
                    DriverComparison::NotEqual => first != second,
                };
                return Ok(if draws {
                    Resolution::Draws
                } else {
                    Resolution::Skips
                });
            }
            (Operand::Counter(report), Operand::Value(value))
            | (Operand::Value(value), Operand::Counter(report)) => {
                DriverOperands::Total { report, value }
            }
            (Operand::Counter(first), Operand::Counter(second)) => {
                DriverOperands::Reports { first, second }
            }
            (first, second) => {
                let words = [self.word(first, context)?, self.word(second, context)?];
                self.recorder().begin_word_condition(words, comparison)?;
                return Ok(Resolution::Recorder);
            }
        };
        self.recorder().begin_condition(operands, comparison)?;
        Ok(Resolution::Recorder)
    }
    /// Takes the operand from a report in flight or from pool storage once the GPU writes finish.
    /// The renderer reads the buffer when the executor cannot read a settled word.
    fn operand(&mut self, span: PoolSpan) -> Result<Operand, HostDriverError> {
        if span.is_composite() {
            return Ok(Operand::Memory(span, WordWriters::ThisEpoch));
        }
        let address = span.start;
        Ok(match self.reports.in_flight(address) {
            Some(ReportWord::Known(value)) => Operand::Value(value),
            Some(ReportWord::Counter(report)) => Operand::Counter(report),
            None => {
                let images = &self.images;
                let pools = &mut self.pools;
                let writes = self.operand_writes.writes(address, |open| {
                    if images.has_native_storage(address, OPERAND_BYTES) {
                        open
                    } else {
                        pools.pending_write_completion(&(address..address + OPERAND_BYTES))
                    }
                });
                match writes {
                    WordWrites::Retired => match self.pools.storage_word(address)? {
                        Some(value) => Operand::Value(value),
                        None => Operand::Memory(span, self.issued_word_writers(span)),
                    },
                    WordWrites::Issued => Operand::Memory(span, self.issued_word_writers(span)),
                    WordWrites::Open => Operand::Memory(span, WordWriters::ThisEpoch),
                }
            }
        })
    }
    /// The epochs that write a word whose recorded writes belong to issued completions. Its
    /// writers are the executor's GPU writes, reports and device-address stores, which
    /// `OperandWrites` dates, and saves of rendered texels, which write the storage of a
    /// surface or mapped page: none can reach a word without either or an eviction save in flight
    /// over it, unless one left its storage or ended since the last completion was issued.
    fn issued_word_writers(&self, span: PoolSpan) -> WordWriters {
        let (address, size) = span.storage();
        if self.images.has_native_storage(address, size)
            || self.images.storage_departures() != self.operand_writes.departures
        {
            WordWriters::ThisEpoch
        } else {
            WordWriters::EarlierEpochs
        }
    }
    /// The word the renderer compares for `operand`, a pool memory word as its buffer range.
    fn word(
        &mut self,
        operand: Operand,
        context: &mut HostDriverContext<'_>,
    ) -> Result<ConditionWord, HostDriverError> {
        Ok(match operand {
            Operand::Value(value) => ConditionWord::Value(value),
            Operand::Counter(report) => ConditionWord::Counter(report),
            Operand::Memory(span, writers) => {
                ConditionWord::Buffer(self.place_draw_buffer(span, ENTRY, context)?, writers)
            }
        })
    }
    /// Whether a render condition was decided or reads operands, which a command that ends
    /// the gated run resets.
    #[inline]
    pub(crate) fn has_render_condition(&self) -> bool {
        self.queue.resolution != Resolution::Unresolved || self.queue.condition_storage.is_some()
    }
    /// Ends the gated run: the next consumer decides the condition again.
    pub(crate) fn end_render_condition(&mut self) -> Result<(), HostDriverError> {
        if self.queue.resolution == Resolution::Recorder {
            self.recorder().end_condition();
        }
        self.queue.resolution = Resolution::Unresolved;
        self.queue.condition_storage = None;
        self.queue.condition_written = false;
        Ok(())
    }
    /// A command whose resolved writes overlap the operands forces a new decision.
    pub(crate) fn finish_render_condition(&mut self) -> Result<(), HostDriverError> {
        if self.queue.condition_written {
            self.end_render_condition()?;
        }
        Ok(())
    }
    /// A GPU write or report covers `address..address + size`.
    pub(super) fn writes_condition(&mut self, address: u64, size: u64) {
        if let Some(operands) = self.queue.condition_storage {
            let end = address.saturating_add(size);
            let overlaps = |span: PoolSpan| address < span.start + span.size && span.start < end;
            self.queue.condition_written |= operands.into_iter().any(|operand| {
                if !operand.is_composite() {
                    return overlaps(operand);
                }
                let mut cursor = 0;
                while let Some(segment) = self.pools.next_buffer_segment(operand, &mut cursor) {
                    if overlaps(segment) {
                        return true;
                    }
                }
                false
            });
        }
    }
    /// The command being recorded stores through device addresses, which can reach any pool
    /// word: the operands are unknown from the next consumer on until the stores retire.
    pub(super) fn address_stores(&mut self) {
        self.queue.condition_written |= self.queue.condition_storage.is_some();
        self.operand_writes.address_stores();
    }
    /// A GPU write other than a report covers `address..address + size`. A write over reports
    /// in flight follows their bytes, which the renderer writes before it.
    pub(super) fn gpu_writes(&mut self, address: u64, size: u64) -> Result<(), HostDriverError> {
        if self.reports.overwritten(address, size) {
            self.recorder().publish_reports();
        }
        self.writes_condition(address, size);
        self.operand_writes.written(address, size);
        Ok(())
    }
    /// A transfer reads `address..address + size`: the reports in flight there are published
    /// first, so the transfer reads their timestamps and totals.
    pub(crate) fn gpu_reads(&mut self, address: u64, size: u64) {
        if self.reports.read_in_flight(address, size) {
            self.recorder().publish_reports();
        }
    }
    /// The next report writes `word` at `address`; `report` is its number.
    pub(crate) fn report(&mut self, address: u64, report: u64, word: ReportWord) {
        self.reports.insert(address, report, word);
        self.pools
            .attend_report(address..address + crate::reports::REPORT_BYTES, report);
        self.writes_condition(address, crate::reports::REPORT_BYTES);
        self.operand_writes
            .written(address, crate::reports::REPORT_BYTES);
    }
}

#[cfg(test)]
mod tests {
    use super::{OperandWrites, WordWrites};

    fn open(writes: &mut OperandWrites, address: u64) -> bool {
        matches!(writes.writes(address, |_| 0), WordWrites::Open)
    }

    #[test]
    fn a_write_marks_every_word_with_a_byte_in_its_range() {
        let mut writes = OperandWrites::default();
        let words = [
            0x1ff8, 0x1ffc, 0x2000, 0x2008, 0x2ffc, 0x5000, 0x9ffc, 0xa000,
        ];
        for word in words {
            assert!(!open(&mut writes, word));
        }
        // The word at 0x1ffc reaches into the next page.
        writes.written(0x2000, 4);
        // A write over several pages.
        writes.written(0x3000, 0x7000);
        let expected = [false, true, true, false, true, true, true, false];
        for (word, expected) in words.into_iter().zip(expected) {
            assert_eq!(open(&mut writes, word), expected, "word {word:#x}");
        }
    }

    #[test]
    fn a_write_marks_words_across_distant_pages() {
        let mut writes = OperandWrites::default();
        let low = 0x1f_fffc; // Reaches across a 2 MiB superpage boundary into 0x20_0000.
        let high = 0x1_0000_0000;
        assert!(!open(&mut writes, low));
        assert!(!open(&mut writes, high));

        // Empty and disjoint writes between distant pools leave both words clean.
        writes.written(0, 0);
        writes.written(0x4000_0000, 0x1000);
        assert!(!open(&mut writes, low));
        assert!(!open(&mut writes, high));

        // A write at the start of the next 2 MiB superpage marks the spanning word.
        writes.written(0x20_0000, 4);
        assert!(open(&mut writes, low));
        assert!(!open(&mut writes, high));

        // A large write spanning more than four 2 MiB superpages marks the high word.
        writes.written(0xff00_0000, 0x200_0000);
        assert!(open(&mut writes, high));
    }
}
