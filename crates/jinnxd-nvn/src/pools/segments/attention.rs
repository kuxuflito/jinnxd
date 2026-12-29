//! Which units of the address segments need attention, and when attention was last set on each.
//! A buffer range over units whose attention bits are clear resolves by arithmetic; a set bit
//! routes it to the slow path (`HostPools::attend_units`), which does the work the bit stands for
//! and clears it, or passes units that need attention only for waiting updates and reports in
//! flight whose bytes the range does not overlap.
use crate::virtual_pools;
use jinnxd_shader::device_address::{
    SEGMENT_ENTRIES, SEGMENT_STRIDE, SEGMENT_STRIDE_BITS, SEGMENT_UNIT_BYTES,
};
use std::ops::Range;

/// The units of a segment's stride.
const STRIDE_UNITS: u64 = SEGMENT_STRIDE / SEGMENT_UNIT_BYTES;
/// The words of a stride's attention bitmap: one bit per unit.
const ATTENTION_WORDS: usize = (STRIDE_UNITS / u64::BITS as u64) as usize;
/// The units whose places among the report units `Attention` remembers.
const REMEMBERED_REPORT_UNITS: usize = 4;
/// The first stride of the virtual window.
const VIRTUAL_FIRST_STRIDE: usize = (virtual_pools::WINDOW.start >> SEGMENT_STRIDE_BITS) as usize;

/// The attention events of the physical and the virtual window at one moment. Each unit holds
/// the event of its window at which attention was last set on it (`Stride::stamps`), and a
/// range a keeper read at stamp `s` still shows the bytes it read, in command order, while no
/// unit under it holds a later event (`Attention::unchanged_since`). This holds because every
/// attention set on a unit that a range may have read since the unit's last event counts a new
/// event and stamps the unit: setting a clear bit does, and setting a set bit does when a range
/// passed the unit since (`passed`). A range reads a unit whose bit is set only through the slow
/// path, which clears the bit or passes the unit, so on a set bit that no range passed every
/// range over the unit was read before its last event already. A report that moves only a
/// remembered unit's report number relies on the same, as clearing and passing forget the
/// remembered places. Clearing a bit records no event: it follows work whose change of the
/// bytes counted one when its attention was set.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct AttentionStamp {
    pub(crate) physical: u64,
    pub(crate) virtual_window: u64,
}

impl AttentionStamp {
    /// The events of the window of stride `index`.
    fn of(self, index: usize) -> u64 {
        if index >= VIRTUAL_FIRST_STRIDE {
            self.virtual_window
        } else {
            self.physical
        }
    }
}

/// The attention state of the units of one segment's stride.
struct Stride {
    /// One bit per unit, set where a buffer range over the unit takes the slow path: the unit is
    /// unbound while a pool or mapping may reach it, or its bytes wait for work that range
    /// resolution does (an update's commit, a resident upload, a report's publication, a texel
    /// save). A clear bit means the unit is bound, or no live pool or mapping reached it when it
    /// was last attended, and nothing waits anywhere in it.
    attention: Box<[u64; ATTENTION_WORDS]>,
    /// The attention bits set for work other than a waiting update or a report in flight.
    pending: Box<[u64; ATTENTION_WORDS]>,
    /// The event of the stride's window at which attention was last set on each unit.
    stamps: Box<[u64]>,
    /// Maximum event recorded in `stamps`, allowing `unchanged_since` to skip unchanged strides.
    max_event: u64,
}

/// The bitmaps of a stride that `Attention::set_bits` changes.
#[derive(Clone, Copy)]
enum Bitmap {
    Attention,
    Pending,
    Both,
}

/// The attention state of the units of every segment, by stride.
pub(super) struct Attention {
    /// A stride's state, from the creation of its segment.
    strides: Box<[Option<Stride>]>,
    events: AttentionStamp,
    /// Whether any virtual-window unit has been attended and had its attention cleared.
    has_attended_virtual: bool,
    /// The units attended for waiting updates since their last commit, in order and without
    /// repeats.
    waiting_units: Vec<u64>,
    /// The units attended for reports in flight, in order, each with the number after the last
    /// report that attended it.
    report_units: Vec<(u64, u64)>,
    /// The units recent reports attended alone, each with its index in `report_units`, while
    /// their attention bits stay set, no range passes them and no completion reorders
    /// `report_units`: a report there only moves the unit's report number. A report attends its
    /// physical unit and the virtual units mapped onto it, so several are remembered.
    report_places: [Option<(u64, usize)>; REMEMBERED_REPORT_UNITS],
    /// The entry of `report_places` the next remembered unit takes.
    next_report_place: usize,
    /// The units of `waiting_units` and `report_units` a range passed since attention was last
    /// set on them, in order.
    passed: Vec<u64>,
}

impl Attention {
    pub(super) fn new() -> Self {
        Self {
            strides: (0..SEGMENT_ENTRIES).map(|_| None).collect(),
            events: AttentionStamp::default(),
            has_attended_virtual: false,
            waiting_units: Vec::new(),
            report_units: Vec::new(),
            report_places: [None; REMEMBERED_REPORT_UNITS],
            next_report_place: 0,
            passed: Vec::new(),
        }
    }

    /// Starts the state of stride `index`, whose segment was created: every unit needs
    /// attention.
    pub(super) fn add_stride(&mut self, index: usize) {
        let event = self.count_event(index);
        self.strides[index] = Some(Stride {
            attention: Box::new([u64::MAX; ATTENTION_WORDS]),
            pending: Box::new([u64::MAX; ATTENTION_WORDS]),
            stamps: vec![event; STRIDE_UNITS as usize].into_boxed_slice(),
            max_event: event,
        });
    }

    /// The attention events so far.
    #[inline]
    pub(super) fn events(&self) -> AttentionStamp {
        self.events
    }

    /// Whether any virtual-window unit has been attended and had its attention cleared.
    #[inline]
    pub(super) fn has_attended_virtual(&self) -> bool {
        self.has_attended_virtual
    }

    /// Whether a unit of the bytes `start..start + size` needs attention, or lies in a stride
    /// without a segment.
    #[inline]
    pub(super) fn needs_attention(&self, start: u64, size: u64) -> bool {
        stride_pieces(byte_units(start, size)).any(|(index, from, to)| {
            self.strides
                .get(index)
                .and_then(Option::as_ref)
                .is_none_or(|stride| any_set(&stride.attention[..], from, to))
        })
    }

    /// Whether no attention was set on a unit of the bytes `start..start + size` after stamp
    /// `since` (`AttentionStamp`).
    pub(super) fn unchanged_since(&self, start: u64, size: u64, since: AttentionStamp) -> bool {
        stride_pieces(byte_units(start, size)).all(|(index, from, to)| {
            self.strides
                .get(index)
                .and_then(Option::as_ref)
                .is_some_and(|stride| {
                    let since = since.of(index);
                    stride.max_event <= since
                        || stride.stamps[from..=to].iter().all(|&event| event <= since)
                })
        })
    }

    /// Sets the attention bits of the units in `gpu`, a unit-aligned range, for work other than
    /// a waiting update; a stride without a segment needs attention throughout already.
    pub(super) fn attend(&mut self, gpu: Range<u64>) {
        if self.set_bits(gpu.clone(), Bitmap::Both, true) {
            self.stamp(gpu);
        }
    }

    /// Sets the attention bits of the units in `gpu`, a unit-aligned range that holds bytes of
    /// an update waiting for its commit.
    pub(super) fn attend_waiting(&mut self, gpu: Range<u64>) {
        self.attend_passable(gpu.clone());
        for unit in gpu.step_by(SEGMENT_UNIT_BYTES as usize) {
            if let Err(at) = self.waiting_units.binary_search(&unit) {
                self.waiting_units.insert(at, unit);
            }
        }
    }

    /// Sets the attention bits of the units in `gpu`, a unit-aligned range that holds bytes of
    /// report `report`, in flight until its completion.
    pub(super) fn attend_report(&mut self, gpu: Range<u64>, report: u64) {
        let after = report + 1;
        let single = gpu.end - gpu.start == SEGMENT_UNIT_BYTES;
        if single
            && let Some(&(_, at)) = self
                .report_places
                .iter()
                .flatten()
                .find(|&&(unit, _)| unit == gpu.start)
        {
            self.report_units[at].1 = after;
            return;
        }
        self.attend_passable(gpu.clone());
        for unit in gpu.step_by(SEGMENT_UNIT_BYTES as usize) {
            let at = match self
                .report_units
                .binary_search_by_key(&unit, |&(unit, _)| unit)
            {
                Ok(at) => {
                    self.report_units[at].1 = after;
                    at
                }
                Err(at) => {
                    self.report_units.insert(at, (unit, after));
                    for (_, place) in self.report_places.iter_mut().flatten() {
                        if *place >= at {
                            *place += 1;
                        }
                    }
                    at
                }
            };
            if single {
                self.report_places[self.next_report_place] = Some((unit, at));
                self.next_report_place = (self.next_report_place + 1) % REMEMBERED_REPORT_UNITS;
            }
        }
    }

    /// Forgets the remembered places of report units.
    fn forget_report_places(&mut self) {
        self.report_places = [None; REMEMBERED_REPORT_UNITS];
    }

    /// Sets the attention bits of the units in `gpu` for bytes a range passes by unless it
    /// overlaps them. Attention set on units a range passed counts an event, as the range may
    /// have read their bytes.
    fn attend_passable(&mut self, gpu: Range<u64>) {
        let len = self.passed.len();
        self.passed.retain(|unit| !gpu.contains(unit));
        let passed = self.passed.len() != len;
        if self.set_bits(gpu.clone(), Bitmap::Attention, true) || passed {
            self.stamp(gpu);
        }
    }

    /// Whether the units in `gpu`, a unit-aligned range, need attention for waiting updates
    /// and reports in flight alone, which a range that overlaps none of their bytes passes by.
    pub(super) fn only_passable(&self, gpu: Range<u64>) -> bool {
        stride_pieces(aligned_units(&gpu)).all(|(index, from, to)| {
            self.strides
                .get(index)
                .and_then(Option::as_ref)
                .is_some_and(|stride| !any_set(&stride.pending[..], from, to))
        })
    }

    /// A range over the units in `gpu`, a unit-aligned range, passed their waiting updates and
    /// reports in flight.
    pub(super) fn passed_units(&mut self, gpu: Range<u64>) {
        self.forget_report_places();
        for unit in gpu.step_by(SEGMENT_UNIT_BYTES as usize) {
            if let Err(at) = self.passed.binary_search(&unit) {
                self.passed.insert(at, unit);
            }
        }
    }

    /// The waiting updates were committed: units that need attention for them alone need none.
    pub(super) fn updates_committed(&mut self) {
        let units = std::mem::take(&mut self.waiting_units);
        for unit in units {
            self.settle(unit);
        }
    }

    /// The reports before `end` completed: units that need attention for them alone need none.
    pub(super) fn reports_completed(&mut self, end: u64) {
        if self.report_units.iter().all(|&(_, after)| after > end) {
            return;
        }
        self.forget_report_places();
        let units = std::mem::take(&mut self.report_units);
        let (settled, kept): (Vec<_>, Vec<_>) =
            units.into_iter().partition(|&(_, after)| after <= end);
        self.report_units = kept;
        for (unit, _) in settled {
            self.settle(unit);
        }
    }

    /// Clears the attention bit of `unit` when nothing else needs it: no waiting update, no
    /// report in flight and no work.
    fn settle(&mut self, unit: u64) {
        if self.holds_passable(unit) {
            return;
        }
        if let Ok(at) = self.passed.binary_search(&unit) {
            self.passed.remove(at);
        }
        if self.only_passable(unit..unit + SEGMENT_UNIT_BYTES) {
            self.set_bits(unit..unit + SEGMENT_UNIT_BYTES, Bitmap::Attention, false);
        }
    }

    /// Whether `unit` holds bytes of a waiting update or a report in flight.
    fn holds_passable(&self, unit: u64) -> bool {
        self.waiting_units.binary_search(&unit).is_ok()
            || self
                .report_units
                .binary_search_by_key(&unit, |&(unit, _)| unit)
                .is_ok()
    }

    /// Clears the attention bits of the units in `gpu`, a unit-aligned range that the slow path
    /// bound and brought up to date; a unit that holds a waiting update or a report in flight
    /// keeps its bit, and the range passed it.
    pub(super) fn attended(&mut self, gpu: Range<u64>) {
        if !gpu.is_empty() && virtual_pools::WINDOW.contains(&gpu.start) {
            self.has_attended_virtual = true;
        }
        self.set_bits(gpu.clone(), Bitmap::Pending, false);
        if self.waiting_units.is_empty() && self.report_units.is_empty() {
            self.set_bits(gpu, Bitmap::Attention, false);
            return;
        }
        for unit in gpu.step_by(SEGMENT_UNIT_BYTES as usize) {
            if self.holds_passable(unit) {
                self.passed_units(unit..unit + SEGMENT_UNIT_BYTES);
            } else {
                self.set_bits(unit..unit + SEGMENT_UNIT_BYTES, Bitmap::Attention, false);
            }
        }
    }

    /// Sets or clears the bits of the units in `gpu`, a unit-aligned range, in `bitmap`, a word
    /// at a time; returns whether a bit that was clear was set.
    fn set_bits(&mut self, gpu: Range<u64>, bitmap: Bitmap, set: bool) -> bool {
        if gpu.is_empty() {
            return false;
        }
        if !set && matches!(bitmap, Bitmap::Attention | Bitmap::Both) {
            self.forget_report_places();
        }
        let mut raised = false;
        for (index, from, to) in stride_pieces(aligned_units(&gpu)) {
            let Some(Some(stride)) = self.strides.get_mut(index) else {
                continue;
            };
            if matches!(bitmap, Bitmap::Attention | Bitmap::Both) {
                raised |= fill(&mut stride.attention[..], from, to, set);
            }
            if matches!(bitmap, Bitmap::Pending | Bitmap::Both) {
                raised |= fill(&mut stride.pending[..], from, to, set);
            }
        }
        raised && set
    }

    /// Counts an attention event for each window `gpu`, a unit-aligned range, reaches in a
    /// stride with a segment, and stamps its units there with it.
    fn stamp(&mut self, gpu: Range<u64>) {
        let next = AttentionStamp {
            physical: self.events.physical + 1,
            virtual_window: self.events.virtual_window + 1,
        };
        for (index, from, to) in stride_pieces(aligned_units(&gpu)) {
            let Some(Some(stride)) = self.strides.get_mut(index) else {
                continue;
            };
            let event = next.of(index);
            stride.stamps[from..=to].fill(event);
            stride.max_event = event;
            if index >= VIRTUAL_FIRST_STRIDE {
                self.events.virtual_window = next.virtual_window;
            } else {
                self.events.physical = next.physical;
            }
        }
    }

    /// Counts an attention event for the window of stride `index` and returns it.
    fn count_event(&mut self, index: usize) -> u64 {
        let events = if index >= VIRTUAL_FIRST_STRIDE {
            &mut self.events.virtual_window
        } else {
            &mut self.events.physical
        };
        *events += 1;
        *events
    }
}

/// The first and last unit, numbered by GPU address, of the bytes `start..start + size`.
#[inline]
fn byte_units(start: u64, size: u64) -> (u64, u64) {
    (
        start / SEGMENT_UNIT_BYTES,
        (start + size.max(1) - 1) / SEGMENT_UNIT_BYTES,
    )
}

/// The first and last unit, numbered by GPU address, of `gpu`, a non-empty unit-aligned range.
fn aligned_units(gpu: &Range<u64>) -> (u64, u64) {
    (
        gpu.start / SEGMENT_UNIT_BYTES,
        (gpu.end - 1) / SEGMENT_UNIT_BYTES,
    )
}

/// The pieces of the units `first..=last` in each stride: the stride's index and the first and
/// last of the units in it, numbered within the stride.
#[inline]
fn stride_pieces((first, last): (u64, u64)) -> impl Iterator<Item = (usize, usize, usize)> {
    let mut at = first;
    std::iter::from_fn(move || {
        (at <= last).then(|| {
            let index = at / STRIDE_UNITS;
            let end = last.min((index + 1) * STRIDE_UNITS - 1);
            let piece = (
                index as usize,
                (at % STRIDE_UNITS) as usize,
                (end % STRIDE_UNITS) as usize,
            );
            at = end + 1;
            piece
        })
    })
}

/// Sets or clears the bits `first..=last` of `words`; returns whether a bit changed.
fn fill(words: &mut [u64], first: usize, last: usize, set: bool) -> bool {
    let (first_word, last_word) = (first / 64, last / 64);
    let mut changed = false;
    for (index, word) in words[first_word..=last_word].iter_mut().enumerate() {
        let index = first_word + index;
        let low = if index == first_word { first % 64 } else { 0 };
        let high = if index == last_word { last % 64 } else { 63 };
        let mask = bit_span(low, high);
        let before = *word;
        match set {
            true => *word |= mask,
            false => *word &= !mask,
        }
        changed |= *word != before;
    }
    changed
}

/// Whether any bit `first..=last` of `words` is set.
#[inline]
fn any_set(words: &[u64], first: usize, last: usize) -> bool {
    let (first_word, last_word) = (first / 64, last / 64);
    if first_word == last_word {
        return words[first_word] & bit_span(first % 64, last % 64) != 0;
    }
    words[first_word] & bit_span(first % 64, 63) != 0
        || words[first_word + 1..last_word]
            .iter()
            .any(|&word| word != 0)
        || words[last_word] & bit_span(0, last % 64) != 0
}

/// The bits `first..=last` of a word.
#[inline]
fn bit_span(first: usize, last: usize) -> u64 {
    (u64::MAX >> (63 - last)) & (u64::MAX << first)
}

#[cfg(test)]
mod tests {
    use super::{Attention, SEGMENT_UNIT_BYTES};

    /// A range kept over a unit no longer stands once an update waits over its bytes, even
    /// after another range over the same unit, which overlaps none of the update's bytes,
    /// passed the unit.
    #[test]
    fn a_pass_by_another_range_keeps_an_update_from_a_kept_range() {
        let unit = 0x4000_0000;
        let mut attention = Attention::new();
        attention.add_stride((unit >> super::SEGMENT_STRIDE_BITS) as usize);
        attention.attended(unit..unit + SEGMENT_UNIT_BYTES);
        let kept = attention.events();
        assert!(attention.unchanged_since(unit, 0x100, kept));

        attention.attend_waiting(unit..unit + SEGMENT_UNIT_BYTES);
        assert!(attention.only_passable(unit..unit + SEGMENT_UNIT_BYTES));
        attention.passed_units(unit..unit + SEGMENT_UNIT_BYTES);
        assert!(!attention.unchanged_since(unit, 0x100, kept));

        // A second update after the pass is a new event for the range that passed.
        let passed = attention.events();
        attention.attend_waiting(unit..unit + SEGMENT_UNIT_BYTES);
        assert!(!attention.unchanged_since(unit + 0x800, 0x100, passed));
    }
}
