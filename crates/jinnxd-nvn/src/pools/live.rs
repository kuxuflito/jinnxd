//! Interval index of live pools by storage range, avoiding scans over finalized pool slots.
use std::ops::Range;

/// Storage span and visibility flags of one live pool.
#[derive(Clone, Copy)]
pub(super) struct LivePool {
    pub(super) start: u64,
    pub(super) end: u64,
    pub(super) id: u32,
    pub(super) gpu_visible: bool,
    pub(super) in_segments: bool,
}

impl LivePool {
    #[inline]
    pub(super) fn storage(self) -> Range<u64> {
        self.start..self.end
    }
}

/// Live pools sorted by `(start, id)` with prefix-maximum `end` (`reach`) so overlap queries
/// visit only pools that can reach the queried start.
#[derive(Default)]
pub(super) struct LivePools {
    entries: Vec<LivePool>,
    reach: Vec<u64>,
}

impl LivePools {
    pub(super) fn insert(&mut self, entry: LivePool) {
        let at = self
            .entries
            .partition_point(|live| (live.start, live.id) < (entry.start, entry.id));
        self.entries.insert(at, entry);
        let max_end = if at == 0 {
            entry.end
        } else {
            self.reach[at - 1].max(entry.end)
        };
        self.reach.insert(at, max_end);
        for reach in &mut self.reach[at + 1..] {
            if *reach >= max_end {
                break;
            }
            *reach = max_end;
        }
    }

    pub(super) fn remove(&mut self, start: u64, id: u32) {
        let at = self
            .entries
            .partition_point(|live| (live.start, live.id) < (start, id));
        if at >= self.entries.len() || self.entries[at].start != start || self.entries[at].id != id
        {
            return;
        }
        let removed = self.entries.remove(at);
        self.reach.remove(at);
        let mut max_end = if at == 0 { 0 } else { self.reach[at - 1] };
        if removed.end > max_end {
            for (entry, reach) in self.entries[at..].iter().zip(&mut self.reach[at..]) {
                max_end = max_end.max(entry.end);
                if *reach == max_end {
                    break;
                }
                *reach = max_end;
            }
        }
    }

    /// Every live pool whose storage overlaps `span`.
    pub(super) fn overlapping(&self, span: Range<u64>) -> impl Iterator<Item = LivePool> + '_ {
        let at = if span.start < span.end {
            self.entries.partition_point(|live| live.start < span.end)
        } else {
            0
        };
        self.entries[..at]
            .iter()
            .zip(&self.reach[..at])
            .rev()
            .take_while(move |&(_, &reach)| reach > span.start)
            .filter(move |&(live, _)| live.end > span.start)
            .map(|(&live, _)| live)
    }

    /// Whether any live pool overlaps `span`.
    pub(super) fn any_overlapping(&self, span: Range<u64>) -> bool {
        self.overlapping(span).next().is_some()
    }

    /// Every live pool id in storage-start order.
    pub(super) fn ids(&self) -> impl Iterator<Item = u32> + '_ {
        self.entries.iter().map(|live| live.id)
    }

    /// Lowest-id live pool with `in_segments` overlapping `unit_start..unit_start + unit_len`.
    /// When it is the sole overlapping `in_segments` pool, also returns the highest subsequent
    /// unit start for which it remains the sole overlapping `in_segments` pool.
    pub(super) fn first_in_segments_overlapping(
        &self,
        unit_start: u64,
        unit_len: u64,
    ) -> Option<(u32, Option<u64>)> {
        let unit_end = unit_start.checked_add(unit_len)?;
        let at = self.entries.partition_point(|live| live.start < unit_end);
        let mut best: Option<LivePool> = None;
        let mut count = 0usize;
        for (&entry, &reach) in self.entries[..at].iter().zip(&self.reach[..at]).rev() {
            if reach <= unit_start {
                break;
            }
            if entry.in_segments && entry.end > unit_start {
                count += 1;
                if best.is_none_or(|prev| entry.id < prev.id) {
                    best = Some(entry);
                }
            }
        }
        let hit = best?;
        let cache_until = (count == 1).then(|| {
            let next_start = self.entries.get(at).map_or(u64::MAX, |live| live.start);
            (hit.end - 1).min(next_start.saturating_sub(unit_len))
        });
        Some((hit.id, cache_until))
    }
}
