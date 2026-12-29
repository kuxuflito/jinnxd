//! Pure host-address span queries for Windows section views and lazy ranges.

use std::{collections::BTreeMap, ops::Range};

/// Yields the subranges of `start..end` that intersect live mapped views in
/// `views` (keyed by view start to view end). Unmapped gaps between views are
/// skipped so each yielded range lies within one native view.
pub(crate) fn intersecting_spans(
    views: &BTreeMap<usize, usize>,
    start: usize,
    end: usize,
) -> impl Iterator<Item = Range<usize>> + '_ {
    let first = if start >= end {
        end
    } else {
        views
            .range(..=start)
            .next_back()
            .filter(|&(_, &view_end)| view_end > start)
            .map_or(start, |(&view_start, _)| view_start)
    };
    views
        .range(first..end)
        .map(move |(&view_start, &view_end)| view_start.max(start)..view_end.min(end))
}

/// Whether `address` lies in a lazy span, and the address where that changes.
pub(crate) fn lazy_extent(views: &BTreeMap<usize, usize>, address: usize) -> (bool, usize) {
    if let Some((_, &end)) = views
        .range(..=address)
        .next_back()
        .filter(|&(_, &end)| end > address)
    {
        return (true, end);
    }
    let next = views.range(address..).next();
    (false, next.map_or(usize::MAX, |(&start, _)| start))
}
