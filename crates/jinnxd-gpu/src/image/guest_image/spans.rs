//! Sets of byte ranges.
use smallvec::SmallVec;
use std::ops::Range;

pub(super) type Spans = SmallVec<[Range<u64>; 2]>;

/// Removes `blocked` from each span of `spans`.
pub(super) fn subtract(spans: &mut Spans, blocked: &Range<u64>) {
    let mut remaining = Spans::new();
    for span in spans.drain(..) {
        let left = span.start..span.end.min(blocked.start);
        let right = span.start.max(blocked.end)..span.end;
        remaining.extend([left, right].into_iter().filter(|part| !part.is_empty()));
    }
    *spans = remaining;
}

/// The bytes both ranges hold.
pub(super) fn intersection(a: &Range<u64>, b: &Range<u64>) -> Range<u64> {
    a.start.max(b.start)..a.end.min(b.end)
}

/// The bytes of `spans` in ascending order, with a gap between any two ranges.
pub(super) fn merged(spans: impl IntoIterator<Item = Range<u64>>) -> Spans {
    let mut spans: Spans = spans.into_iter().filter(|span| !span.is_empty()).collect();
    spans.sort_unstable_by_key(|span| span.start);
    spans.dedup_by(|next, span| {
        let touches = next.start <= span.end;
        if touches {
            span.end = span.end.max(next.end);
        }
        touches
    });
    spans
}

/// The bytes of `spans`, in ascending order, that `span` holds too.
pub(super) fn within(span: &Range<u64>, spans: &[Range<u64>]) -> Spans {
    let first = spans.partition_point(|part| part.end <= span.start);
    spans[first..]
        .iter()
        .take_while(|part| part.start < span.end)
        .map(|part| intersection(span, part))
        .collect()
}

/// The bytes of `span` that no range of `blocked` holds, whose ranges are `merged`.
pub(super) fn without(span: &Range<u64>, blocked: &[Range<u64>]) -> Spans {
    let mut remaining = Spans::new();
    let mut at = span.start;
    let first = blocked.partition_point(|blocked| blocked.end <= span.start);
    for blocked in &blocked[first..] {
        if blocked.start >= span.end {
            break;
        }
        if at < blocked.start {
            remaining.push(at..blocked.start);
        }
        at = blocked.end;
    }
    if at < span.end {
        remaining.push(at..span.end);
    }
    remaining
}

/// The bytes of the first `size` that no range of `blocked` holds.
pub(super) fn outside(blocked: &[Range<u64>], size: u64) -> Spans {
    without(&(0..size), &merged(blocked.iter().cloned()))
}
