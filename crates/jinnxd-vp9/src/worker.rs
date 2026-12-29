//! Scoped ownership of the frame arrays used by VP9 workers.

use std::ops::{Index, IndexMut, Range, RangeFrom, RangeTo};

/// Frame-indexed storage. A tile view borrows only its own row segments;
/// indices keep their frame meaning without allocating a frame per worker.
#[derive(Debug)]
pub(crate) struct Buffer<'a, T> {
    storage: Storage<'a, T>,
    len: usize,
}

#[derive(Debug)]
enum Storage<'a, T> {
    Owned(Vec<T>),
    Shared(&'a [T]),
    Spans {
        spans: Vec<Span<'a, T>>,
        rows: RowIndex,
    },
}

/// For each row of `stride` entries, the range of `spans` that lie in it.
#[derive(Debug)]
struct RowIndex {
    stride: usize,
    spans: Vec<Range<usize>>,
}

#[derive(Debug)]
struct Span<'a, T> {
    start: usize,
    data: &'a mut [T],
}

impl<T> Default for Buffer<'_, T> {
    fn default() -> Self {
        Vec::new().into()
    }
}

impl<T> From<Vec<T>> for Buffer<'_, T> {
    fn from(data: Vec<T>) -> Self {
        Self {
            len: data.len(),
            storage: Storage::Owned(data),
        }
    }
}

impl<'a, T> Buffer<'a, T> {
    pub(crate) fn len(&self) -> usize {
        self.len
    }
    pub(crate) fn shared(data: &'a [T]) -> Self {
        Self {
            len: data.len(),
            storage: Storage::Shared(data),
        }
    }
    pub(crate) fn as_slice(&self) -> &[T] {
        match &self.storage {
            Storage::Owned(v) => v,
            Storage::Shared(v) => v,
            Storage::Spans { .. } => panic!("a tile buffer has no whole-frame slice"),
        }
    }
    pub(crate) fn as_mut_slice(&mut self) -> &mut [T] {
        match &mut self.storage {
            Storage::Owned(v) => v,
            _ => panic!("only the frame owner has a whole-frame mutable slice"),
        }
    }
    fn tail(&self, index: usize) -> &[T] {
        match &self.storage {
            Storage::Owned(v) => &v[index..],
            Storage::Shared(v) => &v[index..],
            Storage::Spans { spans, rows } => {
                let i = span_index(spans, rows, index).expect("index outside tile storage");
                let span = &spans[i];
                &span.data[index - span.start..]
            }
        }
    }
    fn tail_mut(&mut self, index: usize) -> &mut [T] {
        match &mut self.storage {
            Storage::Owned(v) => &mut v[index..],
            Storage::Shared(_) => panic!("immutable reference buffer"),
            Storage::Spans { spans, rows } => {
                let i = span_index(spans, rows, index).expect("index outside tile storage");
                let span = &mut spans[i];
                &mut span.data[index - span.start..]
            }
        }
    }
    pub(crate) fn get(&self, index: usize) -> Option<&T> {
        match &self.storage {
            Storage::Owned(v) => v.get(index),
            Storage::Shared(v) => v.get(index),
            Storage::Spans { spans, rows } => {
                let i = span_index(spans, rows, index)?;
                spans[i].data.get(index - spans[i].start)
            }
        }
    }
    pub(crate) fn iter(&self) -> Iter<'_, 'a, T> {
        match &self.storage {
            Storage::Owned(v) => Iter {
                current: v.iter(),
                spans: None,
            },
            Storage::Shared(v) => Iter {
                current: v.iter(),
                spans: None,
            },
            Storage::Spans { spans, .. } => Iter {
                current: [].iter(),
                spans: Some(spans.iter()),
            },
        }
    }
    pub(crate) fn iter_mut(&mut self) -> IterMut<'_, 'a, T> {
        match &mut self.storage {
            Storage::Owned(v) => IterMut {
                current: v.iter_mut(),
                spans: None,
            },
            Storage::Shared(_) => panic!("immutable reference buffer"),
            Storage::Spans { spans, .. } => IterMut {
                current: [].iter_mut(),
                spans: Some(spans.iter_mut()),
            },
        }
    }
    pub(crate) fn fill(&mut self, value: T)
    where
        T: Clone,
    {
        for dst in self.iter_mut() {
            *dst = value.clone();
        }
    }
    pub(crate) fn copy_from_slice(&mut self, src: &[T])
    where
        T: Copy,
    {
        self.as_mut_slice().copy_from_slice(src);
    }
}

impl<T> Index<usize> for Buffer<'_, T> {
    type Output = T;
    fn index(&self, index: usize) -> &T {
        self.get(index).expect("index outside tile storage")
    }
}
impl<T> IndexMut<usize> for Buffer<'_, T> {
    fn index_mut(&mut self, index: usize) -> &mut T {
        &mut self.tail_mut(index)[0]
    }
}
impl<T> Index<RangeFrom<usize>> for Buffer<'_, T> {
    type Output = [T];
    fn index(&self, range: RangeFrom<usize>) -> &[T] {
        self.tail(range.start)
    }
}
impl<T> IndexMut<RangeFrom<usize>> for Buffer<'_, T> {
    fn index_mut(&mut self, range: RangeFrom<usize>) -> &mut [T] {
        self.tail_mut(range.start)
    }
}
impl<T> Index<RangeTo<usize>> for Buffer<'_, T> {
    type Output = [T];
    fn index(&self, range: RangeTo<usize>) -> &[T] {
        &self.as_slice()[range]
    }
}
impl<T> IndexMut<RangeTo<usize>> for Buffer<'_, T> {
    fn index_mut(&mut self, range: RangeTo<usize>) -> &mut [T] {
        &mut self.as_mut_slice()[range]
    }
}

/// Split disjoint ranges using ordinary mutable slice borrows. Gaps (frame
/// borders and unused padding) remain owned by the frame and are not copied.
pub(crate) fn split_rows<'a, T>(
    data: &'a mut [T],
    regions: &[Vec<Range<usize>>],
    stride: usize,
) -> Vec<Buffer<'a, T>> {
    let len = data.len();
    let mut ranges: Vec<_> = regions
        .iter()
        .enumerate()
        .flat_map(|(owner, ranges)| ranges.iter().cloned().map(move |range| (owner, range)))
        .collect();
    ranges.sort_unstable_by_key(|(_, range)| range.start);
    let mut spans: Vec<Vec<Span<'a, T>>> = (0..regions.len()).map(|_| Vec::new()).collect();
    let mut tail = data;
    let mut offset = 0;
    for (owner, range) in ranges {
        assert!(range.start >= offset && range.end <= len && range.end >= range.start);
        let (_, next) = tail.split_at_mut(range.start - offset);
        let (region, next) = next.split_at_mut(range.end - range.start);
        spans[owner].push(Span {
            start: range.start,
            data: region,
        });
        tail = next;
        offset = range.end;
    }
    spans
        .into_iter()
        .map(|spans| {
            let mut rows = RowIndex {
                stride,
                spans: vec![0..0; len.div_ceil(stride)],
            };
            for (i, span) in spans.iter().enumerate() {
                let row = span.start / stride;
                assert!(span.data.len() <= stride - span.start % stride);
                if rows.spans[row].is_empty() {
                    rows.spans[row] = i..i + 1;
                } else {
                    rows.spans[row].end = i + 1;
                }
            }
            Buffer {
                storage: Storage::Spans { spans, rows },
                len,
            }
        })
        .collect()
}

impl<T> Index<Range<usize>> for Buffer<'_, T> {
    type Output = [T];
    fn index(&self, range: Range<usize>) -> &[T] {
        &self.tail(range.start)[..range.end - range.start]
    }
}

fn span_index<T>(spans: &[Span<'_, T>], rows: &RowIndex, index: usize) -> Option<usize> {
    let range = rows.spans.get(index / rows.stride)?.clone();
    let spans_in_row = &spans[range.clone()];
    if spans_in_row.len() == 1 {
        return (index >= spans_in_row[0].start).then_some(range.start);
    }
    spans_in_row
        .partition_point(|span| span.start <= index)
        .checked_sub(1)
        .map(|i| range.start + i)
}

pub(crate) struct Iter<'s, 'a, T> {
    current: std::slice::Iter<'s, T>,
    spans: Option<std::slice::Iter<'s, Span<'a, T>>>,
}
impl<'s, T> Iterator for Iter<'s, '_, T> {
    type Item = &'s T;
    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(value) = self.current.next() {
                return Some(value);
            }
            self.current = self.spans.as_mut()?.next()?.data.iter();
        }
    }
}
pub(crate) struct IterMut<'s, 'a, T> {
    current: std::slice::IterMut<'s, T>,
    spans: Option<std::slice::IterMut<'s, Span<'a, T>>>,
}
impl<'s, T> Iterator for IterMut<'s, '_, T> {
    type Item = &'s mut T;
    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(value) = self.current.next() {
                return Some(value);
            }
            self.current = self.spans.as_mut()?.next()?.data.iter_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disjoint_rows_keep_global_indices_and_leave_gaps_untouched() {
        let mut values: Vec<u8> = (0..24).collect();
        let regions = [vec![1..4, 9..12, 17..20], vec![4..7, 12..15, 20..23]];
        {
            let mut owners = split_rows(&mut values, &regions, 8);
            std::thread::scope(|scope| {
                for (worker, mut view) in owners.drain(..).enumerate() {
                    scope.spawn(move || {
                        for row in 0..3 {
                            let column = 1 + 3 * worker;
                            view[row * 8 + column..][..3].fill(100 + worker as u8);
                        }
                    });
                }
            });
        }
        for row in 0..3 {
            assert_eq!(&values[row * 8 + 1..row * 8 + 4], &[100; 3]);
            assert_eq!(&values[row * 8 + 4..row * 8 + 7], &[101; 3]);
            assert_eq!(values[row * 8], (row * 8) as u8);
            assert_eq!(values[row * 8 + 7], (row * 8 + 7) as u8);
        }
    }
}
