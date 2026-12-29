/// How the sixteen-byte segments of a 64-byte by 8-row GOB are ordered in its
/// 512 bytes. Each segment is one GOB row's 16 contiguous bytes; the
/// arrangements differ only in which coordinate bits select offset bits 5
/// and 6. Mesa's NIL tiling documents both GOB types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GobArrangement {
    /// Tegra color GOBs, used by the Switch: offset bits 4 to 8 hold y0, x4,
    /// y1, y2 and x5.
    Tegra,
    /// Turing and later color GOBs, used by the Switch 2's Ampere GPU: offset
    /// bits 4 to 8 hold y0, y1, x4, y2 and x5.
    Turing,
}

impl GobArrangement {
    /// The offset inside a GOB of the segment row `y`, taken modulo 8.
    pub(crate) const fn row(self, y: u64) -> u64 {
        let y = y % 8;
        match self {
            Self::Tegra => (y / 2) * 64 + (y % 2) * 16,
            Self::Turing => (y / 4) * 128 + ((y % 4) / 2) * 32 + (y % 2) * 16,
        }
    }

    /// The offset inside a GOB of byte `x` of a row, taken modulo 64.
    pub(crate) const fn column(self, x: u64) -> u64 {
        let x = x % 64;
        let segment = (x % 32) / 16;
        let segment = match self {
            Self::Tegra => segment * 32,
            Self::Turing => segment * 64,
        };
        (x / 32) * 256 + segment + x % 16
    }
}

/// The bytes of one GOB: 64 bytes by 8 block rows.
pub const GOB_BYTES: usize = 512;
pub const GOB_ROW_BYTES: usize = 64;
pub const GOB_ROWS: usize = 8;
/// The bytes of one segment of a GOB row.
pub const SEGMENT_BYTES: usize = 16;
const ROW_SEGMENTS: usize = GOB_ROW_BYTES / SEGMENT_BYTES;
const GOB_SEGMENTS: usize = GOB_BYTES / SEGMENT_BYTES;

/// Offsets in a GOB of its segments under `arrangement`, indexed by
/// `row * ROW_SEGMENTS + segment`.
const fn segment_offsets(arrangement: GobArrangement) -> [usize; GOB_SEGMENTS] {
    let mut offsets = [0; GOB_SEGMENTS];
    let mut index = 0;
    while index < GOB_SEGMENTS {
        let (y, segment) = (index / ROW_SEGMENTS, index % ROW_SEGMENTS);
        let row = arrangement.row(y as u64);
        let column = arrangement.column((segment * SEGMENT_BYTES) as u64);
        offsets[index] = (row + column) as usize;
        index += 1;
    }
    offsets
}

/// The segment indices of [`segment_offsets`] in ascending offset order.
const fn segment_order(offsets: [usize; GOB_SEGMENTS]) -> [usize; GOB_SEGMENTS] {
    let mut order = [0; GOB_SEGMENTS];
    let mut index = 0;
    while index < GOB_SEGMENTS {
        order[offsets[index] / SEGMENT_BYTES] = index;
        index += 1;
    }
    order
}

const TEGRA_OFFSETS: [usize; GOB_SEGMENTS] = segment_offsets(GobArrangement::Tegra);
const TURING_OFFSETS: [usize; GOB_SEGMENTS] = segment_offsets(GobArrangement::Turing);
const TEGRA_ORDER: [usize; GOB_SEGMENTS] = segment_order(TEGRA_OFFSETS);
const TURING_ORDER: [usize; GOB_SEGMENTS] = segment_order(TURING_OFFSETS);

impl GobArrangement {
    fn segment_offsets(self) -> &'static [usize; GOB_SEGMENTS] {
        match self {
            Self::Tegra => &TEGRA_OFFSETS,
            Self::Turing => &TURING_OFFSETS,
        }
    }

    /// Visits a GOB's segments in ascending offset order as `visit(row, byte
    /// column, offset in the GOB)`.
    pub fn segments(self, mut visit: impl FnMut(usize, usize, usize)) {
        let order = match self {
            Self::Tegra => &TEGRA_ORDER,
            Self::Turing => &TURING_ORDER,
        };
        for (at, &index) in order.iter().enumerate() {
            let (row, segment) = (index / ROW_SEGMENTS, index % ROW_SEGMENTS);
            visit(row, segment * SEGMENT_BYTES, at * SEGMENT_BYTES);
        }
    }

    /// Copies the GOB in the first [`GOB_BYTES`] of `gob` to its 8 rows of
    /// [`GOB_ROW_BYTES`], `stride` bytes apart from the start of `rows`, row
    /// by row.
    ///
    /// # Panics
    ///
    /// If `gob` is shorter than a GOB or `rows` than its last row's end.
    pub fn copy_to_rows(self, gob: &[u8], rows: &mut [u8], stride: usize) {
        let gob = &gob[..GOB_BYTES];
        let offsets = self.segment_offsets();
        for row in 0..GOB_ROWS {
            let line = &mut rows[row * stride..][..GOB_ROW_BYTES];
            for (segment, part) in line.chunks_exact_mut(SEGMENT_BYTES).enumerate() {
                let from = offsets[row * ROW_SEGMENTS + segment];
                part.copy_from_slice(&gob[from..from + SEGMENT_BYTES]);
            }
        }
    }

    /// Copies 8 rows of [`GOB_ROW_BYTES`], `stride` bytes apart from the
    /// start of `rows`, into the GOB in the first [`GOB_BYTES`] of `gob`.
    ///
    /// # Panics
    ///
    /// If `gob` is shorter than a GOB or `rows` than its last row's end.
    pub fn copy_from_rows(self, rows: &[u8], stride: usize, gob: &mut [u8]) {
        let gob = &mut gob[..GOB_BYTES];
        let offsets = self.segment_offsets();
        for row in 0..GOB_ROWS {
            let line = &rows[row * stride..][..GOB_ROW_BYTES];
            for (segment, part) in line.chunks_exact(SEGMENT_BYTES).enumerate() {
                let to = offsets[row * ROW_SEGMENTS + segment];
                gob[to..to + SEGMENT_BYTES].copy_from_slice(part);
            }
        }
    }
}

/// The bytes of one row of blocks of a block-linear slice in guest memory.
/// A row crosses its GOBs in columns of [`GOB_ROW_BYTES`], each of them
/// segments of [`SEGMENT_BYTES`].
#[derive(Clone, Copy)]
pub(crate) struct GuestRow {
    /// The texture byte of the row's first byte.
    pub(crate) base: usize,
    /// Bytes from one GOB column of the row to the next.
    pub(crate) column_stride: usize,
    /// Where the row's segments start in a GOB column.
    pub(crate) segments: [usize; GOB_ROW_BYTES / SEGMENT_BYTES],
}

impl GuestRow {
    /// The texture byte of byte `x` of the row.
    pub(crate) fn offset(&self, x: usize) -> usize {
        self.base
            + (x / GOB_ROW_BYTES) * self.column_stride
            + self.segments[(x % GOB_ROW_BYTES) / SEGMENT_BYTES]
            + x % SEGMENT_BYTES
    }

    /// Calls `copy` for each contiguous span of bytes `x..x + len` of the
    /// row, in row order, with the span's texture byte, its place in
    /// `x..x + len` and its length. Whole segments are passed with the
    /// literal length [`SEGMENT_BYTES`], so that their copies take no call.
    #[inline(always)]
    pub(crate) fn for_each_span(
        &self,
        x: usize,
        len: usize,
        mut copy: impl FnMut(usize, usize, usize),
    ) {
        let end = x + len;
        let columns_start = x.next_multiple_of(GOB_ROW_BYTES).min(end);
        let columns_end = end - (end - columns_start) % GOB_ROW_BYTES;
        self.partial_spans(x, x..columns_start, &mut copy);
        for column in (columns_start..columns_end).step_by(GOB_ROW_BYTES) {
            let guest = self.base + (column / GOB_ROW_BYTES) * self.column_stride;
            for (segment, start) in self.segments.into_iter().enumerate() {
                copy(
                    guest + start,
                    column - x + segment * SEGMENT_BYTES,
                    SEGMENT_BYTES,
                );
            }
        }
        self.partial_spans(x, columns_end..end, &mut copy);
    }

    /// The spans of bytes `bytes` of the row, which hold no whole GOB
    /// column, counted from byte `origin`.
    #[inline(always)]
    fn partial_spans(
        &self,
        origin: usize,
        bytes: std::ops::Range<usize>,
        copy: &mut impl FnMut(usize, usize, usize),
    ) {
        let mut at = bytes.start;
        while at < bytes.end {
            let span = (SEGMENT_BYTES - at % SEGMENT_BYTES).min(bytes.end - at);
            copy(self.offset(at), at - origin, span);
            at += span;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The segment tables that NVDEC and VIC copy whole GOBs with must place
    /// every byte where `row` and `column` do.
    #[test]
    fn gob_copies_place_bytes_as_row_and_column() {
        for arrangement in [GobArrangement::Tegra, GobArrangement::Turing] {
            let offset = |y: usize, x: usize| {
                (arrangement.row(y as u64) + arrangement.column(x as u64)) as usize
            };
            let gob: Vec<u8> = (0..GOB_BYTES).map(|i| (i * 7 + i / 64) as u8).collect();
            let stride = GOB_ROW_BYTES + 3;
            let mut rows = vec![0; stride * GOB_ROWS];
            arrangement.copy_to_rows(&gob, &mut rows, stride);
            for y in 0..GOB_ROWS {
                for x in 0..GOB_ROW_BYTES {
                    assert_eq!(rows[y * stride + x], gob[offset(y, x)]);
                }
            }
            let mut back = vec![0; GOB_BYTES];
            arrangement.copy_from_rows(&rows, stride, &mut back);
            assert_eq!(back, gob);
            let mut next = 0;
            arrangement.segments(|y, x, at| {
                assert_eq!((at, offset(y, x)), (next, next));
                next += SEGMENT_BYTES;
            });
            assert_eq!(next, GOB_BYTES);
        }
    }
}
