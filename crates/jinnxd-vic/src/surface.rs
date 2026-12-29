//! The intermediate surface (10-bit RGBA in 16-bit channels), plane pitch and
//! the block-linear conversion of VIC surfaces.

use std::ops::Range;

use jinnxd_texture::{GOB_BYTES, GOB_ROW_BYTES, GOB_ROWS, GobArrangement, SEGMENT_BYTES};

use crate::VicError;
use crate::pool::{BufferPool, Rented};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Pixel {
    pub(crate) r: u16,
    pub(crate) g: u16,
    pub(crate) b: u16,
    pub(crate) a: u16,
}

/// A rented pixel buffer viewed as `width` x `height`, row-major. The buffer
/// keeps the pool's stale contents until written.
pub(crate) struct Surface {
    pub(crate) pixels: Rented<Pixel>,
    pub(crate) width: usize,
    pub(crate) height: usize,
}

impl Surface {
    pub(crate) fn new(
        pool: &mut BufferPool<Pixel>,
        width: usize,
        height: usize,
    ) -> Result<Self, VicError> {
        Ok(Self {
            pixels: pool.rent(width * height)?,
            width,
            height,
        })
    }
}

/// Pitch of a linear plane: rows padded to 256 bytes.
pub(crate) fn pitch(width: usize, bytes_per_pixel: usize) -> usize {
    (width * bytes_per_pixel).next_multiple_of(256)
}

pub(crate) fn upsample(value: u8) -> u16 {
    u16::from(value) << 2
}

/// Narrowing to 8 bits that wraps channels above 1023.
pub(crate) fn downsample(value: u16) -> u8 {
    (value >> 2) as u8
}

/// Narrowing to 8 bits that saturates, as `packuswb` does in the vector
/// groups.
pub(crate) fn downsample_saturating(value: u16) -> u8 {
    (value >> 2).min(255) as u8
}

/// A plane's geometry in device memory: pitch-linear (rows padded to 256
/// bytes) or block-linear with `gob_blocks_in_y` GOBs per block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PlaneLayout {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) bytes_per_pixel: usize,
    pub(crate) gob_blocks_in_y: Option<usize>,
}

impl PlaneLayout {
    pub(crate) fn pitch(&self) -> usize {
        pitch(self.width, self.bytes_per_pixel)
    }

    /// Bytes the plane occupies in device memory (`SizeCalculator` for a
    /// single-level 2D block-linear plane, whose GOB height shrinks for planes
    /// shorter than half a block).
    pub(crate) fn size(&self) -> usize {
        let Some(mut gobs) = self.gob_blocks_in_y else {
            return self.pitch() * self.height;
        };
        while self.height <= (gobs >> 1) * GOB_ROWS && gobs != 1 {
            gobs >>= 1;
        }
        let width_in_gobs = (self.width * self.bytes_per_pixel).div_ceil(GOB_ROW_BYTES);
        self.height.div_ceil(GOB_ROWS).div_ceil(gobs) * width_in_gobs * gobs * GOB_BYTES
    }

    /// Copies the plane from its device layout in `src` to rows `stride` apart
    /// from `dst[start..]`. Pitch-linear rows are copied with their padding.
    pub(crate) fn copy_to_linear(&self, src: &[u8], dst: &mut [u8], start: usize, stride: usize) {
        let Some(gobs) = self.gob_blocks_in_y else {
            for (y, row) in src.chunks_exact(self.pitch()).take(self.height).enumerate() {
                let at = start + y * stride;
                dst[at..at + row.len()].copy_from_slice(row);
            }
            return;
        };
        let segment = |dst: &mut [u8], (y, x): (usize, usize), block: i64, len: usize| {
            let at = start + y * stride + x;
            let output = &mut dst[at..at + len];
            if let Some(input) = usize::try_from(block)
                .ok()
                .and_then(|start| src.get(start..start + len))
            {
                output.copy_from_slice(input);
                return;
            }
            // Short programmed GOB layouts can address past the sized plane.
            for (i, out) in output.iter_mut().enumerate() {
                *out = usize::try_from(block + i as i64)
                    .ok()
                    .and_then(|i| src.get(i))
                    .copied()
                    .unwrap_or(0);
            }
        };
        self.pieces(gobs, 0..self.height, |piece| match piece {
            Piece::Gob { top, left, base } => match src.get(base..base + GOB_BYTES) {
                Some(gob) => {
                    let rows = &mut dst[start + top * stride + left..];
                    GobArrangement::Tegra.copy_to_rows(gob, rows, stride);
                }
                None => GobArrangement::Tegra.segments(|y, x, at| {
                    segment(dst, (top + y, left + x), (base + at) as i64, SEGMENT_BYTES)
                }),
            },
            Piece::Segment { y, x, offset, len } => segment(dst, (y, x), offset, len),
        });
    }

    /// Converts plane rows `rows`, held `pitch()` apart from the start of
    /// `src`, to the block-linear layout in `dst`, which may be longer than
    /// [`size`](Self::size). `rows` starts at a multiple of [`GOB_ROWS`] and
    /// ends at one or at the plane's height, so `src` holds every row of each
    /// whole GOB the range visits. Converting a plane's rows in order in
    /// several ranges writes what one range over the plane writes.
    pub(crate) fn copy_rows_to_block_linear(
        &self,
        gobs: usize,
        rows: Range<usize>,
        src: &[u8],
        dst: &mut [u8],
    ) {
        debug_assert!(
            rows.start.is_multiple_of(GOB_ROWS)
                && (rows.end.is_multiple_of(GOB_ROWS) || rows.end == self.height),
            "block-linear rows start and end on GOB rows"
        );
        let stride = self.pitch();
        let first = rows.start;
        let segment = |dst: &mut [u8], (y, x): (usize, usize), block: i64, len: usize| {
            let at = (y - first) * stride + x;
            let input = &src[at..at + len];
            if let Some(output) = usize::try_from(block)
                .ok()
                .and_then(|start| dst.get_mut(start..start + len))
            {
                output.copy_from_slice(input);
                return;
            }
            for (i, &value) in input.iter().enumerate() {
                if let Some(out) = usize::try_from(block + i as i64)
                    .ok()
                    .and_then(|i| dst.get_mut(i))
                {
                    *out = value;
                }
            }
        };
        self.pieces(gobs, rows, |piece| match piece {
            Piece::Gob { top, left, base } => match dst.get_mut(base..base + GOB_BYTES) {
                Some(gob) => {
                    let rows = &src[(top - first) * stride + left..];
                    GobArrangement::Tegra.copy_from_rows(rows, stride, gob);
                }
                None => GobArrangement::Tegra.segments(|y, x, at| {
                    segment(dst, (top + y, left + x), (base + at) as i64, SEGMENT_BYTES)
                }),
            },
            Piece::Segment { y, x, offset, len } => segment(dst, (y, x), offset, len),
        });
    }

    /// Visits plane rows `rows` in pieces contiguous in both layouts: whole
    /// GOBs of a layout whose offsets fit in 32 bits, otherwise rows in
    /// 16-byte segments. Each byte of the rows is visited once, in GOB rows
    /// from the top, so visiting a plane in consecutive ranges that start at
    /// multiples of [`GOB_ROWS`] visits it in the same order as one range.
    /// Only a layout whose offsets wrap maps two bytes to one offset, and its
    /// segments keep their row order.
    fn pieces(&self, gobs: usize, rows: Range<usize>, mut visit: impl FnMut(Piece)) {
        let layout = BlockLinearLayout::new(self.width, self.bytes_per_pixel, gobs);
        let row_bytes = self.width * self.bytes_per_pixel;
        let mut whole_rows = 0;
        if layout.fits(self.height, row_bytes) {
            whole_rows = self.height - self.height % GOB_ROWS;
            let whole_bytes = row_bytes - row_bytes % GOB_ROW_BYTES;
            for top in (rows.start..rows.end.min(whole_rows)).step_by(GOB_ROWS) {
                let row = layout.row(top as i32);
                for left in (0..whole_bytes).step_by(GOB_ROW_BYTES) {
                    // Fits: the offset is the unwrapped, non-negative sum.
                    let base = layout.segment(row, left as i32) as usize;
                    visit(Piece::Gob { top, left, base });
                }
                for y in top..top + GOB_ROWS {
                    let row = layout.row(y as i32);
                    for x in (whole_bytes..row_bytes).step_by(SEGMENT_BYTES) {
                        visit(Piece::Segment {
                            y,
                            x,
                            offset: layout.segment(row, x as i32),
                            len: (row_bytes - x).min(SEGMENT_BYTES),
                        });
                    }
                }
            }
        }
        for y in rows.start.max(whole_rows)..rows.end {
            let row = layout.row(y as i32);
            for x in (0..row_bytes).step_by(SEGMENT_BYTES) {
                visit(Piece::Segment {
                    y,
                    x,
                    offset: layout.segment(row, x as i32),
                    len: (row_bytes - x).min(SEGMENT_BYTES),
                });
            }
        }
    }
}

/// One part of a plane, as [`PlaneLayout::pieces`] visits it.
enum Piece {
    /// 8 rows of 64 bytes from row `top`, byte column `left`, at block-linear
    /// offset `base`.
    Gob {
        top: usize,
        left: usize,
        base: usize,
    },
    /// `len` bytes of row `y` from byte column `x`, at block-linear `offset`.
    Segment {
        y: usize,
        x: usize,
        offset: i64,
        len: usize,
    },
}

/// Byte offsets of a 2D block-linear plane, in wrapping 32-bit arithmetic.
///
/// Unlike the size, the layout keeps the unreduced GOB height, so for short
/// planes the conversion addresses bytes past the sized span. Those bytes
/// are outside every buffer here: reads give zero, writes are dropped.
struct BlockLinearLayout {
    x_shift: u32,
    bh_shift: u32,
    bh_mask: i32,
    rob_size: i32,
    /// Unwrapped bytes of a row of blocks, for [`fits`](Self::fits).
    block_row_bytes: i64,
}

impl BlockLinearLayout {
    fn new(width: usize, bytes_per_pixel: usize, gob_blocks_in_y: usize) -> Self {
        let aligned = width.next_multiple_of(GOB_ROW_BYTES / bytes_per_pixel);
        let width_in_gobs = (aligned * bytes_per_pixel).div_ceil(GOB_ROW_BYTES) as i32;
        let gobs = gob_blocks_in_y as i32;
        Self {
            x_shift: ((GOB_BYTES as i32) * gobs).trailing_zeros(),
            bh_shift: gobs.trailing_zeros(),
            bh_mask: gobs - 1,
            rob_size: (GOB_BYTES as i32)
                .wrapping_mul(gobs)
                .wrapping_mul(width_in_gobs),
            block_row_bytes: GOB_BYTES as i64 * i64::from(gobs) * i64::from(width_in_gobs),
        }
    }

    /// Whether every offset of a `height`-row plane of `row_bytes` is below
    /// 2^31, so the wrapping arithmetic never wraps. Offsets grow with the row
    /// and the column, so the last segment of the last row is the largest.
    fn fits(&self, height: usize, row_bytes: usize) -> bool {
        if height == 0 || row_bytes == 0 {
            return true;
        }
        let gob_row = (height as i64 - 1) / GOB_ROWS as i64;
        let row = (gob_row >> self.bh_shift) * self.block_row_bytes
            + (gob_row & i64::from(self.bh_mask)) * GOB_BYTES as i64;
        let columns = (row_bytes as i64 - 1) / GOB_ROW_BYTES as i64 + 1;
        self.x_shift < 31
            && row
                .checked_add(columns << self.x_shift)
                .is_some_and(|end| end + GOB_BYTES as i64 <= i64::from(i32::MAX))
    }

    fn row(&self, y: i32) -> i32 {
        let gob_row = y / (GOB_ROWS as i32);
        ((gob_row >> self.bh_shift).wrapping_mul(self.rob_size))
            .wrapping_add((gob_row & self.bh_mask) * (GOB_BYTES as i32))
            + (((y & 7) >> 1) << 6)
            + ((y & 1) << 4)
    }

    /// Offset of the 16-byte segment holding byte column `x` (a multiple of
    /// 16).
    fn segment(&self, row: i32, x: i32) -> i64 {
        let offset = (x / (GOB_ROW_BYTES as i32)).wrapping_shl(self.x_shift)
            + (((x & 0x3f) >> 5) << 8)
            + (((x & 0x1f) >> 4) << 5);
        i64::from(offset.wrapping_add(row))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_linear_round_trip_covers_the_plane() {
        // 40 x 20 at 2 bytes per pixel and 2 GOBs per block: rows split into
        // 64-, 16-byte and partial chunks, and the plane spans two block rows.
        let plane = PlaneLayout {
            width: 40,
            height: 20,
            bytes_per_pixel: 2,
            gob_blocks_in_y: Some(2),
        };
        assert_eq!(plane.size(), 2 * 2 * 2 * 512);
        let stride = plane.pitch();
        let linear: Vec<u8> = (0..stride * 20).map(|i| (i * 7 + i / 251) as u8).collect();
        let mut block = vec![0xAA; plane.size()];
        plane.copy_rows_to_block_linear(2, 0..20, &linear, &mut block);
        // Pixel (33, 9): GOB column 1, block row 0, GOB row 1 of the block,
        // line 1 of the GOB, byte 66 & 15 of its 16-byte sector.
        let pixel = 9 * stride + 33 * 2;
        let offset = 2 * 512 + 512 + (1 << 4) + (66 & 15);
        assert_eq!(block[offset..offset + 2], linear[pixel..pixel + 2]);

        let mut back = vec![0u8; stride * 20];
        plane.copy_to_linear(&block, &mut back, 0, stride);
        for y in 0..20 {
            let row = y * stride..y * stride + 80;
            assert_eq!(back[row.clone()], linear[row]);
        }
    }

    #[test]
    fn partial_block_chunks_keep_zero_reads_and_discarded_writes() {
        let plane = PlaneLayout {
            width: 128,
            height: 12,
            bytes_per_pixel: 1,
            gob_blocks_in_y: Some(16),
        };
        let layout = BlockLinearLayout::new(128, 1, 16);
        let stride = plane.pitch();
        // The second row's first chunk has one valid byte; later columns are
        // outside this short allocation, including the unreduced GOB column.
        let block: Vec<u8> = (0..17).map(|i| i as u8 + 1).collect();
        let mut linear = vec![0xaa; stride * plane.height];
        plane.copy_to_linear(&block, &mut linear, 0, stride);
        for y in 0..plane.height {
            for x in 0..plane.width {
                let offset =
                    layout.segment(layout.row(y as i32), (x & !15) as i32) + (x & 15) as i64;
                let expected = usize::try_from(offset)
                    .ok()
                    .and_then(|i| block.get(i))
                    .copied()
                    .unwrap_or(0);
                assert_eq!(linear[y * stride + x], expected);
            }
            assert!(
                linear[y * stride + plane.width..(y + 1) * stride]
                    .iter()
                    .all(|&byte| byte == 0xaa)
            );
        }
        let source: Vec<u8> = (0..linear.len()).map(|i| (i * 7 + 3) as u8).collect();
        let mut short = vec![0xbb; 17];
        plane.copy_rows_to_block_linear(16, 0..plane.height, &source, &mut short);
        assert_eq!(&short[..16], &source[..16]);
        assert_eq!(short[16], source[stride]);
    }

    #[test]
    fn short_planes_reduce_the_size_but_not_the_layout() {
        // 16 GOBs per block shrink to 2 for 12 rows; the layout keeps 16, so
        // the second GOB column starts past the sized span.
        let plane = PlaneLayout {
            width: 128,
            height: 12,
            bytes_per_pixel: 1,
            gob_blocks_in_y: Some(16),
        };
        assert_eq!(plane.size(), 2 * 2 * 512);
        let layout = BlockLinearLayout::new(128, 1, 16);
        assert_eq!(layout.segment(layout.row(0), 64), 16 * 512);
    }
}
