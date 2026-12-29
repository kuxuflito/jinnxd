//! The block-linear plane layout of NVDEC surfaces: two GOBs per block.

use jinnxd_texture::{GOB_BYTES, GOB_ROW_BYTES, GOB_ROWS, GobArrangement, SEGMENT_BYTES};

use crate::error::NvdecError;
use crate::memory::DeviceMemory;

const GOB_BLOCKS_IN_Y: i64 = 2;

/// `value / divisor` rounded up, for non-negative values.
fn div_up(value: i64, divisor: i64) -> i64 {
    (value + divisor - 1) / divisor
}

/// A `width` x `height` plane of `bytes_per_pixel` in device memory.
///
/// A plane of 8 rows or fewer is sized with one GOB per block but addressed
/// with two, so for such a plane wider than one GOB the conversion reaches
/// bytes past the sized span. [`span`](Self::span) covers them: they are read
/// from and written to guest memory, as the recorded transfers show. What the
/// hardware writes there is unknown.
pub(crate) struct PlaneLayout {
    width: i64,
    height: i64,
    bytes_per_pixel: i64,
    rob_size: i64,
}

impl PlaneLayout {
    pub(crate) fn new(width: i32, height: i32, bytes_per_pixel: i32) -> Self {
        let (width, height, bpp) = (
            i64::from(width),
            i64::from(height),
            i64::from(bytes_per_pixel),
        );
        let aligned =
            div_up(width.max(0), GOB_ROW_BYTES as i64 / bpp) * (GOB_ROW_BYTES as i64 / bpp);
        Self {
            width,
            height,
            bytes_per_pixel: bpp,
            rob_size: GOB_BYTES as i64 * GOB_BLOCKS_IN_Y * (aligned * bpp / GOB_ROW_BYTES as i64),
        }
    }

    /// Size of the plane as one block-linear 2D level, with one GOB per block
    /// for planes of 8 rows or fewer.
    fn size(&self) -> i64 {
        let width = self.width.max(1);
        let height = self.height.max(1);
        let mut gobs = GOB_BLOCKS_IN_Y;
        while height <= (gobs >> 1) * GOB_ROWS as i64 && gobs != 1 {
            gobs >>= 1;
        }
        let width_in_gobs = div_up(width * self.bytes_per_pixel, GOB_ROW_BYTES as i64);
        div_up(div_up(height, GOB_ROWS as i64), gobs) * width_in_gobs * gobs * GOB_BYTES as i64
    }

    fn row(&self, y: i64) -> i64 {
        let gob_row = y / GOB_ROWS as i64;
        (gob_row >> 1) * self.rob_size
            + (gob_row & 1) * GOB_BYTES as i64
            + (((y & 7) >> 1) << 6)
            + ((y & 1) << 4)
    }

    /// Offset of byte column `x` within its row.
    fn column(x: i64) -> i64 {
        ((x / GOB_ROW_BYTES as i64) << 10)
            + (((x & 0x3f) >> 5) << 8)
            + (((x & 0x1f) >> 4) << 5)
            + (x & 0xf)
    }

    fn row_bytes(&self) -> i64 {
        self.width * self.bytes_per_pixel
    }

    /// Bytes from the plane's address that the conversion touches: the sized
    /// span, or more for short planes. Spans larger than `i32::MAX` bytes are
    /// rejected.
    pub(crate) fn span(&self) -> Result<usize, NvdecError> {
        let mut span = self.size();
        if self.height > 0 && self.row_bytes() > 0 {
            let last = (self.row_bytes() - 1) & !15;
            let end = self.row(self.height - 1) + Self::column(last) + (self.row_bytes() - last);
            span = span.max(end);
        }
        if span > i64::from(i32::MAX) {
            return Err(NvdecError::InvalidSurfaceSize);
        }
        Ok(span as usize)
    }

    /// Visits the plane in ascending block-linear offset order: each GOB that
    /// lies wholly inside the plane as one [`Piece::Gob`], and the 16-byte
    /// segments of the plane's edge GOBs as [`Piece::Segment`]s, each
    /// contiguous in both layouts. GOBs are Tegra GOBs, as
    /// [`row`](Self::row) and [`column`](Self::column) compute.
    pub(crate) fn pieces(&self, mut visit: impl FnMut(Piece)) {
        let row_bytes = self.row_bytes().max(0) as usize;
        let height = self.height.max(0) as usize;
        let gobs_in_y = GOB_BLOCKS_IN_Y as usize;
        let block_height = GOB_ROWS * gobs_in_y;
        let rob_size = self.rob_size as usize;
        for block_row in 0..height.div_ceil(block_height) {
            for gob_column in 0..row_bytes.div_ceil(GOB_ROW_BYTES) {
                for gob in 0..gobs_in_y {
                    let base =
                        block_row * rob_size + gob_column * GOB_BYTES * gobs_in_y + gob * GOB_BYTES;
                    let top = block_row * block_height + gob * GOB_ROWS;
                    let left = gob_column * GOB_ROW_BYTES;
                    if top + GOB_ROWS <= height && left + GOB_ROW_BYTES <= row_bytes {
                        visit(Piece::Gob { top, left, base });
                        continue;
                    }
                    gob_segments(top, left, base, |y, x, offset| {
                        if y < height && x < row_bytes {
                            visit(Piece::Segment {
                                y,
                                x,
                                offset,
                                len: (row_bytes - x).min(SEGMENT_BYTES),
                            });
                        }
                    });
                }
            }
        }
    }
}

/// One part of a plane in block-linear order, as [`PlaneLayout::pieces`]
/// visits it.
#[derive(Clone, Copy)]
pub(crate) enum Piece {
    /// A whole GOB: 8 rows of 64 bytes from row `top`, byte column `left`, at
    /// block-linear offset `base`.
    Gob {
        top: usize,
        left: usize,
        base: usize,
    },
    /// `len` bytes of row `y` from byte column `x`, at block-linear `offset`.
    Segment {
        y: usize,
        x: usize,
        offset: usize,
        len: usize,
    },
}

/// Visits the segments of a whole GOB as `visit(row, byte column, offset)`.
pub(crate) fn gob_segments(
    top: usize,
    left: usize,
    base: usize,
    mut visit: impl FnMut(usize, usize, usize),
) {
    GobArrangement::Tegra.segments(|y, x, at| visit(top + y, left + x, base + at));
}

/// Reads `len` bytes of device memory into `buffer`, which only grows.
pub(crate) fn read_region<'a, M: DeviceMemory + ?Sized>(
    memory: &M,
    address: u64,
    len: usize,
    buffer: &'a mut Vec<u8>,
) -> Result<&'a [u8], NvdecError> {
    if let Some(more) = len.checked_sub(buffer.len()) {
        buffer
            .try_reserve_exact(more)
            .map_err(|_| NvdecError::OutOfMemory)?;
        buffer.resize(len, 0);
    }
    let region = &mut buffer[..len];
    memory.read(address, region);
    Ok(region)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_planes_reach_past_the_sized_span() {
        // 8 rows reduce the size to one GOB per block (2 GOB columns, 1 KiB),
        // but the layout keeps two, so the second GOB column starts at 1 KiB.
        // Row 7 (offset 208) ends with bytes 96-99 at 1024 + 256 in it.
        let plane = PlaneLayout::new(100, 8, 1);
        assert_eq!(plane.size(), 1024);
        assert_eq!(plane.span(), Ok(208 + 1024 + 256 + 4));
    }

    #[test]
    fn tall_planes_stay_within_the_sized_span() {
        let plane = PlaneLayout::new(100, 20, 2);
        assert_eq!(plane.size(), 2 * 4 * 1024);
        let mut end = 0;
        plane.pieces(|piece| {
            end = end.max(match piece {
                Piece::Gob { base, .. } => base + GOB_BYTES,
                Piece::Segment { offset, len, .. } => offset + len,
            })
        });
        assert!(end <= plane.size() as usize);
        assert_eq!(plane.span(), Ok(plane.size() as usize));
    }

    #[test]
    fn oversized_planes_are_rejected() {
        assert_eq!(
            PlaneLayout::new(65535, 65535, 1).span(),
            Err(NvdecError::InvalidSurfaceSize)
        );
        assert_eq!(PlaneLayout::new(0, 0, 2).span(), Ok(512));
    }
}
