use crate::{GobArrangement, LayoutError};

/// Byte addressing of the first depth slice of a surface, as used by the DMA,
/// 2D and inline-to-memory engines. Coordinates are pixels and may lie outside
/// the surface size; only arithmetic overflow is rejected.
///
/// Equal layouts address memory identically, so a copy between them needs no
/// conversion. Pitch layouts also compare width and height.
///
/// Only z = 0 is addressable: the copy engines' callers pass no Z coordinate.
/// Addressing other slices needs console evidence of how the engines do it.
///
/// Block-linear pixels are addressed by byte (x * bytes_per_pixel). For power-
/// of-two sizes this equals shifting x by the pixel size's trailing zeros; for
/// three-, six- and twelve-byte DMA remap pixels the two differ. The byte form
/// matches the GOB layout the console showed for twelve-byte textures, but no
/// copy-engine result is validated. A console DMA probe is required before the
/// DMA caller relies on these sizes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SurfaceLayout {
    bytes_per_pixel: u32,
    kind: Kind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Pitch {
        width: u32,
        height: u32,
        stride: i32,
    },
    BlockLinear {
        gob_blocks_y: u32,
        gob_blocks_z: u32,
        row_of_gobs: u64,
        slice_of_gobs: u64,
        gob: GobArrangement,
    },
}

/// Bytes of a GOB line that are contiguous in memory.
pub const GOB_SEGMENT: u64 = 16;

fn overflow<T>(value: Option<T>) -> Result<T, LayoutError> {
    value.ok_or(LayoutError::SizeOverflow)
}

fn check_bytes_per_pixel(bytes_per_pixel: u32) -> Result<(), LayoutError> {
    match bytes_per_pixel {
        0 => Err(LayoutError::InvalidGeometry),
        1..=16 => Ok(()),
        _ => Err(LayoutError::UnsupportedGeometry),
    }
}

impl SurfaceLayout {
    /// A negative stride addresses rows downwards from the base.
    pub fn pitch(
        width: u32,
        height: u32,
        stride: i32,
        bytes_per_pixel: u32,
    ) -> Result<Self, LayoutError> {
        check_bytes_per_pixel(bytes_per_pixel)?;
        Ok(Self {
            bytes_per_pixel,
            kind: Kind::Pitch {
                width,
                height,
                stride,
            },
        })
    }

    /// GOB counts are powers of two up to 2^15, the range of the engine
    /// registers. Width and height only size the rows and slices of GOBs.
    pub fn block_linear(
        width: u32,
        height: u32,
        gob_blocks_y: u32,
        gob_blocks_z: u32,
        bytes_per_pixel: u32,
        gob: GobArrangement,
    ) -> Result<Self, LayoutError> {
        check_bytes_per_pixel(bytes_per_pixel)?;
        if ![gob_blocks_y, gob_blocks_z]
            .iter()
            .all(|&n| n.is_power_of_two() && n <= 1 << 15)
        {
            return Err(LayoutError::InvalidGeometry);
        }
        let width_gobs = (u64::from(width) * u64::from(bytes_per_pixel)).div_ceil(64);
        let row_of_gobs = overflow(
            width_gobs.checked_mul(u64::from(gob_blocks_y) * u64::from(gob_blocks_z) * 512),
        )?;
        let slice_of_gobs = overflow(
            u64::from(height)
                .div_ceil(u64::from(gob_blocks_y) * 8)
                .checked_mul(row_of_gobs),
        )?;
        if slice_of_gobs > i64::MAX as u64 {
            return Err(LayoutError::SizeOverflow);
        }
        Ok(Self {
            bytes_per_pixel,
            kind: Kind::BlockLinear {
                gob_blocks_y,
                gob_blocks_z,
                row_of_gobs,
                slice_of_gobs,
                gob,
            },
        })
    }

    /// Offset of a pixel's first byte. Pixels of non-power-of-two size can
    /// cross a sixteen-byte GOB segment in block-linear memory; address each
    /// byte with a one-byte-per-pixel layout to copy them.
    pub fn offset(&self, x: u32, y: u32) -> Result<i64, LayoutError> {
        let x_bytes = u64::from(x) * u64::from(self.bytes_per_pixel);
        match self.kind {
            Kind::Pitch { stride, .. } => overflow(
                i64::from(y)
                    .checked_mul(i64::from(stride))
                    .and_then(|row| row.checked_add(x_bytes as i64)),
            ),
            Kind::BlockLinear { .. } => self.block_offset(x_bytes, u64::from(y)),
        }
    }

    /// The row term of [`offset`](Self::offset): `offset(x, y)` equals
    /// `row_offset(y) + column_offset(x)` whenever `offset` succeeds. Neither
    /// term checks for overflow; a caller that addresses many pixels checks the
    /// extremes of its rectangle with `offset` or `rectangle_range` first.
    pub fn row_offset(&self, y: u32) -> i64 {
        match self.kind {
            Kind::Pitch { stride, .. } => i64::from(y).wrapping_mul(i64::from(stride)),
            Kind::BlockLinear { row_of_gobs, .. } => {
                let (rows, within) = self.block_row(u64::from(y));
                rows.wrapping_mul(row_of_gobs).wrapping_add(within) as i64
            }
        }
    }

    /// The column term of [`offset`](Self::offset); see
    /// [`row_offset`](Self::row_offset).
    pub fn column_offset(&self, x: u32) -> i64 {
        let x_bytes = u64::from(x) * u64::from(self.bytes_per_pixel);
        match self.kind {
            Kind::Pitch { .. } => x_bytes as i64,
            Kind::BlockLinear { .. } => {
                let (columns, within) = self.block_column(x_bytes);
                columns
                    .wrapping_mul(self.block_of_gobs())
                    .wrapping_add(within) as i64
            }
        }
    }

    /// Bytes that follow column `x` back to back in memory within its row:
    /// unbounded for pitch layouts, the rest of the sixteen-byte GOB segment
    /// for block-linear ones.
    pub fn contiguous_bytes(&self, x: u32) -> u64 {
        match self.kind {
            Kind::Pitch { .. } => u64::MAX,
            Kind::BlockLinear { .. } => {
                let x_bytes = u64::from(x) * u64::from(self.bytes_per_pixel);
                GOB_SEGMENT - x_bytes % GOB_SEGMENT
            }
        }
    }

    /// The offset of the rectangle's first pixel and the byte count from the
    /// lowest to one past the highest byte it covers. For a negative stride the
    /// offset is that of the first row, which is the highest row in memory.
    pub fn rectangle_range(
        &self,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    ) -> Result<(i64, usize), LayoutError> {
        if width == 0 || height == 0 {
            return Err(LayoutError::InvalidGeometry);
        }
        let bpp = u64::from(self.bytes_per_pixel);
        let (x, y) = (u64::from(x), u64::from(y));
        let end_x = (x + u64::from(width)) * bpp;
        let last_y = y + u64::from(height) - 1;
        let (offset, size) = match self.kind {
            Kind::Pitch { stride, .. } => {
                let stride_bytes = u64::from(stride.unsigned_abs());
                // The range length does not depend on its starting coordinates.
                // Avoid endpoints that can overflow even when the span fits.
                let size = overflow(
                    (u64::from(height) - 1)
                        .checked_mul(stride_bytes)
                        .and_then(|rows| rows.checked_add(u64::from(width) * bpp)),
                )?;
                (self.offset(x as u32, y as u32)?, size)
            }
            Kind::BlockLinear { .. } => {
                let start = self.block_offset(x * bpp, y)?;
                // The final byte may be at i64::MAX while the unsigned span
                // still fits. Add its byte after subtracting the start.
                let last = self.block_offset(end_x - 1, last_y)? as u64;
                let size = overflow(
                    last.checked_sub(start as u64)
                        .and_then(|bytes| bytes.checked_add(1)),
                )?;
                (start, size)
            }
        };
        Ok((offset, overflow(usize::try_from(size).ok())?))
    }

    fn block_offset(&self, x: u64, y: u64) -> Result<i64, LayoutError> {
        let Kind::BlockLinear { row_of_gobs, .. } = self.kind else {
            unreachable!("pitch layouts have no GOBs");
        };
        let (rows, row_within) = self.block_row(y);
        let (columns, column_within) = self.block_column(x);
        let offset = rows
            .checked_mul(row_of_gobs)
            .and_then(|rows| rows.checked_add(columns.checked_mul(self.block_of_gobs())?))
            .and_then(|base| base.checked_add(row_within + column_within))
            .filter(|&offset| offset <= i64::MAX as u64);
        Ok(overflow(offset)? as i64)
    }

    /// Bytes in one block of GOBs.
    fn block_of_gobs(&self) -> u64 {
        let Kind::BlockLinear {
            gob_blocks_y,
            gob_blocks_z,
            ..
        } = self.kind
        else {
            unreachable!("pitch layouts have no GOBs");
        };
        u64::from(gob_blocks_y) * u64::from(gob_blocks_z) * 512
    }

    /// Row Y as whole rows of blocks and the byte offset of its line inside
    /// a block.
    fn block_row(&self, y: u64) -> (u64, u64) {
        let Kind::BlockLinear {
            gob_blocks_y, gob, ..
        } = self.kind
        else {
            unreachable!("pitch layouts have no GOBs");
        };
        let gy = u64::from(gob_blocks_y);
        let within = ((y / 8) % gy) * 512 + gob.row(y);
        (y / (8 * gy), within)
    }

    /// Byte X as whole block columns and its byte offset inside a block.
    fn block_column(&self, x: u64) -> (u64, u64) {
        let Kind::BlockLinear { gob, .. } = self.kind else {
            unreachable!("pitch layouts have no GOBs");
        };
        (x / 64, gob.column(x))
    }
}
