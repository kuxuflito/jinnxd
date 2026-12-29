//! Texel boxes of a byte range of block-linear storage, and the transfer of
//! one box's blocks. A texture whose memory maps page by page loads and binds
//! its mapped pages through them.

use crate::divide::for_each_piece;
use crate::gob::{GOB_BYTES, GOB_ROW_BYTES, GOB_ROWS};
use crate::{GobArrangement, LayoutError, MemoryLayout, MipLayout, TextureLayout, mip_gob_blocks};
use std::ops::Range;

/// A box of texels in one layer and level, clipped to the level: X, Y and Z
/// offsets and extents. A level of a 2D texture is one slice deep.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TexelRegion {
    pub layer: u32,
    pub level: u32,
    pub offset: [u32; 3],
    pub extent: [u32; 3],
}

/// A 2D block-linear surface of one GOB in Z that lies in a texture's
/// bytes, as a copy engine addresses it.
#[derive(Clone, Copy, Debug)]
pub struct BlockSurface {
    /// The texture byte the surface starts at.
    pub offset: usize,
    pub width_bytes: usize,
    /// Rows of the surface's blocks.
    pub height: u32,
    /// GOB rows per GOB block, before the reduction for the surface's height.
    pub gob_blocks_y: u32,
    pub gob: GobArrangement,
}

/// A box of whole GOBs of one level: GOB columns, GOB rows and slices.
struct GobBox {
    columns: Range<usize>,
    rows: Range<usize>,
    slices: Range<usize>,
}

impl TextureLayout {
    /// The boxes of every layer and level whose bytes all lie in the texture
    /// bytes `range`, in byte order. A box is a set of whole GOBs; at most
    /// nine cover the part of `range` in one level. Bytes of a GOB that
    /// `range` holds only in part, and the padding between levels and layers,
    /// belong to no box. Only block-linear storage with a GOB row of whole
    /// blocks has boxes.
    pub fn texel_regions(
        &self,
        range: Range<usize>,
    ) -> Result<impl Iterator<Item = TexelRegion> + '_, LayoutError> {
        self.require_regions()?;
        let range = range.start..range.end.min(self.guest_size());
        let stride = self.layer_stride().max(1);
        let layers =
            (range.start / stride)..range.end.div_ceil(stride).min(self.desc.layers as usize);
        Ok(layers.flat_map(move |layer| {
            let base = layer * stride;
            self.mips.iter().zip(0u32..).flat_map(move |(mip, level)| {
                let start = base + mip.guest_offset;
                let local = range.start.max(start).saturating_sub(start)
                    ..range.end.min(start + mip.guest_size).saturating_sub(start);
                gob_boxes(mip, local)
                    .filter_map(move |gobs| self.texel_region(mip, layer as u32, level, gobs))
            })
        }))
    }

    /// Whether the texture bytes `a..a + len` and `b..b + len` hold texel rectangles of equal
    /// extent at the same GOB positions, so that a copy of any part of one onto the same part of
    /// the other moves whole rectangles. That holds when both lie at the same byte of their
    /// layers, or in one level at byte offsets that differ by whole rows of GOB blocks, clear of
    /// the level's end and of a last block row the level's height cuts short. Storage without
    /// texel rectangles holds them only at the same byte of a layer.
    ///
    /// The range returned with the answer is a window of layer-local bytes over which other
    /// pairs whose layer-local offsets differ by the same signed delta get the same answer: when
    /// the answer is true, every such pair whose two byte ranges lie in the window; when it is
    /// false, every such pair whose two starts lie in the window. An empty window covers no
    /// other pair.
    pub fn texel_positions_window(&self, a: usize, b: usize, len: usize) -> (bool, Range<usize>) {
        let (a, b) = match self.layer_stride() {
            0 => (a, b),
            stride => (a % stride, b % stride),
        };
        if a == b {
            return (true, 0..0);
        }
        if self.require_regions().is_err() || self.is_3d() {
            return (false, 0..usize::MAX);
        }
        let level = |at: usize| {
            self.mips
                .iter()
                .position(|mip| (mip.guest_offset..mip.guest_offset + mip.guest_size).contains(&at))
        };
        let (Some(level), Some(other)) = (level(a), level(b)) else {
            return (false, 0..0);
        };
        if level != other {
            return (false, 0..0);
        }
        let mip = &self.mips[level];
        if mip.row_of_gobs == 0 || !a.abs_diff(b).is_multiple_of(mip.row_of_gobs) {
            return (false, mip.guest_offset..mip.guest_offset + mip.guest_size);
        }
        // `texel_region` clips a block row to the level's texel height, so only block rows
        // whose texels the height holds in full give equal extents at every shift.
        let texel_rows_per_block = mip.gob_blocks_y * GOB_ROWS as u32 * self.desc.block_height;
        let height = (self.desc.height >> level).max(1);
        let whole_block_rows = (height / texel_rows_per_block) as usize;
        let end = mip.guest_offset + mip.guest_size.min(whole_block_rows * mip.row_of_gobs);
        if a.max(b).saturating_add(len) <= end {
            (true, mip.guest_offset..end)
        } else {
            (false, 0..0)
        }
    }

    /// The texels of the blocks `blocks` (column, row, columns, rows) of
    /// `surface`, when the surface addresses one level of one layer of the
    /// texture as the texture does: it starts at a row of GOB blocks of the
    /// level, with the level's GOB columns, GOB rows per block and GOB
    /// arrangement, and its blocks are the texture's blocks in size. None
    /// otherwise, or when the blocks pass the level's edge.
    pub fn surface_region(
        &self,
        surface: BlockSurface,
        bytes_per_block: u32,
        blocks: [u32; 4],
    ) -> Option<TexelRegion> {
        self.require_regions().ok()?;
        let MemoryLayout::BlockLinear { gob, .. } = self.desc.memory_layout else {
            return None;
        };
        if self.is_3d() || gob != surface.gob || bytes_per_block != self.desc.bytes_per_block {
            return None;
        }
        let stride = self.layer_stride().max(1);
        let layer = surface.offset / stride;
        let within = surface.offset % stride;
        let (level, mip) = (0u32..).zip(&self.mips).find(|(_, mip)| {
            (mip.guest_offset..mip.guest_offset + mip.guest_size).contains(&within)
        })?;
        let inner = within - mip.guest_offset;
        let gob_blocks_y = mip_gob_blocks(surface.height, 1, 1, surface.gob_blocks_y, 1, 0).0;
        let column = mip.gob_blocks_y as usize;
        if layer >= self.desc.layers as usize
            || gob_blocks_y != mip.gob_blocks_y
            || surface.width_bytes.div_ceil(GOB_ROW_BYTES) != mip.row_of_gobs / GOB_BYTES / column
            || !inner.is_multiple_of(mip.row_of_gobs)
        {
            return None;
        }
        let first_row = (inner / mip.row_of_gobs * column) as u32 * GOB_ROWS as u32;
        let [x, y, width, height] = blocks;
        let rows = first_row.checked_add(y)?..first_row.checked_add(y)?.checked_add(height)?;
        let columns = x..x.checked_add(width)?;
        if columns.is_empty()
            || rows.is_empty()
            || columns.end > mip.width_blocks
            || rows.end > mip.height_blocks
        {
            return None;
        }
        let d = &self.desc;
        let size = [(d.width >> level).max(1), (d.height >> level).max(1)];
        let offset = [columns.start * d.block_width, rows.start * d.block_height];
        let end = [
            (columns.end * d.block_width).min(size[0]),
            (rows.end * d.block_height).min(size[1]),
        ];
        Some(TexelRegion {
            layer: layer as u32,
            level,
            offset: [offset[0], offset[1], 0],
            extent: [end[0] - offset[0], end[1] - offset[1], 1],
        })
    }

    /// Byte span from the first through the last GOB touched by a block copy.
    pub fn enclosing_gobs(&self, region: TexelRegion) -> Result<Range<usize>, LayoutError> {
        self.require_regions()?;
        let mip = self.select(region.level, region.layer, 0)?;
        let (x, y) = self.region_blocks(region);
        let z = region_slices(region);
        if x.is_empty()
            || y.is_empty()
            || z.is_empty()
            || x.end > mip.width_blocks as usize
            || y.end > mip.height_blocks
            || z.end > mip.depth
        {
            return Err(LayoutError::CoordinateOutOfRange);
        }
        // A byte's offset rises with slab, block row, column, slice in its
        // block, GOB row and place in its GOB, so the first and last texels
        // bound the box's bytes.
        let bytes = self.desc.bytes_per_block as usize;
        let start =
            self.byte_offset_unchecked(mip, region.layer, x.start * bytes, y.start, z.start);
        let last =
            self.byte_offset_unchecked(mip, region.layer, x.end * bytes - 1, y.end - 1, z.end - 1);
        Ok(start / GOB_BYTES * GOB_BYTES
            ..(last + 1)
                .next_multiple_of(GOB_BYTES)
                .min(self.guest_size()))
    }

    /// The texture bytes from the first row of GOB blocks that holds `region`
    /// in its first slab of GOB blocks to the last one in its last slab.
    pub fn region_bytes(&self, region: TexelRegion) -> Result<Range<usize>, LayoutError> {
        self.require_regions()?;
        let mip = self.select(region.level, region.layer, 0)?;
        let (_, rows) = self.region_blocks(region);
        let slices = region_slices(region);
        if slices.is_empty() {
            return Err(LayoutError::CoordinateOutOfRange);
        }
        let rows_per_block = mip.gob_blocks_y * GOB_ROWS as u32;
        let slab = |z: u32| (z / mip.gob_blocks_z) as usize * mip.slice_of_gobs;
        let start = region.layer as usize * self.layer_stride() + mip.guest_offset;
        Ok(
            start + slab(slices.start) + (rows.start / rows_per_block) as usize * mip.row_of_gobs
                ..start
                    + (slab(slices.end - 1)
                        + rows.end.div_ceil(rows_per_block) as usize * mip.row_of_gobs)
                        .min(mip.guest_size),
        )
    }

    /// Copies the blocks of `region`, one of [`texel_regions`](Self::texel_regions),
    /// into `host` row by row and slice by slice with no padding. `guest` holds the texture
    /// bytes from `guest_offset` and covers the region's bytes. A region of
    /// [`DIVIDE_BYTES`](crate::DIVIDE_BYTES) or more divides its rows among
    /// threads started for it; a smaller one allocates nothing.
    pub fn linearize_region(
        &self,
        region: TexelRegion,
        guest_offset: usize,
        guest: &[u8],
        host: &mut [u8],
    ) -> Result<(), LayoutError> {
        self.require_regions()?;
        let MemoryLayout::BlockLinear { gob, .. } = self.desc.memory_layout else {
            return Err(LayoutError::UnsupportedGeometry);
        };
        let mip = self.select(region.level, region.layer, 0)?;
        let (columns, rows) = self.region_blocks(region);
        let slices = region_slices(region);
        if columns.end > mip.width_blocks as usize
            || rows.end > mip.height_blocks
            || slices.end > mip.depth
        {
            return Err(LayoutError::CoordinateOutOfRange);
        }
        let bpp = self.desc.bytes_per_block as usize;
        let row_bytes = columns.len() * bpp;
        let required = self.region_size(region);
        if host.len() < required {
            return Err(LayoutError::BufferTooSmall {
                required,
                actual: host.len(),
            });
        }
        if row_bytes == 0 {
            return Ok(());
        }
        let first = columns.start * bpp;
        let height = rows.len();
        // Host row `n` is row `n % height` of slice `n / height`.
        let guest_row = |n: usize| {
            let (z, y) = (
                slices.start + (n / height) as u32,
                rows.start + (n % height) as u32,
            );
            self.guest_row(mip, gob, (region.layer, z, y))
        };
        // A row's bytes rise with its columns, so its first and last bytes
        // bound it.
        let count = height * slices.len();
        for n in 0..count {
            let row = guest_row(n);
            if row.offset(first) < guest_offset
                || row.offset(first + row_bytes - 1) - guest_offset >= guest.len()
            {
                return Err(LayoutError::CoordinateOutOfRange);
            }
        }
        let host = &mut host[..required];
        for_each_piece(host, row_bytes, |first_row, piece| {
            for (n, host_row) in (first_row..).zip(piece.chunks_exact_mut(row_bytes)) {
                guest_row(n).for_each_span(first, row_bytes, |byte, at, length| {
                    let source = byte - guest_offset;
                    host_row[at..at + length].copy_from_slice(&guest[source..source + length]);
                });
            }
        });
        Ok(())
    }

    /// Updates a rectangle of guest blocks from tightly packed native blocks, preserving
    /// row padding and any bytes of the page outside the rectangle.
    pub fn swizzle_region(
        &self,
        region: TexelRegion,
        guest_offset: usize,
        host: &[u8],
        guest: &mut [u8],
    ) -> Result<(), LayoutError> {
        self.require_regions()?;
        let MemoryLayout::BlockLinear { gob, .. } = self.desc.memory_layout else {
            return Err(LayoutError::UnsupportedGeometry);
        };
        let mip = self.select(region.level, region.layer, 0)?;
        let (columns, rows) = self.region_blocks(region);
        let slices = region_slices(region);
        let bpp = self.desc.bytes_per_block as usize;
        let width = columns.len() * bpp;
        if columns.end > mip.width_blocks as usize
            || rows.end > mip.height_blocks
            || slices.end > mip.depth
            || host.len() != self.region_size(region)
        {
            return Err(LayoutError::CoordinateOutOfRange);
        }
        if width == 0 {
            return Ok(());
        }
        let first = columns.start * bpp;
        let places = slices.flat_map(|z| rows.clone().map(move |y| (z, y)));
        for ((z, y), source) in places.zip(host.chunks_exact(width)) {
            let row = self.guest_row(mip, gob, (region.layer, z, y));
            if row.offset(first) < guest_offset
                || row.offset(first + width - 1) - guest_offset >= guest.len()
            {
                return Err(LayoutError::CoordinateOutOfRange);
            }
            row.for_each_span(first, width, |byte, at, length| {
                let dst = byte - guest_offset;
                guest[dst..dst + length].copy_from_slice(&source[at..at + length]);
            });
        }
        Ok(())
    }

    /// The bytes [`linearize_region`](Self::linearize_region) writes for
    /// `region`.
    pub fn region_size(&self, region: TexelRegion) -> usize {
        let (columns, rows) = self.region_blocks(region);
        columns.len()
            * rows.len()
            * region_slices(region).len()
            * self.desc.bytes_per_block as usize
    }

    fn require_regions(&self) -> Result<(), LayoutError> {
        let bpp = self.desc.bytes_per_block as usize;
        if !matches!(self.desc.memory_layout, MemoryLayout::BlockLinear { .. })
            || !GOB_ROW_BYTES.is_multiple_of(bpp)
        {
            return Err(LayoutError::UnsupportedGeometry);
        }
        Ok(())
    }

    /// The block columns and rows of `region`.
    fn region_blocks(&self, region: TexelRegion) -> (Range<usize>, Range<u32>) {
        let [width, height] = [self.desc.block_width, self.desc.block_height];
        let columns =
            region.offset[0] / width..(region.offset[0] + region.extent[0]).div_ceil(width);
        let rows =
            region.offset[1] / height..(region.offset[1] + region.extent[1]).div_ceil(height);
        (columns.start as usize..columns.end as usize, rows)
    }

    /// The texels of `gobs` in `level` of `layer`, or None when they lie in
    /// the padding past the level's blocks.
    fn texel_region(
        &self,
        mip: &MipLayout,
        layer: u32,
        level: u32,
        gobs: GobBox,
    ) -> Option<TexelRegion> {
        let blocks_per_column = GOB_ROW_BYTES / self.desc.bytes_per_block as usize;
        let columns = (gobs.columns.start * blocks_per_column) as u32
            ..((gobs.columns.end * blocks_per_column) as u32).min(mip.width_blocks);
        let rows = gobs.rows.start as u32 * GOB_ROWS as u32
            ..(gobs.rows.end as u32 * GOB_ROWS as u32).min(mip.height_blocks);
        let slices = gobs.slices.start as u32..(gobs.slices.end as u32).min(mip.depth);
        if columns.is_empty() || rows.is_empty() || slices.is_empty() {
            return None;
        }
        let d = &self.desc;
        let size = [(d.width >> level).max(1), (d.height >> level).max(1)];
        let offset = [
            columns.start * d.block_width,
            rows.start * d.block_height,
            slices.start,
        ];
        let end = [
            (columns.end * d.block_width).min(size[0]),
            (rows.end * d.block_height).min(size[1]),
            slices.end,
        ];
        Some(TexelRegion {
            layer,
            level,
            offset,
            extent: std::array::from_fn(|axis| end[axis] - offset[axis]),
        })
    }
}

/// The slices of `region`.
fn region_slices(region: TexelRegion) -> Range<u32> {
    region.offset[2]..region.offset[2] + region.extent[2]
}

/// The boxes of the whole GOBs in bytes `range` of `mip`, relative to the
/// level's first byte. GOBs run down a GOB column of a GOB block first, then
/// through the block's slices, then across the block row, then down the block
/// rows of a slab, then through the slabs.
fn gob_boxes(mip: &MipLayout, range: Range<usize>) -> impl Iterator<Item = GobBox> {
    let column = mip.gob_blocks_y as usize;
    let depth = mip.gob_blocks_z as usize;
    let block = column * depth;
    let row = mip.row_of_gobs / GOB_BYTES;
    let slab = mip.slice_of_gobs / GOB_BYTES;
    let width = row / block.max(1);
    let rows = slab / row.max(1);
    let mut next = range.start.div_ceil(GOB_BYTES);
    let end = range.end / GOB_BYTES;
    std::iter::from_fn(move || {
        if next >= end || row == 0 {
            return None;
        }
        let (slab_index, in_slab) = (next / slab, next % slab);
        let (block_row, in_row) = (in_slab / row, in_slab % row);
        let (first_column, in_block) = (in_row / block, in_row % block);
        let (first_slice, first_gob) = (in_block / column, in_block % column);
        let top = block_row * column;
        let front = slab_index * depth;
        let left = end - next;
        let (gobs, count) = if first_gob != 0 || left < column {
            // The rest of one GOB column in one slice.
            let count = (column - first_gob).min(left);
            let z = front + first_slice;
            let gobs = GobBox {
                columns: first_column..first_column + 1,
                rows: top + first_gob..top + first_gob + count,
                slices: z..z + 1,
            };
            (gobs, count)
        } else if first_slice != 0 || left < block {
            // Whole GOB columns of one block in successive slices.
            let count = (depth - first_slice).min(left / column);
            let z = front + first_slice;
            let gobs = GobBox {
                columns: first_column..first_column + 1,
                rows: top..top + column,
                slices: z..z + count,
            };
            (gobs, count * column)
        } else if first_column != 0 || left < row {
            // Whole blocks to the end of the block row, or to the range's end.
            let count = (width - first_column).min(left / block);
            let gobs = GobBox {
                columns: first_column..first_column + count,
                rows: top..top + column,
                slices: front..front + depth,
            };
            (gobs, count * block)
        } else if block_row != 0 || left < slab {
            // Whole block rows to the end of the slab.
            let count = (rows - block_row).min(left / row);
            let gobs = GobBox {
                columns: 0..width,
                rows: top..top + count * column,
                slices: front..front + depth,
            };
            (gobs, count * row)
        } else {
            // Whole slabs.
            let count = left / slab;
            let gobs = GobBox {
                columns: 0..width,
                rows: 0..rows * column,
                slices: front..front + count * depth,
            };
            (gobs, count * slab)
        };
        next += count;
        Some(gobs)
    })
}

#[cfg(test)]
#[path = "region_tests.rs"]
mod tests;
