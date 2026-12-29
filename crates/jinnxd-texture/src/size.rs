use crate::{MemoryLayout, TextureDescriptor};

/// Rounds `value` up to a power-of-two `alignment` by masking. The
/// non-power-of-two alignments of twelve-byte formats go through the same mask,
/// which gives the masked value rather than a multiple. This is kept so sizes
/// match the recorded size calculation; the console's alignment for these
/// formats is open.
fn align_mask(value: u32, alignment: u32) -> u32 {
    value.wrapping_add(alignment.wrapping_sub(1)) & alignment.wrapping_neg()
}

impl TextureDescriptor {
    /// Mip dimensions in blocks, padded for texture compatibility queries.
    /// Pitch widths pad to 32 bytes; block-linear dimensions pad to the mip's
    /// GOB block or sparse tile. This query does not validate storage geometry.
    /// Format block dimensions and bytes per block must be nonzero; level must be below 32.
    #[inline]
    pub fn aligned_size(&self, level: u32) -> [u32; 3] {
        let width = (self.width >> level).max(1).div_ceil(self.block_width);
        let height = (self.height >> level).max(1).div_ceil(self.block_height);
        let depth = (self.depth >> level).max(1);
        match self.memory_layout {
            MemoryLayout::Pitch { .. } => [align_mask(width, 32 / self.bytes_per_block), height, 1],
            MemoryLayout::BlockLinear {
                gob_blocks_y,
                gob_blocks_z,
                gob_blocks_x,
                ..
            } => {
                let gob_width = 64 / self.bytes_per_block;
                let alignment = if depth < gob_blocks_z
                    || width <= gob_width * gob_blocks_x
                    || height <= gob_blocks_y * 8
                {
                    gob_width
                } else {
                    gob_width * gob_blocks_x
                };
                let (gy, gz) =
                    mip_gob_blocks(height, depth, 1, gob_blocks_y, gob_blocks_z, u32::MAX);
                [
                    align_mask(width, alignment),
                    align_mask(height, gy * 8),
                    align_mask(depth, gz),
                ]
            }
        }
    }
}

/// GOB blocks in Y and Z for a mip whose height (texels) and depth are given.
/// Y halves while the mip fits in half the block; Z halves at most `level`
/// times while the given depth fits in half the block. Counts are powers of two.
/// Panics if `block_height` is zero.
pub fn mip_gob_blocks(
    height: u32,
    depth: u32,
    block_height: u32,
    mut gob_blocks_y: u32,
    mut gob_blocks_z: u32,
    level: u32,
) -> (u32, u32) {
    let height = u64::from(height.div_ceil(block_height));
    while gob_blocks_y > 1 && height <= u64::from(gob_blocks_y / 2) * 8 {
        gob_blocks_y /= 2;
    }
    let mut remaining = level;
    while remaining > 0 && gob_blocks_z > 1 && depth <= gob_blocks_z / 2 {
        gob_blocks_z /= 2;
        remaining -= 1;
    }
    (gob_blocks_y, gob_blocks_z)
}

/// The most GOBs a block holds in height (16), as a logarithm.
pub const MAX_BLOCK_HEIGHT_LOG2: u32 = 4;

/// The block height, as log2 of GOBs, that NVN picks for a 2D texture whose level 0 is `rows`
/// format blocks tall: the steps 16, 32, 64 and 128 compared with one and a half times the rows,
/// up to [`MAX_BLOCK_HEIGHT_LOG2`]. The graphics system lays out decoder images the guest
/// imports as textures with the same rule.
pub fn block_height_log2(rows: u32) -> u32 {
    match rows + rows / 2 {
        0..16 => 0,
        16..32 => 1,
        32..64 => 2,
        64..128 => 3,
        _ => MAX_BLOCK_HEIGHT_LOG2,
    }
}
