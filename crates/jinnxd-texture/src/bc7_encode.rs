//! BC7 recompression of decoded RGBA8 textures, used for ASTC textures when
//! texture recompression is enabled.
//!
//! Input is RGBA8 in the order the software decoders write it: levels, then
//! layers, then depth slices, with no row padding. Output is BC7 blocks in the
//! same order. Every block depends only on its own texels, so block rows are
//! encoded in parallel and the output does not depend on the thread count.

mod block;
mod solid;

use crate::LayoutError;
use crate::bcn::BcFormat;
use crate::extent::{TextureExtent, level_extent, mul, require, sum_levels};
use block::Tile;
use rayon::prelude::*;

const BLOCK_SIZE: usize = 4;
const BLOCK_BYTES: usize = 16;
const TEXEL_BYTES: usize = 4;

/// RGBA8 input bytes `encode_bc7` reads for `extent`.
fn bc7_source_size(extent: TextureExtent) -> Result<usize, LayoutError> {
    sum_levels(extent, |w, h| mul(mul(w, h)?, TEXEL_BYTES))
}

/// Encodes RGBA8 slices into BC7 blocks using the shared worker pool.
pub fn encode_bc7(extent: TextureExtent, data: &[u8]) -> Result<Vec<u8>, LayoutError> {
    let size = BcFormat::Bc7.encoded_size(extent)?;
    require(data.len(), bc7_source_size(extent)?)?;
    let mut output = Vec::new();
    output
        .try_reserve_exact(size)
        .map_err(|_| LayoutError::AllocationFailed)?;
    output.resize(size, 0);
    let mut input_offset = 0;
    let mut remaining = output.as_mut_slice();
    for level in 0..extent.levels {
        let (width, height, depth) = level_extent(extent, level);
        let row_bytes = width.div_ceil(BLOCK_SIZE) * BLOCK_BYTES;
        let slice_bytes = row_bytes * height.div_ceil(BLOCK_SIZE);
        for _ in 0..extent.layers as usize * depth {
            let (slice, rest) = remaining.split_at_mut(slice_bytes);
            slice
                .par_chunks_exact_mut(row_bytes)
                .enumerate()
                .for_each(|(y, out)| {
                    BlockRow {
                        slice: input_offset,
                        width,
                        height,
                        y: y * BLOCK_SIZE,
                    }
                    .encode(data, out);
                });
            remaining = rest;
            input_offset += width * height * TEXEL_BYTES;
        }
    }
    Ok(output)
}

/// One row of blocks of one slice.
#[derive(Clone, Copy)]
struct BlockRow {
    /// Offset of the slice's first texel in the input.
    slice: usize,
    width: usize,
    height: usize,
    y: usize,
}

impl BlockRow {
    fn encode(self, data: &[u8], output: &mut [u8]) {
        let rows = (self.height - self.y).min(BLOCK_SIZE);
        for (x, out) in (0..self.width)
            .step_by(BLOCK_SIZE)
            .zip(output.chunks_exact_mut(BLOCK_BYTES))
        {
            let columns = (self.width - x).min(BLOCK_SIZE);
            let mut tile = Tile {
                texels: [0; 16],
                width: columns,
                height: rows,
            };
            for row in 0..rows {
                let start = self.slice + ((self.y + row) * self.width + x) * TEXEL_BYTES;
                for (column, bytes) in data[start..start + columns * TEXEL_BYTES]
                    .chunks_exact(TEXEL_BYTES)
                    .enumerate()
                {
                    tile.texels[row * columns + column] =
                        u32::from_le_bytes(bytes.try_into().unwrap());
                }
            }
            out.copy_from_slice(&block::encode_block(&tile));
        }
    }
}
