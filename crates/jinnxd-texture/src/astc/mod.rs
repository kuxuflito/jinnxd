//! Software decoder for ASTC textures on hosts without ASTC support.
//!
//! Output matches the recorded results of a reference decoder, including the
//! deviations from the ASTC specification described in `block`; they stay
//! until a console comparison shows what the hardware samples. sRGB formats
//! decode the same way; the caller samples the result as sRGB RGBA8.
//! Blocks with more weights than the reference decoder's weight list holds
//! have no reliable recorded result. They are decoded with bounds checks until
//! a console comparison shows what the hardware samples for them.
//!
//! Input is host-linear block data: levels, then layers, then that layer's
//! blocks. Output uses the same order with four bytes per texel and no padding.
//! The slices of a 3D level decode as one image of `height * depth` rows that
//! holds `height.div_ceil(block_height) * depth` block rows, so when the
//! height is not a multiple of the footprint, blocks of later slices land at
//! rows that belong to other slices and the last block rows are discarded.

mod block;
mod ise;

use rayon::prelude::*;

use crate::LayoutError;
use crate::extent::{TextureExtent, level_extent, mul, require, sum_levels};

const BLOCK_BYTES: usize = 16;
const TEXEL_BYTES: usize = 4;
// Small textures stay on the caller; larger ones share Rayon's reusable pool.
const PARALLEL_BLOCKS: usize = 1024;
const TASK_BLOCKS: usize = 128;

/// The block footprints of the supported ASTC formats.
const FOOTPRINTS: [(u8, u8); 14] = [
    (4, 4),
    (5, 4),
    (5, 5),
    (6, 5),
    (6, 6),
    (8, 5),
    (8, 6),
    (8, 8),
    (10, 5),
    (10, 6),
    (10, 8),
    (10, 10),
    (12, 10),
    (12, 12),
];

/// A 2D ASTC block footprint, decoded to RGBA8.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AstcFormat {
    block_width: u8,
    block_height: u8,
}

impl AstcFormat {
    /// None unless the footprint is one of the supported ASTC formats, 4x4 to
    /// 12x12.
    pub fn new(block_width: u32, block_height: u32) -> Option<Self> {
        FOOTPRINTS
            .iter()
            .find(|&&(w, h)| (w as u32, h as u32) == (block_width, block_height))
            .map(|&(block_width, block_height)| Self {
                block_width,
                block_height,
            })
    }

    pub fn block_width(self) -> u32 {
        self.block_width.into()
    }

    pub fn block_height(self) -> u32 {
        self.block_height.into()
    }

    /// Compressed input bytes consumed for `extent`.
    fn encoded_size(self, extent: TextureExtent) -> Result<usize, LayoutError> {
        let (bw, bh) = (self.block_width as usize, self.block_height as usize);
        sum_levels(extent, |w, h| {
            mul(mul(w.div_ceil(bw), h.div_ceil(bh))?, BLOCK_BYTES)
        })
    }

    /// Decoded RGBA8 output bytes for `extent`.
    fn decoded_size(self, extent: TextureExtent) -> Result<usize, LayoutError> {
        sum_levels(extent, |w, h| mul(mul(w, h)?, TEXEL_BYTES))
    }

    /// Decodes `extent` into a new buffer of `decoded_size` bytes. Also returns
    /// the number of rejected blocks, which decode to transparent black.
    pub fn decode(
        self,
        extent: TextureExtent,
        data: &[u8],
    ) -> Result<(Vec<u8>, usize), LayoutError> {
        let size = self.decoded_size(extent)?;
        require(data.len(), self.encoded_size(extent)?)?;
        let mut output = Vec::new();
        output
            .try_reserve_exact(size)
            .map_err(|_| LayoutError::AllocationFailed)?;
        output.resize(size, 0);
        let rejected = self.decode_into(extent, data, &mut output)?;
        Ok((output, rejected))
    }

    /// Decodes into `output`, which needs `decoded_size` bytes, and returns the
    /// number of rejected blocks. Bytes past `decoded_size` stay unchanged. Both
    /// buffers are validated before any write. Large decodes use Rayon's shared
    /// pool; workers keep block scratch on their stacks.
    pub fn decode_into(
        self,
        extent: TextureExtent,
        data: &[u8],
        output: &mut [u8],
    ) -> Result<usize, LayoutError> {
        self.decode_into_impl(extent, data, output, true)
    }

    fn decode_into_impl(
        self,
        extent: TextureExtent,
        data: &[u8],
        output: &mut [u8],
        parallel: bool,
    ) -> Result<usize, LayoutError> {
        let input_size = self.encoded_size(extent)?;
        require(data.len(), input_size)?;
        let size = self.decoded_size(extent)?;
        require(output.len(), size)?;
        let data = &data[..input_size];
        let output = &mut output[..size];
        let parallel = parallel && input_size / BLOCK_BYTES >= PARALLEL_BLOCKS;
        if !parallel {
            return Ok(self.decode_levels(extent, data, output, None));
        }
        let rejected = std::sync::atomic::AtomicUsize::new(0);
        rayon::scope(|scope| {
            self.decode_levels(extent, data, output, Some((scope, &rejected)));
        });
        Ok(rejected.into_inner())
    }

    fn decode_levels<'scope>(
        self,
        extent: TextureExtent,
        mut data: &'scope [u8],
        mut output: &'scope mut [u8],
        parallel: Option<(
            &rayon::Scope<'scope>,
            &'scope std::sync::atomic::AtomicUsize,
        )>,
    ) -> usize {
        let (bw, bh) = (self.block_width as usize, self.block_height as usize);
        let mut rejected = 0;
        for level in 0..extent.levels {
            let (w, h, d) = level_extent(extent, level);
            let image_bytes = w * h * d * TEXEL_BYTES;
            let input_bytes = w.div_ceil(bw) * h.div_ceil(bh) * d * BLOCK_BYTES;
            let (input_level, input_rest) = data.split_at(input_bytes * extent.layers as usize);
            let (output_level, output_rest) =
                output.split_at_mut(image_bytes * extent.layers as usize);
            data = input_rest;
            output = output_rest;
            if let Some((scope, total)) = parallel {
                // All levels remain runnable until the enclosing texture scope joins.
                scope.spawn(move |_| {
                    let count = output_level
                        .par_chunks_mut(image_bytes)
                        .zip(input_level.par_chunks(input_bytes))
                        .with_min_len(TASK_BLOCKS.div_ceil(input_bytes / BLOCK_BYTES))
                        .map(|(out, input)| self.decode_image(w, input, out))
                        .sum::<usize>();
                    total.fetch_add(count, std::sync::atomic::Ordering::Relaxed);
                });
            } else {
                for (out, input) in output_level
                    .chunks_mut(image_bytes)
                    .zip(input_level.chunks(input_bytes))
                {
                    rejected += self.decode_rows(w, input, out);
                }
            }
        }
        rejected
    }

    fn decode_image(self, width: usize, data: &[u8], output: &mut [u8]) -> usize {
        let (bw, bh) = (self.block_width as usize, self.block_height as usize);
        let stride = width * TEXEL_BYTES;
        let blocks_x = width.div_ceil(bw);
        let input_row_bytes = blocks_x * BLOCK_BYTES;
        if data.len() / BLOCK_BYTES <= TASK_BLOCKS {
            return self.decode_rows(width, data, output);
        }

        // The flattened 3D layout can leave encoded rows beyond the output.
        // They still need decoding for the rejected-block count.
        let visible_input_bytes = (output.len() / stride).div_ceil(bh) * input_row_bytes;
        let (visible, discarded) = data.split_at(visible_input_bytes);
        let row_bytes = stride * bh.min(output.len() / stride);
        let written = output
            .par_chunks_mut(row_bytes)
            .zip(visible.par_chunks(input_row_bytes))
            .with_min_len(TASK_BLOCKS.div_ceil(blocks_x))
            .map(|(out, input)| {
                let mut rows = out.chunks_mut(stride);
                self.decode_strip(
                    input,
                    std::array::from_fn(|_| rows.next().unwrap_or(&mut [])),
                )
            })
            .sum::<usize>();
        written
            + discarded
                .par_chunks(TASK_BLOCKS * BLOCK_BYTES)
                .map(|input| self.decode_rows(width, input, &mut []))
                .sum::<usize>()
    }

    fn decode_strip(self, data: &[u8], mut rows: [&mut [u8]; 12]) -> usize {
        let blocks = data.len() / BLOCK_BYTES;
        let bw = self.block_width as usize;
        if blocks > TASK_BLOCKS {
            let middle = blocks / 2;
            let mut left = std::array::from_fn(|_| &mut [][..]);
            let mut right = std::array::from_fn(|_| &mut [][..]);
            // Each split lies between blocks in every nonempty texel row.
            // Owning the row slices keeps horizontal tasks disjoint without
            // exposing the rest of the image through a shared output pointer.
            for ((row, left), right) in rows.iter_mut().zip(&mut left).zip(&mut right) {
                let column = if row.is_empty() {
                    0
                } else {
                    middle * bw * TEXEL_BYTES
                };
                (*left, *right) = std::mem::take(row).split_at_mut(column);
            }
            let (first, second) = data.split_at(middle * BLOCK_BYTES);
            let (a, b) = rayon::join(
                || self.decode_strip(first, left),
                || self.decode_strip(second, right),
            );
            return a + b;
        }
        let mut texels = [[0u8; 4]; block::MAX_TEXELS];
        let mut rejected = 0;
        for (column, encoded) in data.chunks_exact(BLOCK_BYTES).enumerate() {
            let encoded = u128::from_le_bytes(encoded.try_into().unwrap());
            if !block::decode(encoded, bw, self.block_height as usize, &mut texels) {
                rejected += 1;
            }
            let x = column * bw * TEXEL_BYTES;
            for (y, row) in rows
                .iter_mut()
                .enumerate()
                .filter(|(_, row)| !row.is_empty())
            {
                let bytes = (row.len() - x).min(bw * TEXEL_BYTES);
                row[x..x + bytes].copy_from_slice(&texels[y * bw..].as_flattened()[..bytes]);
            }
        }
        rejected
    }

    fn decode_rows(self, width: usize, data: &[u8], output: &mut [u8]) -> usize {
        let (bw, bh) = (self.block_width as usize, self.block_height as usize);
        let stride = width * TEXEL_BYTES;
        let rows = output.len() / stride;
        let blocks_x = width.div_ceil(bw);
        let mut texels = [[0u8; 4]; block::MAX_TEXELS];
        let mut rejected = 0;
        for (block_row, encoded_row) in data.chunks(blocks_x * BLOCK_BYTES).enumerate() {
            let y = block_row * bh;
            let visible_rows = rows.saturating_sub(y).min(bh);
            for (column, encoded) in encoded_row.chunks_exact(BLOCK_BYTES).enumerate() {
                let encoded = u128::from_le_bytes(encoded.try_into().unwrap());
                if !block::decode(encoded, bw, bh, &mut texels) {
                    rejected += 1;
                }
                let x = column * bw;
                let columns = (width - x).min(bw);
                for row in 0..visible_rows {
                    let start = (y + row) * stride + x * TEXEL_BYTES;
                    let source = &texels[row * bw..row * bw + columns];
                    output[start..start + columns * TEXEL_BYTES]
                        .copy_from_slice(source.as_flattened());
                }
            }
        }
        rejected
    }
}

#[cfg(test)]
mod tests;
