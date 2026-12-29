//! Software decoders for BC1-BC7 textures on hosts without the compressed format.
//!
//! Input is host-linear block data: levels, then layers, then depth slices, then
//! block rows. Output uses the same order with one decoded texel per texel and
//! no block padding. Decoded bytes match the recorded output of a reference
//! decoder, including its BC6H deviations from the format specification.
//! BC1-BC3 use `texpresso` and BC7 uses `bcdec_rs`, whose block output matches
//! the recording. BC4/BC5, whose signed palettes no crate matches, and BC6H
//! are decoded here.

mod bc6;
mod tables;

pub(crate) use tables::{ANCHORS, PARTITIONS};

use crate::LayoutError;
use crate::extent::{TextureExtent, level_extent, mul, require, sum_levels};

const BLOCK_SIZE: usize = 4;

/// A block-compressed format and the decoded texel layout it produces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BcFormat {
    /// RGBA8; three-colour blocks decode index 3 as transparent black.
    Bc1,
    /// RGBA8 with explicit four-bit alpha.
    Bc2,
    /// RGBA8 with interpolated alpha.
    Bc3,
    /// R8 (or R8 two's complement when signed); rows padded to four texels.
    Bc4 { signed: bool },
    /// RG8 (or RG8 two's complement when signed); rows padded to two texels.
    Bc5 { signed: bool },
    /// RGBA16 half floats with the alpha channel at 1.0.
    Bc6h { signed: bool },
    /// RGBA8.
    Bc7,
}

impl BcFormat {
    /// Bytes per compressed 4x4 block.
    pub fn block_bytes(self) -> usize {
        match self {
            Self::Bc1 | Self::Bc4 { .. } => 8,
            _ => 16,
        }
    }

    /// Bytes per decoded texel.
    pub fn texel_bytes(self) -> usize {
        match self {
            Self::Bc4 { .. } => 1,
            Self::Bc5 { .. } => 2,
            Self::Bc6h { .. } => 8,
            Self::Bc1 | Self::Bc2 | Self::Bc3 | Self::Bc7 => 4,
        }
    }

    /// Decoded row stride in texels. BC4 and BC5 rows keep a four-byte stride.
    fn row_texels(self, width: usize) -> usize {
        match self {
            Self::Bc4 { .. } => width.next_multiple_of(4),
            Self::Bc5 { .. } => width.next_multiple_of(2),
            _ => width,
        }
    }

    /// Compressed input bytes consumed for `extent`.
    pub(crate) fn encoded_size(self, extent: TextureExtent) -> Result<usize, LayoutError> {
        sum_levels(extent, |w, h| {
            mul(
                mul(w.div_ceil(BLOCK_SIZE), h.div_ceil(BLOCK_SIZE))?,
                self.block_bytes(),
            )
        })
    }

    /// Decoded output bytes for `extent`, including BC4/BC5 row padding.
    fn decoded_size(self, extent: TextureExtent) -> Result<usize, LayoutError> {
        sum_levels(extent, |w, h| {
            mul(mul(self.row_texels(w), h)?, self.texel_bytes())
        })
    }

    /// Decodes `extent` into a new zero-initialized buffer of `decoded_size`.
    pub fn decode(self, extent: TextureExtent, data: &[u8]) -> Result<Vec<u8>, LayoutError> {
        let size = self.decoded_size(extent)?;
        require(data.len(), self.encoded_size(extent)?)?;
        let mut output = Vec::new();
        output
            .try_reserve_exact(size)
            .map_err(|_| LayoutError::AllocationFailed)?;
        output.resize(size, 0);
        self.decode_into(extent, data, &mut output)?;
        Ok(output)
    }

    /// Decodes into `output`, which needs `decoded_size` bytes. BC4/BC5 row
    /// padding and bytes past `decoded_size` stay unchanged. Both buffers are
    /// validated before any write; this method allocates nothing.
    pub fn decode_into(
        self,
        extent: TextureExtent,
        data: &[u8],
        output: &mut [u8],
    ) -> Result<(), LayoutError> {
        require(data.len(), self.encoded_size(extent)?)?;
        require(output.len(), self.decoded_size(extent)?)?;
        let texel = self.texel_bytes();
        let mut blocks = data.chunks_exact(self.block_bytes());
        let mut slice_offset = 0;
        let mut tile = [0u8; BLOCK_SIZE * BLOCK_SIZE * 8];
        for level in 0..extent.levels {
            let (w, h, d) = level_extent(extent, level);
            let stride = self.row_texels(w) * texel;
            for _ in 0..extent.layers as usize * d {
                for y in (0..h).step_by(BLOCK_SIZE) {
                    let rows = (h - y).min(BLOCK_SIZE);
                    for x in (0..w).step_by(BLOCK_SIZE) {
                        let columns = (w - x).min(BLOCK_SIZE);
                        // encoded_size bounds the number of blocks taken here.
                        let block = blocks.next().unwrap();
                        self.decode_block(block, columns, rows, &mut tile);
                        for row in 0..rows {
                            let start = slice_offset + (y + row) * stride + x * texel;
                            let tile_start = row * BLOCK_SIZE * texel;
                            output[start..start + columns * texel]
                                .copy_from_slice(&tile[tile_start..tile_start + columns * texel]);
                        }
                    }
                }
                slice_offset += stride * h;
            }
        }
        Ok(())
    }

    /// Writes the texels of one block to `tile` as four rows of four texels.
    /// `columns` and `rows` give the visible part of an edge block.
    fn decode_block(self, block: &[u8], columns: usize, rows: usize, tile: &mut [u8]) {
        match self {
            Self::Bc1 | Self::Bc2 | Self::Bc3 => {
                let format = match self {
                    Self::Bc1 => texpresso::Format::Bc1,
                    Self::Bc2 => texpresso::Format::Bc2,
                    _ => texpresso::Format::Bc3,
                };
                tile[..64].copy_from_slice(format.decompress_block(block).as_flattened());
            }
            Self::Bc4 { signed } => {
                let red = read_u64(block);
                let palette = channel_palette(red, signed);
                for texel in 0..16 {
                    tile[texel] = palette[channel_index(red, texel)];
                }
            }
            Self::Bc5 { signed } => {
                let red = read_u64(block);
                let green = read_u64(&block[8..]);
                let red_palette = channel_palette(red, signed);
                let green_palette = channel_palette(green, signed);
                for texel in 0..16 {
                    tile[texel * 2] = red_palette[channel_index(red, texel)];
                    tile[texel * 2 + 1] = green_palette[channel_index(green, texel)];
                }
            }
            Self::Bc6h { signed } => bc6::decode_block(block, columns, rows, signed, tile),
            Self::Bc7 => bcdec_rs::bc7(block, tile, BLOCK_SIZE * 4),
        }
    }
}

fn read_u64(bytes: &[u8]) -> u64 {
    u64::from_le_bytes(bytes[..8].try_into().unwrap())
}

fn channel_index(block: u64, texel: usize) -> usize {
    (block >> (16 + texel * 3)) as usize & 7
}

/// Eight-entry palette from the two endpoint bytes of a BC4/BC5 channel.
/// Signed endpoints are two's complement; division truncates toward zero.
fn channel_palette(block: u64, signed: bool) -> [u8; 8] {
    let (a0, a1) = if signed {
        (block as i8 as i32, (block >> 8) as i8 as i32)
    } else {
        (block as u8 as i32, (block >> 8) as u8 as i32)
    };
    let mix = |w0: i32, w1: i32, divisor: i32| ((w0 * a0 + w1 * a1) / divisor) as u8;
    let mut palette = [a0 as u8, a1 as u8, 0, 0, 0, 0, 0, 0];
    if a0 > a1 {
        for i in 1..7 {
            palette[i + 1] = mix(7 - i as i32, i as i32, 7);
        }
    } else {
        for i in 1..5 {
            palette[i + 1] = mix(5 - i as i32, i as i32, 5);
        }
        (palette[6], palette[7]) = if signed { (0x80, 0x7f) } else { (0, 0xff) };
    }
    palette
}
