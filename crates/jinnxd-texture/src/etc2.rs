//! ETC2 fallback decoding using native block decoders.
//!
//! Buffers are mip-major, then layer-major, then depth-major, with cropped
//! edge blocks and tightly packed RGBA8 output. sRGB sampling belongs to the
//! caller; decoding preserves the encoded channel values.

use crate::LayoutError;
use crate::extent::{TextureExtent, level_extent, mul, require, sum_levels};

const BLOCK_SIZE: usize = 4;
const TEXEL_BYTES: usize = 4;

/// An ETC2 format, decoded to RGBA8.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Etc2Format {
    /// RGB8 with the alpha channel at 255.
    Rgb,
    /// RGB8 with an EAC alpha block before each colour block.
    Rgba,
    /// RGB8 with punch-through alpha: transparent texels decode to zero.
    PunchThrough,
}

impl Etc2Format {
    /// Bytes per compressed 4x4 block.
    pub fn block_bytes(self) -> usize {
        match self {
            Self::Rgba => 16,
            Self::Rgb | Self::PunchThrough => 8,
        }
    }

    /// Compressed input bytes consumed for `extent`.
    fn encoded_size(self, extent: TextureExtent) -> Result<usize, LayoutError> {
        sum_levels(extent, |w, h| {
            mul(
                mul(w.div_ceil(BLOCK_SIZE), h.div_ceil(BLOCK_SIZE))?,
                self.block_bytes(),
            )
        })
    }

    /// Decoded RGBA8 output bytes for `extent`.
    fn decoded_size(self, extent: TextureExtent) -> Result<usize, LayoutError> {
        sum_levels(extent, |w, h| mul(mul(w, h)?, TEXEL_BYTES))
    }

    /// Decodes `extent` into a new buffer of `decoded_size` bytes.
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

    /// Decodes into `output`, which needs `decoded_size` bytes. Bytes past
    /// `decoded_size` stay unchanged. Both buffers are validated before any
    /// write; this method allocates nothing.
    pub fn decode_into(
        self,
        extent: TextureExtent,
        data: &[u8],
        output: &mut [u8],
    ) -> Result<(), LayoutError> {
        require(data.len(), self.encoded_size(extent)?)?;
        require(output.len(), self.decoded_size(extent)?)?;
        let (mut input, mut output) = (data, output);
        for level in 0..extent.levels {
            let (w, h, d) = level_extent(extent, level);
            let slice_input = w.div_ceil(BLOCK_SIZE) * h.div_ceil(BLOCK_SIZE) * self.block_bytes();
            for _ in 0..extent.layers as usize * d {
                let (slice, rest) = output.split_at_mut(w * h * TEXEL_BYTES);
                self.decode_slice(&input[..slice_input], w, h, slice);
                input = &input[slice_input..];
                output = rest;
            }
        }
        Ok(())
    }

    /// Decodes one `w` x `h` slice. Slices and block rows are independent, so
    /// callers may split work along either.
    fn decode_slice(self, input: &[u8], w: usize, h: usize, output: &mut [u8]) {
        let mut blocks = input.chunks_exact(self.block_bytes());
        for y in (0..h).step_by(BLOCK_SIZE) {
            let rows = (h - y).min(BLOCK_SIZE);
            for x in (0..w).step_by(BLOCK_SIZE) {
                let columns = (w - x).min(BLOCK_SIZE);
                // The caller sizes `input` to the slice's blocks.
                let tile = self.decode_block(blocks.next().unwrap());
                for row in 0..rows {
                    let start = ((y + row) * w + x) * TEXEL_BYTES;
                    let texels = &tile[row * BLOCK_SIZE..row * BLOCK_SIZE + columns];
                    for (out, texel) in output[start..start + columns * TEXEL_BYTES]
                        .chunks_exact_mut(TEXEL_BYTES)
                        .zip(texels)
                    {
                        out.copy_from_slice(&texel.to_le_bytes());
                    }
                }
            }
        }
    }

    /// Texels of one block in row-major order, as little-endian RGBA words.
    fn decode_block(self, block: &[u8]) -> [u32; 16] {
        let mut tile = [0; 16];
        match self {
            Self::Rgb => texture2ddecoder::decode_etc2_rgb_block(block, &mut tile),
            Self::Rgba => texture2ddecoder::decode_etc2_rgba8_block(block, &mut tile),
            Self::PunchThrough => texture2ddecoder::decode_etc2_rgba1_block(block, &mut tile),
        }
        tile.map(|texel| {
            // The decoder returns BGRA and keeps RGB under a zero alpha channel;
            // a transparent punch-through texel is black, as the format
            // specifies.
            let [b, g, r, a] = texel.to_le_bytes();
            if a == 0 && self == Self::PunchThrough {
                0
            } else {
                u32::from_le_bytes([r, g, b, a])
            }
        })
    }
}
