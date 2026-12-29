//! Expansion of packed 4- and 5-bit colour formats the host cannot sample.
//!
//! Each conversion reads a host-linear buffer as rows of `width` texels at a
//! four-byte-aligned stride and writes rows at the output format's
//! four-byte-aligned stride. One `width` applies to the whole buffer,
//! including any further mip levels, as in the recorded conversions; this
//! stays until a console comparison shows whether each level converts at its
//! own width.
//! Padded rows count only complete input rows; unpadded R4G4 conversion also
//! consumes a partial last row. Output is always twice the input length;
//! padding texels and unconsumed tail bytes are not written.

use crate::LayoutError;
use crate::extent::{mul, require};

const STRIDE_ALIGNMENT: usize = 4;

/// The conversion of a packed format the host cannot sample to one it can.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackedConversion {
    /// R4G4 bytes to R4G4B4A4 words holding the byte in their low half.
    R4G4ToR4G4B4A4,
    /// R4G4B4A4 words to RGBA8, replicating each nibble.
    R4G4B4A4ToRgba8,
    /// R5G6B5 (and B5G6R5) words to RGBA8 with the alpha channel at 255.
    R5G6B5ToRgba8,
    /// A1B5G5R5 words to RGBA8: red from bits 11-15, green from bits 6-10,
    /// blue from bits 1-5 and the alpha channel from bit 15, so bit 15 feeds
    /// both red and the alpha channel. This matches the recorded conversions
    /// and stays until a console comparison shows the hardware's bit layout.
    A1B5G5R5ToRgba8,
    /// R5G5B5A1 (and B5G5R5A1) words to RGBA8; with `force_alpha` (R5G5B5X1)
    /// the top bit is ignored and the alpha channel is 255.
    R5G5B5ToRgba8 { force_alpha: bool },
}

impl PackedConversion {
    fn texel_bytes(self) -> (usize, usize) {
        match self {
            Self::R4G4ToR4G4B4A4 => (1, 2),
            _ => (2, 4),
        }
    }

    /// Output bytes for `input_len` input bytes.
    fn converted_size(self, input_len: usize) -> Result<usize, LayoutError> {
        mul(input_len, 2)
    }

    /// Converts `data` into a new zero-initialized buffer of `converted_size`.
    pub fn convert(self, data: &[u8], width: u32) -> Result<Vec<u8>, LayoutError> {
        let size = self.converted_size(data.len())?;
        let mut output = Vec::new();
        output
            .try_reserve_exact(size)
            .map_err(|_| LayoutError::AllocationFailed)?;
        output.resize(size, 0);
        self.convert_into(data, width, &mut output)?;
        Ok(output)
    }

    /// Converts into `output`, which needs `converted_size` bytes. Bytes the
    /// conversion does not write stay unchanged. The output is validated
    /// before any write; this method allocates nothing.
    pub fn convert_into(
        self,
        data: &[u8],
        width: u32,
        output: &mut [u8],
    ) -> Result<(), LayoutError> {
        if width == 0 {
            return Err(LayoutError::InvalidGeometry);
        }
        require(output.len(), self.converted_size(data.len())?)?;
        let width = width as usize;
        let (texel, out_texel) = self.texel_bytes();
        let stride = mul(width, texel)?.next_multiple_of(STRIDE_ALIGNMENT);
        let out_stride = mul(width, out_texel)?.next_multiple_of(STRIDE_ALIGNMENT);
        if self == Self::R4G4ToR4G4B4A4 && stride == width {
            // Unpadded rows convert every input byte, including a partial last row.
            for (out, &byte) in output.chunks_exact_mut(2).zip(data) {
                out.copy_from_slice(&u16::from(byte).to_le_bytes());
            }
            return Ok(());
        }
        for (row, out_row) in data.chunks_exact(stride).zip(output.chunks_mut(out_stride)) {
            let texels = row[..width * texel].chunks_exact(texel);
            for (out, input) in out_row.chunks_exact_mut(out_texel).zip(texels) {
                let value = input
                    .iter()
                    .rev()
                    .fold(0, |value, &byte| value << 8 | u32::from(byte));
                out.copy_from_slice(&self.expand(value).to_le_bytes()[..out_texel]);
            }
        }
        Ok(())
    }

    /// Output texel for one little-endian input texel.
    fn expand(self, packed: u32) -> u32 {
        match self {
            Self::R4G4ToR4G4B4A4 => packed,
            Self::R4G4B4A4ToRgba8 => {
                let nibbles = packed & 0xf
                    | packed << 4 & 0xf00
                    | packed << 8 & 0xf_0000
                    | packed << 12 & 0xf00_0000;
                nibbles * 0x11
            }
            Self::R5G6B5ToRgba8 => {
                let mut rgba = 0xff00_0000 | packed << 3 & 0xf8 | packed << 8 & 0xf8_0000;
                rgba |= rgba >> 5 & 0x07_0007;
                rgba | packed << 5 & 0xfc00 | packed >> 1 & 0x300
            }
            Self::A1B5G5R5ToRgba8 => {
                let rgba = ((packed >> 15) * 0xff00_0000)
                    | packed >> 8 & 0xf8
                    | packed << 5 & 0xf800
                    | packed << 18 & 0xf8_0000;
                rgba | rgba >> 5 & 0x07_0707
            }
            Self::R5G5B5ToRgba8 { force_alpha } => {
                let alpha = if force_alpha { 1 } else { packed >> 15 };
                let rgba = (alpha * 0xff00_0000)
                    | packed << 3 & 0xf8
                    | packed << 6 & 0xf800
                    | packed << 9 & 0xf8_0000;
                rgba | rgba >> 5 & 0x07_0707
            }
        }
    }
}
