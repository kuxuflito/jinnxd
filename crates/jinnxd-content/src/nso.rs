use std::{fmt, io, io::Read};

use ruzstd::decoding::{
    BlockDecodingStrategy, FrameDecoder, FrameFormat, errors::FrameDecoderError,
};
use sha2::{Digest, Sha256};

use crate::{ContentError, ExecutableImage, SegmentKind, allocate_image, range, source, word};

/// Header flag that selects ZBIC instead of LZ4 for the compressed segments.
const ZBIC_FLAG: u32 = 1 << 7;
/// Bytes decoded per step before they are copied to the segment; the decoder
/// also keeps its window buffered.
const ZBIC_DECODE_STEP: usize = 1024 * 1024;

/// Decodes NSO segments. `max_image_size` bounds the program allocation only;
/// BSS is described but not allocated. Segment compression and hash flags are
/// independent, and hashes cover decoded bytes.
pub fn parse_nso(bytes: &[u8], max_image_size: u32) -> Result<ExecutableImage, ContentError> {
    if bytes.len() < 0x100 {
        return Err(ContentError::Truncated);
    }
    if &bytes[..4] != b"NSO0" {
        return Err(ContentError::InvalidMagic);
    }
    let flags = word(bytes, 0x0c);
    let mut segments = [0..0, 0..0, 0..0];
    let mut inputs = [&[][..]; 3];
    for (index, segment) in segments.iter_mut().enumerate() {
        let header = 0x10 + index * 0x10;
        let size = word(bytes, header + 8);
        *segment = range(word(bytes, header + 4), size)?;
        let stored_size = if flags & (1 << index) != 0 {
            let compressed_size = word(bytes, 0x60 + index * 4);
            if compressed_size > size {
                return Err(ContentError::InvalidCompression);
            }
            compressed_size
        } else {
            size
        };
        inputs[index] = source(bytes, word(bytes, header), stored_size)?;
    }
    let mut image = allocate_image(
        segments[2].end,
        max_image_size,
        segments,
        word(bytes, 0x3c),
        &bytes[0x40..0x60],
        None,
    )?;
    let mut zbic = (flags & ZBIC_FLAG != 0).then(|| FrameDecoder::with_format(FrameFormat::Zbic));
    for kind in SegmentKind::ALL {
        let index = kind as usize;
        let segment = &image.segments[index];
        let output = &mut image.program[segment.start as usize..segment.end as usize];
        if flags & (1 << index) == 0 {
            output.copy_from_slice(inputs[index]);
        } else if let Some(decoder) = &mut zbic {
            decode_zbic(decoder, inputs[index], output)
                .map_err(|error| ContentError::Zbic(kind, error))?;
        } else {
            let written = lz4_flex::block::decompress_into(inputs[index], output)
                .map_err(|_| ContentError::InvalidCompression)?;
            if written != output.len() {
                return Err(ContentError::InvalidCompression);
            }
        }
        if flags & (8 << index) != 0 {
            let expected = &bytes[0xa0 + index * 32..0xc0 + index * 32];
            if Sha256::digest(&*output).as_slice() != expected {
                return Err(ContentError::HashMismatch(kind));
            }
        }
    }
    Ok(image)
}

/// Why a ZBIC-compressed segment failed to decode.
#[derive(Debug)]
pub enum ZbicError {
    /// The frame is malformed.
    Frame(FrameDecoderError),
    /// Decoded bytes could not be taken from the decoder.
    Drain(io::Error),
    /// The frame declares a decoded size other than the segment's.
    ContentSize { declared: u64, segment: usize },
    /// The frame decodes to a size other than the one it declares.
    DecodedSize,
    /// Bytes follow the frame within the segment's stored size.
    TrailingInput { bytes: usize },
    /// The decoded data does not match the frame's content checksum.
    Checksum { stored: u32, calculated: u32 },
}

impl fmt::Display for ZbicError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Frame(error) => write!(f, "invalid ZBIC frame: {error}"),
            Self::Drain(error) => write!(f, "cannot read decoded ZBIC data: {error}"),
            Self::ContentSize { declared, segment } => write!(
                f,
                "ZBIC frame declares {declared} bytes for a {segment}-byte segment"
            ),
            Self::DecodedSize => f.write_str("ZBIC frame decodes to a size other than it declares"),
            Self::TrailingInput { bytes } => {
                write!(f, "{bytes} bytes follow the ZBIC frame in the segment")
            }
            Self::Checksum { stored, calculated } => write!(
                f,
                "ZBIC content checksum {calculated:#010x} does not match the stored {stored:#010x}"
            ),
        }
    }
}

// Display carries the decoder's error, as `ContentError` and its callers
// show errors without walking sources.
impl std::error::Error for ZbicError {}

/// Decodes a segment stored as one ZBIC frame that fills `input` and declares
/// the segment's decoded size. `decoder` keeps its buffers between segments.
fn decode_zbic(
    decoder: &mut FrameDecoder,
    mut input: &[u8],
    output: &mut [u8],
) -> Result<(), ZbicError> {
    decoder.init(&mut input).map_err(ZbicError::Frame)?;
    if decoder.content_size() != output.len() as u64 {
        return Err(ZbicError::ContentSize {
            declared: decoder.content_size(),
            segment: output.len(),
        });
    }
    let mut written = 0;
    while !decoder.is_finished() {
        decoder
            .decode_blocks(
                &mut input,
                BlockDecodingStrategy::UptoBytes(ZBIC_DECODE_STEP),
            )
            .map_err(ZbicError::Frame)?;
        written += decoder
            .read(&mut output[written..])
            .map_err(ZbicError::Drain)?;
        if decoder.can_collect() != 0 {
            return Err(ZbicError::DecodedSize);
        }
    }
    if written != output.len() {
        return Err(ZbicError::DecodedSize);
    }
    if !input.is_empty() {
        return Err(ZbicError::TrailingInput { bytes: input.len() });
    }
    // The decoder hashes the bytes it hands out, so the whole frame is hashed
    // once it is drained.
    if let (Some(stored), Some(calculated)) = (
        decoder.get_checksum_from_data(),
        decoder.get_calculated_checksum(),
    ) && stored != calculated
    {
        return Err(ZbicError::Checksum { stored, calculated });
    }
    Ok(())
}
