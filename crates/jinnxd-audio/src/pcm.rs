use crate::{DecodeError, sample_count};
use std::ops::Range;

/// Decode one channel of little-endian interleaved PCM16 into caller storage.
///
/// `samples` addresses frames from input byte zero, with an exclusive end.
/// Returns at most output.len() samples; the unused output tail is unchanged.
/// Invalid ranges/channels, overflow and short input leave all output unchanged.
pub fn decode_pcm16(
    input: &[u8],
    samples: Range<usize>,
    channel: usize,
    channels: usize,
    output: &mut [i16],
) -> Result<usize, DecodeError> {
    decode(
        input,
        samples,
        channel,
        channels,
        output,
        |bytes: [u8; 2]| i16::from_le_bytes(bytes),
    )
}

/// Decode little-endian binary32 PCM with the same frame/channel contract as
/// [`decode_pcm16`]. Multiply by 32767 in binary32, saturate, then truncate toward
/// zero. Infinities saturate and NaN produces zero.
pub fn decode_pcm_float(
    input: &[u8],
    samples: Range<usize>,
    channel: usize,
    channels: usize,
    output: &mut [i16],
) -> Result<usize, DecodeError> {
    decode(
        input,
        samples,
        channel,
        channels,
        output,
        |bytes: [u8; 4]| (f32::from_le_bytes(bytes) * 32767.0) as i16,
    )
}

fn decode<const N: usize>(
    input: &[u8],
    samples: Range<usize>,
    channel: usize,
    channels: usize,
    output: &mut [i16],
    convert: impl Fn([u8; N]) -> i16,
) -> Result<usize, DecodeError> {
    let count = sample_count(&samples, output.len())?;
    if channels == 0 || channel >= channels {
        return Err(DecodeError::InvalidChannel);
    }
    if count == 0 {
        return Ok(0);
    }
    let stride = channels.checked_mul(N).ok_or(DecodeError::SizeOverflow)?;
    let start = samples
        .start
        .checked_mul(stride)
        .ok_or(DecodeError::SizeOverflow)?;
    let end = (samples.start + count)
        .checked_mul(stride)
        .ok_or(DecodeError::SizeOverflow)?;
    let frames = input.get(start..end).ok_or(DecodeError::InputTooShort)?;
    for (frame, sample) in frames.chunks_exact(stride).zip(output) {
        let mut bytes = [0; N];
        bytes.copy_from_slice(&frame[channel * N..(channel + 1) * N]);
        *sample = convert(bytes);
    }
    Ok(count)
}
