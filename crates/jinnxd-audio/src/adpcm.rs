use crate::{DecodeError, sample_count};
use std::ops::Range;

/// Predictor/scale and the two preceding decoded samples for one ADPCM stream.
/// Copy or restore this value explicitly when the caller changes loop history.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AdpcmContext {
    pub pred_scale: i16,
    /// Most recently decoded saturated sample.
    pub history0: i16,
    /// Sample immediately preceding history0.
    pub history1: i16,
}

impl AdpcmContext {
    /// Read the guest's six-byte little-endian loop context without alignment requirements.
    pub fn from_le_bytes(bytes: [u8; 6]) -> Self {
        Self {
            pred_scale: i16::from_le_bytes([bytes[0], bytes[1]]),
            history0: i16::from_le_bytes([bytes[2], bytes[3]]),
            history1: i16::from_le_bytes([bytes[4], bytes[5]]),
        }
    }
}

/// Decode Nintendo DSP ADPCM from an absolute sample range with an exclusive end.
///
/// Returns at most output.len() samples, leaving its tail unchanged. At a
/// mid-frame start, context must describe the sample immediately before start;
/// the decoder does not replay skipped samples. At frame boundaries it reads
/// the header from input. Missing coefficient entries contribute zero.
///
/// All required bytes are checked before writing output or context. Errors and
/// empty decodes preserve both. Successful nonempty calls retain the active
/// header in the low byte of pred_scale and clear its high byte.
pub fn decode_adpcm(
    input: &[u8],
    samples: Range<usize>,
    coefficients: &[i16],
    context: &mut AdpcmContext,
    output: &mut [i16],
) -> Result<usize, DecodeError> {
    let count = sample_count(&samples, output.len())?;
    if count == 0 {
        return Ok(0);
    }
    let last = samples.start + count - 1;
    let required = (last / 14)
        .checked_mul(8)
        .and_then(|base| base.checked_add(2 + (last % 14) / 2))
        .ok_or(DecodeError::SizeOverflow)?;
    if required > input.len() {
        return Err(DecodeError::InputTooShort);
    }
    let mut state = *context;
    let mut header = state.pred_scale as u8;
    for (position, out) in (samples.start..samples.start + count).zip(output) {
        let frame = position / 14 * 8;
        let within = position % 14;
        if within == 0 {
            header = input[frame];
        }
        let byte = input[frame + 1 + within / 2];
        let nibble = if within % 2 == 0 {
            (byte as i8) >> 4
        } else {
            ((byte << 4) as i8) >> 4
        };
        let index = (header >> 4) as usize * 2;
        let c0 = i32::from(coefficients.get(index).copied().unwrap_or(0));
        let c1 = i32::from(coefficients.get(index + 1).copied().unwrap_or(0));
        let prediction = c0
            .wrapping_mul(i32::from(state.history0))
            .wrapping_add(c1.wrapping_mul(i32::from(state.history1)));
        let residual = i32::from(nibble) * (2048 << (header & 15));
        // The sum wraps at 32 bits before it is widened for the Q11 rounding.
        let rounded = (i64::from(residual.wrapping_add(prediction)) + 1024) >> 11;
        let sample = rounded.clamp(i16::MIN as i64, i16::MAX as i64) as i16;
        state.history1 = state.history0;
        state.history0 = sample;
        *out = sample;
    }
    state.pred_scale = i16::from(header);
    *context = state;
    Ok(count)
}
