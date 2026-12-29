//! Effect states and their per-quantum processing, independent of command
//! generation.
//!
//! An effect command carries a copy of the effect parameter taken at
//! generation, and processing an enabled command first recreates the state
//! when that copy's status is invalid, or refreshes its derived values when the
//! status is new. Every effect has the same entry points:
//!
//! - `prepare(&parameter, ...) -> Result<(), RenderFault>` reserves the state's
//!   storage for a parameter. The effect context calls it at update time when
//!   the stored parameter will build the state at the next generation, and
//!   charges the storage, measured by `storage_bytes`, to the session's effect
//!   memory budget. It is the only call that allocates.
//! - `process(&parameter, enabled, [extra,] &mut EffectBuffers) ->
//!   Result<(), RenderFault>` runs one command over a quantum. It never
//!   allocates: a state whose storage was not prepared faults and keeps its
//!   previous contents.
//!
//! Effect state lives in host memory sized from the guest's parameter, so it
//! is capped: line sample rates above [`SAMPLE_RATE_MAX`] and delay lines above
//! [`DELAY_SAMPLES_MAX`] fault in `prepare` and when a state is created,
//! without reserving.
mod compressor;
mod delay;
mod delay_line;
#[cfg(test)]
mod dynamics_tests;
mod limiter;
mod reverb;
mod reverb3d;
#[cfg(test)]
pub(crate) mod test_alloc;
#[cfg(test)]
mod tests;

pub(crate) use compressor::{CompressorParameter, CompressorState, CompressorStatistics};
pub(crate) use delay::{DelayParameter, DelayState};
#[cfg(test)]
pub(crate) use delay_line::DelayLine;
pub(crate) use limiter::{LimiterParameter, LimiterState, LimiterStatistics};
pub(crate) use reverb::{ReverbParameter, ReverbState};
pub(crate) use reverb3d::{Reverb3dParameter, Reverb3dState};

use super::{EffectMemoryLimit, RenderFault};
use std::hint::black_box;

pub(crate) use super::command::CHANNEL_MAX;

/// Parameter status that recreates the state when an enabled command runs.
pub(crate) const STATUS_INVALID: u8 = 0;
/// Parameter status that refreshes the state's derived values.
pub(crate) const STATUS_NEW: u8 = 1;

/// Largest line sample rate, in samples per millisecond (192 kHz).
pub(crate) const SAMPLE_RATE_MAX: u32 = 192;
/// Largest delay of one delay line: one second at 192 kHz.
pub(crate) const DELAY_SAMPLES_MAX: u32 = 192_000;

/// Fault for a sample rate or delay above the host memory caps.
pub(crate) const MEMORY_CAP: RenderFault = RenderFault::EffectMemory(EffectMemoryLimit::Cap);

/// Checks a line sample rate in samples per millisecond against the cap.
pub(crate) fn capped_sample_rate(sample_rate: u32) -> Result<u32, RenderFault> {
    if sample_rate > SAMPLE_RATE_MAX {
        return Err(MEMORY_CAP);
    }
    Ok(sample_rate)
}

/// Mix buffers one effect command reads and writes.
///
/// `inputs` and `outputs` hold the start of each channel's buffer in `samples`
/// for the parameter's channel count. The generator resolves them from the
/// parameter's `buffer_indices`. For an index past the mix and voice channel
/// buffers it passes an offset that does not fit, such as `usize::MAX`: the
/// command then still updates its state from the parameter status and skips
/// only the samples, as the mix commands skip such indices. Inputs and outputs
/// may name the same buffers.
pub(crate) struct EffectBuffers<'a> {
    pub(crate) samples: &'a mut [f32],
    pub(crate) sample_count: usize,
    pub(crate) inputs: [usize; CHANNEL_MAX],
    pub(crate) outputs: [usize; CHANNEL_MAX],
}

impl EffectBuffers<'_> {
    /// Whether every buffer of the first `channel_count` channels lies within
    /// `samples`. Processing skips the samples when one does not.
    pub(crate) fn fits(&self, channel_count: usize) -> bool {
        let fits = |start: &usize| {
            start
                .checked_add(self.sample_count)
                .is_some_and(|end| end <= self.samples.len())
        };
        let channels = channel_count.min(CHANNEL_MAX);
        self.inputs[..channels].iter().all(fits) && self.outputs[..channels].iter().all(fits)
    }

    /// A disabled effect copies each input to its output in channel order, so
    /// a later channel can read a buffer an earlier one wrote. The caller
    /// checked [`fits`](Self::fits).
    pub(crate) fn copy_through(&mut self, channel_count: usize) {
        for channel in 0..channel_count {
            let (input, output) = (self.inputs[channel], self.outputs[channel]);
            if input != output {
                self.samples
                    .copy_within(input..input + self.sample_count, output);
            }
        }
    }
}

/// Channel counts an effect command processes: 1, 2, 4 or 6.
pub(crate) fn is_channel_count_valid(count: u16) -> bool {
    matches!(count, 1 | 2 | 4 | 6)
}

/// Q14 fixed point to float.
pub(crate) fn q14(value: i64) -> f32 {
    value as f32 / 16384.0
}

/// `10^x` clamped to 1 for `x >= 0` and 0 for `x <= -5.3`.
pub(crate) fn pow10(x: f32) -> f32 {
    if x >= 0.0 {
        1.0
    } else if x <= -5.3 {
        0.0
    } else {
        // Keep the C library call; compilers may rewrite constant-base powers.
        black_box(10.0f32).powf(x)
    }
}

/// IEEE 754-2019 maximum: a NaN operand is returned and +0 is greater than
/// -0. `f32::max` returns the other operand for a NaN instead.
pub(crate) fn ieee_maximum(a: f32, b: f32) -> f32 {
    if a != b {
        if a.is_nan() || b < a { a } else { b }
    } else if b.is_sign_negative() {
        a
    } else {
        b
    }
}

/// IEEE 754-2019 minimum: a NaN operand is returned and -0 is less than +0.
/// `f32::min` returns the other operand for a NaN instead.
pub(crate) fn ieee_minimum(a: f32, b: f32) -> f32 {
    if a != b {
        if a.is_nan() || a < b { a } else { b }
    } else if a.is_sign_negative() {
        a
    } else {
        b
    }
}

/// Buffer indices of an effect command: the mix's buffer offset plus each
/// channel's byte, truncated to 16 bits. Indices past `count` are zero.
pub(crate) fn channel_indices(
    buffer_offset: u32,
    channels: &[u8; CHANNEL_MAX],
    count: usize,
) -> [u16; CHANNEL_MAX] {
    let mut indices = [0; CHANNEL_MAX];
    for (index, &channel) in indices.iter_mut().zip(channels).take(count) {
        *index = buffer_offset.wrapping_add(channel.into()) as u16;
    }
    indices
}

/// Swaps channels 2 and 3 with 4 and 5 of six-channel indices.
fn swap_surround_pairs(indices: &mut [u16; CHANNEL_MAX]) {
    let [_, _, a, b, c, d] = *indices;
    indices[2..].copy_from_slice(&[c, d, a, b]);
}

/// Reorders six-channel indices from the guest's legacy surround order (front,
/// back, center, low frequency) to the channel resource order (front, center,
/// low frequency, back). Applied to six-channel commands when REV11 is not
/// supported.
pub(crate) fn legacy_to_resource_order(indices: &mut [u16; CHANNEL_MAX]) {
    swap_surround_pairs(indices);
}

/// Reorders six-channel indices from the channel resource order to the legacy
/// surround order, the inverse permutation (the swap is its own inverse).
/// Applied to six-channel commands when REV11 is supported.
pub(crate) fn resource_to_legacy_order(indices: &mut [u16; CHANNEL_MAX]) {
    swap_surround_pairs(indices);
}

pub(crate) fn read_u16(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}

pub(crate) fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

pub(crate) fn read_i32(bytes: &[u8], offset: usize) -> i32 {
    read_u32(bytes, offset) as i32
}

pub(crate) fn read_f32(bytes: &[u8], offset: usize) -> f32 {
    f32::from_bits(read_u32(bytes, offset))
}
