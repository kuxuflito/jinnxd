//! Audio sample decoding, resampling and owned renderer state. Renderer sessions
//! allocate DSP scratch and sample history during configuration; quantum execution
//! borrows guest memory. Callers schedule quanta with `pacing`.
//! Input must be immutable for the duration of each call. Guest memory adapters
//! must provide a snapshot or protect it from concurrent guest writes. PCM/ADPCM
//! decoders and resampling allocate nothing and perform no I/O. Opus decoders
//! allocate native state during construction and retain it until drop.
mod adpcm;
pub mod device;
mod direct_progress;
pub mod native;
pub mod opus;
pub mod pacing;
mod pcm;
pub mod renderer;
mod resample;
mod resample_tables;
pub mod result;
mod rounding;
#[cfg(feature = "test-support")]
pub mod test_support;

pub use adpcm::{AdpcmContext, decode_adpcm};
pub use pcm::{decode_pcm_float, decode_pcm16};
pub use resample::{ResampleError, ResampleQuality, resample};

/// Invalid host decoding requests leave output and history unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeError {
    InvalidRange,
    InvalidChannel,
    SizeOverflow,
    InputTooShort,
}

impl std::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::InvalidRange => "sample range is inverted",
            Self::InvalidChannel => "channel is outside the interleaved frame",
            Self::SizeOverflow => "sample byte position overflows usize",
            Self::InputTooShort => "input does not contain the requested samples",
        })
    }
}

impl std::error::Error for DecodeError {}

fn sample_count(samples: &std::ops::Range<usize>, capacity: usize) -> Result<usize, DecodeError> {
    samples
        .end
        .checked_sub(samples.start)
        .map(|remaining| remaining.min(capacity))
        .ok_or(DecodeError::InvalidRange)
}
