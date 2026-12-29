//! Horizon's framed Opus requests over a fixed-point native decoder.
use opusic_sys as sys;
use std::ptr::NonNull;

use crate::result::{
    INVALID_CHANNEL_COUNT, INVALID_LENGTH, INVALID_NUMBER_OF_STREAMS, INVALID_SAMPLE_RATE,
    OPUS_BAD_ARG, OPUS_INVALID_PACKET,
};

/// Multistream layout from Horizon's multistream parameter structures.
#[derive(Clone, Debug)]
pub struct StreamLayout {
    pub streams: i32,
    pub coupled: i32,
    pub mapping: [u8; 256],
}

/// The manager operation whose parameter checks apply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Check {
    /// Normal and multistream opens check the rate before the channel count.
    Open,
    /// The extended single-stream open checks the channel count first.
    OpenEx,
    /// Work-size queries check channels first and report invalid stream counts
    /// as an invalid sample rate.
    WorkSize,
}

#[derive(Clone, Debug)]
pub struct DecoderParameters {
    pub sample_rate: i32,
    pub channels: i32,
    pub streams: Option<StreamLayout>,
    pub large_frame: bool,
}
impl DecoderParameters {
    pub fn validate(&self, check: Check) -> Result<(), u32> {
        let rate = || {
            matches!(self.sample_rate, 8000 | 12000 | 16000 | 24000 | 48000)
                .then_some(())
                .ok_or(INVALID_SAMPLE_RATE)
        };
        let channels = || {
            (self.channels > 0 && self.channels <= if self.streams.is_some() { 255 } else { 2 })
                .then_some(())
                .ok_or(INVALID_CHANNEL_COUNT)
        };
        if check == Check::Open {
            rate()?;
            channels()?;
        } else {
            channels()?;
            rate()?;
        }
        // The stream counts add with 32-bit wrapping, which matches the
        // recorded runs.
        if let Some(layout) = &self.streams
            && !(layout.streams > 0
                && layout.streams.wrapping_add(layout.coupled) <= self.channels
                && layout.coupled >= 0
                && layout.coupled <= layout.streams)
        {
            return Err(if check == Check::WorkSize {
                INVALID_SAMPLE_RATE
            } else {
                INVALID_NUMBER_OF_STREAMS
            });
        }
        Ok(())
    }
    /// The work buffer size the guest must provide, independent of what
    /// libopus allocates.
    pub fn work_buffer_size(&self, dsp: bool) -> Result<i32, u32> {
        self.validate(Check::WorkSize)?;
        let alloc = |channels: i32| channels.wrapping_mul(0x800).wrapping_add(0x4800);
        let decoder = |channels: i32| {
            (alloc(channels) | 0x50)
                .wrapping_add(0x2160)
                .wrapping_add((0x2030 + 120 * 4) * channels + 21 * 16 + 0x54)
        };
        let align =
            |value: i32, alignment: i32| value.wrapping_add(alignment - 1) & !(alignment - 1);
        let (decoder_size, stream_size) = if let Some(StreamLayout {
            streams, coupled, ..
        }) = self.streams
        {
            let size = if streams < 1 || coupled > streams || coupled < 0 {
                0
            } else {
                align(decoder(1) - alloc(1), 4)
                    .wrapping_mul(streams.wrapping_sub(coupled))
                    .wrapping_add(align(decoder(2) - alloc(2), 4).wrapping_mul(coupled))
                    .wrapping_add(0xb920)
            };
            (size, align(streams.wrapping_mul(1500), 64))
        } else {
            (decoder(self.channels), 1536)
        };
        let frame = align(
            self.channels
                .wrapping_mul(if self.large_frame { 5760 } else { 1920 })
                / (48000 / self.sample_rate),
            64,
        );
        Ok((if dsp { 0 } else { decoder_size })
            .wrapping_add(stream_size)
            .wrapping_add(frame))
    }
}

enum NativeDecoder {
    Single(NonNull<sys::OpusDecoder>),
    Multi(NonNull<sys::OpusMSDecoder>),
}
/// Each decoder is accessed serially; service callers hold their session mutex.
pub struct Decoder {
    native: NativeDecoder,
    rate: i32,
    channels: usize,
}
// SAFETY: libopus state has no thread affinity. Access requires exclusive &mut self.
unsafe impl Send for Decoder {}
impl Decoder {
    pub fn new(parameters: &DecoderParameters) -> Result<Self, i32> {
        parameters
            .validate(Check::Open)
            .map_err(|_| sys::OPUS_BAD_ARG)?;
        let mut error = 0;
        // SAFETY: validated rate/channel/stream values; the mapping array lives through creation.
        let native = unsafe {
            if let Some(layout) = &parameters.streams {
                let pointer = sys::opus_multistream_decoder_create(
                    parameters.sample_rate,
                    parameters.channels,
                    layout.streams,
                    layout.coupled,
                    layout.mapping.as_ptr(),
                    &mut error,
                );
                NativeDecoder::Multi(NonNull::new(pointer).ok_or(error)?)
            } else {
                let pointer = sys::opus_decoder_create(
                    parameters.sample_rate,
                    parameters.channels,
                    &mut error,
                );
                NativeDecoder::Single(NonNull::new(pointer).ok_or(error)?)
            }
        };
        Ok(Self {
            native,
            rate: parameters.sample_rate,
            channels: parameters.channels as usize,
        })
    }
    /// Only the first framed packet is consumed. The frame header's final
    /// range field is not checked.
    pub fn decode(
        &mut self,
        input: &[u8],
        output: &mut [i16],
        reset: bool,
    ) -> Result<DecodeOutcome, DecodeFault> {
        if input.len() < 8 {
            return Ok(DecodeOutcome::error(INVALID_LENGTH));
        }
        let length = u32::from_be_bytes(input[..4].try_into().unwrap());
        let total = length.wrapping_add(8);
        if u64::from(total) > input.len() as u64 {
            return Ok(DecodeOutcome::error(INVALID_LENGTH));
        }
        let packet = input
            .get(
                8..8usize
                    .checked_add(length as usize)
                    .ok_or(DecodeFault::PacketRange)?,
            )
            .ok_or(DecodeFault::PacketRange)?;
        let packet_length = i32::try_from(packet.len()).map_err(|_| DecodeFault::PacketRange)?;
        // SAFETY: packet is valid for packet_length bytes; the rate was checked at creation.
        let frames =
            unsafe { sys::opus_packet_get_nb_samples(packet.as_ptr(), packet_length, self.rate) };
        // A packet whose duration cannot be read succeeds with nothing
        // consumed, which matches the recorded runs, and applies no reset
        // (checked by `rejected_requests_keep_output_and_decoder_history`).
        if frames < 0 {
            return Ok(DecodeOutcome::default());
        }
        if frames as usize * self.channels > output.len() {
            return Ok(DecodeOutcome::error(INVALID_LENGTH));
        }
        let output = &mut output[..frames as usize * self.channels];
        // SAFETY: native state is live and exclusively borrowed. Output contains
        // frames*channels samples.
        let result = unsafe {
            if reset {
                let status = match self.native {
                    NativeDecoder::Single(pointer) => {
                        sys::opus_decoder_ctl(pointer.as_ptr(), sys::OPUS_RESET_STATE)
                    }
                    NativeDecoder::Multi(pointer) => {
                        sys::opus_multistream_decoder_ctl(pointer.as_ptr(), sys::OPUS_RESET_STATE)
                    }
                };
                if status < 0 {
                    return Err(DecodeFault::Native(status));
                }
            }
            // A packet of zero frames faults the host for a single-stream
            // decoder and is an invalid packet for a multistream decoder, which
            // matches the recorded runs.
            if frames == 0 {
                return match self.native {
                    NativeDecoder::Single(_) => Err(DecodeFault::FrameSize),
                    NativeDecoder::Multi(_) => Ok(DecodeOutcome::error(OPUS_INVALID_PACKET)),
                };
            }
            match self.native {
                NativeDecoder::Single(pointer) => sys::opus_decode(
                    pointer.as_ptr(),
                    packet.as_ptr(),
                    packet_length,
                    output.as_mut_ptr(),
                    frames,
                    0,
                ),
                NativeDecoder::Multi(pointer) => sys::opus_multistream_decode(
                    pointer.as_ptr(),
                    packet.as_ptr(),
                    packet_length,
                    output.as_mut_ptr(),
                    frames,
                    0,
                ),
            }
        };
        if result < 0 {
            Ok(DecodeOutcome::error(match result {
                sys::OPUS_BAD_ARG => OPUS_BAD_ARG,
                sys::OPUS_INVALID_PACKET => OPUS_INVALID_PACKET,
                _ => INVALID_LENGTH,
            }))
        } else {
            Ok(DecodeOutcome {
                result: 0,
                consumed: total as i32,
                samples: result,
            })
        }
    }
}
impl Drop for Decoder {
    fn drop(&mut self) {
        // SAFETY: creation owns this allocation; Drop runs exactly once.
        unsafe {
            match self.native {
                NativeDecoder::Single(pointer) => sys::opus_decoder_destroy(pointer.as_ptr()),
                NativeDecoder::Multi(pointer) => {
                    sys::opus_multistream_decoder_destroy(pointer.as_ptr())
                }
            }
        }
    }
}
#[derive(Debug)]
pub enum DecodeFault {
    PacketRange,
    FrameSize,
    Native(i32),
}
impl std::fmt::Display for DecodeFault {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "Opus decode fault: {self:?}")
    }
}
impl std::error::Error for DecodeFault {}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DecodeOutcome {
    pub result: u32,
    pub consumed: i32,
    pub samples: i32,
}
impl DecodeOutcome {
    fn error(result: u32) -> Self {
        Self {
            result,
            ..Self::default()
        }
    }
}
