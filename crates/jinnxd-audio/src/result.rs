//! Horizon result codes of the audio services (module 153) and the hardware
//! Opus decoder (module 111).

const AUDIO: u32 = 153;
const CODEC: u32 = 111;

const fn result(module: u32, description: u32) -> u32 {
    module | (description << 9)
}

pub const DEVICE_NOT_FOUND: u32 = result(AUDIO, 1);
/// An id that names nothing; the same value as `DEVICE_NOT_FOUND`.
pub const NOT_FOUND: u32 = result(AUDIO, 1);
pub const OPERATION_FAILED: u32 = result(AUDIO, 2);
pub const UNSUPPORTED_SAMPLE_RATE: u32 = result(AUDIO, 3);
pub const WORK_BUFFER_TOO_SMALL: u32 = result(AUDIO, 4);
pub const BUFFER_RING_FULL: u32 = result(AUDIO, 8);
pub const UNSUPPORTED_CHANNEL_CONFIGURATION: u32 = result(AUDIO, 10);
pub const INVALID_UPDATE_INFO: u32 = result(AUDIO, 41);
pub const INVALID_MIX_SORTING: u32 = result(AUDIO, 43);
pub const UNSUPPORTED_OPERATION: u32 = result(AUDIO, 513);
pub const INVALID_EXECUTION_CONTEXT_OPERATION: u32 = result(AUDIO, 514);
/// An unsupported renderer revision; the same value as `OPERATION_FAILED`.
pub const UNSUPPORTED_REVISION: u32 = result(AUDIO, 2);
/// An unimplemented operation; the same value as `UNSUPPORTED_OPERATION`.
pub const NOT_IMPLEMENTED: u32 = result(AUDIO, 513);

pub const INVALID_LENGTH: u32 = result(CODEC, 3);
pub const OPUS_BAD_ARG: u32 = result(CODEC, 130);
pub const OPUS_INVALID_PACKET: u32 = result(CODEC, 133);
pub const INVALID_NUMBER_OF_STREAMS: u32 = result(CODEC, 1000);
pub const INVALID_SAMPLE_RATE: u32 = result(CODEC, 1001);
pub const INVALID_CHANNEL_COUNT: u32 = result(CODEC, 1002);
