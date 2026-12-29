//! Versioned renderer state and DSP execution over owned session scratch buffers.
mod arithmetic;
mod auxiliary;
mod biquad;
mod command;
mod command_buffer;
mod configuration;
mod effect;
mod effect_dsp;
mod estimate;
mod index_sort;
mod memory;
mod mix;
mod performance;
mod pool;
mod processor;
mod sink;
mod splitter;
mod state;
mod storage;
mod update_io;
mod upsample;
mod voice;
mod voice_dsp;

pub use biquad::BiquadState;
pub use configuration::{RendererConfiguration, RendererPlatform};
pub use estimate::{EstimateError, EstimatedCommand, EstimatorVersion, ProcessingTimeEstimator};
pub use memory::AudioMemory;
pub use processor::RendererDsp;
pub use sink::{DEVICE_FRAMES, DeviceBuffer, DeviceChannels};
pub use state::{EffectMemoryLimit, RenderFault, RendererServer, RendererState};
pub use update_io::{UpdateInput, UpdateOutput};
pub use upsample::UpsamplerState;

/// One generated command of the last quantum: the command's type name, the
/// guest node id, the processing time estimate and whether it runs.
#[cfg(feature = "test-support")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CommandTrace {
    pub kind: &'static str,
    pub node: i32,
    pub estimate: u32,
    pub enabled: bool,
}

use crate::result::{
    INVALID_MIX_SORTING, INVALID_UPDATE_INFO, OPERATION_FAILED, WORK_BUFFER_TOO_SMALL,
};
