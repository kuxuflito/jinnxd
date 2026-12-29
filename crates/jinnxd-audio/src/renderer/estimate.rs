//! Command processing time estimates, estimator versions 1 to 5.
//!
//! Voice drop compares these estimates with the rendering time limit. The
//! estimator is selected once, from the configuration's revision, and keeps the
//! configured sample count and mix buffer count. Each estimate reads only the
//! command values listed on [`EstimatedCommand`].
//!
//! Arithmetic is single precision in a fixed operand order, converted to `u32`
//! with saturation (NaN gives zero), so estimates match the recorded runs on
//! every host. Any sample count other than 160 takes the 240-sample costs.
use super::RendererConfiguration;
use super::command::{GroupedVolumes, MIX_BUFFER_MAX};

/// Estimator generation. Later versions keep earlier costs unless overridden.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum EstimatorVersion {
    V1,
    /// REV5 and later.
    V2,
    /// REV8 and later.
    V3,
    /// REV10 and later.
    V4,
    /// REV11 and later.
    V5,
}

impl EstimatorVersion {
    /// The version selected at initialization from the configured revision.
    pub fn for_configuration(configuration: &RendererConfiguration) -> Self {
        if configuration.supports_revision(11) {
            Self::V5
        } else if configuration.supports_revision(10) {
            Self::V4
        } else if configuration.supports_revision(8) {
            Self::V3
        } else if configuration.supports_revision(5) {
            Self::V2
        } else {
            Self::V1
        }
    }
}

/// Values a generated command contributes to its estimate.
///
/// The delay, reverb, 3D reverb, auxiliary buffer, capture buffer and
/// compressor estimates always take the enabled cost, whatever the effect's
/// enabled parameter, so they have no enabled input here; this matches the
/// recorded runs. Only the limiters read the effect's enabled parameter.
#[derive(Clone, Copy, Debug)]
pub enum EstimatedCommand<'a> {
    ClearMixBuffer,
    DepopPrepare,
    Performance,
    VolumeRamp,
    /// A voice's data source: its raw sample format and conversion quality
    /// bytes, sample rate and pitch. Estimator versions 1 and 2 cost a data
    /// source by its format alone; from version 3 the cost depends on the
    /// format and the quality.
    DataSource {
        format: u8,
        quality: u8,
        sample_rate: u32,
        pitch: f32,
    },
    BiquadFilter,
    MultiTapBiquadFilter,
    BiquadFilterAndMix {
        volume_ramp: bool,
    },
    MultiTapBiquadFilterAndMix {
        volume_ramp: bool,
    },
    Mix,
    MixRamp,
    /// `buffer_count` buffers of the previous (`volumes[0]`) and current
    /// (`volumes[1]`) volumes; a buffer counts when either volume is nonzero.
    MixRampGrouped {
        buffer_count: u32,
        volumes: &'a GroupedVolumes,
    },
    DepopForMixBuffers {
        buffer_count: u32,
    },
    CopyMixBuffer,
    Volume,
    Delay {
        channel_count: u16,
    },
    Reverb {
        channel_count: u16,
    },
    Reverb3d {
        channel_count: u16,
    },
    AuxiliaryBuffer,
    CaptureBuffer,
    LimiterVersion1 {
        channel_count: u16,
        effect_enabled: bool,
    },
    LimiterVersion2 {
        channel_count: u16,
        effect_enabled: bool,
        statistics_enabled: bool,
    },
    Compressor {
        channel_count: u16,
        statistics_enabled: bool,
    },
    DownMixSurroundToStereo,
    Upsample,
    /// `input_count` is the sink parameter's input count.
    DeviceSink {
        input_count: u32,
    },
    CircularBufferSink {
        input_count: u32,
    },
    FillBuffer,
}

/// Inputs that fault generation or estimation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EstimateError {
    /// An effect channel count other than 1, 2, 4 or 6.
    ChannelCount(u16),
    /// A data source format, or from version 3 a format and quality, without a
    /// cost.
    SampleFormat { format: u8, quality: u8 },
    /// A grouped ramp over more buffers than its volume arrays hold.
    GroupedBufferCount(u32),
}

impl std::fmt::Display for EstimateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ChannelCount(count) => write!(f, "no processing time for {count} channels"),
            Self::SampleFormat { format, quality } => write!(
                f,
                "no processing time for sample format {format} at quality {quality}"
            ),
            Self::GroupedBufferCount(count) => {
                write!(f, "grouped mix ramp over {count} buffers")
            }
        }
    }
}

impl std::error::Error for EstimateError {}

/// Costs of an effect by channel count 1, 2, 4 and 6.
type ChannelCosts = [f32; 4];

/// Effect costs at 160 and at 240 samples.
type EffectCosts = [ChannelCosts; 2];

/// Sample formats with a data source cost.
const PCM16: u8 = 2;
const PCM_FLOAT: u8 = 5;
const ADPCM: u8 = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProcessingTimeEstimator {
    version: EstimatorVersion,
    sample_count: u32,
    buffer_count: u32,
}

impl ProcessingTimeEstimator {
    /// `buffer_count` is the configured mix buffer count.
    pub fn new(version: EstimatorVersion, sample_count: u32, buffer_count: u32) -> Self {
        Self {
            version,
            sample_count,
            buffer_count,
        }
    }

    pub fn for_configuration(configuration: &RendererConfiguration) -> Self {
        Self::new(
            EstimatorVersion::for_configuration(configuration),
            configuration.sample_count,
            configuration.mix_buffer_count,
        )
    }

    pub fn version(&self) -> EstimatorVersion {
        self.version
    }

    pub fn estimate(&self, command: EstimatedCommand<'_>) -> Result<u32, EstimateError> {
        match self.version {
            EstimatorVersion::V1 => self.version1(command),
            EstimatorVersion::V2 => self.version2(command),
            _ => self.version3(command),
        }
    }

    fn short(&self) -> bool {
        self.sample_count == 160
    }

    /// The 160-sample cost or, for every other sample count, the 240-sample cost.
    fn by_count(&self, short: f32, long: f32) -> u32 {
        (if self.short() { short } else { long }) as u32
    }

    fn samples(&self) -> f32 {
        self.sample_count as f32
    }

    /// Resampling cost shared by the data source estimates.
    fn source(&self, base: f32, per_sample: f32, sample_rate: u32, pitch: f32, offset: f32) -> u32 {
        let ratio = sample_rate as f32 / 200.0 / self.samples() * (pitch * 0.000030518);
        (base + per_sample * (ratio - offset)) as u32
    }

    fn effect(&self, costs: &EffectCosts, channel_count: u16) -> Result<u32, EstimateError> {
        channels(&costs[usize::from(!self.short())], channel_count)
    }

    fn version1(&self, command: EstimatedCommand<'_>) -> Result<u32, EstimateError> {
        use EstimatedCommand as C;
        let samples = self.samples();
        Ok(match command {
            C::Performance => 1454,
            C::ClearMixBuffer => (samples * 0.83 * self.buffer_count as f32 * 1.2) as u32,
            C::BiquadFilter => (samples * 58.0 * 1.2) as u32,
            C::MixRampGrouped {
                buffer_count,
                volumes,
            } => (samples * 14.4 * 1.2 * audible(buffer_count, volumes)? as f32) as u32,
            C::MixRamp => (samples * 14.4 * 1.2) as u32,
            C::DepopPrepare => 1080,
            C::VolumeRamp => (samples * 9.8 * 1.2) as u32,
            C::DataSource {
                format,
                quality,
                pitch,
                ..
            } => match format {
                PCM16 => (pitch * 0.25 * 1.2) as u32,
                ADPCM => (pitch * 0.46 * 1.2) as u32,
                PCM_FLOAT => 0,
                _ => return Err(EstimateError::SampleFormat { format, quality }),
            },
            C::DepopForMixBuffers { buffer_count } => (samples * 8.9 * buffer_count as f32) as u32,
            // Version 1 generates the copy but costs it nothing.
            C::CopyMixBuffer => 0,
            C::Mix => (samples * 10.0 * 1.2) as u32,
            // The integer products wrap in 32 bits.
            C::Delay { channel_count } => {
                (self.sample_count.wrapping_mul(u32::from(channel_count)) as f32 * 202.5) as u32
            }
            C::Reverb { channel_count } => {
                (750u32
                    .wrapping_mul(self.sample_count)
                    .wrapping_mul(u32::from(channel_count)) as f32
                    * 1.2) as u32
            }
            C::Reverb3d { channel_count } => {
                (530u32
                    .wrapping_mul(self.sample_count)
                    .wrapping_mul(u32::from(channel_count)) as f32
                    * 1.2) as u32
            }
            C::AuxiliaryBuffer => 15956,
            C::Volume => (samples * 8.8 * 1.2) as u32,
            C::CircularBufferSink { .. } => 55,
            C::DownMixSurroundToStereo => 16108,
            C::Upsample => 357915,
            C::DeviceSink { .. } => 10042,
            C::LimiterVersion1 { .. }
            | C::LimiterVersion2 { .. }
            | C::MultiTapBiquadFilter
            | C::CaptureBuffer
            | C::Compressor { .. }
            | C::BiquadFilterAndMix { .. }
            | C::MultiTapBiquadFilterAndMix { .. }
            | C::FillBuffer => 0,
        })
    }

    fn version2(&self, command: EstimatedCommand<'_>) -> Result<u32, EstimateError> {
        use EstimatedCommand as C;
        Ok(match command {
            C::Performance => self.by_count(489.35, 491.18),
            C::ClearMixBuffer => {
                let (base, per_buffer) = if self.short() {
                    (139.65f32, 260.4f32)
                } else {
                    (193.2, 668.8)
                };
                (base + per_buffer * self.buffer_count as f32) as u32
            }
            C::BiquadFilter => self.by_count(4813.2, 6915.4),
            C::MixRampGrouped {
                buffer_count,
                volumes,
            } => (self.samples() * 7.245 * audible(buffer_count, volumes)? as f32) as u32,
            C::MixRamp => self.by_count(1859.0, 2286.1),
            C::DepopPrepare => self.by_count(306.62, 293.22),
            C::VolumeRamp => self.by_count(1403.9, 1884.3),
            C::DataSource {
                format,
                quality,
                sample_rate,
                pitch,
            } => {
                let (base, per_sample) = match (format, self.short()) {
                    (PCM16, true) => (6138.9, 749.27),
                    (PCM16, false) => (7797.0, 1195.5),
                    (ADPCM, true) => (9039.5, 2125.6),
                    (ADPCM, false) => (6225.5, 3564.1),
                    (PCM_FLOAT, true) => (7845.3, 2310.4),
                    (PCM_FLOAT, false) => (10091.0, 3490.9),
                    _ => return Err(EstimateError::SampleFormat { format, quality }),
                };
                self.source(base, per_sample, sample_rate, pitch, 0.0)
            }
            C::DepopForMixBuffers { .. } => self.by_count(762.96, 726.96),
            C::CopyMixBuffer => self.by_count(836.32, 1000.9),
            C::Mix => self.by_count(1342.2, 1833.2),
            C::Delay { channel_count } => self.effect(&DELAY_V2, channel_count)?,
            C::Reverb { channel_count } => self.effect(&REVERB_V2, channel_count)?,
            C::Reverb3d { channel_count } => self.effect(&REVERB3D_V2, channel_count)?,
            C::AuxiliaryBuffer => self.by_count(7177.9, 9499.8),
            C::Volume => self.by_count(1280.3, 1737.8),
            C::CircularBufferSink { input_count } => {
                let (base, per_buffer) = if self.short() {
                    (1284.5f32, 853.63f32)
                } else {
                    (1369.7, 1726.0)
                };
                (base + per_buffer * input_count as f32) as u32
            }
            C::DownMixSurroundToStereo => self.by_count(10009.0, 14577.0),
            C::Upsample => self.by_count(292000.0, 0.0),
            // Any input count other than two takes the six-input cost.
            C::DeviceSink { input_count } => {
                if input_count == 2 {
                    self.by_count(9261.5, 9336.1)
                } else {
                    self.by_count(9111.8, 9566.7)
                }
            }
            C::LimiterVersion1 { .. }
            | C::LimiterVersion2 { .. }
            | C::MultiTapBiquadFilter
            | C::CaptureBuffer
            | C::Compressor { .. }
            | C::BiquadFilterAndMix { .. }
            | C::MultiTapBiquadFilterAndMix { .. }
            | C::FillBuffer => 0,
        })
    }

    /// Versions 3 to 5; version 4 adds the multi-tap and capture costs and
    /// version 5 replaces the delay and reverb costs and adds the rest.
    fn version3(&self, command: EstimatedCommand<'_>) -> Result<u32, EstimateError> {
        use EstimatedCommand as C;
        let v4 = self.version != EstimatorVersion::V3;
        let v5 = self.version == EstimatorVersion::V5;
        Ok(match command {
            C::Performance => self.by_count(498.17, 489.42),
            C::ClearMixBuffer => {
                let per_buffer = if self.short() { 266.65f32 } else { 440.68 };
                (0.0 + per_buffer * self.buffer_count as f32) as u32
            }
            C::BiquadFilter => self.by_count(4173.2, 5585.1),
            C::MixRampGrouped {
                buffer_count,
                volumes,
            } => {
                let per_sample = if self.short() { 6.708f32 } else { 6.4434 };
                (self.samples() * per_sample * audible(buffer_count, volumes)? as f32) as u32
            }
            C::MixRamp => self.by_count(1968.7, 2459.4),
            C::DepopPrepare => 0,
            C::VolumeRamp => self.by_count(1425.3, 1700.0),
            C::DataSource {
                format,
                quality,
                sample_rate,
                pitch,
            } => {
                let (base, per_sample) = self.source_costs(format, quality)?;
                self.source(base, per_sample, sample_rate, pitch, 1.0)
            }
            C::DepopForMixBuffers { .. } => self.by_count(739.64, 910.97),
            C::CopyMixBuffer => self.by_count(842.59, 986.72),
            C::Mix => self.by_count(1402.8, 1853.2),
            C::Delay { channel_count } => {
                self.effect(if v5 { &DELAY_V5 } else { &DELAY_V3 }, channel_count)?
            }
            C::Reverb { channel_count } => {
                self.effect(if v5 { &REVERB_V5 } else { &REVERB_V3 }, channel_count)?
            }
            C::Reverb3d { channel_count } => {
                self.effect(if v5 { &REVERB3D_V5 } else { &REVERB3D_V3 }, channel_count)?
            }
            C::AuxiliaryBuffer => self.by_count(7182.14, 9435.96),
            C::Volume => self.by_count(1311.1, 1713.6),
            C::CircularBufferSink { input_count } => {
                let per_buffer = if self.short() { 531.07f32 } else { 770.26 };
                (0.0 + per_buffer * input_count as f32) as u32
            }
            C::DownMixSurroundToStereo => self.by_count(9949.7, 14679.0),
            C::Upsample => self.by_count(312990.0, 0.0),
            C::DeviceSink { input_count } => {
                if input_count == 2 {
                    self.by_count(8980.0, 9221.9)
                } else {
                    self.by_count(9177.9, 9725.9)
                }
            }
            C::LimiterVersion1 {
                channel_count,
                effect_enabled,
            } => self.limiter(channel_count, effect_enabled)?,
            C::LimiterVersion2 {
                channel_count,
                effect_enabled,
                statistics_enabled,
            } => {
                if statistics_enabled && effect_enabled {
                    self.effect(&LIMITER_STATISTICS, channel_count)?
                } else {
                    self.limiter(channel_count, effect_enabled)?
                }
            }
            C::MultiTapBiquadFilter if v4 => self.by_count(7424.5, 9730.4),
            // The 160-sample cost is far below the 240-sample cost; this matches
            // the recorded runs.
            C::CaptureBuffer if v4 => self.by_count(435.2, 5858.26),
            C::Compressor {
                channel_count,
                statistics_enabled,
            } if v5 => {
                let costs = if statistics_enabled {
                    &COMPRESSOR_STATISTICS
                } else {
                    &COMPRESSOR
                };
                self.effect(costs, channel_count)?
            }
            C::BiquadFilterAndMix { volume_ramp } if v5 => {
                if volume_ramp {
                    self.by_count(5204.0, 6683.0)
                } else {
                    self.by_count(3427.0, 4752.0)
                }
            }
            C::MultiTapBiquadFilterAndMix { volume_ramp } if v5 => {
                if volume_ramp {
                    self.by_count(7939.0, 10669.0)
                } else {
                    self.by_count(6256.0, 8683.0)
                }
            }
            C::MultiTapBiquadFilter
            | C::CaptureBuffer
            | C::Compressor { .. }
            | C::BiquadFilterAndMix { .. }
            | C::MultiTapBiquadFilterAndMix { .. }
            | C::FillBuffer => 0,
        })
    }

    /// The limiter costs with the effect enabled or disabled.
    fn limiter(&self, channel_count: u16, effect_enabled: bool) -> Result<u32, EstimateError> {
        let costs = if effect_enabled {
            &LIMITER
        } else {
            &LIMITER_DISABLED
        };
        self.effect(costs, channel_count)
    }

    /// Version 3's data source base and per-sample costs by format and quality.
    fn source_costs(&self, format: u8, quality: u8) -> Result<(f32, f32), EstimateError> {
        // Qualities: 0 default, 1 high, 2 low.
        let costs: [(f32, f32); 2] = match (format, quality) {
            (PCM16, 0) => [(6329.44, 427.52), (7853.28, 710.14)],
            (PCM16, 1) => [(8049.42, 371.88), (10138.84, 610.49)],
            (PCM16, 2) => [(5062.66, 423.43), (5810.96, 676.72)],
            (PCM_FLOAT, 0) => [(7845.25, 2310.4), (10090.9, 3490.9)],
            (PCM_FLOAT, 1 | 2) => [(9446.36, 2308.91), (12520.85, 3480.61)],
            (ADPCM, 0) => [(7913.81, 1827.66), (9736.70, 2756.37)],
            (ADPCM, 1) => [(9607.81, 1829.29), (12154.38, 2731.31)],
            (ADPCM, 2) => [(6517.48, 1824.61), (7929.44, 2732.15)],
            _ => return Err(EstimateError::SampleFormat { format, quality }),
        };
        Ok(costs[usize::from(!self.short())])
    }
}

/// Counts the grouped ramp buffers with a nonzero previous or current volume.
fn audible(buffer_count: u32, volumes: &GroupedVolumes) -> Result<i32, EstimateError> {
    let count = usize::try_from(buffer_count)
        .ok()
        .filter(|&count| count <= MIX_BUFFER_MAX)
        .ok_or(EstimateError::GroupedBufferCount(buffer_count))?;
    Ok((0..count)
        .filter(|&i| volumes[0][i] != 0.0 || volumes[1][i] != 0.0)
        .count() as i32)
}

fn channels(costs: &ChannelCosts, channel_count: u16) -> Result<u32, EstimateError> {
    let index = match channel_count {
        1 => 0,
        2 => 1,
        4 => 2,
        6 => 3,
        _ => return Err(EstimateError::ChannelCount(channel_count)),
    };
    Ok(costs[index] as u32)
}

const DELAY_V2: EffectCosts = [
    [41636.0, 97861.0, 192520.0, 301760.0],
    [8770.3, 25741.0, 47551.0, 81629.0],
];

const REVERB_V2: EffectCosts = [
    [97192.0, 103280.0, 109580.0, 115070.0],
    [136460.0, 145750.0, 154800.0, 161970.0],
];

const REVERB3D_V2: EffectCosts = [
    [138840.0, 135430.0, 199180.0, 247350.0],
    [199950.0, 195200.0, 290580.0, 363490.0],
];

const DELAY_V3: EffectCosts = [
    [8929.04, 25500.75, 47759.62, 82203.07],
    [11941.05, 37197.37, 69749.84, 120042.4],
];

const REVERB_V3: EffectCosts = [
    [81475.05, 84975.0, 91625.15, 95332.27],
    // The two-channel cost lacks the leading digit that version 5 has; this
    // matches the recorded runs.
    [120174.47, 25262.22, 135751.23, 141129.23],
];

const REVERB3D_V3: EffectCosts = [
    [116754.0, 125912.05, 146336.03, 165812.66],
    [170292.34, 183875.63, 214696.19, 243846.77],
];

const DELAY_V5: EffectCosts = [
    [8929.0, 25501.0, 47760.0, 82203.0],
    // The six-channel cost is a tenth of version 3's; this matches the
    // recorded runs.
    [11941.0, 37197.0, 69750.0, 12004.0],
];

const REVERB_V5: EffectCosts = [
    [81475.0, 84975.0, 91625.0, 95332.0],
    [120170.0, 125260.0, 135750.0, 141130.0],
];

const REVERB3D_V5: EffectCosts = [
    [116750.0, 125910.0, 146340.0, 165810.0],
    [170290.0, 183880.0, 214700.0, 243850.0],
];

const LIMITER: EffectCosts = [
    [21392.0, 26829.0, 32405.0, 52219.0],
    [30556.0, 39011.0, 48270.0, 76712.0],
];

const LIMITER_DISABLED: EffectCosts = [
    [897.0, 931.55, 975.39, 1016.8],
    [874.43, 921.55, 945.26, 992.26],
];

/// Version 2 limiter with statistics on an enabled effect.
const LIMITER_STATISTICS: EffectCosts = [
    [23309.0, 29954.0, 35807.0, 58340.0],
    [33526.0, 43549.0, 52190.0, 85527.0],
];

const COMPRESSOR: EffectCosts = [
    [19052.0, 29852.0, 37904.0, 55020.0],
    [27963.0, 44016.0, 56183.0, 81862.0],
];

const COMPRESSOR_STATISTICS: EffectCosts = [
    [22100.0, 33211.0, 41587.0, 58819.0],
    [32518.0, 49102.0, 61685.0, 87250.0],
];
