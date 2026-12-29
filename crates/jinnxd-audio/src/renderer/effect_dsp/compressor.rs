//! Compressor effect: parameter layout, state, statistics and the DSP command.
use super::{
    CHANNEL_MAX, EffectBuffers, RenderFault, STATUS_INVALID, STATUS_NEW, channel_indices,
    ieee_maximum, ieee_minimum, is_channel_count_valid, read_f32, read_i32, read_u16,
};

/// Guest compressor parameter, decoded from the effect's specific data.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct CompressorParameter {
    pub(crate) input: [u8; CHANNEL_MAX],
    pub(crate) output: [u8; CHANNEL_MAX],
    pub(crate) channel_count_max: u16,
    pub(crate) channel_count: u16,
    pub(crate) sample_rate: i32,
    pub(crate) threshold: f32,
    pub(crate) ratio: f32,
    pub(crate) attack_time: i32,
    pub(crate) release_time: i32,
    pub(crate) input_gain: f32,
    pub(crate) attack_coefficient: f32,
    pub(crate) release_coefficient: f32,
    pub(crate) output_gain: f32,
    /// Raw usage state: 0 initializes the state, 1 applies a new parameter.
    pub(crate) status: u8,
    pub(crate) makeup_gain_enabled: bool,
    pub(crate) statistics_enabled: bool,
    pub(crate) statistics_reset: bool,
}

impl CompressorParameter {
    pub(crate) const SIZE: usize = 56;

    /// Decodes the effect's specific data. Flags are true for any nonzero byte.
    pub(crate) fn decode(bytes: &[u8]) -> Option<Self> {
        let bytes = bytes.get(..Self::SIZE)?;
        Some(Self {
            input: bytes[0..6].try_into().unwrap(),
            output: bytes[6..12].try_into().unwrap(),
            channel_count_max: read_u16(bytes, 12),
            channel_count: read_u16(bytes, 14),
            sample_rate: read_i32(bytes, 16),
            threshold: read_f32(bytes, 20),
            ratio: read_f32(bytes, 24),
            attack_time: read_i32(bytes, 28),
            release_time: read_i32(bytes, 32),
            input_gain: read_f32(bytes, 36),
            attack_coefficient: read_f32(bytes, 40),
            release_coefficient: read_f32(bytes, 44),
            output_gain: read_f32(bytes, 48),
            status: bytes[52],
            makeup_gain_enabled: bytes[53] != 0,
            statistics_enabled: bytes[54] != 0,
            statistics_reset: bytes[55] != 0,
        })
    }

    /// Whether the channel count is 1, 2, 4 or 6, the counts the command
    /// generator emits a compressor command for.
    pub(crate) fn is_channel_count_valid(&self) -> bool {
        is_channel_count_valid(self.channel_count)
    }

    /// Input and output buffer indices of the command for a mix whose buffers
    /// start at `buffer_offset`. The compressor keeps the guest's channel
    /// order for every revision. Indices past the channel count are zero.
    pub(crate) fn buffer_indices(
        &self,
        buffer_offset: u32,
    ) -> ([u16; CHANNEL_MAX], [u16; CHANNEL_MAX]) {
        let count = usize::from(self.channel_count).min(CHANNEL_MAX);
        (
            channel_indices(buffer_offset, &self.input, count),
            channel_indices(buffer_offset, &self.output, count),
        )
    }
}

/// Compressor DSP state. The default is the zeroed state before the first
/// initialization.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct CompressorState {
    pub(crate) input_mean: f32,
    /// Gain target of the previous sample, used to choose the averaging coefficient.
    pub(crate) previous_target: f32,
    pub(crate) gain_mean: f32,
    pub(crate) gain_reduction: f32,
    /// Lower and upper bounds of the soft knee in decibels.
    pub(crate) knee_low: f32,
    pub(crate) knee_high: f32,
    pub(crate) previous_coefficient: f32,
    pub(crate) makeup_gain: f32,
    pub(crate) output_gain: f32,
}

impl CompressorState {
    pub(crate) fn new(parameter: &CompressorParameter) -> Self {
        let mut state = Self {
            input_mean: 0.0,
            previous_target: 1.0,
            gain_mean: 1.0,
            ..Self::default()
        };
        state.update_parameter(parameter);
        state
    }

    /// Applies a new parameter and keeps the running averages.
    pub(crate) fn update_parameter(&mut self, parameter: &CompressorParameter) {
        let threshold = parameter.threshold;
        let ratio = 1.0 / parameter.ratio;
        let makeup_gain = if parameter.makeup_gain_enabled {
            (threshold * 0.5 * (ratio - 1.0)) - 3.0
        } else {
            0.0
        };
        self.previous_coefficient = parameter.attack_coefficient;
        self.makeup_gain = makeup_gain;
        // The divisor is the channel count limit, six, which equals twice the
        // 3 dB knee width of a quadratic soft knee.
        self.gain_reduction = (1.0 - ratio) / CHANNEL_MAX as f32;
        self.knee_low = threshold - 1.5;
        self.knee_high = threshold + 1.5;
        self.output_gain = decibel_to_linear(parameter.output_gain + makeup_gain);
    }
}

/// Statistics written to the effect's DSP result state.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct CompressorStatistics {
    pub(crate) maximum_mean: f32,
    pub(crate) minimum_gain: f32,
    /// Absolute value of each channel's last input sample, normalized to 1.
    pub(crate) last_samples: [f32; CHANNEL_MAX],
}

impl CompressorStatistics {
    pub(crate) const SIZE: usize = 32;

    pub(crate) fn decode(bytes: &[u8]) -> Option<Self> {
        let bytes = bytes.get(..Self::SIZE)?;
        Some(Self {
            maximum_mean: read_f32(bytes, 0),
            minimum_gain: read_f32(bytes, 4),
            last_samples: std::array::from_fn(|i| read_f32(bytes, 8 + i * 4)),
        })
    }

    pub(crate) fn encode(&self) -> [u8; Self::SIZE] {
        let mut bytes = [0; Self::SIZE];
        let values = [self.maximum_mean, self.minimum_gain]
            .into_iter()
            .chain(self.last_samples);
        for (chunk, value) in bytes.chunks_exact_mut(4).zip(values) {
            chunk.copy_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    /// Clears the first `channel_count` last samples; the others keep their values.
    pub(crate) fn reset(&mut self, channel_count: u16) {
        self.maximum_mean = 0.0;
        self.minimum_gain = 1.0;
        let count = usize::from(channel_count).min(CHANNEL_MAX);
        self.last_samples[..count].fill(0.0);
    }
}

/// `10^(db / 20)` through the host `powf`. The opaque base keeps the call to
/// `powf`; the compiler would otherwise replace it with `exp10f`.
fn decibel_to_linear(db: f32) -> f32 {
    std::hint::black_box(10.0f32).powf(db / 20.0)
}

fn mean_square(inputs: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for &input in inputs {
        let normalized = input * (1.0 / 32768.0);
        sum += normalized * normalized;
    }
    sum / inputs.len() as f32
}

impl CompressorState {
    /// Runs one compressor command over a quantum.
    ///
    /// `parameter` is the command's copy and `enabled` the effect's enabled
    /// flag, both taken at generation; `statistics` is the effect's result
    /// state when the parameter enables statistics. An enabled command first
    /// applies the parameter status and, with a valid channel count, a
    /// statistics reset; then, if every buffer fits, it processes the samples,
    /// or copies each input to a differing output when disabled or when the
    /// channel count is invalid. Only a channel count above six faults.
    pub(crate) fn process(
        &mut self,
        parameter: &CompressorParameter,
        enabled: bool,
        mut statistics: Option<&mut CompressorStatistics>,
        buffers: &mut EffectBuffers<'_>,
    ) -> Result<(), RenderFault> {
        let channel_count = usize::from(parameter.channel_count);
        if channel_count > CHANNEL_MAX {
            return Err(RenderFault::IndexRange("effect channel"));
        }
        let active = enabled && parameter.is_channel_count_valid();
        if enabled {
            match parameter.status {
                STATUS_INVALID => *self = CompressorState::new(parameter),
                STATUS_NEW => self.update_parameter(parameter),
                _ => {}
            }
        }
        if active
            && parameter.statistics_reset
            && let Some(statistics) = statistics.as_deref_mut()
        {
            statistics.reset(parameter.channel_count);
        }
        if !buffers.fits(channel_count) {
            return Ok(());
        }
        if active {
            self.process_enabled(parameter, statistics, buffers);
        } else {
            buffers.copy_through(channel_count);
        }
        Ok(())
    }

    fn process_enabled(
        &mut self,
        parameter: &CompressorParameter,
        mut statistics: Option<&mut CompressorStatistics>,
        buffers: &mut EffectBuffers<'_>,
    ) {
        let state = self;
        let channels = usize::from(parameter.channel_count);
        let sample_count = buffers.sample_count;
        let (input, output) = (&buffers.inputs[..channels], &buffers.outputs[..channels]);
        let buffers = &mut *buffers.samples;
        let mut input_mean = state.input_mean;
        let mut previous_target = state.previous_target;
        let mut gain_mean = state.gain_mean;
        let mut previous_coefficient = state.previous_coefficient;
        let mut samples = [0.0f32; CHANNEL_MAX];
        let samples = &mut samples[..channels];
        for i in 0..sample_count {
            for (sample, &start) in samples.iter_mut().zip(input) {
                *sample = buffers[start + i];
            }
            let mean = mean_square(samples);
            input_mean += parameter.input_gain * (mean - input_mean);
            let mut level = ieee_maximum(input_mean, 1.0e-10).log10() * 10.0;
            let mut compressing = level >= state.knee_low;
            if input_mean < 1.0e-10 {
                level = -100.0;
                compressing = state.knee_low <= -100.0;
            }
            let mut target = 1.0;
            if compressing {
                let gain = if level >= state.knee_high {
                    ((1.0 / parameter.ratio) - 1.0) * (level - parameter.threshold)
                } else {
                    (level - state.knee_low) * ((level - state.knee_low) * -state.gain_reduction)
                };
                target = decibel_to_linear(gain);
            }

            let mut next_target = target;
            let coefficient;
            if previous_target - target <= 0.08 {
                if previous_target - target >= -0.08 {
                    if (gain_mean - target).abs() >= 0.001 {
                        next_target = previous_target;
                    }
                    coefficient = previous_coefficient;
                } else {
                    coefficient = parameter.release_coefficient;
                }
            } else {
                coefficient = parameter.attack_coefficient;
            }
            gain_mean += coefficient * (target - gain_mean);

            for (&sample, &start) in samples.iter().zip(output) {
                buffers[start + i] = sample * gain_mean * state.output_gain;
            }
            previous_target = next_target;
            previous_coefficient = coefficient;

            if let Some(statistics) = statistics.as_deref_mut() {
                statistics.minimum_gain =
                    ieee_minimum(statistics.minimum_gain, gain_mean * state.output_gain);
                statistics.maximum_mean = ieee_maximum(statistics.maximum_mean, mean);
                for (last, &sample) in statistics.last_samples.iter_mut().zip(samples.iter()) {
                    *last = (sample * (1.0 / 32768.0)).abs();
                }
            }
        }
        state.input_mean = input_mean;
        state.previous_target = previous_target;
        state.gain_mean = gain_mean;
        state.previous_coefficient = previous_coefficient;
    }
}
