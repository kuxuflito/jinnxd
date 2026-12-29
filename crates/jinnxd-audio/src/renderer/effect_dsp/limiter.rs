//! Limiter effect: parameter layout, state, statistics and both DSP command
//! versions. Version 2 adds statistics; with statistics disabled it equals version 1.
use super::{
    CHANNEL_MAX, DELAY_SAMPLES_MAX, EffectBuffers, MEMORY_CAP, RenderFault, STATUS_INVALID,
    channel_indices, ieee_maximum, ieee_minimum, is_channel_count_valid, read_f32, read_i32,
    read_u16,
};

/// Largest delay line of one limiter: [`DELAY_SAMPLES_MAX`] (one second at
/// 192 kHz) for each of six channels, 1,152,000 samples or 4.4 MiB. The
/// limiter keeps one flat line for all channels at a guest-chosen stride, so
/// the cap applies to its total length. Longer lines fault with
/// [`MEMORY_CAP`] instead of allocating. The console keeps the line in the
/// guest's work buffer; jinnxd keeps it in host memory, so the guest's
/// parameter alone must not size it.
pub(crate) const LIMITER_DELAY_SAMPLES_MAX: usize = DELAY_SAMPLES_MAX as usize * CHANNEL_MAX;

/// Wraps of the 32-bit delay position tried before the limiter faults; for some
/// negative periods the position never wraps below the period.
const POSITION_WRAPS_MAX: u32 = 1 << 16;

/// Guest limiter parameter, decoded from the effect's specific data.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct LimiterParameter {
    pub(crate) input: [u8; CHANNEL_MAX],
    pub(crate) output: [u8; CHANNEL_MAX],
    pub(crate) channel_count_max: u16,
    pub(crate) channel_count: u16,
    pub(crate) sample_rate: i32,
    pub(crate) look_ahead_time_max: i32,
    pub(crate) attack_time: i32,
    pub(crate) release_time: i32,
    pub(crate) look_ahead_time: i32,
    pub(crate) attack_coefficient: f32,
    pub(crate) release_coefficient: f32,
    pub(crate) threshold: f32,
    pub(crate) input_gain: f32,
    pub(crate) output_gain: f32,
    /// Delay position period of each channel.
    pub(crate) delay_sample_count_min: i32,
    /// Delay line stride of each channel.
    pub(crate) delay_sample_count_max: i32,
    /// Raw usage state: 0 initializes the state. Other values change nothing.
    pub(crate) status: u8,
    pub(crate) statistics_enabled: bool,
    pub(crate) statistics_reset: bool,
}

impl LimiterParameter {
    pub(crate) const SIZE: usize = 68;

    /// Decodes the effect's specific data. Flags are true for any nonzero byte.
    pub(crate) fn decode(bytes: &[u8]) -> Option<Self> {
        let bytes = bytes.get(..Self::SIZE)?;
        Some(Self {
            input: bytes[0..6].try_into().unwrap(),
            output: bytes[6..12].try_into().unwrap(),
            channel_count_max: read_u16(bytes, 12),
            channel_count: read_u16(bytes, 14),
            sample_rate: read_i32(bytes, 16),
            look_ahead_time_max: read_i32(bytes, 20),
            attack_time: read_i32(bytes, 24),
            release_time: read_i32(bytes, 28),
            look_ahead_time: read_i32(bytes, 32),
            attack_coefficient: read_f32(bytes, 36),
            release_coefficient: read_f32(bytes, 40),
            threshold: read_f32(bytes, 44),
            input_gain: read_f32(bytes, 48),
            output_gain: read_f32(bytes, 52),
            delay_sample_count_min: read_i32(bytes, 56),
            delay_sample_count_max: read_i32(bytes, 60),
            status: bytes[64],
            statistics_enabled: bytes[65] != 0,
            statistics_reset: bytes[66] != 0,
        })
    }

    /// Whether the channel count is 1, 2, 4 or 6, the counts the command
    /// generator emits a limiter command for.
    pub(crate) fn is_channel_count_valid(&self) -> bool {
        is_channel_count_valid(self.channel_count)
    }

    /// Input and output buffer indices of the command for a mix whose buffers
    /// start at `buffer_offset`. The limiter keeps the guest's channel order
    /// for every revision. Indices past the channel count are zero.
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

    /// Delay line length allocated at initialization: the channel count times
    /// the delay stride, as a wrapping 32-bit product. `None` when the product
    /// is negative; initialization then faults.
    pub(crate) fn delay_length(&self) -> Option<usize> {
        usize::try_from(i32::from(self.channel_count).wrapping_mul(self.delay_sample_count_max))
            .ok()
    }
}

/// Limiter DSP state. The default is the state before the first
/// initialization, which faults when an enabled limiter processes samples.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct LimiterState {
    initialized: bool,
    channels: usize,
    detector: [f32; CHANNEL_MAX],
    gain: [f32; CHANNEL_MAX],
    positions: [i32; CHANNEL_MAX],
    /// Storage allocated by [`LimiterState::prepare`]; the line is its prefix.
    storage: Box<[f32]>,
    delay_length: usize,
}

impl LimiterState {
    /// Bytes of delay storage the state holds after `prepare(parameter)`,
    /// faulting where `prepare` faults. With `None`, the current storage.
    pub(crate) fn storage_bytes(
        &self,
        parameter: Option<&LimiterParameter>,
    ) -> Result<usize, RenderFault> {
        let length = parameter
            .and_then(LimiterParameter::delay_length)
            .unwrap_or(0);
        if length > LIMITER_DELAY_SAMPLES_MAX {
            return Err(MEMORY_CAP);
        }
        Ok(self.storage.len().max(length) * size_of::<f32>())
    }

    /// Allocates delay storage for `parameter`; the only limiter call that
    /// allocates. Call at update time whenever the update sets status 0, before
    /// the quantum that initializes. Storage only grows: a smaller parameter
    /// keeps the larger allocation, bounded by [`LIMITER_DELAY_SAMPLES_MAX`]. A
    /// line above the cap faults without allocating; a negative length
    /// allocates nothing and faults when the state is created.
    pub(crate) fn prepare(&mut self, parameter: &LimiterParameter) -> Result<(), RenderFault> {
        let Some(length) = parameter.delay_length() else {
            return Ok(());
        };
        if length > LIMITER_DELAY_SAMPLES_MAX {
            return Err(MEMORY_CAP);
        }
        if length <= self.storage.len() {
            return Ok(());
        }
        // The current line stays in use until the state initializes, which a
        // disabled effect does not do.
        let mut storage = Vec::new();
        storage
            .try_reserve_exact(length)
            .map_err(RenderFault::Allocation)?;
        storage.extend_from_slice(self.delay_line());
        storage.resize(length, 0.0);
        self.storage = storage.into_boxed_slice();
        Ok(())
    }

    /// Replaces the state for `parameter` within prepared storage. On a fault
    /// the state is unchanged.
    fn initialize(&mut self, parameter: &LimiterParameter) -> Result<(), RenderFault> {
        let length = parameter
            .delay_length()
            .ok_or(RenderFault::IndexRange("limiter delay length"))?;
        if length > LIMITER_DELAY_SAMPLES_MAX {
            return Err(MEMORY_CAP);
        }
        let line = self
            .storage
            .get_mut(..length)
            .ok_or(RenderFault::IndexRange("limiter unprepared delay memory"))?;
        line.fill(0.0);
        self.delay_length = length;
        self.initialized = true;
        self.channels = usize::from(parameter.channel_count);
        self.detector = [0.0; CHANNEL_MAX];
        self.gain = [1.0; CHANNEL_MAX];
        self.positions = [0; CHANNEL_MAX];
        Ok(())
    }

    /// Whether an initialization has succeeded.
    #[cfg(test)]
    pub(crate) fn is_initialized(&self) -> bool {
        self.initialized
    }

    /// Detector averages of the channels allocated at initialization.
    #[cfg(test)]
    pub(crate) fn detector_averages(&self) -> &[f32] {
        &self.detector[..self.channels]
    }

    /// Compression gain averages of the channels allocated at initialization.
    #[cfg(test)]
    pub(crate) fn gain_averages(&self) -> &[f32] {
        &self.gain[..self.channels]
    }

    /// Delay positions of the channels allocated at initialization.
    #[cfg(test)]
    pub(crate) fn delay_positions(&self) -> &[i32] {
        &self.positions[..self.channels]
    }

    /// The delay line of all channels, each `delay_sample_count_max` samples
    /// apart as allocated.
    pub(crate) fn delay_line(&self) -> &[f32] {
        &self.storage[..self.delay_length]
    }
}

/// Statistics written to the effect's DSP result state by version 2.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct LimiterStatistics {
    pub(crate) input_max: [f32; CHANNEL_MAX],
    pub(crate) compression_gain_min: [f32; CHANNEL_MAX],
}

impl LimiterStatistics {
    pub(crate) const SIZE: usize = 48;

    pub(crate) fn decode(bytes: &[u8]) -> Option<Self> {
        let bytes = bytes.get(..Self::SIZE)?;
        Some(Self {
            input_max: std::array::from_fn(|i| read_f32(bytes, i * 4)),
            compression_gain_min: std::array::from_fn(|i| read_f32(bytes, 24 + i * 4)),
        })
    }

    pub(crate) fn encode(&self) -> [u8; Self::SIZE] {
        let mut bytes = [0; Self::SIZE];
        let values = self.input_max.into_iter().chain(self.compression_gain_min);
        for (chunk, value) in bytes.chunks_exact_mut(4).zip(values) {
            chunk.copy_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    /// Resets all six channels.
    pub(crate) fn reset(&mut self) {
        self.input_max = [0.0; CHANNEL_MAX];
        self.compression_gain_min = [1.0; CHANNEL_MAX];
    }
}

/// The delay position wrap: `while position >= min { position -= min }` in
/// wrapping 32-bit arithmetic, computed without the subtraction loop: a
/// negative period advances in whole wraps of the 32-bit position. A period of
/// zero, or a negative one whose wraps do not end within
/// [`POSITION_WRAPS_MAX`], faults instead of looping forever.
fn wrap_position(position: i32, min: i32) -> Result<i32, RenderFault> {
    if position < min {
        return Ok(position);
    }
    if min > 0 {
        return Ok(position % min);
    }
    if min == 0 {
        return Err(RenderFault::IndexRange("limiter delay position"));
    }
    // A negative period adds its magnitude until the position wraps below it.
    let step = -i64::from(min);
    let mut position = i64::from(position);
    for _ in 0..POSITION_WRAPS_MAX {
        let steps = (i64::from(i32::MAX) - position) / step + 1;
        position += steps * step - (1i64 << 32);
        if position < i64::from(min) {
            return Ok(position as i32);
        }
    }
    Err(RenderFault::IndexRange("limiter delay position"))
}

impl LimiterState {
    /// Runs one limiter command over a quantum, channel by channel.
    ///
    /// `parameter` is the command's copy and `enabled` the effect's enabled
    /// flag, both taken at generation. Version 1, and version 2 without
    /// statistics, pass `None` for `statistics`. An enabled command first
    /// applies the parameter status and, with a valid channel count, a
    /// statistics reset; then, if every buffer fits, it processes the samples,
    /// or copies each input to a differing output when disabled or when the
    /// channel count is invalid.
    ///
    /// Faults on an uninitialized state, more channels than were initialized,
    /// a delay index outside the delay line or a negative delay length. It
    /// also faults when an initialization finds storage that
    /// [`prepare`](Self::prepare) did not allocate or a line above
    /// [`LIMITER_DELAY_SAMPLES_MAX`]; it never allocates. Samples, state and
    /// statistics processed before the fault remain.
    pub(crate) fn process(
        &mut self,
        parameter: &LimiterParameter,
        enabled: bool,
        mut statistics: Option<&mut LimiterStatistics>,
        buffers: &mut EffectBuffers<'_>,
    ) -> Result<(), RenderFault> {
        let channel_count = usize::from(parameter.channel_count);
        if channel_count > CHANNEL_MAX {
            return Err(RenderFault::IndexRange("effect channel"));
        }
        let active = enabled && parameter.is_channel_count_valid();
        if enabled && parameter.status == STATUS_INVALID {
            self.initialize(parameter)?;
        }
        if active
            && parameter.statistics_reset
            && let Some(statistics) = statistics.as_deref_mut()
        {
            statistics.reset();
        }
        if !buffers.fits(channel_count) {
            return Ok(());
        }
        if active {
            self.process_enabled(parameter, statistics, buffers)
        } else {
            buffers.copy_through(channel_count);
            Ok(())
        }
    }

    fn process_enabled(
        &mut self,
        parameter: &LimiterParameter,
        mut statistics: Option<&mut LimiterStatistics>,
        buffers: &mut EffectBuffers<'_>,
    ) -> Result<(), RenderFault> {
        let state = self;
        let channels = usize::from(parameter.channel_count);
        let sample_count = buffers.sample_count;
        let (input, output) = (&buffers.inputs[..channels], &buffers.outputs[..channels]);
        let buffers = &mut *buffers.samples;
        if sample_count == 0 {
            return Ok(());
        }
        if !state.initialized {
            return Err(RenderFault::MissingEffectState("limiter state"));
        }

        let stride = parameter.delay_sample_count_max;
        for channel in 0..channels {
            if channel >= state.channels {
                return Err(RenderFault::IndexRange("limiter channel"));
            }
            let delay_start = (channel as i32).wrapping_mul(stride);
            for i in 0..sample_count {
                let raw = buffers[input[channel] + i];
                let sample = (raw / 32767.0) * parameter.input_gain;
                let level = sample.abs();

                let detector = &mut state.detector[channel];
                let coefficient = if level > *detector {
                    parameter.attack_coefficient
                } else {
                    parameter.release_coefficient
                };
                *detector += coefficient * (level - *detector);
                let attenuation = if *detector > parameter.threshold {
                    parameter.threshold / *detector
                } else {
                    1.0
                };

                let gain = &mut state.gain[channel];
                let coefficient = if *gain > attenuation {
                    parameter.attack_coefficient
                } else {
                    parameter.release_coefficient
                };
                *gain += coefficient * (attenuation - *gain);
                let gain = *gain;

                let position = state.positions[channel];
                let delayed = usize::try_from(delay_start.wrapping_add(position))
                    .ok()
                    .and_then(|index| state.storage[..state.delay_length].get_mut(index))
                    .ok_or(RenderFault::IndexRange("limiter delay"))?;
                let output_sample = *delayed * gain * parameter.output_gain;
                buffers[output[channel] + i] = output_sample * 32767.0;
                *delayed = sample;
                state.positions[channel] =
                    wrap_position(position.wrapping_add(1), parameter.delay_sample_count_min)?;

                if let Some(statistics) = statistics.as_deref_mut() {
                    statistics.input_max[channel] =
                        ieee_maximum(statistics.input_max[channel], level);
                    statistics.compression_gain_min[channel] =
                        ieee_minimum(statistics.compression_gain_min[channel], gain);
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::wrap_position;

    /// The subtraction loop itself, for periods that terminate quickly.
    fn spin(mut position: i32, min: i32) -> i32 {
        while position >= min {
            position = position.wrapping_sub(min);
        }
        position
    }

    #[test]
    fn position_wrap_matches_the_subtraction_loop() {
        for (position, min) in [
            (5, 3),
            (2, 3),
            (3, 3),
            (1_000_000, 7),
            (-4, 3),
            (0, -1_000_000),
            (999_999, -1_000_000),
            (-5, -4),
            (i32::MAX, -1_000_000),
            (12, -(1 << 30)),
        ] {
            assert_eq!(
                wrap_position(position, min).unwrap(),
                spin(position, min),
                "{position} {min}"
            );
        }
        assert!(wrap_position(0, 0).is_err());
        assert_eq!(wrap_position(-1, 0).unwrap(), -1);
        assert!(wrap_position(0, i32::MIN).is_err());
    }
}
