//! The delay effect: one low-passed feedback delay line per channel with
//! feedback spread between neighbouring channels.
use super::delay_line::{DelayLine, Line, line_length};
use super::{
    CHANNEL_MAX, EffectBuffers, RenderFault, STATUS_INVALID, STATUS_NEW, capped_sample_rate,
    channel_indices, is_channel_count_valid, legacy_to_resource_order, q14, read_u16, read_u32,
};

/// The guest's delay parameter. Times are milliseconds; the sample rate is in
/// hertz and the gains are Q14 fixed point.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DelayParameter {
    pub(crate) input: [u8; CHANNEL_MAX],
    pub(crate) output: [u8; CHANNEL_MAX],
    pub(crate) channel_count_max: u16,
    pub(crate) channel_count: u16,
    pub(crate) delay_time_max: u32,
    pub(crate) delay_time: u32,
    pub(crate) sample_rate: u32,
    pub(crate) in_gain: u32,
    pub(crate) feedback_gain: u32,
    pub(crate) out_gain: u32,
    pub(crate) dry_gain: u32,
    pub(crate) channel_spread: u32,
    pub(crate) low_pass_amount: u32,
    /// Raw usage state; only invalid (0) and new (1) change processing.
    pub(crate) status: u8,
}

impl DelayParameter {
    /// Size of the effect-specific data the parameter occupies.
    pub(crate) const SIZE: usize = 53;

    pub(crate) fn decode(bytes: &[u8]) -> Option<Self> {
        let bytes = bytes.get(..Self::SIZE)?;
        Some(Self {
            input: bytes[0..6].try_into().unwrap(),
            output: bytes[6..12].try_into().unwrap(),
            channel_count_max: read_u16(bytes, 12),
            channel_count: read_u16(bytes, 14),
            delay_time_max: read_u32(bytes, 16),
            delay_time: read_u32(bytes, 20),
            sample_rate: read_u32(bytes, 24),
            in_gain: read_u32(bytes, 28),
            feedback_gain: read_u32(bytes, 32),
            out_gain: read_u32(bytes, 36),
            dry_gain: read_u32(bytes, 40),
            channel_spread: read_u32(bytes, 44),
            low_pass_amount: read_u32(bytes, 48),
            status: bytes[52],
        })
    }

    /// Whether the channel count is 1, 2, 4 or 6, the counts the command
    /// generator emits a delay command for.
    pub(crate) fn is_channel_count_valid(&self) -> bool {
        is_channel_count_valid(self.channel_count)
    }

    /// Input and output buffer indices of the command for a mix whose buffers
    /// start at `buffer_offset`. Before REV11 (`new_channel_mapping` false) a
    /// six-channel delay reorders the guest's legacy surround channels.
    /// Indices past the channel count are zero.
    pub(crate) fn buffer_indices(
        &self,
        buffer_offset: u32,
        new_channel_mapping: bool,
    ) -> ([u16; CHANNEL_MAX], [u16; CHANNEL_MAX]) {
        let count = usize::from(self.channel_count).min(CHANNEL_MAX);
        let mut input = channel_indices(buffer_offset, &self.input, count);
        let mut output = channel_indices(buffer_offset, &self.output, count);
        if !new_channel_mapping && self.channel_count == 6 {
            legacy_to_resource_order(&mut input);
            legacy_to_resource_order(&mut output);
        }
        (input, output)
    }

    /// Delay-line sample rate in samples per millisecond: the Q14 hertz
    /// value's integer part divided by 1000. Faults above the cap.
    fn line_sample_rate(&self) -> Result<u32, RenderFault> {
        capped_sample_rate((self.sample_rate >> 14) / 1000)
    }

    /// Storage length of each line, faulting above the caps.
    fn line_length(&self) -> Result<usize, RenderFault> {
        line_length(self.line_sample_rate()?, self.delay_time_max as f32)
    }

    /// Lines an initialization creates for this parameter.
    fn line_count(&self) -> usize {
        usize::from(self.channel_count).min(CHANNEL_MAX)
    }
}

/// Delay lines, low-pass history and derived gains of one delay effect.
///
/// A new state is uninitialized: an enabled command whose status is not
/// invalid faults on its first sample until an invalid status creates the
/// lines.
#[derive(Debug, Default)]
pub(crate) struct DelayState {
    pub(crate) lines: [DelayLine; CHANNEL_MAX],
    /// Lines created by the last initialization; zero before the first.
    pub(crate) line_count: usize,
    pub(crate) low_pass: [f32; CHANNEL_MAX],
    pub(crate) feedback_gain: f32,
    pub(crate) feedback_base_gain: f32,
    pub(crate) feedback_cross_gain: f32,
    pub(crate) low_pass_feedback_gain: f32,
    pub(crate) low_pass_base_gain: f32,
}

impl DelayState {
    /// Reserves delay-line storage for `parameter`, keeping the current lines.
    /// Call it whenever an update stores a parameter that a command may later
    /// carry. A sample rate or maximum delay above the caps faults without
    /// reserving.
    pub(crate) fn prepare(&mut self, parameter: &DelayParameter) -> Result<(), RenderFault> {
        let length = parameter.line_length()?;
        for line in &mut self.lines[..parameter.line_count()] {
            line.reserve(length)?;
        }
        Ok(())
    }

    /// Bytes of line storage the state holds after `prepare(parameter)`,
    /// faulting where `prepare` faults. With `None`, the current storage.
    pub(crate) fn storage_bytes(
        &self,
        parameter: Option<&DelayParameter>,
    ) -> Result<usize, RenderFault> {
        let (length, count) = match parameter {
            Some(parameter) => (parameter.line_length()?, parameter.line_count()),
            None => (0, 0),
        };
        Ok(self
            .lines
            .iter()
            .enumerate()
            .map(|(i, line)| line.bytes_for(if i < count { length } else { 0 }))
            .sum())
    }

    /// Creates the lines and derived gains, within storage `prepare` reserved.
    /// On a fault, including unprepared storage, the previous state is kept.
    fn initialize(&mut self, parameter: &DelayParameter) -> Result<(), RenderFault> {
        let length = parameter.line_length()?;
        let count = parameter.line_count();
        if !self.lines[..count].iter().all(|line| line.fits(length)) {
            return Err(RenderFault::IndexRange("delay unprepared memory"));
        }
        let sample_rate = parameter.line_sample_rate()?;
        self.line_count = count;
        for line in &mut self.lines[..self.line_count] {
            line.reset(sample_rate, parameter.delay_time_max as f32, length);
            line.set_delay(parameter.delay_time as f32);
        }
        self.low_pass = [0.0; CHANNEL_MAX];
        self.update_parameter(parameter);
        Ok(())
    }

    /// Recomputes the derived gains. Delay times change only on initialization.
    fn update_parameter(&mut self, parameter: &DelayParameter) {
        self.feedback_gain = q14(parameter.feedback_gain.into()) * 0.98;
        let spread = q14(parameter.channel_spread.into());
        self.feedback_base_gain = (1.0 - spread) * self.feedback_gain;
        self.feedback_cross_gain = if matches!(parameter.channel_count, 4 | 6) {
            spread * 0.5 * self.feedback_gain
        } else {
            spread * self.feedback_gain
        };
        self.low_pass_feedback_gain = 0.95 * q14(parameter.low_pass_amount.into());
        self.low_pass_base_gain = 1.0 - self.low_pass_feedback_gain;
    }

    /// Runs one delay command over a quantum.
    ///
    /// `parameter` is the command's copy and `enabled` the effect's enabled
    /// flag, both taken at generation. An enabled command first applies the
    /// parameter status; then, if every buffer fits, it processes the samples,
    /// or copies each input to a differing output when disabled or when the
    /// channel count is invalid. A fault keeps the samples and state written
    /// before it.
    pub(crate) fn process(
        &mut self,
        parameter: &DelayParameter,
        enabled: bool,
        buffers: &mut EffectBuffers<'_>,
    ) -> Result<(), RenderFault> {
        let channel_count = usize::from(parameter.channel_count);
        if channel_count > CHANNEL_MAX {
            return Err(RenderFault::IndexRange("effect channel"));
        }
        if enabled {
            match parameter.status {
                STATUS_INVALID => self.initialize(parameter)?,
                STATUS_NEW => self.update_parameter(parameter),
                _ => {}
            }
        }
        if !buffers.fits(channel_count) {
            return Ok(());
        }
        if enabled && parameter.is_channel_count_valid() {
            self.process_enabled(parameter, buffers)
        } else {
            buffers.copy_through(channel_count);
            Ok(())
        }
    }

    fn process_enabled(
        &mut self,
        parameter: &DelayParameter,
        buffers: &mut EffectBuffers<'_>,
    ) -> Result<(), RenderFault> {
        let channels = usize::from(parameter.channel_count);
        let feedback_gain = q14(parameter.feedback_gain.into());
        let in_gain = q14(parameter.in_gain.into());
        let dry_gain = q14(parameter.dry_gain.into());
        let out_gain = q14(parameter.out_gain.into());
        let matrix = self.feedback_matrix(channels, feedback_gain);
        for i in 0..buffers.sample_count {
            let mut input = [0.0f32; CHANNEL_MAX];
            let mut delayed = [0.0f32; CHANNEL_MAX];
            for (value, &start) in input.iter_mut().zip(&buffers.inputs).take(channels) {
                *value = buffers.samples[start + i] * 64.0;
            }
            for (channel, value) in delayed.iter_mut().enumerate().take(channels) {
                *value = self.line(channel)?.read();
            }
            let mut feedback = [0.0f32; CHANNEL_MAX];
            if channels == 1 {
                feedback[0] = input[0] * in_gain + delayed[0] * feedback_gain;
            } else {
                for (row, value) in feedback.iter_mut().enumerate().take(channels) {
                    let mut sum = matrix[row][0] * delayed[0];
                    for column in 1..channels {
                        sum += matrix[row][column] * delayed[column];
                    }
                    *value = sum + input[row] * in_gain;
                }
            }
            for (channel, &value) in feedback.iter().enumerate().take(channels) {
                let filtered = self.low_pass_feedback_gain * self.low_pass[channel]
                    + value * self.low_pass_base_gain;
                self.low_pass[channel] = filtered;
                self.lines[channel].update(filtered);
            }
            for channel in 0..channels {
                buffers.samples[buffers.outputs[channel] + i] =
                    (input[channel] * dry_gain + delayed[channel] * out_gain) / 64.0;
            }
        }
        Ok(())
    }

    /// A line created by the last initialization. Any other faults: as a
    /// missing state before the first initialization, as an index fault
    /// after.
    fn line(&self, channel: usize) -> Result<&DelayLine, RenderFault> {
        if self.line_count == 0 {
            Err(RenderFault::MissingEffectState("delay state"))
        } else if channel < self.line_count {
            Ok(&self.lines[channel])
        } else {
            Err(RenderFault::IndexRange("delay line"))
        }
    }

    /// Feedback matrices by channel count. Zero entries still multiply, so an
    /// infinite delayed sample spreads NaN to every channel. The six-channel
    /// low-frequency row uses the parameter's unscaled feedback gain.
    fn feedback_matrix(
        &self,
        channels: usize,
        feedback_gain: f32,
    ) -> [[f32; CHANNEL_MAX]; CHANNEL_MAX] {
        let (b, c) = (self.feedback_base_gain, self.feedback_cross_gain);
        match channels {
            2 => [
                [b, c, 0.0, 0.0, 0.0, 0.0],
                [c, b, 0.0, 0.0, 0.0, 0.0],
                [0.0; CHANNEL_MAX],
                [0.0; CHANNEL_MAX],
                [0.0; CHANNEL_MAX],
                [0.0; CHANNEL_MAX],
            ],
            4 => [
                [b, c, c, 0.0, 0.0, 0.0],
                [c, b, 0.0, c, 0.0, 0.0],
                [c, 0.0, b, c, 0.0, 0.0],
                [0.0, c, c, b, 0.0, 0.0],
                [0.0; CHANNEL_MAX],
                [0.0; CHANNEL_MAX],
            ],
            _ => [
                [b, 0.0, c, 0.0, c, 0.0],
                [0.0, b, c, 0.0, 0.0, c],
                [c, c, b, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, feedback_gain, 0.0, 0.0],
                [c, 0.0, 0.0, 0.0, b, c],
                [0.0, c, 0.0, 0.0, c, b],
            ],
        }
    }
}
