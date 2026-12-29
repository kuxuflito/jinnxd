//! The reverb effect: early reflections tapped from a pre-delay line and a
//! four-line feedback delay network for the late reverberation.
use super::delay_line::{DecayDelay, DelayLine, Line, line_length, sample_count};
use super::{
    CHANNEL_MAX, EffectBuffers, RenderFault, STATUS_INVALID, STATUS_NEW, capped_sample_rate,
    channel_indices, is_channel_count_valid, pow10, q14, read_i32, read_u16, read_u32,
    resource_to_legacy_order,
};

const LINES: usize = 4;
const EARLY_TAPS: usize = 10;
/// Late mode whose delay times size the feedback and decay lines: the
/// longest, equal to the hall.
const LATE_MODE_LIMIT: usize = 4;

/// Feedback delay network times in milliseconds for room, hall, plate,
/// cathedral and the sizing limit. Some literals carry more digits than an
/// `f32` holds.
#[expect(
    clippy::excessive_precision,
    reason = "the delay-time table preserves the recorded decimal coefficients before f32 rounding"
)]
const FDN_DELAY_TIMES: [[f32; LINES]; 5] = [
    [53.953247, 79.192566, 116.238770, 130.615295],
    [53.953247, 79.192566, 116.238770, 170.615295],
    [5.0, 10.0, 5.0, 10.0],
    [47.03, 71.0, 103.0, 170.0],
    [53.953247, 79.192566, 116.238770, 170.615295],
];
const DECAY_DELAY_TIMES: [[f32; LINES]; 5] = [
    [7.0, 9.0, 13.0, 17.0],
    [7.0, 9.0, 13.0, 17.0],
    [1.0, 1.0, 1.0, 1.0],
    [7.0, 7.0, 13.0, 9.0],
    [7.0, 9.0, 13.0, 17.0],
];
/// Early reflection delays and gains: the room's, used for every early
/// mode.
const EARLY_DELAY_TIMES: [f32; EARLY_TAPS] = [0.0, 3.5, 2.8, 3.9, 2.7, 13.4, 7.9, 8.4, 9.9, 12.0];
const EARLY_GAIN_BASE: [f32; EARLY_TAPS] =
    [0.70, 0.68, 0.70, 0.68, 0.70, 0.68, 0.70, 0.68, 0.68, 0.68];
/// Pre-delay of the late reverberation per early mode: room, chamber, hall,
/// cathedral and disabled.
const PRE_DELAY_TIMES: [f32; 5] = [12.5, 40.0, 50.0, 50.0, 0.0];

/// Output channel of each early tap. Surround taps also feed the
/// low-frequency channel, which is then scaled by 0.2.
const EARLY_MONO: [usize; EARLY_TAPS] = [0; EARLY_TAPS];
const EARLY_STEREO: [usize; EARLY_TAPS] = [0, 0, 1, 1, 0, 1, 0, 0, 1, 1];
const EARLY_QUADRAPHONIC: [usize; EARLY_TAPS] = [0, 0, 1, 1, 0, 1, 2, 2, 3, 3];
const EARLY_SURROUND: [usize; EARLY_TAPS] = [0, 0, 1, 1, 4, 4, 2, 2, 3, 3];
const FRONT_CENTER: usize = 4;
const LOW_FREQUENCY: usize = 5;
/// Late outputs: (feedback line, output channel).
const LATE_MONO: [(usize, usize); 4] = [(0, 0), (1, 0), (2, 0), (3, 0)];
const LATE_STEREO: [(usize, usize); 4] = [(2, 0), (0, 0), (3, 1), (1, 1)];
const LATE_QUADRAPHONIC: [(usize, usize); 4] = [(0, 0), (1, 1), (2, 2), (3, 3)];
/// The surround front center takes the delayed difference of lines 2 and 3 instead.
const LATE_SURROUND: [(usize, usize); 5] = [(0, 0), (1, 1), (2, 2), (3, 3), (3, 5)];

/// The guest's reverb parameter. The sample rate is Q14 kilohertz, the
/// pre-delay Q14 milliseconds and the gains, decay time, high-frequency decay
/// ratio and coloration Q14 fixed point.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ReverbParameter {
    pub(crate) input: [u8; CHANNEL_MAX],
    pub(crate) output: [u8; CHANNEL_MAX],
    pub(crate) channel_count_max: u16,
    pub(crate) channel_count: u16,
    pub(crate) sample_rate: i32,
    pub(crate) early_mode: u32,
    pub(crate) early_gain: i32,
    pub(crate) pre_delay_time: i32,
    pub(crate) late_mode: u32,
    pub(crate) late_gain: i32,
    pub(crate) decay_time: i32,
    pub(crate) high_frequency_decay_ratio: i32,
    pub(crate) coloration: i32,
    pub(crate) reverb_gain: i32,
    pub(crate) out_gain: i32,
    pub(crate) dry_gain: i32,
    /// Raw usage state; only invalid (0) and new (1) change processing.
    pub(crate) status: u8,
}

impl ReverbParameter {
    /// Size of the effect-specific data the parameter occupies.
    pub(crate) const SIZE: usize = 65;

    pub(crate) fn decode(bytes: &[u8]) -> Option<Self> {
        let bytes = bytes.get(..Self::SIZE)?;
        let int = |offset| read_i32(bytes, offset);
        Some(Self {
            input: bytes[0..6].try_into().unwrap(),
            output: bytes[6..12].try_into().unwrap(),
            channel_count_max: read_u16(bytes, 12),
            channel_count: read_u16(bytes, 14),
            sample_rate: int(16),
            early_mode: read_u32(bytes, 20),
            early_gain: int(24),
            pre_delay_time: int(28),
            late_mode: read_u32(bytes, 32),
            late_gain: int(36),
            decay_time: int(40),
            high_frequency_decay_ratio: int(44),
            coloration: int(48),
            reverb_gain: int(52),
            out_gain: int(56),
            dry_gain: int(60),
            status: bytes[64],
        })
    }

    /// Whether the channel count is 1, 2, 4 or 6, the counts the command
    /// generator emits a reverb command for.
    pub(crate) fn is_channel_count_valid(&self) -> bool {
        is_channel_count_valid(self.channel_count)
    }

    /// Input and output buffer indices of the command for a mix whose buffers
    /// start at `buffer_offset`. From REV11 (`new_channel_mapping` true) a
    /// six-channel reverb converts the channel resource order back to the
    /// legacy order its processing expects. Indices past the channel count
    /// are zero.
    pub(crate) fn buffer_indices(
        &self,
        buffer_offset: u32,
        new_channel_mapping: bool,
    ) -> ([u16; CHANNEL_MAX], [u16; CHANNEL_MAX]) {
        let count = usize::from(self.channel_count).min(CHANNEL_MAX);
        let mut input = channel_indices(buffer_offset, &self.input, count);
        let mut output = channel_indices(buffer_offset, &self.output, count);
        if new_channel_mapping && self.channel_count == 6 {
            resource_to_legacy_order(&mut input);
            resource_to_legacy_order(&mut output);
        }
        (input, output)
    }

    /// Sample rate in samples per millisecond: the Q14 kilohertz value as a
    /// float, truncated. Faults above the cap.
    fn line_sample_rate(&self) -> Result<u32, RenderFault> {
        capped_sample_rate(q14((self.sample_rate as u32).into()) as u32)
    }

    /// Index of the early mode's pre-delay time; a mode past the table faults.
    fn pre_delay_index(&self) -> Result<usize, RenderFault> {
        let index = self.early_mode as i32;
        usize::try_from(index)
            .ok()
            .filter(|&index| index < PRE_DELAY_TIMES.len())
            .ok_or(RenderFault::IndexRange("reverb early mode"))
    }

    /// Row of the late mode's delay times: the mode times four in wrapping
    /// 32-bit arithmetic, divided by four, so a mode such as `0x4000_0001`
    /// selects the hall.
    fn late_index(&self) -> Result<usize, RenderFault> {
        let start = (self.late_mode as i32).wrapping_mul(LINES as i32);
        usize::try_from(start)
            .ok()
            .map(|start| start / LINES)
            .filter(|&row| row < FDN_DELAY_TIMES.len())
            .ok_or(RenderFault::IndexRange("reverb late mode"))
    }
}

/// Delay lines and derived values of one reverb effect.
///
/// A new state is uninitialized: an enabled command whose status is not
/// invalid faults until an invalid status creates the lines.
#[derive(Debug, Default)]
pub(crate) struct ReverbState {
    pub(crate) initialized: bool,
    pub(crate) fdn: [DelayLine; LINES],
    pub(crate) decay: [DecayDelay; LINES],
    pub(crate) pre_delay: DelayLine,
    pub(crate) front_center: DelayLine,
    pub(crate) early_delay: [u32; EARLY_TAPS],
    pub(crate) early_gain: [f32; EARLY_TAPS],
    pub(crate) late_pre_delay: u32,
    pub(crate) high_frequency_direct_gain: [f32; LINES],
    pub(crate) high_frequency_previous_gain: [f32; LINES],
    pub(crate) previous_feedback: [f32; LINES],
}

/// Storage lengths of every line: feedback, decay, pre-delay and front center.
struct Lengths {
    fdn: [usize; LINES],
    decay: [usize; LINES],
    pre_delay: usize,
    front_center: usize,
}

impl Lengths {
    /// Lengths an initialization needs: feedback and decay lines sized by
    /// the hall delays, the pre-delay by its REV3 limit, and 5 ms of front center.
    fn new(sample_rate: u32, long_pre_delay: bool) -> Result<Self, RenderFault> {
        let limit = &FDN_DELAY_TIMES[LATE_MODE_LIMIT];
        let decay_limit = &DECAY_DELAY_TIMES[LATE_MODE_LIMIT];
        let mut lengths = Lengths {
            fdn: [0; LINES],
            decay: [0; LINES],
            pre_delay: line_length(sample_rate, pre_delay_max(long_pre_delay))?,
            front_center: line_length(sample_rate, 5.0)?,
        };
        for i in 0..LINES {
            lengths.fdn[i] = line_length(sample_rate, limit[i])?;
            lengths.decay[i] = line_length(sample_rate, decay_limit[i])?;
        }
        Ok(lengths)
    }
}

fn pre_delay_max(long_pre_delay: bool) -> f32 {
    if long_pre_delay { 350.0 } else { 150.0 }
}

impl ReverbState {
    /// Reserves line storage for `parameter`, keeping the current lines.
    /// Call it whenever an update stores a parameter that a command may later
    /// carry; `long_pre_delay` is the renderer's REV3 support. A sample rate
    /// above the cap faults without reserving.
    pub(crate) fn prepare(
        &mut self,
        parameter: &ReverbParameter,
        long_pre_delay: bool,
    ) -> Result<(), RenderFault> {
        let lengths = Lengths::new(parameter.line_sample_rate()?, long_pre_delay)?;
        for i in 0..LINES {
            self.fdn[i].reserve(lengths.fdn[i])?;
            self.decay[i].line.reserve(lengths.decay[i])?;
        }
        self.pre_delay.reserve(lengths.pre_delay)?;
        self.front_center.reserve(lengths.front_center)
    }

    /// Bytes of line storage the state holds after `prepare(parameter,
    /// long_pre_delay)`, faulting where `prepare` faults. With `None`, the
    /// current storage.
    pub(crate) fn storage_bytes(
        &self,
        parameter: Option<&ReverbParameter>,
        long_pre_delay: bool,
    ) -> Result<usize, RenderFault> {
        let lengths = match parameter {
            Some(parameter) => Lengths::new(parameter.line_sample_rate()?, long_pre_delay)?,
            None => Lengths {
                fdn: [0; LINES],
                decay: [0; LINES],
                pre_delay: 0,
                front_center: 0,
            },
        };
        let mut bytes = self.pre_delay.bytes_for(lengths.pre_delay)
            + self.front_center.bytes_for(lengths.front_center);
        for i in 0..LINES {
            bytes += self.fdn[i].bytes_for(lengths.fdn[i])
                + self.decay[i].line.bytes_for(lengths.decay[i]);
        }
        Ok(bytes)
    }

    /// Whether every line fits `lengths` without allocating.
    fn fits(&self, lengths: &Lengths) -> bool {
        (0..LINES)
            .all(|i| self.fdn[i].fits(lengths.fdn[i]) && self.decay[i].line.fits(lengths.decay[i]))
            && self.pre_delay.fits(lengths.pre_delay)
            && self.front_center.fits(lengths.front_center)
    }

    /// Creates the lines and derived values, within storage `prepare`
    /// reserved. On a fault, including unprepared storage or an early or late mode that the
    /// parameter update rejects, the previous state is kept.
    fn initialize(
        &mut self,
        parameter: &ReverbParameter,
        long_pre_delay: bool,
    ) -> Result<(), RenderFault> {
        let sample_rate = parameter.line_sample_rate()?;
        let lengths = Lengths::new(sample_rate, long_pre_delay)?;
        if !self.fits(&lengths) {
            return Err(RenderFault::IndexRange("reverb unprepared memory"));
        }
        parameter.pre_delay_index()?;
        parameter.late_index()?;
        let limit = &FDN_DELAY_TIMES[LATE_MODE_LIMIT];
        let decay_limit = &DECAY_DELAY_TIMES[LATE_MODE_LIMIT];
        for i in 0..LINES {
            self.fdn[i].reset(sample_rate, limit[i], lengths.fdn[i]);
            self.decay[i]
                .line
                .reset(sample_rate, decay_limit[i], lengths.decay[i]);
            self.decay[i].decay_rate = 0.0;
        }
        self.pre_delay.reset(
            sample_rate,
            pre_delay_max(long_pre_delay),
            lengths.pre_delay,
        );
        self.front_center
            .reset(sample_rate, 5.0, lengths.front_center);
        self.initialized = true;
        self.update_parameter(parameter)
    }

    /// Recomputes early taps, pre-delay, line delays and decay gains. An
    /// invalid early mode faults after the early taps are written and an
    /// invalid late mode after the pre-delay is written.
    fn update_parameter(&mut self, parameter: &ReverbParameter) -> Result<(), RenderFault> {
        if !self.initialized {
            return Err(RenderFault::MissingEffectState("reverb state"));
        }
        let sample_rate = parameter.line_sample_rate()?;
        let pre_delay = q14(parameter.pre_delay_time.into());
        let early_gain = q14(parameter.early_gain.into());
        let coloration = q14(parameter.coloration.into());
        let decay_time = q14(parameter.decay_time.into());
        for i in 0..EARLY_TAPS {
            self.early_delay[i] = sample_count(sample_rate, EARLY_DELAY_TIMES[i] + pre_delay)
                .min(self.pre_delay.delay_max)
                .wrapping_add(1);
            self.early_gain[i] = EARLY_GAIN_BASE[i] * early_gain;
        }
        if parameter.channel_count == 2 {
            self.early_gain[4] *= 0.5;
            self.early_gain[5] *= 0.5;
        }
        let pre_delay_index = parameter.pre_delay_index()?;
        self.late_pre_delay =
            sample_count(sample_rate, PRE_DELAY_TIMES[pre_delay_index] + pre_delay)
                .min(self.pre_delay.delay_max);
        let late = parameter.late_index()?;
        let ratio = q14(parameter.high_frequency_decay_ratio.into());
        let cosine = (1280.0 / sample_rate as f32 * std::f32::consts::PI / 180.0).cos();
        for i in 0..LINES {
            self.fdn[i].set_delay(FDN_DELAY_TIMES[late][i]);
            self.decay[i].line.set_delay(DECAY_DELAY_TIMES[late][i]);
            let line_samples = self.decay[i].line.delay.wrapping_add(self.fdn[i].delay);
            let a = (-3 * i64::from(line_samples)) as f32;
            let b = a / (decay_time * sample_rate as f32);
            let (previous_gain, direct_gain) = if ratio < 0.995 {
                let e = pow10((1.0 / ratio - 1.0) * 2.0 / 100.0 * (b / 10.0));
                let f = 1.0 - e;
                let g = 2.0 - e * 2.0 * cosine;
                let h = (g * g - f * f * 4.0).sqrt();
                let c = (g - h) / (f * 2.0);
                (c, 1.0 - c)
            } else {
                (0.0, 1.0)
            };
            // Four digits of 1/sqrt(2), not the constant rounded to single
            // precision; this matches the recorded runs.
            #[expect(
                clippy::approx_constant,
                reason = "the DSP uses the four-digit coefficient 0.7071 rather than the rounded mathematical constant"
            )]
            let scale = 0.7071;
            self.high_frequency_direct_gain[i] = pow10(b / 1000.0) * direct_gain * scale;
            self.high_frequency_previous_gain[i] = previous_gain;
            self.previous_feedback[i] = 0.0;
            self.decay[i].decay_rate = 0.6 * (1.0 - coloration);
        }
        Ok(())
    }

    /// Runs one reverb command over a quantum.
    ///
    /// `parameter` is the command's copy and `enabled` the effect's enabled
    /// flag, both taken at generation; `long_pre_delay` is the renderer's REV3
    /// support and sizes the pre-delay line when the state is created. An
    /// enabled command first applies the parameter status; then, if every
    /// buffer fits, it processes the samples, or copies each input to a
    /// differing output when disabled or when the channel count is invalid.
    /// A fault keeps the samples and state written before it: an early tap
    /// past the pre-delay line faults on the sample where the line position
    /// returns to zero, after the earlier samples were written.
    pub(crate) fn process(
        &mut self,
        parameter: &ReverbParameter,
        enabled: bool,
        long_pre_delay: bool,
        buffers: &mut EffectBuffers<'_>,
    ) -> Result<(), RenderFault> {
        let channel_count = usize::from(parameter.channel_count);
        if channel_count > CHANNEL_MAX {
            return Err(RenderFault::IndexRange("effect channel"));
        }
        if enabled {
            match parameter.status {
                STATUS_INVALID => self.initialize(parameter, long_pre_delay)?,
                STATUS_NEW => self.update_parameter(parameter)?,
                _ => {}
            }
        }
        if !buffers.fits(channel_count) {
            return Ok(());
        }
        if !(enabled && parameter.is_channel_count_valid()) {
            buffers.copy_through(channel_count);
            return Ok(());
        }
        match channel_count {
            1 => self.process_layout(parameter, buffers, &EARLY_MONO, &LATE_MONO),
            2 => self.process_layout(parameter, buffers, &EARLY_STEREO, &LATE_STEREO),
            4 => self.process_layout(parameter, buffers, &EARLY_QUADRAPHONIC, &LATE_QUADRAPHONIC),
            _ => self.process_layout(parameter, buffers, &EARLY_SURROUND, &LATE_SURROUND),
        }
    }

    fn process_layout(
        &mut self,
        parameter: &ReverbParameter,
        buffers: &mut EffectBuffers<'_>,
        early_outputs: &[usize; EARLY_TAPS],
        late_outputs: &[(usize, usize)],
    ) -> Result<(), RenderFault> {
        if !self.initialized && buffers.sample_count > 0 {
            return Err(RenderFault::MissingEffectState("reverb state"));
        }
        let channels = usize::from(parameter.channel_count);
        let surround = channels == 6;
        let reverb_gain = q14(parameter.reverb_gain.into());
        let late_gain = q14(parameter.late_gain.into());
        let out_gain = q14(parameter.out_gain.into());
        let dry_gain = q14(parameter.dry_gain.into());
        for sample in 0..buffers.sample_count {
            let mut output = [0.0f32; CHANNEL_MAX];
            for (tap, &channel) in early_outputs.iter().enumerate() {
                let value = self.pre_delay.tap_unsafe(self.early_delay[tap], 0)?;
                output[channel] += value * self.early_gain[tap];
                if surround {
                    output[LOW_FREQUENCY] += value * self.early_gain[tap];
                }
            }
            if surround {
                output[LOW_FREQUENCY] *= 0.2;
            }
            let mut input = [0.0f32; CHANNEL_MAX];
            let mut pre_delay_input = 0.0f32;
            for (value, &start) in input.iter_mut().zip(&buffers.inputs).take(channels) {
                *value = buffers.samples[start + sample] * 64.0;
                pre_delay_input += *value * reverb_gain;
            }
            self.pre_delay.update(pre_delay_input);
            let late = self.pre_delay.tap(self.late_pre_delay)? * late_gain;

            let mut network = [0.0f32; LINES];
            for (i, value) in network.iter_mut().enumerate() {
                *value = self.fdn[i].read() * self.high_frequency_direct_gain[i]
                    + self.previous_feedback[i] * self.high_frequency_previous_gain[i];
                self.previous_feedback[i] = *value;
            }
            let feedback = [
                network[2] + network[1],
                -network[0] - network[3],
                network[0] - network[3],
                network[1] - network[2],
            ];
            for i in 0..LINES {
                network[i] = self.decay[i].update(feedback[i] + late);
                self.fdn[i].update(network[i]);
            }
            for &(line, channel) in late_outputs {
                output[channel] += network[line];
            }
            if surround {
                output[FRONT_CENTER] += self.front_center.update((network[2] - network[3]) * 0.5);
            }
            for channel in 0..channels {
                buffers.samples[buffers.outputs[channel] + sample] =
                    (output[channel] * out_gain + input[channel] * dry_gain) / 64.0;
            }
        }
        Ok(())
    }
}
