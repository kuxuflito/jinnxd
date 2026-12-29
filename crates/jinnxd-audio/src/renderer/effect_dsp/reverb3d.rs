//! The 3D reverb effect: its parameter, state and delay line. `DelayLine3d`
//! keeps its own wrap and tap rules and plugs into the shared
//! `DecayDelay` through `Line`.
//!
//! The command generator decodes the guest parameter with
//! [`Reverb3dParameter::decode`] and resolves buffer indices with
//! [`Reverb3dParameter::buffer_indices`]. When an update stores a parameter it
//! calls [`Reverb3dState::prepare`], which reserves the delay memory that
//! parameter needs. Each quantum it calls [`Reverb3dState::process`], which
//! never allocates. A new state is uninitialized.
//!
//! Every arithmetic step runs in the written operand order and single
//! precision, without fused multiply-add, and `f32::powf`, `cos` and `sin` call the host C
//! library, so the output matches the recorded runs.
use super::super::storage::reserve_total;
use super::delay_line::{DecayDelay, Line, line_length, sample_count, storage_bytes};
use super::{
    CHANNEL_MAX, EffectBuffers, RenderFault, STATUS_INVALID, STATUS_NEW, capped_sample_rate,
    channel_indices, ieee_minimum, is_channel_count_valid, pow10, read_f32, read_u16, read_u32,
    resource_to_legacy_order,
};
use std::hint::black_box;

const EARLY_COUNT: usize = 20;
const FDN_COUNT: usize = 4;
/// Pre-delay taps read one sample further back than the tap index.
const TAP_OFFSET: i32 = 1;

const FDN_DELAY_MIN_TIMES: [f32; FDN_COUNT] = [5.0, 6.0, 13.0, 14.0];
const FDN_DELAY_MAX_TIMES: [f32; FDN_COUNT] = [45.704, 82.782, 149.94, 271.58];
const DECAY_DELAY_MAX_TIMES_1: [f32; FDN_COUNT] = [17.0, 13.0, 9.0, 7.0];
const DECAY_DELAY_MAX_TIMES_2: [f32; FDN_COUNT] = [19.0, 11.0, 10.0, 6.0];
/// 1/sqrt(2) to four digits, not the exact constant; this matches the
/// recorded runs.
#[expect(
    clippy::approx_constant,
    reason = "the DSP uses the four-digit coefficient 0.7071 rather than the rounded mathematical constant"
)]
const FRAC_1_SQRT_2_FOUR_DIGITS: f32 = 0.7071;
const PRE_DELAY_MAX_TIME: f32 = 400.0;
const FRONT_CENTER_MAX_TIME: f32 = 5.0;
const EARLY_DELAY_TIMES: [f32; EARLY_COUNT] = [
    0.017136, 0.059154, 0.16173, 0.39019, 0.42526, 0.45541, 0.68974, 0.74591, 0.83384, 0.8595, 0.0,
    0.075024, 0.16879, 0.2999, 0.33744, 0.3719, 0.59901, 0.71674, 0.81786, 0.85166,
];
const EARLY_GAIN: [f32; EARLY_COUNT] = [
    0.67096, 0.61027, 1.0, 0.35680, 0.68361, 0.65978, 0.51939, 0.24712, 0.45945, 0.45021, 0.64196,
    0.54879, 0.92925, 0.38270, 0.72867, 0.69794, 0.5464, 0.24563, 0.45214, 0.44042,
];

/// Channel routing of one supported channel count.
struct Layout {
    /// Output slot of each early reflection, indexed by early reflection.
    early_outputs: &'static [usize],
    /// Early reflections in summation order. Surround visits each one twice.
    early_order: &'static [usize],
    /// Late reverberation line written to each output channel; `None` leaves
    /// the channel to the front-center path.
    feedback: &'static [Option<usize>],
}

const SEQUENTIAL: [usize; EARLY_COUNT] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
];
const MONO: Layout = Layout {
    early_outputs: &[0; EARLY_COUNT],
    early_order: &SEQUENTIAL,
    feedback: &[Some(0)],
};
const STEREO: Layout = Layout {
    early_outputs: &[0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1],
    early_order: &SEQUENTIAL,
    feedback: &[Some(0), Some(1)],
};
const QUADRAPHONIC: Layout = Layout {
    early_outputs: &[0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 0, 0, 0, 0, 3, 3, 3],
    early_order: &SEQUENTIAL,
    feedback: &[Some(0), Some(1), Some(2), Some(3)],
};
/// Surround output slots are indexed by early reflection, as in the other
/// layouts, so the two visits of a reflection add it twice to the same slot.
/// This matches the recorded runs.
const SURROUND: Layout = Layout {
    early_outputs: &[4, 5, 0, 5, 0, 5, 1, 5, 1, 5, 1, 5, 1, 5, 2, 5, 2, 5, 2, 5],
    early_order: &[
        0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13,
        14, 14, 15, 15, 16, 16, 17, 17, 18, 18, 19, 19,
    ],
    feedback: &[Some(0), Some(1), Some(2), Some(3), None, Some(3)],
};

/// The guest's 3D reverb parameter, the effect's specific data.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Reverb3dParameter {
    pub(crate) input: [u8; CHANNEL_MAX],
    pub(crate) output: [u8; CHANNEL_MAX],
    pub(crate) channel_count_max: u16,
    pub(crate) channel_count: u16,
    /// Sample rate in Hz; delay lengths use it divided by 1000.
    pub(crate) sample_rate: u32,
    pub(crate) room_hf: f32,
    pub(crate) hf_reference: f32,
    pub(crate) decay_time: f32,
    pub(crate) hf_decay_ratio: f32,
    pub(crate) room_gain: f32,
    pub(crate) reflections_gain: f32,
    pub(crate) reverb_gain: f32,
    pub(crate) diffusion: f32,
    pub(crate) reflection_delay: f32,
    pub(crate) reverb_delay_time: f32,
    pub(crate) density: f32,
    pub(crate) dry_gain: f32,
    /// Raw usage state byte; the guest supplies it unless the server set it.
    pub(crate) status: u8,
}

impl Reverb3dParameter {
    /// Size of the packed parameter.
    pub(crate) const SIZE: usize = 73;

    /// Decodes the packed layout; `None` when `bytes` is too short.
    pub(crate) fn decode(bytes: &[u8]) -> Option<Self> {
        let bytes = bytes.get(..Self::SIZE)?;
        let float = |offset| read_f32(bytes, offset);
        Some(Self {
            input: bytes[0..6].try_into().unwrap(),
            output: bytes[6..12].try_into().unwrap(),
            channel_count_max: read_u16(bytes, 12),
            channel_count: read_u16(bytes, 14),
            sample_rate: read_u32(bytes, 20),
            room_hf: float(24),
            hf_reference: float(28),
            decay_time: float(32),
            hf_decay_ratio: float(36),
            room_gain: float(40),
            reflections_gain: float(44),
            reverb_gain: float(48),
            diffusion: float(52),
            reflection_delay: float(56),
            reverb_delay_time: float(60),
            density: float(64),
            dry_gain: float(68),
            status: bytes[72],
        })
    }

    /// Whether the channel count is 1, 2, 4 or 6, the counts the command
    /// generator emits a 3D reverb command for.
    pub(crate) fn is_channel_count_valid(&self) -> bool {
        is_channel_count_valid(self.channel_count)
    }

    /// Input and output buffer indices of a command for a valid channel count.
    /// Indices past the channel count are zero.
    ///
    /// From REV11 (`new_channel_mapping` true) a six-channel 3D reverb converts
    /// the channel resource order to the legacy order its layouts expect,
    /// swapping the third and fourth channels with the fifth and sixth.
    pub(crate) fn buffer_indices(
        &self,
        buffer_offset: u32,
        new_channel_mapping: bool,
    ) -> ([u16; CHANNEL_MAX], [u16; CHANNEL_MAX]) {
        let count = usize::from(self.channel_count).min(CHANNEL_MAX);
        let mut inputs = channel_indices(buffer_offset, &self.input, count);
        let mut outputs = channel_indices(buffer_offset, &self.output, count);
        if new_channel_mapping && self.channel_count == 6 {
            resource_to_legacy_order(&mut inputs);
            resource_to_legacy_order(&mut outputs);
        }
        (inputs, outputs)
    }
}

/// Fault of a quantum whose state was never built.
const MISSING_STATE: RenderFault = RenderFault::MissingEffectState("reverb 3d state");
/// Fault of a tap past the pre-delay line.
const PRE_DELAY_TAP: RenderFault = RenderFault::IndexRange("reverb 3d pre-delay");

fn degrees_cos(degrees: f32) -> f32 {
    (degrees * std::f32::consts::PI / 180.0).cos()
}

fn degrees_sin(degrees: f32) -> f32 {
    // Keeps `cosf` and `sinf` separate calls, as the module doc describes; the
    // compiler would otherwise fuse them into `sincosf` where both take the
    // same angle.
    black_box(degrees * std::f32::consts::PI / 180.0).sin()
}

/// A delay line of the 3D reverb. Its length is one sample more than the
/// maximum delay, but the read and write positions wrap at the maximum delay; only a write
/// position placed there by a delay change, and taps, reach the last sample.
#[derive(Debug, Default)]
struct DelayLine3d {
    samples: Vec<f32>,
    /// Sample rate in samples per millisecond at construction. Delay changes
    /// keep using it, even when a later parameter changes the rate.
    sample_rate: u32,
    sample_count_max: u32,
    current_sample_count: u32,
    current: u32,
    last: u32,
}

impl DelayLine3d {
    /// Reserves storage for `length` samples, keeping the current contents.
    fn reserve(&mut self, length: usize) -> Result<(), RenderFault> {
        reserve_total(&mut self.samples, length)
    }

    /// Returns the line to its constructed state: silent, with the write
    /// position at the maximum delay. The caller checked that `length`
    /// samples fit without allocating.
    fn reset(&mut self, sample_rate: u32, delay_time_max: f32, length: usize) {
        self.samples.clear();
        self.samples.resize(length, 0.0);
        self.sample_rate = sample_rate;
        self.sample_count_max = sample_count(sample_rate, delay_time_max);
        self.current = 0;
        self.set_delay(delay_time_max);
    }

    fn set_delay(&mut self, delay_time: f32) {
        let target = sample_count(self.sample_rate, delay_time);
        // Delays above the maximum are ignored.
        if self.sample_count_max >= target {
            self.current_sample_count = target;
            self.last = self.current.wrapping_add(target) % self.sample_count_max.wrapping_add(1);
        }
    }

    /// Reads `sample_index + offset` samples behind the write position,
    /// wrapping once by the line length in signed 32-bit arithmetic. `None`
    /// when the target lies outside the samples.
    fn tap(&self, sample_index: u32, offset: i32) -> Option<f32> {
        let mut target =
            (self.last as i32).wrapping_sub((sample_index as i32).wrapping_add(offset));
        if target < 0 {
            target = target.wrapping_add(self.sample_count_max.wrapping_add(1) as i32);
        }
        usize::try_from(target)
            .ok()
            .and_then(|index| self.samples.get(index).copied())
    }
}

impl Line for DelayLine3d {
    fn read(&self) -> f32 {
        self.samples[self.current as usize]
    }

    /// Writes before reading, so a zero delay returns `value`.
    fn update(&mut self, value: f32) -> f32 {
        self.samples[self.last as usize] = value;
        self.last += 1;
        let output = self.read();
        self.current += 1;
        if self.current >= self.sample_count_max {
            self.current = 0;
        }
        if self.last >= self.sample_count_max {
            self.last = 0;
        }
        output
    }
}

/// Parameter-derived values of a state, for inspection.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Reverb3dSnapshot {
    pub(crate) dry_gain: f32,
    pub(crate) early_delay_time: [u32; EARLY_COUNT],
    pub(crate) previous_pre_delay_gain: f32,
    pub(crate) target_pre_delay_gain: f32,
    pub(crate) early_reflections_gain: f32,
    pub(crate) late_reverb_gain: f32,
    pub(crate) reflection_delay_time: u32,
    pub(crate) echo_late_reverb_decay: f32,
    pub(crate) decay_direct_fdn_gain: [f32; FDN_COUNT],
    pub(crate) decay_current_fdn_gain: [f32; FDN_COUNT],
    pub(crate) decay_current_output_gain: [f32; FDN_COUNT],
    /// Current delay of each feedback delay network line.
    pub(crate) fdn_delay: [u32; FDN_COUNT],
    /// Maximum delays: four network lines, four first and four second decay
    /// lines, the pre-delay and the front-center line.
    pub(crate) sample_count_max: [u32; 14],
    pub(crate) previous_pre_delay_value: f32,
    pub(crate) previous_feedback_output_decayed: [f32; FDN_COUNT],
}

/// 3D reverb state: a pre-delay with early reflection taps feeding a four-line
/// feedback delay network.
///
/// A default state is uninitialized: an enabled command whose status does not
/// build the state faults.
#[derive(Debug, Default)]
pub(crate) struct Reverb3dState {
    initialized: bool,
    fdn: [DelayLine3d; FDN_COUNT],
    decay1: [DecayDelay<DelayLine3d>; FDN_COUNT],
    decay2: [DecayDelay<DelayLine3d>; FDN_COUNT],
    pre_delay: DelayLine3d,
    front_center: DelayLine3d,
    dry_gain: f32,
    early_delay_time: [u32; EARLY_COUNT],
    previous_pre_delay_value: f32,
    previous_pre_delay_gain: f32,
    target_pre_delay_gain: f32,
    early_reflections_gain: f32,
    late_reverb_gain: f32,
    reflection_delay_time: u32,
    echo_late_reverb_decay: f32,
    decay_direct_fdn_gain: [f32; FDN_COUNT],
    decay_current_fdn_gain: [f32; FDN_COUNT],
    decay_current_output_gain: [f32; FDN_COUNT],
    previous_feedback_output_decayed: [f32; FDN_COUNT],
}

/// Storage lengths of every line, one sample more than its maximum delay.
struct Lengths {
    fdn: [usize; FDN_COUNT],
    decay1: [usize; FDN_COUNT],
    decay2: [usize; FDN_COUNT],
    pre_delay: usize,
    front_center: usize,
}

impl Lengths {
    /// `sample_rate` passed the cap, so every line is at most 400 ms at 192
    /// samples per millisecond, below the delay cap.
    fn new(sample_rate: u32) -> Result<Self, RenderFault> {
        let mut fdn = [0; FDN_COUNT];
        let mut decay1 = [0; FDN_COUNT];
        let mut decay2 = [0; FDN_COUNT];
        for i in 0..FDN_COUNT {
            fdn[i] = line_length(sample_rate, FDN_DELAY_MAX_TIMES[i])?;
            decay1[i] = line_length(sample_rate, DECAY_DELAY_MAX_TIMES_1[i])?;
            decay2[i] = line_length(sample_rate, DECAY_DELAY_MAX_TIMES_2[i])?;
        }
        Ok(Self {
            fdn,
            decay1,
            decay2,
            pre_delay: line_length(sample_rate, PRE_DELAY_MAX_TIME)?,
            front_center: line_length(sample_rate, FRONT_CENTER_MAX_TIME)?,
        })
    }
}

impl Reverb3dState {
    /// Reserves delay memory for a state built from `parameter`. Call it at
    /// update time whenever a parameter is stored that a later command may
    /// carry. A sample rate above the cap faults here and when a command would
    /// build the state, without reserving.
    pub(crate) fn prepare(&mut self, parameter: &Reverb3dParameter) -> Result<(), RenderFault> {
        let lengths = Lengths::new(capped_sample_rate(parameter.sample_rate / 1000)?)?;
        for i in 0..FDN_COUNT {
            self.fdn[i].reserve(lengths.fdn[i])?;
            self.decay1[i].line.reserve(lengths.decay1[i])?;
            self.decay2[i].line.reserve(lengths.decay2[i])?;
        }
        self.pre_delay.reserve(lengths.pre_delay)?;
        self.front_center.reserve(lengths.front_center)
    }

    /// Bytes of delay storage the state holds after `prepare(parameter)`,
    /// faulting where `prepare` faults. With `None`, the current storage.
    pub(crate) fn storage_bytes(
        &self,
        parameter: Option<&Reverb3dParameter>,
    ) -> Result<usize, RenderFault> {
        let lengths = match parameter {
            Some(parameter) => Lengths::new(capped_sample_rate(parameter.sample_rate / 1000)?)?,
            None => Lengths {
                fdn: [0; FDN_COUNT],
                decay1: [0; FDN_COUNT],
                decay2: [0; FDN_COUNT],
                pre_delay: 0,
                front_center: 0,
            },
        };
        let bytes =
            |line: &DelayLine3d, length: usize| storage_bytes(line.samples.capacity(), length);
        let mut total = bytes(&self.pre_delay, lengths.pre_delay)
            + bytes(&self.front_center, lengths.front_center);
        for i in 0..FDN_COUNT {
            total += bytes(&self.fdn[i], lengths.fdn[i])
                + bytes(&self.decay1[i].line, lengths.decay1[i])
                + bytes(&self.decay2[i].line, lengths.decay2[i]);
        }
        Ok(total)
    }

    /// Creates the lines and derived values, in the memory [`Self::prepare`]
    /// reserved.
    /// On a fault the previous state is kept.
    fn initialize(&mut self, parameter: &Reverb3dParameter) -> Result<(), RenderFault> {
        let sample_rate = capped_sample_rate(parameter.sample_rate / 1000)?;
        let lengths = Lengths::new(sample_rate)?;
        let fits = |line: &DelayLine3d, length: usize| line.samples.capacity() >= length;
        let prepared = (0..FDN_COUNT).all(|i| {
            fits(&self.fdn[i], lengths.fdn[i])
                && fits(&self.decay1[i].line, lengths.decay1[i])
                && fits(&self.decay2[i].line, lengths.decay2[i])
        }) && fits(&self.pre_delay, lengths.pre_delay)
            && fits(&self.front_center, lengths.front_center);
        if !prepared {
            return Err(RenderFault::IndexRange("reverb 3d unprepared memory"));
        }
        for i in 0..FDN_COUNT {
            self.fdn[i].reset(sample_rate, FDN_DELAY_MAX_TIMES[i], lengths.fdn[i]);
            self.decay1[i]
                .line
                .reset(sample_rate, DECAY_DELAY_MAX_TIMES_1[i], lengths.decay1[i]);
            self.decay1[i].decay_rate = 0.0;
            self.decay2[i]
                .line
                .reset(sample_rate, DECAY_DELAY_MAX_TIMES_2[i], lengths.decay2[i]);
            self.decay2[i].decay_rate = 0.0;
        }
        self.pre_delay
            .reset(sample_rate, PRE_DELAY_MAX_TIME, lengths.pre_delay);
        self.front_center
            .reset(sample_rate, FRONT_CENTER_MAX_TIME, lengths.front_center);
        self.initialized = true;
        // Every other field is assigned by the parameter update.
        self.update_parameter(parameter)
    }

    /// Applies the parameter. Delay contents and positions are kept, apart
    /// from the network delays, which move the write positions.
    fn update_parameter(&mut self, parameter: &Reverb3dParameter) -> Result<(), RenderFault> {
        if !self.initialized {
            return Err(MISSING_STATE);
        }
        let sample_rate = parameter.sample_rate / 1000;
        let rate = parameter.sample_rate as f32;

        self.dry_gain = parameter.dry_gain;
        self.previous_feedback_output_decayed = [0.0; FDN_COUNT];
        self.previous_pre_delay_value = 0.0;

        self.early_reflections_gain =
            pow10(ieee_minimum(parameter.room_gain + parameter.reflections_gain, 5000.0) / 2000.0);
        self.late_reverb_gain =
            pow10(ieee_minimum(parameter.room_gain + parameter.reverb_gain, 5000.0) / 2000.0);

        let high_frequency_room_gain = pow10(parameter.room_hf / 2000.0);
        if high_frequency_room_gain < 1.0 {
            let a = 1.0 - high_frequency_room_gain;
            let b = 2.0
                - ((2.0 * high_frequency_room_gain)
                    * degrees_cos(256.0 * parameter.hf_reference / rate));
            let c = (b.powf(black_box(2.0))
                - (4.0 * (1.0 - high_frequency_room_gain) * (1.0 - high_frequency_room_gain)))
                .sqrt();
            self.previous_pre_delay_gain = (b - c) / (2.0 * a);
            self.target_pre_delay_gain = 1.0 - self.previous_pre_delay_gain;
        } else {
            self.previous_pre_delay_gain = 0.0;
            self.target_pre_delay_gain = 1.0;
        }

        self.reflection_delay_time = sample_count(
            sample_rate,
            1000.0 * (parameter.reflection_delay + parameter.reverb_delay_time),
        );
        self.echo_late_reverb_decay = 0.6 * parameter.diffusion * 0.01;

        for i in 0..FDN_COUNT {
            self.fdn[i].set_delay(
                FDN_DELAY_MIN_TIMES[i]
                    + (parameter.density / 100.0
                        * (FDN_DELAY_MAX_TIMES[i] - FDN_DELAY_MIN_TIMES[i])),
            );
            let delay = self.fdn[i]
                .current_sample_count
                .wrapping_add(self.decay1[i].line.current_sample_count)
                .wrapping_add(self.decay2[i].line.current_sample_count);

            let a = (-60.0 * delay as f32) / (parameter.decay_time * rate);
            let b = a / parameter.hf_decay_ratio;
            let c = degrees_cos(64.0 * parameter.hf_reference / rate)
                / degrees_sin(64.0 * parameter.hf_reference / rate);
            let d = pow10((b - a) / 40.0);
            let e = pow10((b + a) / 40.0) * FRAC_1_SQRT_2_FOUR_DIGITS;

            self.decay_direct_fdn_gain[i] = e * ((d * c) + 1.0) / (c + d);
            self.decay_current_fdn_gain[i] = e * (1.0 - (d * c)) / (c + d);
            self.decay_current_output_gain[i] = (c - d) / (c + d);

            self.decay1[i].decay_rate = self.echo_late_reverb_decay;
            self.decay2[i].decay_rate = self.echo_late_reverb_decay * -0.9;
        }

        for (delay, time) in self.early_delay_time.iter_mut().zip(EARLY_DELAY_TIMES) {
            *delay = sample_count(
                sample_rate,
                (parameter.reflection_delay * 1000.0)
                    + (time * 1000.0 * ((parameter.reverb_delay_time * 0.9998) + 0.02)),
            )
            .min(self.pre_delay.sample_count_max);
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn is_initialized(&self) -> bool {
        self.initialized
    }

    #[cfg(test)]
    pub(crate) fn snapshot(&self) -> Reverb3dSnapshot {
        let mut sample_count_max = [0; 14];
        for i in 0..FDN_COUNT {
            sample_count_max[i] = self.fdn[i].sample_count_max;
            sample_count_max[4 + i] = self.decay1[i].line.sample_count_max;
            sample_count_max[8 + i] = self.decay2[i].line.sample_count_max;
        }
        sample_count_max[12] = self.pre_delay.sample_count_max;
        sample_count_max[13] = self.front_center.sample_count_max;
        Reverb3dSnapshot {
            dry_gain: self.dry_gain,
            early_delay_time: self.early_delay_time,
            previous_pre_delay_gain: self.previous_pre_delay_gain,
            target_pre_delay_gain: self.target_pre_delay_gain,
            early_reflections_gain: self.early_reflections_gain,
            late_reverb_gain: self.late_reverb_gain,
            reflection_delay_time: self.reflection_delay_time,
            echo_late_reverb_decay: self.echo_late_reverb_decay,
            decay_direct_fdn_gain: self.decay_direct_fdn_gain,
            decay_current_fdn_gain: self.decay_current_fdn_gain,
            decay_current_output_gain: self.decay_current_output_gain,
            fdn_delay: self.fdn.each_ref().map(|line| line.current_sample_count),
            sample_count_max,
            previous_pre_delay_value: self.previous_pre_delay_value,
            previous_feedback_output_decayed: self.previous_feedback_output_decayed,
        }
    }

    /// Runs one 3D reverb command over a quantum.
    ///
    /// `parameter` is the copy taken at command generation, including its
    /// status byte, and `enabled` the effect's enabled flag at generation.
    /// When enabled, status 0 builds the state in prepared memory and status 1
    /// applies the parameter; the effect then processes. When disabled the
    /// state is untouched; when disabled, or for a channel count other than 1,
    /// 2, 4 or 6, each input is copied to a different output. Buffers that do not fit skip
    /// only the samples, after the status was applied. A fault keeps the
    /// samples and state written before it: a reflection delay past the
    /// pre-delay line faults at the sample where the tap leaves the line, after
    /// earlier samples were written.
    pub(crate) fn process(
        &mut self,
        parameter: &Reverb3dParameter,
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
                STATUS_NEW => self.update_parameter(parameter)?,
                _ => {}
            }
        }
        if !buffers.fits(channel_count) {
            return Ok(());
        }
        let layout = match parameter.channel_count {
            1 => &MONO,
            2 => &STEREO,
            4 => &QUADRAPHONIC,
            6 => &SURROUND,
            _ => {
                buffers.copy_through(channel_count);
                return Ok(());
            }
        };
        if !enabled {
            buffers.copy_through(channel_count);
            return Ok(());
        }
        self.process_samples(layout, channel_count, buffers)
    }

    /// Processes an enabled command's quantum one sample at a time.
    fn process_samples(
        &mut self,
        layout: &Layout,
        channel_count: usize,
        buffers: &mut EffectBuffers<'_>,
    ) -> Result<(), RenderFault> {
        if !self.initialized && buffers.sample_count > 0 {
            return Err(MISSING_STATE);
        }
        let (inputs, outputs) = (&buffers.inputs, &buffers.outputs);
        let samples = &mut *buffers.samples;
        for sample in 0..buffers.sample_count {
            let mut output_values = [0.0f32; CHANNEL_MAX];
            let tap_out = self
                .pre_delay
                .tap(self.reflection_delay_time, TAP_OFFSET)
                .ok_or(PRE_DELAY_TAP)?;

            for &early in layout.early_order {
                let tapped = self
                    .pre_delay
                    .tap(self.early_delay_time[early], TAP_OFFSET)
                    .ok_or(PRE_DELAY_TAP)?;
                output_values[layout.early_outputs[early]] += tapped * EARLY_GAIN[early];
            }

            let mut channel_input = [0.0f32; CHANNEL_MAX];
            let mut target_pre_delay_value = 0.0f32;
            for (channel, &start) in inputs[..channel_count].iter().enumerate() {
                channel_input[channel] = samples[start + sample];
                target_pre_delay_value += channel_input[channel];
            }
            for value in &mut output_values[..channel_count] {
                *value *= self.early_reflections_gain;
            }

            self.previous_pre_delay_value = (target_pre_delay_value * self.target_pre_delay_gain)
                + (self.previous_pre_delay_value * self.previous_pre_delay_gain);
            self.pre_delay.update(self.previous_pre_delay_value);

            let mut feedback_output = [0.0f32; FDN_COUNT];
            for (i, output) in feedback_output.iter_mut().enumerate() {
                let fdn_value = self.fdn[i].read();
                let value = fdn_value * self.decay_direct_fdn_gain[i]
                    + self.previous_feedback_output_decayed[i];
                self.previous_feedback_output_decayed[i] = (fdn_value
                    * self.decay_current_fdn_gain[i])
                    + (value * self.decay_current_output_gain[i]);
                *output = value;
            }
            let feedback = [
                feedback_output[2] + feedback_output[1],
                -feedback_output[0] - feedback_output[3],
                feedback_output[0] - feedback_output[3],
                feedback_output[1] - feedback_output[2],
            ];

            let mut values = [0.0f32; FDN_COUNT];
            for i in 0..FDN_COUNT {
                let decayed = self.decay1[i].update(tap_out * self.late_reverb_gain + feedback[i]);
                values[i] = self.decay2[i].update(decayed);
                self.fdn[i].update(values[i]);
            }

            for (channel, line) in layout.feedback.iter().enumerate() {
                if let Some(line) = *line {
                    samples[outputs[channel] + sample] = output_values[channel]
                        + values[line]
                        + channel_input[channel] * self.dry_gain;
                }
            }
            if channel_count == 1 {
                samples[outputs[0] + sample] += values[1];
            }
            if channel_count == 6 {
                // The front-center channel adds to what its output buffer holds.
                let center = self.front_center.update((values[2] - values[3]) * 0.5);
                samples[outputs[4] + sample] +=
                    output_values[4] + center + channel_input[4] * self.dry_gain;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "reverb3d_tests.rs"]
mod tests;
