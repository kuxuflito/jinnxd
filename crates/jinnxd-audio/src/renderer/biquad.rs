//! Biquad filter coefficients, their guest encodings and the filter arithmetic.
//!
//! The filters compute in single precision without fused multiply-add and
//! without a vector path, and evaluate each sum left to right, so their
//! samples match the recorded runs bit for bit.
use super::command::Buffers;
use super::state::word;
use crate::rounding::round_half_even;

/// One filter state, eight floats. A single filter keeps a transposed direct
/// form II in the first two values; the cascaded voice filter keeps direct
/// form I input and output history in the first four.
pub type BiquadState = [f32; 8];

/// Fraction bits of the fixed-point coefficients before REV15.
const FIXED_POINT_BITS: i32 = 14;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct BiquadFilter {
    pub numerator: [f32; 3],
    pub denominator: [f32; 2],
}

impl BiquadFilter {
    /// Three numerator and two denominator coefficients stored as Q14 shorts.
    pub fn from_fixed(bytes: &[u8]) -> Self {
        let value = |index: usize| {
            let raw = i16::from_le_bytes([bytes[index * 2], bytes[index * 2 + 1]]);
            raw as f32 / (1 << FIXED_POINT_BITS) as f32
        };
        Self {
            numerator: [value(0), value(1), value(2)],
            denominator: [value(3), value(4)],
        }
    }

    /// Three numerator and two denominator coefficients stored as floats.
    pub fn from_float(bytes: &[u8]) -> Self {
        let value = |index: usize| f32::from_bits(word(bytes, index * 4));
        Self {
            numerator: [value(0), value(1), value(2)],
            denominator: [value(3), value(4)],
        }
    }

    /// The single filter: transposed direct form II over state values 0 and 1.
    pub fn process(
        &self,
        state: &mut BiquadState,
        buffers: &mut [f32],
        input: usize,
        output: usize,
        count: usize,
    ) {
        let [a0, a1, a2] = self.numerator;
        let [b1, b2] = self.denominator;
        for i in 0..count {
            let sample = buffers[input + i];
            let result = sample * a0 + state[0];
            state[0] = sample * a1 + result * b1 + state[1];
            state[1] = sample * a2 + result * b2;
            buffers[output + i] = result;
        }
    }

    /// One stage of the cascaded voice filter: direct form I over state values
    /// 0 to 3, reading the previous stage's output after the first.
    fn process_stage(
        &self,
        state: &mut BiquadState,
        buffers: &mut [f32],
        input: usize,
        output: usize,
        count: usize,
    ) {
        for i in 0..count {
            buffers[output + i] = self.step(state, buffers[input + i]);
        }
    }

    /// One direct form I sample over state values 0 to 3.
    fn step(&self, state: &mut BiquadState, sample: f32) -> f32 {
        let [a0, a1, a2] = self.numerator;
        let [b1, b2] = self.denominator;
        let result = sample * a0 + state[0] * a1 + state[1] * a2 + state[2] * b1 + state[3] * b2;
        state[1] = state[0];
        state[0] = sample;
        state[3] = state[2];
        state[2] = result;
        result
    }
}

/// Filters `input` through one or two direct form I stages and adds the result
/// to `output`, scaled by `volume`, each product rounded half to even. With a
/// `ramp` the volume grows by it after every sample, even by zero, which turns
/// a negative zero volume positive. Returns the last added sample. The
/// splitter's filter-and-mix commands run this.
pub(super) fn process_and_mix(
    filters: &[BiquadFilter],
    states: &mut [BiquadState],
    buffers: &mut Buffers<'_>,
    input: usize,
    output: usize,
    mut volume: f32,
    ramp: Option<f32>,
) -> f32 {
    let mut mixed = 0.0;
    for i in 0..buffers.sample_count {
        let mut sample = buffers.samples[input + i];
        for (filter, state) in filters.iter().zip(states.iter_mut()) {
            sample = filter.step(state, sample);
        }
        mixed = round_half_even(sample * volume);
        buffers.samples[output + i] += mixed;
        if let Some(ramp) = ramp {
            volume += ramp;
        }
    }
    mixed
}

/// Both voice filters in sequence, as the voice's multi-tap command processes them.
pub(super) fn process_cascade(
    filters: &[BiquadFilter; 2],
    states: &mut [BiquadState; 2],
    buffers: &mut [f32],
    input: usize,
    output: usize,
    count: usize,
) {
    filters[0].process_stage(&mut states[0], buffers, input, output, count);
    filters[1].process_stage(&mut states[1], buffers, output, output, count);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_coefficients_are_q14() {
        let bytes: Vec<u8> = [16384i16, -8192, 1, i16::MIN, 0x7fff]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let filter = BiquadFilter::from_fixed(&bytes);
        assert_eq!(filter.numerator, [1.0, -0.5, 1.0 / 16384.0]);
        assert_eq!(filter.denominator, [-2.0, 32767.0 / 16384.0]);
    }

    #[test]
    fn single_and_cascaded_forms_keep_separate_histories() {
        let filter = BiquadFilter {
            numerator: [0.5, 0.25, 0.125],
            denominator: [0.5, -0.25],
        };
        let mut buffers = [1.0, 0.0, 0.0, 0.0];
        let mut state = BiquadState::default();
        filter.process(&mut state, &mut buffers, 0, 0, 4);
        // Impulse response of the transposed form.
        assert_eq!(buffers, [0.5, 0.5, 0.25, 0.0]);
        assert_eq!(&state[..2], &[-0.0625, 0.0]);

        let mut buffers = [1.0, 0.0, 0.0, 0.0];
        let mut states = [BiquadState::default(); 2];
        let pass = BiquadFilter {
            numerator: [1.0, 0.0, 0.0],
            denominator: [0.0, 0.0],
        };
        process_cascade(&[filter, pass], &mut states, &mut buffers, 0, 0, 4);
        assert_eq!(buffers, [0.5, 0.5, 0.25, 0.0]);
        // Direct form I keeps the last inputs and outputs.
        assert_eq!(&states[0][..4], &[0.0, 0.0, 0.0, 0.25]);
        assert_eq!(&states[1][..4], &[0.0, 0.25, 0.0, 0.25]);
    }
}
