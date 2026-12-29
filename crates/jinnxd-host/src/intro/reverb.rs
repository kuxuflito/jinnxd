//! Synthetic reverb with a 4.5 s stereo impulse response of decaying noise,
//! normalized by its RMS amplitude and the output sample rate.
//! Mono input, stereo output, convolved in uniform partitions by FFT
//! (overlap-save) one block at a time without added latency.
use super::synth::{Noise, SAMPLE_RATE};
use std::ops::{Add, Mul, Sub};

/// Samples per block and per partition of the impulse response.
pub(super) const BLOCK: usize = 1024;
const SIZE: usize = 2 * BLOCK;
const BINS: usize = BLOCK + 1;
pub(super) const LENGTH: f64 = 4.5;
const DECAY: f64 = 2.6;
/// Gain calibration at the reference sample rate and minimum RMS amplitude.
const GAIN_CALIBRATION: f64 = 0.00125;
const GAIN_CALIBRATION_SAMPLE_RATE: f64 = 44_100.0;
const MIN_POWER: f64 = 0.000125;

#[derive(Clone, Copy, Default, Debug)]
struct Complex {
    re: f32,
    im: f32,
}
impl Complex {
    fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }
    /// Multiplication by `-i / 2`.
    fn half_minus_i(self) -> Self {
        Self {
            re: self.im * 0.5,
            im: -self.re * 0.5,
        }
    }
}
impl Add for Complex {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        Self {
            re: self.re + other.re,
            im: self.im + other.im,
        }
    }
}
impl Sub for Complex {
    type Output = Self;
    fn sub(self, other: Self) -> Self {
        Self {
            re: self.re - other.re,
            im: self.im - other.im,
        }
    }
}
impl Mul for Complex {
    type Output = Self;
    fn mul(self, other: Self) -> Self {
        Self {
            re: self.re * other.re - self.im * other.im,
            im: self.re * other.im + self.im * other.re,
        }
    }
}

/// An in-place radix-2 FFT of `SIZE` points.
struct Fft {
    twiddles: Vec<Complex>,
    reversed: Vec<usize>,
}
impl Fft {
    fn new() -> Self {
        let bits = SIZE.trailing_zeros();
        Self {
            twiddles: (0..SIZE / 2)
                .map(|k| {
                    let angle = -2.0 * std::f64::consts::PI * k as f64 / SIZE as f64;
                    Complex {
                        re: angle.cos() as f32,
                        im: angle.sin() as f32,
                    }
                })
                .collect(),
            reversed: (0..SIZE)
                .map(|i| i.reverse_bits() >> (usize::BITS - bits))
                .collect(),
        }
    }

    /// The forward transform, or the inverse one scaled by `1 / SIZE`.
    fn transform(&self, data: &mut [Complex], inverse: bool) {
        for (i, &j) in self.reversed.iter().enumerate() {
            if i < j {
                data.swap(i, j);
            }
        }
        let mut width = 2;
        while width <= SIZE {
            let half = width / 2;
            let stride = SIZE / width;
            for start in (0..SIZE).step_by(width) {
                for k in 0..half {
                    let twiddle = self.twiddles[k * stride];
                    let twiddle = if inverse { twiddle.conj() } else { twiddle };
                    let even = data[start + k];
                    let odd = data[start + k + half] * twiddle;
                    data[start + k] = even + odd;
                    data[start + k + half] = even - odd;
                }
            }
            width *= 2;
        }
        if inverse {
            let scale = 1.0 / SIZE as f32;
            for value in data {
                value.re *= scale;
                value.im *= scale;
            }
        }
    }
}

pub(super) struct Reverb {
    fft: Fft,
    partitions: usize,
    /// Spectra of the impulse response's partitions, `BINS` per partition.
    left: Vec<Complex>,
    right: Vec<Complex>,
    /// Spectra of the latest input windows, a ring of `partitions` slots.
    inputs: Vec<Complex>,
    newest: usize,
    previous: Vec<f32>,
    scratch: Vec<Complex>,
}

impl Reverb {
    pub(super) fn new() -> Self {
        let length = (LENGTH * SAMPLE_RATE) as usize;
        let response: [Vec<f64>; 2] = [1, 2].map(|seed| {
            let mut noise = Noise::new(0x5EED_0000 + seed);
            (0..length)
                .map(|i| noise.next() * (1.0 - i as f64 / length as f64).powf(DECAY))
                .collect()
        });
        let power =
            (response.iter().flatten().map(|v| v * v).sum::<f64>() / (2 * length) as f64).sqrt();
        let power = if power.is_finite() && power >= MIN_POWER {
            power
        } else {
            MIN_POWER
        };
        let scale = GAIN_CALIBRATION * GAIN_CALIBRATION_SAMPLE_RATE / SAMPLE_RATE / power;
        let fft = Fft::new();
        let partitions = length.div_ceil(BLOCK);
        let mut left = Vec::with_capacity(partitions * BINS);
        let mut right = Vec::with_capacity(partitions * BINS);
        let mut packed = vec![Complex::default(); SIZE];
        for partition in 0..partitions {
            // Both channels in one transform: left real, right imaginary.
            packed.fill(Complex::default());
            for (i, value) in packed[..BLOCK].iter_mut().enumerate() {
                let sample = partition * BLOCK + i;
                if sample < length {
                    *value = Complex {
                        re: (response[0][sample] * scale) as f32,
                        im: (response[1][sample] * scale) as f32,
                    };
                }
            }
            fft.transform(&mut packed, false);
            for k in 0..BINS {
                let mirror = packed[(SIZE - k) % SIZE].conj();
                let both = packed[k];
                let sum = both + mirror;
                left.push(Complex {
                    re: sum.re * 0.5,
                    im: sum.im * 0.5,
                });
                right.push((both - mirror).half_minus_i());
            }
        }
        Self {
            fft,
            partitions,
            left,
            right,
            inputs: vec![Complex::default(); partitions * BINS],
            newest: 0,
            previous: vec![0.0; BLOCK],
            scratch: vec![Complex::default(); SIZE],
        }
    }

    /// Convolves the next `BLOCK` input samples into `output` (left, right).
    pub(super) fn process(&mut self, input: &[f32], output: &mut [[f32; 2]]) {
        debug_assert_eq!((input.len(), output.len()), (BLOCK, BLOCK));
        for (slot, &sample) in self
            .scratch
            .iter_mut()
            .zip(self.previous.iter().chain(input))
        {
            *slot = Complex {
                re: sample,
                im: 0.0,
            };
        }
        self.previous.copy_from_slice(input);
        self.fft.transform(&mut self.scratch, false);
        self.newest = (self.newest + 1) % self.partitions;
        let newest = self.newest * BINS;
        self.inputs[newest..newest + BINS].copy_from_slice(&self.scratch[..BINS]);
        let mut left = [Complex::default(); BINS];
        let mut right = [Complex::default(); BINS];
        for partition in 0..self.partitions {
            let slot = (self.newest + self.partitions - partition) % self.partitions;
            let spectrum = &self.inputs[slot * BINS..(slot + 1) * BINS];
            let filters = partition * BINS..(partition + 1) * BINS;
            for (k, ((&x, &l), &r)) in spectrum
                .iter()
                .zip(&self.left[filters.clone()])
                .zip(&self.right[filters])
                .enumerate()
            {
                left[k] = left[k] + x * l;
                right[k] = right[k] + x * r;
            }
        }
        // Both real outputs in one inverse transform: left + i * right.
        for k in 0..SIZE {
            let (l, r) = if k < BINS {
                (left[k], right[k])
            } else {
                (left[SIZE - k].conj(), right[SIZE - k].conj())
            };
            self.scratch[k] = Complex {
                re: l.re - r.im,
                im: l.im + r.re,
            };
        }
        self.fft.transform(&mut self.scratch, true);
        for (frame, value) in output.iter_mut().zip(&self.scratch[BLOCK..]) {
            *frame = [value.re, value.im];
        }
    }
}
