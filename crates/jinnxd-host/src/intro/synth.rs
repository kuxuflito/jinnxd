//! Intro sound synthesis: automated parameters, oscillators, noise, biquad
//! filters and a dynamics compressor.
use std::f64::consts::PI;

pub(super) const SAMPLE_RATE: f64 = 48_000.0;
/// Gain applied to the band-limited sawtooth ramp.
const SAWTOOTH_SCALE: f64 = 0.848_542_45;

/// One automation event, in seconds of score time.
#[derive(Clone, Copy, Debug)]
pub(super) enum Event {
    /// Sets `value` at `time`.
    Set { time: f64, value: f64 },
    /// Linearly ramps from the preceding event to `value` at `time`.
    Linear { time: f64, value: f64 },
    /// Exponentially ramps from the preceding event to `value` at `time`.
    Exponential { time: f64, value: f64 },
    /// Approaches `target` exponentially from `time` on.
    Target {
        time: f64,
        target: f64,
        constant: f64,
    },
}
impl Event {
    fn time(self) -> f64 {
        match self {
            Event::Set { time, .. }
            | Event::Linear { time, .. }
            | Event::Exponential { time, .. }
            | Event::Target { time, .. } => time,
        }
    }
}

/// An automated parameter, read at increasing times.
#[derive(Clone, Debug)]
pub(super) struct Param {
    default: f64,
    events: Vec<Event>,
    /// The value each event leaves at its own time: a set or ramp value, or
    /// the value a target curve starts from.
    anchors: Vec<f64>,
    /// Events whose time has passed.
    passed: usize,
}

impl Param {
    pub(super) fn constant(value: f64) -> Self {
        Self::new(value, Vec::new())
    }

    /// Builds a parameter from `events` in time order.
    pub(super) fn new(default: f64, events: Vec<Event>) -> Self {
        let mut param = Self {
            default,
            events,
            anchors: Vec::new(),
            passed: 0,
        };
        for index in 0..param.events.len() {
            let anchor = match param.events[index] {
                Event::Set { value, .. }
                | Event::Linear { value, .. }
                | Event::Exponential { value, .. } => value,
                Event::Target { time, .. } => param.curve(index, time),
            };
            param.anchors.push(anchor);
        }
        param
    }

    /// The value at `time` given that the first `passed` events have started.
    fn curve(&self, passed: usize, time: f64) -> f64 {
        let next = self.events.get(passed).copied();
        let Some(last) = passed.checked_sub(1) else {
            return self.default;
        };
        let (start, from) = (self.events[last].time(), self.anchors[last]);
        match next {
            Some(Event::Linear { time: end, value }) => {
                from + (value - from) * ((time - start) / (end - start))
            }
            Some(Event::Exponential { time: end, value }) => {
                from * (value / from).powf((time - start) / (end - start))
            }
            _ => match self.events[last] {
                Event::Target {
                    target, constant, ..
                } => target + (from - target) * (-(time - start) / constant).exp(),
                _ => from,
            },
        }
    }

    /// The value at `time`, which never decreases between calls.
    pub(super) fn at(&mut self, time: f64) -> f64 {
        while let Some(event) = self.events.get(self.passed)
            && event.time() <= time
        {
            self.passed += 1;
        }
        self.curve(self.passed, time)
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Wave {
    Sine,
    Sawtooth,
}

/// An oscillator that starts at phase zero.
#[derive(Clone, Debug)]
pub(super) struct Oscillator {
    wave: Wave,
    /// Frequency multiplier computed from detune in cents.
    detune: f64,
    phase: f64,
}
impl Oscillator {
    pub(super) fn new(wave: Wave, cents: f64) -> Self {
        Self {
            wave,
            detune: (cents / 1200.0).exp2(),
            phase: 0.0,
        }
    }

    pub(super) fn next(&mut self, frequency: f64) -> f64 {
        let increment = frequency * self.detune / SAMPLE_RATE;
        let phase = self.phase;
        self.phase = (phase + increment).fract();
        match self.wave {
            Wave::Sine => (2.0 * PI * phase).sin(),
            // Polynomial correction smooths the ramp discontinuity.
            Wave::Sawtooth => (2.0 * phase - 1.0 - blep(phase, increment)) * SAWTOOTH_SCALE,
        }
    }
}

/// The polynomial correction around a sawtooth's wrap.
fn blep(phase: f64, increment: f64) -> f64 {
    if phase < increment {
        let t = phase / increment;
        2.0 * t - t * t - 1.0
    } else if phase > 1.0 - increment {
        let t = (phase - 1.0) / increment;
        t * t + 2.0 * t + 1.0
    } else {
        0.0
    }
}

/// Uniform noise in `[-1, 1)`; seeded so
/// the intro sounds the same every time.
#[derive(Clone, Debug)]
pub(super) struct Noise(u64);
impl Noise {
    pub(super) fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    pub(super) fn next(&mut self) -> f64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let bits = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11;
        bits as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Response {
    /// Resonance in decibels.
    Lowpass {
        resonance: f64,
    },
    Bandpass {
        q: f64,
    },
}

/// Biquad filter with coefficients recomputed when its frequency changes.
#[derive(Clone, Debug)]
pub(super) struct Biquad {
    response: Response,
    frequency: f64,
    coefficients: [f64; 5],
    history: [f64; 4],
}
impl Biquad {
    pub(super) fn new(response: Response) -> Self {
        Self {
            response,
            frequency: f64::NAN,
            coefficients: [1.0, 0.0, 0.0, 0.0, 0.0],
            history: [0.0; 4],
        }
    }

    /// Computes filter coefficients with frequency normalized to Nyquist.
    fn update(&mut self, frequency: f64) {
        self.frequency = frequency;
        let normalized = (frequency / (SAMPLE_RATE / 2.0)).clamp(0.0, 1.0);
        let w0 = PI * normalized;
        let (sin, cos) = w0.sin_cos();
        let [b0, b1, b2, a0, a1, a2] = match self.response {
            Response::Lowpass { .. } if normalized >= 1.0 => [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            Response::Lowpass { resonance } => {
                let alpha = sin / (2.0 * 10f64.powf(resonance / 20.0));
                let beta = (1.0 - cos) / 2.0;
                [beta, 2.0 * beta, beta, 1.0 + alpha, -2.0 * cos, 1.0 - alpha]
            }
            Response::Bandpass { q } => {
                let alpha = sin / (2.0 * q);
                [alpha, 0.0, -alpha, 1.0 + alpha, -2.0 * cos, 1.0 - alpha]
            }
        };
        self.coefficients = [b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0];
    }

    pub(super) fn next(&mut self, input: f64, frequency: f64) -> f64 {
        if frequency != self.frequency {
            self.update(frequency);
        }
        let [b0, b1, b2, a1, a2] = self.coefficients;
        let [x1, x2, y1, y2] = self.history;
        let output = b0 * input + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
        self.history = [input, x1, output, y1];
        output
    }
}

/// Compresses peaks with a soft knee, makeup gain, attack/release smoothing
/// and look-ahead.
pub(super) struct Compressor {
    linear_threshold: f64,
    knee_threshold: f64,
    knee_threshold_db: f64,
    knee_output_db: f64,
    slope: f64,
    k: f64,
    makeup: f64,
    attack: f64,
    release: f64,
    gain: f64,
    delay: Vec<[f64; 2]>,
    cursor: usize,
}

fn decibels(linear: f64) -> f64 {
    20.0 * linear.log10()
}
fn linear(decibels: f64) -> f64 {
    10f64.powf(decibels / 20.0)
}

impl Compressor {
    const THRESHOLD_DB: f64 = -18.0;
    const KNEE_DB: f64 = 30.0;
    const RATIO: f64 = 3.0;
    const ATTACK: f64 = 0.003;
    const RELEASE: f64 = 0.25;
    const LOOK_AHEAD: f64 = 0.006;

    pub(super) fn new() -> Self {
        let mut compressor = Self {
            linear_threshold: linear(Self::THRESHOLD_DB),
            knee_threshold: 0.0,
            knee_threshold_db: 0.0,
            knee_output_db: 0.0,
            slope: 1.0 / Self::RATIO,
            k: 0.0,
            makeup: 1.0,
            attack: (-1.0 / (Self::ATTACK * SAMPLE_RATE)).exp(),
            release: (-1.0 / (Self::RELEASE * SAMPLE_RATE)).exp(),
            gain: 1.0,
            delay: vec![[0.0; 2]; (Self::LOOK_AHEAD * SAMPLE_RATE) as usize],
            cursor: 0,
        };
        compressor.k = compressor.k_at_slope(compressor.slope);
        compressor.knee_threshold_db = Self::THRESHOLD_DB + Self::KNEE_DB;
        compressor.knee_threshold = linear(compressor.knee_threshold_db);
        compressor.knee_output_db =
            decibels(compressor.knee_curve(compressor.knee_threshold, compressor.k));
        compressor.makeup = (1.0 / compressor.saturate(1.0)).powf(0.6);
        compressor
    }

    fn knee_curve(&self, x: f64, k: f64) -> f64 {
        if x < self.linear_threshold {
            x
        } else {
            self.linear_threshold + (1.0 - (-k * (x - self.linear_threshold)).exp()) / k
        }
    }

    fn slope_at(&self, x: f64, k: f64) -> f64 {
        if x < self.linear_threshold {
            return 1.0;
        }
        let wider = x * 1.001;
        (decibels(self.knee_curve(wider, k)) - decibels(self.knee_curve(x, k)))
            / (decibels(wider) - decibels(x))
    }

    /// The knee sharpness whose slope at the knee's end is `slope`.
    fn k_at_slope(&self, slope: f64) -> f64 {
        let x = linear(Self::THRESHOLD_DB + Self::KNEE_DB);
        let (mut low, mut high, mut k) = (0.1, 10_000.0, 5.0);
        for _ in 0..15 {
            if self.slope_at(x, k) < slope {
                high = k;
            } else {
                low = k;
            }
            k = f64::sqrt(low * high);
        }
        k
    }

    fn saturate(&self, x: f64) -> f64 {
        if x < self.knee_threshold {
            self.knee_curve(x, self.k)
        } else {
            linear(self.knee_output_db + self.slope * (decibels(x) - self.knee_threshold_db))
        }
    }

    pub(super) fn next(&mut self, input: [f64; 2]) -> [f64; 2] {
        let peak = input[0].abs().max(input[1].abs());
        let target = if peak <= self.linear_threshold {
            1.0
        } else {
            self.saturate(peak) / peak
        };
        let coefficient = if target < self.gain {
            self.attack
        } else {
            self.release
        };
        self.gain = target + (self.gain - target) * coefficient;
        let delayed = std::mem::replace(&mut self.delay[self.cursor], input);
        self.cursor = (self.cursor + 1) % self.delay.len();
        let gain = self.gain * self.makeup;
        [delayed[0] * gain, delayed[1] * gain]
    }
}
