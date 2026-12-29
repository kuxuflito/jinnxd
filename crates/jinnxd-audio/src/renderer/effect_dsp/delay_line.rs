//! Delay lines and decay delays, used by the delay and reverb effects.
use super::super::storage::reserve_total;
use super::{DELAY_SAMPLES_MAX, MEMORY_CAP, RenderFault};

/// Samples for a delay in milliseconds at a sample rate in samples per
/// millisecond, rounded half to even and saturated to `u32` with NaN as
/// zero.
pub(crate) fn sample_count(sample_rate: u32, delay_time: f32) -> u32 {
    (sample_rate as f32 * delay_time).round_ties_even() as u32
}

/// Storage length of a delay line: one sample more than its maximum delay.
/// A maximum above [`DELAY_SAMPLES_MAX`] faults.
pub(crate) fn line_length(sample_rate: u32, delay_time_max: f32) -> Result<usize, RenderFault> {
    let delay_max = sample_count(sample_rate, delay_time_max);
    if delay_max > DELAY_SAMPLES_MAX {
        return Err(MEMORY_CAP);
    }
    Ok(delay_max as usize + 1)
}

/// Bytes of a float line with `capacity` samples after reserving `length`:
/// a reservation never shrinks storage.
pub(crate) fn storage_bytes(capacity: usize, length: usize) -> usize {
    capacity.max(length).saturating_mul(size_of::<f32>())
}

/// A line [`DecayDelay`] wraps: it reads the oldest sample and replaces it.
pub(crate) trait Line {
    fn read(&self) -> f32;
    /// Stores `value` and returns the line's output for this sample.
    fn update(&mut self, value: f32) -> f32;
}

/// One circular delay line. Writing advances the position and wraps it one
/// sample before the configured delay, so a line configured for `n > 1`
/// samples delays by `n - 1`. This matches the recorded runs.
///
/// A line is created by [`reset`](Self::reset); its position then always lies
/// within its samples.
#[derive(Debug, Default)]
pub(crate) struct DelayLine {
    pub(crate) samples: Vec<f32>,
    /// Samples per millisecond at creation. Later delay changes keep using it.
    pub(crate) sample_rate: u32,
    pub(crate) position: u32,
    pub(crate) wrap: u32,
    pub(crate) delay: u32,
    pub(crate) delay_max: u32,
}

impl DelayLine {
    /// Reserves storage for `length` samples, keeping the current contents.
    pub(crate) fn reserve(&mut self, length: usize) -> Result<(), RenderFault> {
        reserve_total(&mut self.samples, length)
    }

    /// Whether `length` samples fit without allocating.
    pub(crate) fn fits(&self, length: usize) -> bool {
        self.samples.capacity() >= length
    }

    /// Bytes of sample storage the line holds after reserving `length`
    /// samples; zero `length` gives the current storage.
    pub(crate) fn bytes_for(&self, length: usize) -> usize {
        storage_bytes(self.samples.capacity(), length)
    }

    /// Recreates the line silent, configured for its maximum delay. `length`
    /// comes from [`line_length`] and [`fits`](Self::fits).
    pub(crate) fn reset(&mut self, sample_rate: u32, delay_time_max: f32, length: usize) {
        debug_assert!(self.fits(length));
        self.samples.clear();
        self.samples.resize(length, 0.0);
        self.sample_rate = sample_rate;
        self.delay_max = sample_count(sample_rate, delay_time_max);
        self.set_delay(delay_time_max);
    }

    /// Selects a delay in milliseconds, clamped to the maximum, and restarts
    /// the position without clearing samples.
    pub(crate) fn set_delay(&mut self, delay_time: f32) {
        self.delay = self
            .delay_max
            .min(sample_count(self.sample_rate, delay_time));
        self.position = 0;
        self.wrap = self.delay.saturating_sub(1);
    }

    /// Reads `index + offset` samples behind the position, wrapping once by
    /// the configured delay in signed 32-bit arithmetic. Faults when the
    /// target lies outside the samples.
    pub(crate) fn tap_unsafe(&self, index: u32, offset: i32) -> Result<f32, RenderFault> {
        let mut target = (self.position as i32).wrapping_sub((index as i32).wrapping_add(offset));
        if target < 0 {
            target = target.wrapping_add(self.delay as i32);
        }
        usize::try_from(target)
            .ok()
            .and_then(|target| self.samples.get(target))
            .copied()
            .ok_or(RenderFault::IndexRange("delay line tap"))
    }

    /// Taps with the index clamped below the configured delay.
    pub(crate) fn tap(&self, index: u32) -> Result<f32, RenderFault> {
        let index = if index >= self.delay {
            self.delay.wrapping_sub(1)
        } else {
            index
        };
        self.tap_unsafe(index, -1)
    }
}

impl Line for DelayLine {
    fn read(&self) -> f32 {
        self.samples[self.position as usize]
    }

    /// Returns the sample `value` replaces.
    fn update(&mut self, value: f32) -> f32 {
        let output = self.read();
        self.samples[self.position as usize] = value;
        self.position += 1;
        if self.position >= self.wrap {
            self.position = 0;
        }
        output
    }
}

/// A line with a feed-forward and feedback decay around it. Generic so other
/// effects can wrap their own line.
#[derive(Debug, Default)]
pub(crate) struct DecayDelay<L = DelayLine> {
    pub(crate) line: L,
    pub(crate) decay_rate: f32,
}

impl<L: Line> DecayDelay<L> {
    pub(crate) fn update(&mut self, value: f32) -> f32 {
        let delayed = self.line.read();
        let processed = value - self.decay_rate * delayed;
        self.line.update(processed) + processed * self.decay_rate
    }
}
