//! Gyroscope calibration averages resting readings over 3 s. Movement or
//! a gap in readings restarts the measurement.
use crate::native_input::{MotionReading, MotionStatus};
use std::time::{Duration, Instant};

/// How long the controller must stay still.
const STEADY: Duration = Duration::from_secs(3);
/// The fewest readings an average takes.
const MINIMUM_READINGS: u32 = 30;
/// Readings in the first moments are ignored while the controller settles.
const SETTLE: Duration = Duration::from_millis(500);
/// A longer gap between accepted readings starts over.
const GAP: Duration = Duration::from_millis(250);
/// Calibration gives up after this long.
const TIMEOUT: Duration = Duration::from_secs(20);
/// Still: gravity alone, strictly between these, in g.
const GRAVITY: (f32, f32) = (0.8, 1.2);
/// Still: the gyroscope reads below this, in °/s.
const RESTING_GYRO: f32 = 3.;
/// How far a reading may stray from the first acceleration (g) and from the
/// average angular velocity (°/s).
const ACCELERATION_DRIFT: f32 = 0.04;
const GYRO_DRIFT: f32 = 0.6;

type Vector = [f32; 3];

/// How a calibration ended.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Outcome {
    /// The gyroscope biases: left (or only) side, then the right side.
    Bias([f32; 6]),
    Failed(&'static str),
}

pub(super) struct Calibration {
    started: Instant,
    steady_since: Option<Instant>,
    last_accepted: Option<Instant>,
    stamps: (u64, u64),
    identity: Option<String>,
    count: u32,
    sum: Vector,
    right_sum: Vector,
    origin: Vector,
    right_origin: Vector,
    progress: f32,
}
impl Calibration {
    pub(super) fn new(started: Instant) -> Self {
        Self {
            started,
            steady_since: None,
            last_accepted: None,
            stamps: (0, 0),
            identity: None,
            count: 0,
            sum: [0.; 3],
            right_sum: [0.; 3],
            origin: [0.; 3],
            right_origin: [0.; 3],
            progress: 0.,
        }
    }
    /// Done, from 0 to 1.
    pub(super) fn progress(&self) -> f32 {
        self.progress
    }
    /// Takes in `reading`, arrived at `now`; `Some` once it ends.
    pub(super) fn update(&mut self, reading: &MotionReading, now: Instant) -> Option<Outcome> {
        if now.duration_since(self.started) > TIMEOUT {
            return Some(Outcome::Failed(
                "Couldn't get steady readings. Keep it still and try again.",
            ));
        }
        if matches!(
            reading.status,
            MotionStatus::Disconnected | MotionStatus::Unsupported | MotionStatus::Unavailable
        ) {
            return Some(Outcome::Failed(
                "Motion readings are unavailable. Reconnect the controller and try again.",
            ));
        }
        if self
            .identity
            .as_ref()
            .is_some_and(|identity| *identity != reading.identity)
        {
            return Some(Outcome::Failed(
                "The controller changed. Start calibration again.",
            ));
        }
        self.identity
            .get_or_insert_with(|| reading.identity.clone());
        let new = reading.left.stamp > self.stamps.0
            && (!reading.paired || reading.right.stamp > self.stamps.1);
        let gap = self
            .last_accepted
            .is_none_or(|last| now.duration_since(last) > GAP);
        if reading.status != MotionStatus::Ready
            || !new
            || now.duration_since(self.started) < SETTLE
        {
            if gap {
                self.reset();
            }
            return None;
        }
        self.stamps = (reading.left.stamp, reading.right.stamp);
        let (left, right) = (&reading.left, &reading.right);
        let mut valid = steady(left.acceleration, left.gyroscope)
            && (!reading.paired || steady(right.acceleration, right.gyroscope));
        if self.count > 0 {
            let average = |sum: Vector| sum.map(|v| v / self.count as f32);
            let near = |acceleration, origin, gyro, sum| {
                distance(acceleration, origin) < ACCELERATION_DRIFT
                    && distance(gyro, average(sum)) < GYRO_DRIFT
            };
            valid &= near(left.acceleration, self.origin, left.gyroscope, self.sum)
                && (!reading.paired
                    || near(
                        right.acceleration,
                        self.right_origin,
                        right.gyroscope,
                        self.right_sum,
                    ));
        }
        if !valid || gap {
            self.reset();
        }
        self.last_accepted = Some(now);
        if !valid {
            return None;
        }
        let since = *self.steady_since.get_or_insert(now);
        if self.count == 0 {
            self.origin = left.acceleration;
            self.right_origin = right.acceleration;
        }
        add(&mut self.sum, left.gyroscope);
        add(&mut self.right_sum, right.gyroscope);
        self.count += 1;
        self.progress =
            (now.duration_since(since).as_secs_f32() / STEADY.as_secs_f32()).clamp(0., 1.);
        if self.progress < 1. || self.count < MINIMUM_READINGS {
            return None;
        }
        let count = self.count as f32;
        let [x, y, z] = self.sum.map(|v| v / count);
        let [rx, ry, rz] = self.right_sum.map(|v| v / count);
        Some(Outcome::Bias([x, y, z, rx, ry, rz]))
    }
    fn reset(&mut self) {
        self.steady_since = None;
        self.count = 0;
        self.sum = [0.; 3];
        self.right_sum = [0.; 3];
        self.progress = 0.;
    }
}

fn length(vector: Vector) -> f32 {
    vector.iter().map(|v| v * v).sum::<f32>().sqrt()
}
fn distance(a: Vector, b: Vector) -> f32 {
    length([a[0] - b[0], a[1] - b[1], a[2] - b[2]])
}
fn add(sum: &mut Vector, value: Vector) {
    for (total, value) in sum.iter_mut().zip(value) {
        *total += value;
    }
}
/// Gravity alone and hardly any rotation.
fn steady(acceleration: Vector, gyroscope: Vector) -> bool {
    let (acceleration, gyroscope) = (length(acceleration), length(gyroscope));
    acceleration.is_finite()
        && gyroscope.is_finite()
        && acceleration > GRAVITY.0
        && acceleration < GRAVITY.1
        && gyroscope < RESTING_GYRO
}
