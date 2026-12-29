//! Live Motion page readings. While requested, the frontend delivery samples
//! controller sensors every 40 ms through the guest motion's `Gamepads` path.
use super::{InputDelivery, gamepads::Sensors, roster::ControllerEvent};
use std::time::{Duration, Instant};

/// How often a reading is reported.
const INTERVAL: Duration = Duration::from_millis(40);

/// The Motion page's request: which controller to read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MotionRequest {
    pub sequence: u64,
    pub device: MotionDevice,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MotionDevice {
    Keyboard,
    /// A controller by its driver ID.
    Pad(String),
    /// A controller that is not connected.
    Away,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MotionStatus {
    /// No reading has arrived yet.
    Waiting,
    Ready,
    /// The controller has no motion sensors.
    Unsupported,
    /// The sensors report unusable values.
    Unavailable,
    Disconnected,
}
/// One side's sensors: acceleration in g, angular velocity in °/s, and a
/// stamp that grows with each new reading.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SensorReading {
    pub acceleration: [f32; 3],
    pub gyroscope: [f32; 3],
    pub stamp: u64,
}
#[derive(Clone, Debug, PartialEq)]
pub struct MotionReading {
    pub status: MotionStatus,
    /// The controller, or the left side of a Joy-Con pair.
    pub left: SensorReading,
    pub right: SensorReading,
    /// A Joy-Con pair: both sides count.
    pub paired: bool,
    /// The identity a calibration is saved under; empty without a
    /// connected controller.
    pub identity: String,
}
impl MotionReading {
    pub fn status_only(status: MotionStatus) -> Self {
        Self {
            status,
            left: SensorReading::default(),
            right: SensorReading::default(),
            paired: false,
            identity: String::new(),
        }
    }
}

/// One side's readings. SDL's sensor state is polled, so each poll of a
/// sensor that has reported is a new reading, identical values included.
#[derive(Default)]
struct Side {
    stamp: u64,
}
impl Side {
    fn read(&mut self, sensors: Sensors) -> (MotionStatus, SensorReading) {
        let (acceleration, gyroscope) = match sensors {
            Sensors::Missing => return (MotionStatus::Disconnected, SensorReading::default()),
            Sensors::Unsupported => return (MotionStatus::Unsupported, SensorReading::default()),
            Sensors::Waiting => return (MotionStatus::Waiting, SensorReading::default()),
            Sensors::Reading(acceleration, gyroscope) => (acceleration, gyroscope),
        };
        if acceleration
            .iter()
            .chain(&gyroscope)
            .any(|value| !value.is_finite())
        {
            return (MotionStatus::Unavailable, SensorReading::default());
        }
        // SDL reads zeros until the first sensor report.
        let status = if self.stamp == 0 && acceleration.iter().chain(&gyroscope).all(|&v| v == 0.) {
            MotionStatus::Waiting
        } else {
            self.stamp += 1;
            MotionStatus::Ready
        };
        let reading = SensorReading {
            acceleration,
            gyroscope,
            stamp: self.stamp,
        };
        (status, reading)
    }
}

pub(super) struct MotionMonitor {
    request: MotionRequest,
    next: Instant,
    sides: [Side; 2],
}

impl InputDelivery {
    /// The Motion page starts, changes or stops reading a controller.
    pub fn monitor_motion(&mut self, request: Option<MotionRequest>) {
        if self.motion_monitor.as_ref().map(|monitor| &monitor.request) == request.as_ref() {
            return;
        }
        self.motion_monitor = request.map(|request| MotionMonitor {
            request,
            next: Instant::now(),
            sides: Default::default(),
        });
    }
    /// Reports every interval, including sensor failures, so calibration can
    /// detect gaps and time out without new readings.
    pub(super) fn update_motion_monitor(&mut self) {
        let Some(monitor) = &mut self.motion_monitor else {
            return;
        };
        let now = Instant::now();
        if now < monitor.next {
            return;
        }
        monitor.next = now + INTERVAL;
        let reading = match &monitor.request.device {
            MotionDevice::Keyboard => MotionReading::status_only(MotionStatus::Unsupported),
            MotionDevice::Away => MotionReading::status_only(MotionStatus::Disconnected),
            MotionDevice::Pad(id) => {
                let paired = id.contains('_');
                let (left_status, left) = monitor.sides[0].read(self.gamepads.sensors(id, false));
                let (right_status, right) = if paired {
                    monitor.sides[1].read(self.gamepads.sensors(id, true))
                } else {
                    (MotionStatus::Ready, SensorReading::default())
                };
                let status = if left_status == MotionStatus::Ready {
                    right_status
                } else {
                    left_status
                };
                MotionReading {
                    status,
                    left,
                    right,
                    paired,
                    identity: self.gamepads.motion_identity(id).unwrap_or_default(),
                }
            }
        };
        self.controller_events.push(ControllerEvent::Motion {
            sequence: monitor.request.sequence,
            reading,
            at: now,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_readings_stay_ready_and_count_as_new() {
        let mut side = Side::default();
        let resting = || Sensors::Reading([0., 1., 0.], [0.2, -0.1, 0.]);
        assert_eq!(
            side.read(Sensors::Reading([0.; 3], [0.; 3])).0,
            MotionStatus::Waiting
        );
        // A second of a controller lying still, polled every 40 ms.
        let stamps: Vec<_> = (0..25)
            .map(|_| {
                let (status, reading) = side.read(resting());
                assert_eq!(status, MotionStatus::Ready);
                reading.stamp
            })
            .collect();
        assert_eq!(stamps, (1..=25).collect::<Vec<_>>());
    }
}
