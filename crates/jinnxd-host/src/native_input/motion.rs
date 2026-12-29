use super::profile::MotionConfig;
use jinnxd_common::input::MotionSample;

/// Integrates gyroscope readings with gravity correction. The scalar
/// quaternion component updates before the vector components, using a
/// timestep scaled by 0.45.
#[derive(Clone, Debug)]
pub(super) struct Motion {
    timestamp: u64,
    acceleration: [f32; 3],
    gyro: [f32; 3],
    rotation: [f32; 3],
    quaternion: [f32; 4],
}
impl Default for Motion {
    fn default() -> Self {
        Self {
            timestamp: 0,
            acceleration: [0.; 3],
            gyro: [0.; 3],
            rotation: [0.; 3],
            quaternion: [0., 0., 0., 1.],
        }
    }
}
impl Motion {
    /// Takes a reading in the console's axes, which order the gyroscope as
    /// pitch, roll and yaw, and applies the setup's gyroscope settings to it.
    pub fn update(
        &mut self,
        mut accel: [f32; 3],
        mut gyro: [f32; 3],
        timestamp: u64,
        config: &MotionConfig,
    ) {
        if self.timestamp != 0 {
            self.acceleration = accel.map(|v| -v);
            if length(gyro) < config.gyro_deadzone {
                gyro.fill(0.);
            }
            gyro = gyro.map(|v| v * (config.sensitivity as f32 / 100.));
            let inverted = [
                config.invert_gyro_pitch,
                config.invert_gyro_roll,
                config.invert_gyro_yaw,
            ];
            for (v, inverted) in gyro.iter_mut().zip(inverted) {
                if inverted {
                    *v = -*v;
                }
            }
            self.gyro = gyro;
            let dt = (timestamp.wrapping_sub(self.timestamp) as i64 as f32 / 1_000_000.).abs();
            for (r, g) in self.rotation.iter_mut().zip(gyro) {
                *r += g * dt;
            }
            let norm = 1. / length(accel);
            if norm.is_finite() {
                accel = accel.map(|v| v * norm);
                let [x, y, z, mut w] = self.quaternion;
                let gravity = [
                    2. * (x * z - w * y),
                    2. * (w * x + y * z),
                    w * w - x * x - y * y + z * z,
                ];
                let error = [
                    accel[1] * gravity[2] - accel[2] * gravity[1],
                    accel[2] * gravity[0] - accel[0] * gravity[2],
                    accel[0] * gravity[1] - accel[1] * gravity[0],
                ];
                for (g, e) in gyro.iter_mut().zip(error) {
                    *g = *g * (std::f32::consts::PI / 180.) + e;
                }
                let dt = 0.45 * dt;
                w += (-x * gyro[0] - y * gyro[1] - z * gyro[2]) * dt;
                let q = [
                    x + (w * gyro[0] + y * gyro[2] - z * gyro[1]) * dt,
                    y + (w * gyro[1] - x * gyro[2] + z * gyro[0]) * dt,
                    z + (w * gyro[2] + x * gyro[1] - y * gyro[0]) * dt,
                    w,
                ];
                let norm = 1. / q.iter().map(|v| v * v).sum::<f32>().sqrt();
                if norm.is_finite() {
                    self.quaternion = q.map(|v| v * norm);
                }
            }
        }
        self.timestamp = timestamp;
    }
    /// Keeps the orientation and leaves the time until the next reading out of
    /// the integration.
    pub(super) fn pause(&mut self) {
        self.timestamp = 0;
    }
    pub fn sample(&self, player: u32) -> MotionSample {
        let [x, y, z, w] = self.quaternion;
        let trunc = |v: f32| (v * 1000.).trunc() / 1000.;
        MotionSample {
            player,
            acceleration: self.acceleration.map(trunc),
            angular_velocity: self.gyro.map(|v| trunc(v * 0.0027)),
            rotation: self.rotation.map(|v| trunc(v * 0.0027)),
            orientation: [
                1. - 2. * (y * y + z * z),
                2. * (x * y + z * w),
                2. * (x * z - y * w),
                2. * (x * y - z * w),
                1. - 2. * (z * z + x * x),
                2. * (y * z + x * w),
                2. * (x * z + y * w),
                2. * (y * z - x * w),
                1. - 2. * (y * y + x * x),
            ]
            .map(|v| v.clamp(-1., 1.)),
        }
    }
}
fn length(v: [f32; 3]) -> f32 {
    v.iter().map(|v| v * v).sum::<f32>().sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn motion_keeps_initial_deadzone_units_and_orientation_order() {
        use super::super::gamepads::sensor_vector;
        assert_eq!(
            sensor_vector("Nintendo Switch Joy-Con (L)", [1., 2., 3.]),
            [-3., 2., 1.]
        );
        assert_eq!(
            sensor_vector("Nintendo Switch Joy-Con (R)", [1., 2., 3.]),
            [3., 2., -1.]
        );
        assert_eq!(
            sensor_vector("Other controller", [1., 2., 3.]),
            [1., 2., 3.]
        );
        let settings = |sensitivity| MotionConfig {
            sensitivity,
            gyro_deadzone: 1.,
            ..Default::default()
        };
        let mut motion = Motion::default();
        motion.update([0., 0., 1.], [0., 0., 100.], 1_000_000, &settings(100));
        let first = motion.sample(2);
        assert_eq!(first.acceleration, [0.; 3]);
        assert_eq!(first.orientation, [1., 0., 0., 0., 1., 0., 0., 0., 1.]);
        motion.update([0., 0., 1.], [0., 0., 100.], 1_010_000, &settings(50));
        let next = motion.sample(2);
        assert_eq!(next.acceleration, [0., 0., -1.]);
        assert_eq!(next.angular_velocity, [0., 0., 0.135]);
        assert_eq!(next.rotation, [0., 0., 0.001]);
        assert!(next.orientation[1] > 0.007 && next.orientation[1] < 0.008);
        motion.update([0.; 3], [0., 0., 0.1], 1_020_000, &settings(100));
        assert_eq!(motion.sample(2).angular_velocity, [0.; 3]);
        assert_eq!(motion.sample(2).orientation, next.orientation);
    }
    #[test]
    fn each_gyro_inversion_reverses_its_own_axis() {
        for (field, expected) in [
            ("invert_gyro_pitch", [-0.27, 0.54, 0.81]),
            ("invert_gyro_roll", [0.27, -0.54, 0.81]),
            ("invert_gyro_yaw", [0.27, 0.54, -0.81]),
        ] {
            let config = serde_json::from_value(serde_json::json!({
                "motion_backend": "GamepadDriver", "sensitivity": 100, (field): true}))
            .unwrap();
            let mut motion = Motion::default();
            for timestamp in [1_000_000, 1_010_000] {
                motion.update([0., 0., 1.], [100., 200., 300.], timestamp, &config);
            }
            let sample = motion.sample(0);
            assert_eq!(sample.angular_velocity, expected, "{field}");
            assert_eq!(sample.acceleration, [0., 0., -1.], "{field}");
        }
    }
}
