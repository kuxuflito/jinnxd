//! Fault points armed for a test's duration.
use jinnxd_vulkan::fault::{FaultPoint, fail_times};

/// Dropping the guard disarms the point, also when the test fails, so later
/// tests in the binary do not inherit it.
pub struct Armed(FaultPoint);
impl Armed {
    pub fn times(point: FaultPoint, count: usize) -> Self {
        fail_times(point, count);
        Self(point)
    }
}
impl Drop for Armed {
    fn drop(&mut self) {
        fail_times(self.0, 0);
    }
}
