//! Backlight and clock-request services retain one root across sessions.
use super::{SdkServerOwner, system::start_declared};
use crate::display::adjunct::{Backlight, ClockRequests, horizon_registration};
use jinnxd_kernel::{ProcessRegistry, service_host::HostedShutdownError};
use std::sync::{Arc, Mutex};
pub fn start_backlight(
    processes: &Arc<Mutex<ProcessRegistry>>,
    root: Arc<Backlight>,
) -> Result<Arc<SdkServerOwner>, HostedShutdownError> {
    start_declared(processes, b"Lbl", move || {
        horizon_registration("lbl", 0, root)
    })
}
pub fn start_clock_requests(
    processes: &Arc<Mutex<ProcessRegistry>>,
    root: Arc<ClockRequests>,
) -> Result<Arc<SdkServerOwner>, HostedShutdownError> {
    start_declared(processes, b"MmNv", move || {
        horizon_registration("mm:u", 0, root)
    })
}
