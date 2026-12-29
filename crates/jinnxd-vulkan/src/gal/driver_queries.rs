//! The host driver's report objects, which the render thread creates.
use super::{ThreadedRenderer, command::ColdCommand};

impl ThreadedRenderer {
    /// Creates the host driver's report objects, before its first report. Report ticks count
    /// `ticks_per_second` from `epoch`.
    pub(crate) fn driver_reports(
        &self,
        epoch: std::time::Instant,
        ticks_per_second: u64,
    ) -> crate::Result<crate::driver::ReportObjects> {
        let (result, receive) = super::reply::channel();
        self.shared.send_cold(ColdCommand::DriverReports {
            epoch,
            ticks_per_second,
            result,
        })?;
        receive.wait()
    }
}
