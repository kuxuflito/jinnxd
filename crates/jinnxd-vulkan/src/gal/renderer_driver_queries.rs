use super::*;

impl Renderer {
    /// Creates the host driver's report objects: the report timestamps, with their clock
    /// calibrated against `epoch`, the counter queries, with setup submissions that reset
    /// their slots, the report pass and, with conditional rendering, the summing helper.
    pub(super) fn create_driver_reports(
        &mut self,
        epoch: std::time::Instant,
        ticks_per_second: u64,
        result: super::reply::Sender<crate::driver::ReportObjects>,
    ) -> crate::Result<()> {
        self.flush()?;
        let device = self.queue.device().clone();
        let queue = &mut self.queue;
        let (timestamps, clock) =
            graphics::report_timestamps(&device, epoch, ticks_per_second, |pool, narrow| {
                RenderRecorder::record_and_submit(
                    queue,
                    crate::resources::FencePurpose::Render,
                    |recorder| {
                        recorder.reset_driver_timestamps(pool, narrow);
                        Ok(())
                    },
                )?
                .1
                .wait()?;
                Ok(())
            })?;
        let counters = graphics::ReportCounters::new(&device, |pools, slots| {
            RenderRecorder::record_and_submit(
                queue,
                crate::resources::FencePurpose::Render,
                |recorder| {
                    recorder.reset_query_pools(pools, slots);
                    Ok(())
                },
            )?
            .1
            .wait()?;
            Ok(())
        })?;
        let pass = graphics::ReportPass::new(&device, &self.compiler)?;
        // The summing module reads operands through 64-bit device addresses.
        let sums = match device.driver_conditional {
            Some(_) if device.has_host_driver_device_addresses() => {
                Some(graphics::CounterSums::new(&device, &self.compiler)?)
            }
            _ => None,
        };
        result.complete(Ok(crate::driver::ReportObjects {
            timestamps: graphics::DriverTimestamps::new(timestamps, clock),
            counters,
            pass,
            sums,
        }));
        Ok(())
    }
}
