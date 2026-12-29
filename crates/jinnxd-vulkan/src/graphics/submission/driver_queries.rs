use super::super::timestamps;
use super::*;

impl RenderRecorder {
    /// Resets slots `0..slots` of each of `pools` in the setup recording.
    pub(crate) fn reset_query_pools(&mut self, pools: &[vk::QueryPool], slots: u32) {
        let command = self.native.commands.buffers[0];
        for &pool in pools {
            // SAFETY: This fresh recording is outside rendering, and the caller waits for it
            // before the pool's slots are used.
            unsafe {
                self.device
                    .raw
                    .cmd_reset_query_pool(command, pool, 0, slots)
            };
        }
    }

    /// Resets every timestamp slot, writes the calibration slot and copies it as a 32-bit
    /// result to the start of `narrow`, a host-visible buffer, in the setup recording.
    pub(crate) fn reset_driver_timestamps(&mut self, pool: vk::QueryPool, narrow: vk::Buffer) {
        let command = self.native.commands.buffers[0];
        // SAFETY: This fresh recording is outside rendering, and the caller waits for it
        // before the pool's slots are written or read and before it reads `narrow`, which
        // lives until then. WAIT orders the copy after the timestamp.
        unsafe {
            self.device
                .raw
                .cmd_reset_query_pool(command, pool, 0, timestamps::QUERY_COUNT);
            self.device.raw.cmd_write_timestamp(
                command,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                pool,
                timestamps::CALIBRATION_SLOT,
            );
            self.device.raw.cmd_copy_query_pool_results(
                command,
                pool,
                timestamps::CALIBRATION_SLOT,
                1,
                narrow,
                0,
                4,
                vk::QueryResultFlags::WAIT,
            );
            self.device.raw.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ)],
                &[],
                &[],
            );
        }
    }
}
