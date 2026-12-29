use super::{
    DisplayManager,
    queue::{BufferQueue, Item},
};
use crate::nv::NvDriver;
use jinnxd_gpu::{
    DisplayCrop, DisplayError, DisplayFormat, DisplayFrame, DisplayFrameInfo, DisplayFrameLease,
    DisplayFrameSource,
};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};
struct Lease {
    queue: Arc<BufferQueue>,
    item: Option<Item>,
    nv: Arc<NvDriver>,
}
impl Lease {
    /// Returns true when a syncpoint wait times out.
    fn wait_fence(
        &self,
        fence: &super::buffer::AndroidFence,
        timeout: Duration,
    ) -> Result<bool, DisplayError> {
        for &(id, value) in &fence.points[..fence.count as usize] {
            if id == u32::MAX || self.nv.runtime().syncpoints().wait(id, value, timeout)? {
                continue;
            }
            log::error!(
                target: "Gpu",
                "Wait on syncpoint {id} for threshold {value} took more than {}ms, resuming execution...",
                timeout.as_millis()
            );
            return Ok(true);
        }
        Ok(false)
    }
}
impl DisplayFrameLease for Lease {
    /// Waits up to three seconds per syncpoint, then retries once for one second.
    fn wait(&mut self) -> Result<(), DisplayError> {
        let Some(item) = &self.item else {
            return Ok(());
        };
        let fence = item.input.fence;
        if self.wait_fence(&fence, Duration::from_millis(3000))? {
            log::error!(
                target: "SurfaceFlinger",
                "WaitForever: Android fence didn't signal in 3000 ms"
            );
            self.wait_fence(&fence, Duration::from_secs(1))?;
        }
        Ok(())
    }
    fn release(&mut self) {
        if let Some(item) = self.item.take() {
            self.queue.release_item(&item);
        }
    }
}
pub struct DisplaySource(pub(super) Arc<DisplayManager>);
impl DisplayFrameSource for DisplaySource {
    fn acquire(&mut self) -> Result<Option<DisplayFrame>, DisplayError> {
        if let Some(error) = self.0.frame_fault.lock().unwrap().take() {
            return Err(Box::new(std::io::Error::other(error)));
        }
        let mut frames = self.0.frames.lock().unwrap();
        if self
            .0
            .available
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |count| {
                count.checked_sub(1)
            })
            .is_err()
        {
            return Ok(None);
        }
        Ok(frames.pop_front())
    }
}
impl DisplayManager {
    pub(super) fn compose(self: &Arc<Self>) {
        self.ready_waiters
            .lock()
            .unwrap()
            .retain(|(done, _)| !done.load(Ordering::Acquire));
        let result = (|| -> Result<(), DisplayError> {
            if let Some((frame, fence)) = self.compose_frame()? {
                {
                    let mut frames = self.frames.lock().unwrap();
                    frames.try_reserve(1)?;
                    frames.push_back(frame);
                }
                // Publish the frame before exposing its availability indication.
                self.register_ready(fence)?;
            }
            Ok(())
        })();
        if let Err(error) = result {
            *self.frame_fault.lock().unwrap() = Some(error.to_string());
        }
    }
    fn register_ready(&self, fence: super::buffer::AndroidFence) -> Result<(), DisplayError> {
        let available = self.available.clone();
        let notify = move || {
            available.fetch_add(1, Ordering::AcqRel);
        };
        let last = (fence.count != 0).then(|| fence.points[fence.count as usize - 1]);
        if let Some((id, threshold)) = last.filter(|&(id, _)| id != u32::MAX) {
            let done = Arc::new(AtomicBool::new(false));
            let completed = done.clone();
            let runtime = self.nv.runtime().clone();
            let waiter = self
                .nv
                .runtime()
                .syncpoints()
                .register(id, threshold, move || {
                    notify();
                    completed.store(true, Ordering::Release);
                    runtime.interrupt();
                })?;
            if let Some(waiter) = waiter {
                let mut waiters = self.ready_waiters.lock().unwrap();
                waiters.try_reserve(1)?;
                waiters.push((done, waiter));
            }
        } else {
            notify();
            self.nv.runtime().interrupt();
        }
        Ok(())
    }
    fn compose_frame(
        self: &Arc<Self>,
    ) -> Result<Option<(DisplayFrame, super::buffer::AndroidFence)>, DisplayError> {
        let manager = self;
        if let Some(frame) = manager.compose_native()? {
            return Ok(Some((frame, super::buffer::AndroidFence::default())));
        }
        let queue = {
            let layers = manager.layers.lock().unwrap();
            layers.entries.get(&layers.render).map(|l| l.queue.clone())
        };
        let Some(queue) = queue else {
            return Ok(None);
        };
        let item = match queue.acquire() {
            Ok(Some(item)) => item,
            Ok(None) | Err(-37) => return Ok(None),
            Err(status) => {
                return Err(Box::new(std::io::Error::other(format!(
                    "display acquire failed: {status}"
                ))));
            }
        };
        let result = (|| -> Result<_, DisplayError> {
            let memory = manager.processes.memory(queue.owner());
            let surface = 0x28 + 0x34;
            let handle = item.buffer.surface_handle();
            let handle = if handle == 0 {
                item.buffer.field(0x2c)
            } else {
                handle
            };
            let map = manager
                .nv
                .map_handle(handle)
                .ok_or_else(|| std::io::Error::other("display frame nvmap is unavailable"))?;
            let color =
                u64::from_le_bytes(item.buffer.0[surface + 8..surface + 16].try_into().unwrap());
            let format = match color {
                0x1_0053_2120 | 0x1_0a53_2120 => DisplayFormat::Rgba8,
                0x1_00d1_2120 => DisplayFormat::Bgra8,
                0x1_0a88_1210 => DisplayFormat::Rgb565,
                0x1_0053_1510 => DisplayFormat::Rgba4,
                _ => {
                    return Err(Box::new(std::io::Error::other(format!(
                        "display color format {color:#x} is not implemented"
                    ))));
                }
            };
            let [left, top, right, bottom] = item.input.crop;
            let aspect = *manager.aspect.read().unwrap();
            let info = DisplayFrameInfo {
                process_id: queue.owner(),
                cpu_address: map
                    .address
                    .wrapping_add(item.buffer.field(surface + 0x1c) as i32 as u64),
                width: item.buffer.width(),
                height: item.buffer.height(),
                stride: 0,
                is_linear: false,
                gob_blocks_y: 1u32.wrapping_shl(item.buffer.field(surface + 0x24) & 31),
                gob: jinnxd_gpu::GobArrangement::Tegra,
                format,
                crop: DisplayCrop {
                    left,
                    right,
                    top,
                    bottom,
                    flip_x: item.input.transform & 1 != 0,
                    flip_y: item.input.transform & 2 != 0,
                    is_stretched: aspect.0,
                    aspect_ratio_x: aspect.1,
                    aspect_ratio_y: aspect.2,
                },
                swap_interval: item.input.swap_interval,
                timestamp: item.input.timestamp,
                frame_number: item.number,
                host_driver_fence: item.host_driver_fence,
            };
            Ok((info, memory))
        })();
        let (info, memory) = match result {
            Ok(value) => value,
            Err(error) => {
                queue.release_item(&item);
                return Err(error);
            }
        };
        let Some(memory) = memory else {
            queue.release_item(&item);
            return Ok(None);
        };
        manager.pacing.frame(item.input.swap_interval);
        let fence = item.input.fence;
        let frame = DisplayFrame::new(
            info,
            memory,
            Box::new(Lease {
                queue,
                item: Some(item),
                nv: manager.nv.clone(),
            }),
        );
        Ok(Some((frame, fence)))
    }
}
