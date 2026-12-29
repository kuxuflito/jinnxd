//! The power the processor and the GPU draw while a game runs, in watts, for
//! the status bar.
use jinnxd_vulkan::{Device, PciAddress, Vendor};
use std::{
    sync::mpsc::{Receiver, SyncSender, TrySendError, channel, sync_channel},
    thread::{self, JoinHandle},
};

#[cfg(target_os = "linux")]
mod amd_chip;
#[cfg(target_os = "linux")]
mod energy;
mod nvidia;
#[cfg_attr(target_os = "linux", path = "power/linux.rs")]
#[cfg_attr(windows, path = "power/windows.rs")]
mod sources;
#[cfg(target_os = "linux")]
mod sysfs;

/// What the processor and the GPU draw, in watts; none where the machine
/// reports no figure to jinnxd.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct PowerDraw {
    /// The processor, without the GPU of the same chip where the machine
    /// tells them apart.
    pub(crate) processor: Option<f32>,
    /// The GPU that draws the game.
    pub(crate) gpu: Option<f32>,
}

/// The GPU that draws the game, as the sources find it.
#[derive(Clone, Copy)]
pub(crate) struct DrawingGpu {
    address: PciAddress,
    vendor: Vendor,
}

impl DrawingGpu {
    /// None when the driver does not tell where the GPU sits.
    pub(crate) fn of(device: &Device) -> Option<Self> {
        Some(Self {
            address: device.pci_address()?,
            vendor: device.capabilities().vendor,
        })
    }
}

/// The share of a new reading in the shown figure. Several drivers report
/// the power of one moment, which swings to twice its average and back.
const NEW_SHARE: f32 = 0.3;

impl PowerDraw {
    /// These figures moved towards `reading`; a figure without one before
    /// or after takes the reading as it is.
    fn towards(self, reading: Self) -> Self {
        let blend = |shown: Option<f32>, read: Option<f32>| match (shown, read) {
            (Some(shown), Some(read)) => Some(shown + (read - shown) * NEW_SHARE),
            _ => read,
        };
        Self {
            processor: blend(self.processor, reading.processor),
            gpu: blend(self.gpu, reading.gpu),
        }
    }
}

/// Reads the power on a thread of its own: the drivers' reports can block for
/// about a millisecond, which the thread that presents cannot spare. The
/// thread reads only when asked, and dropping the meter ends and joins it.
pub(crate) struct PowerMeter {
    /// None only while the meter is dropped, which ends the thread.
    requests: Option<SyncSender<()>>,
    readings: Receiver<PowerDraw>,
    shown: PowerDraw,
    /// None only once the thread is joined.
    thread: Option<JoinHandle<()>>,
}

impl PowerMeter {
    /// A meter for the processor and `gpu`. None when its thread does not
    /// start.
    pub(crate) fn start(gpu: Option<DrawingGpu>) -> Option<Self> {
        let (requests, requested) = sync_channel(1);
        let (finished, readings) = channel();
        let thread = thread::Builder::new()
            .name("Power".to_owned())
            .spawn(move || {
                let mut sources = None;
                while requested.recv().is_ok() {
                    if sources.is_none() {
                        sources = sources::Sources::open(gpu);
                    }
                    let reading = sources
                        .as_mut()
                        .map(sources::Sources::read)
                        .unwrap_or_default();
                    if finished.send(reading).is_err() {
                        break;
                    }
                }
            })
            .inspect_err(|error| {
                log::warn!(target: "Application", "The status bar shows no power draw: {error}");
            })
            .ok()?;
        Some(Self {
            requests: Some(requests),
            readings,
            shown: PowerDraw::default(),
            thread: Some(thread),
        })
    }

    /// Forgets the figures from before the status bar was hidden and
    /// requests the first new one.
    pub(crate) fn restart(&mut self) {
        self.readings.try_iter().for_each(drop);
        self.shown = PowerDraw::default();
        self.request();
    }

    /// The figures with the finished reading taken in; requests the next one.
    pub(crate) fn update(&mut self) -> PowerDraw {
        for reading in self.readings.try_iter() {
            self.shown = self.shown.towards(reading);
        }
        self.request();
        self.shown
    }

    fn request(&self) {
        let Some(requests) = &self.requests else {
            return;
        };
        match requests.try_send(()) {
            // The thread has yet to take the request before, or has ended.
            Ok(()) | Err(TrySendError::Full(()) | TrySendError::Disconnected(())) => {}
        }
    }
}

impl Drop for PowerMeter {
    fn drop(&mut self) {
        self.requests = None;
        if self
            .thread
            .take()
            .is_some_and(|thread| thread.join().is_err())
        {
            log::warn!(target: "Application", "The thread that reads the power draw panicked");
        }
    }
}
