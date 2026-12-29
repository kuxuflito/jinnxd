//! The process timer resolution a game session holds on Windows. Other hosts
//! have no such setting.

/// Raises the Windows multimedia timer resolution to the closest supported
/// value to the target while it lives.
pub struct MultimediaTimerResolution {
    #[cfg(windows)]
    active: Option<u32>,
}

impl MultimediaTimerResolution {
    pub fn new(target_milliseconds: u32) -> Self {
        #[cfg(windows)]
        {
            let resolution = windows::supported(target_milliseconds);
            Self {
                active: windows::activate(resolution).then_some(resolution),
            }
        }
        #[cfg(not(windows))]
        {
            let _ = target_milliseconds;
            Self {}
        }
    }
}

#[cfg(windows)]
impl Drop for MultimediaTimerResolution {
    fn drop(&mut self) {
        if let Some(resolution) = self.active {
            windows::disable(resolution);
        }
    }
}

#[cfg(windows)]
#[expect(
    unsafe_code,
    reason = "Windows multimedia timer APIs use native pointer calls"
)]
mod windows {
    use windows_sys::Win32::Media::{TIMECAPS, timeBeginPeriod, timeEndPeriod, timeGetDevCaps};

    /// The target clamped to the device's supported periods.
    pub(super) fn supported(target: u32) -> u32 {
        let mut caps = TIMECAPS {
            wPeriodMin: 0,
            wPeriodMax: 0,
        };
        // SAFETY: `caps` is one writable TIMECAPS of the size passed.
        let result = unsafe { timeGetDevCaps(&mut caps, size_of::<TIMECAPS>() as u32) };
        if result != 0 {
            log::error!(target: "Notice::Application", "EnsureResolutionSupport: timeGetDevCaps failed with result: {result}");
            return target;
        }
        let supported = target.max(caps.wPeriodMin).min(caps.wPeriodMax);
        if supported != target {
            log::error!(target: "Notice::Application", "EnsureResolutionSupport: Target resolution isn't supported by OS, using closest resolution: {supported}ms");
        }
        supported
    }

    pub(super) fn activate(resolution: u32) -> bool {
        // SAFETY: timeBeginPeriod takes a value and keeps no pointer.
        let result = unsafe { timeBeginPeriod(resolution) };
        if result != 0 {
            log::error!(target: "Notice::Application", "Activate: timeBeginPeriod failed with result: {result}");
        }
        result == 0
    }

    pub(super) fn disable(resolution: u32) {
        // SAFETY: ends the period this value began; it keeps no pointer.
        let result = unsafe { timeEndPeriod(resolution) };
        if result != 0 {
            log::error!(target: "Notice::Application", "Disable: timeEndPeriod failed with result: {result}");
        }
    }
}
