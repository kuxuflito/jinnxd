//! Where Windows reports power: the processor's energy meter among the
//! performance counters, and NVIDIA's library for its GPUs.
use super::{DrawingGpu, PowerDraw, nvidia::NvidiaGpu};
use jinnxd_vulkan::Vendor;
use std::ptr;
use windows_sys::{
    Win32::{
        Foundation::ERROR_SUCCESS,
        System::Performance::{
            PDH_FMT_COUNTERVALUE, PDH_FMT_DOUBLE, PDH_HCOUNTER, PDH_HQUERY, PdhAddEnglishCounterW,
            PdhCloseQuery, PdhCollectQueryData, PdhGetFormattedCounterValue, PdhOpenQueryW,
        },
    },
    core::w,
};

pub(super) struct Sources {
    processor: Option<EnergyMeter>,
    gpu: Option<NvidiaGpu>,
}

impl Sources {
    /// Always the machine's sources; on Linux they can be busy.
    pub(super) fn open(gpu: Option<DrawingGpu>) -> Option<Self> {
        Some(Self {
            processor: EnergyMeter::open(),
            gpu: gpu
                .filter(|gpu| gpu.vendor == Vendor::Nvidia)
                .and_then(|gpu| NvidiaGpu::open(gpu.address)),
        })
    }

    pub(super) fn read(&mut self) -> PowerDraw {
        PowerDraw {
            processor: self.processor.as_ref().and_then(EnergyMeter::watts),
            gpu: self.gpu.as_ref().and_then(NvidiaGpu::watts),
        }
    }
}

/// The power counter of the first processor package.
///
/// Invariant: `query` is open, and `counter` belongs to it once `open` returns.
struct EnergyMeter {
    query: PDH_HQUERY,
    counter: PDH_HCOUNTER,
}

impl EnergyMeter {
    /// None on a machine without the counter.
    fn open() -> Option<Self> {
        let mut query = ptr::null_mut();
        // SAFETY: The call writes the handle it opens to the live variable.
        if unsafe { PdhOpenQueryW(ptr::null(), 0, &mut query) } != ERROR_SUCCESS {
            return None;
        }
        let mut meter = Self {
            query,
            counter: ptr::null_mut(),
        };
        // SAFETY: The query is open, the path is a constant string with its
        // terminator, and the call writes the counter to the live meter. The
        // English name finds the counter in every display language.
        let added = unsafe {
            PdhAddEnglishCounterW(
                meter.query,
                w!(r"\Energy Meter(RAPL_Package0_PKG)\Power"),
                0,
                &mut meter.counter,
            )
        };
        (added == ERROR_SUCCESS).then_some(meter)
    }

    fn watts(&self) -> Option<f32> {
        let mut value = PDH_FMT_COUNTERVALUE::default();
        // SAFETY: The type's invariant; the formatted value is a double, as
        // requested, when the call succeeds.
        let milliwatts = unsafe {
            if PdhCollectQueryData(self.query) != ERROR_SUCCESS
                || PdhGetFormattedCounterValue(
                    self.counter,
                    PDH_FMT_DOUBLE,
                    ptr::null_mut(),
                    &mut value,
                ) != ERROR_SUCCESS
            {
                return None;
            }
            value.Anonymous.doubleValue
        };
        Some((milliwatts / 1000.) as f32)
    }
}

impl Drop for EnergyMeter {
    fn drop(&mut self) {
        // SAFETY: The type's invariant; closing the query frees its counter.
        unsafe { PdhCloseQuery(self.query) };
    }
}
