//! The power report of an NVIDIA GPU, from the management library its driver
//! installs (NVML).
use jinnxd_vulkan::PciAddress;
use libloading::Library;
use std::ffi::{CString, c_char, c_int, c_uint, c_void};

#[cfg(windows)]
const LIBRARY: &str = "nvml.dll";
#[cfg(not(windows))]
const LIBRARY: &str = "libnvidia-ml.so.1";

/// `NVML_SUCCESS`.
const SUCCESS: c_int = 0;

type Startup = unsafe extern "C" fn() -> c_int;
type HandleByPciBusId = unsafe extern "C" fn(*const c_char, *mut *mut c_void) -> c_int;
type PowerUsage = unsafe extern "C" fn(*mut c_void, *mut c_uint) -> c_int;

/// One GPU of the initialized library, shut down when dropped.
///
/// Invariant: `power_usage` and `shutdown` belong to `_library`, which stays
/// loaded as long as they, and `device` is a handle of its initialized state.
pub(super) struct NvidiaGpu {
    device: *mut c_void,
    power_usage: PowerUsage,
    shutdown: Startup,
    _library: Library,
}

impl NvidiaGpu {
    /// The NVIDIA GPU at `address`, none when its driver has no management
    /// library.
    pub(super) fn open(address: PciAddress) -> Option<Self> {
        let address = CString::new(address.to_string()).ok()?;
        // SAFETY: The library is the driver's own, and the symbols have the
        // types `nvml.h` declares. The function pointers are kept beside the
        // library they come from.
        unsafe {
            let library = Library::new(LIBRARY).ok()?;
            let initialize = *library.get::<Startup>(b"nvmlInit_v2\0").ok()?;
            let shutdown = *library.get::<Startup>(b"nvmlShutdown\0").ok()?;
            let find = *library
                .get::<HandleByPciBusId>(b"nvmlDeviceGetHandleByPciBusId_v2\0")
                .ok()?;
            let power_usage = *library
                .get::<PowerUsage>(b"nvmlDeviceGetPowerUsage\0")
                .ok()?;
            if initialize() != SUCCESS {
                return None;
            }
            // From here a return drops the value, which shuts the library down.
            let mut gpu = Self {
                device: std::ptr::null_mut(),
                power_usage,
                shutdown,
                _library: library,
            };
            (find(address.as_ptr(), &mut gpu.device) == SUCCESS).then_some(gpu)
        }
    }

    pub(super) fn watts(&self) -> Option<f32> {
        let mut milliwatts = 0;
        // SAFETY: The type's invariant.
        let result = unsafe { (self.power_usage)(self.device, &mut milliwatts) };
        (result == SUCCESS).then_some(milliwatts as f32 / 1000.)
    }
}

impl Drop for NvidiaGpu {
    fn drop(&mut self) {
        // SAFETY: The type's invariant; nothing uses the library after this.
        unsafe { (self.shutdown)() };
    }
}
