//! Host operations needed by adaptive spinning, bound before a demanded wait.

#[cfg(target_os = "linux")]
mod cgroup;

pub(super) fn yield_thread() {
    std::thread::yield_now();
}

#[cfg(not(windows))]
pub(super) fn sleep_zero() {
    // Outside Windows, a zero sleep is a plain yield (sched_yield).
    std::thread::yield_now();
}

#[cfg(windows)]
#[expect(unsafe_code, reason = "Windows Sleep(0) requires its native API")]
pub(super) fn sleep_zero() {
    // SAFETY: Sleep(0) yields this thread's timeslice without borrowing memory.
    unsafe { windows_sys::Win32::System::Threading::Sleep(0) };
}

#[cfg(target_os = "linux")]
#[expect(unsafe_code, reason = "process affinity is a native host query")]
pub(super) fn is_single_processor() -> bool {
    // SAFETY: These queries fill only the supplied initialized CPU mask and
    // return scalar process/system information; no retained pointers exist.
    let affinity_single = unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(libc::getpid(), size_of_val(&set), &mut set) == 0 {
            libc::CPU_COUNT(&set) == 1
        } else {
            libc::sysconf(libc::_SC_NPROCESSORS_ONLN) == 1
        }
    };
    affinity_single || cgroup::single_cpu_quota().unwrap_or(false)
}

#[cfg(windows)]
#[expect(
    unsafe_code,
    reason = "process affinity and job limits require native queries"
)]
pub(super) fn is_single_processor() -> bool {
    use windows_sys::Win32::System::{JobObjects::*, SystemInformation::*, Threading::*};
    const FULL_CPU_RATE: u32 = 10_000;
    // SAFETY: Every output points to its own writable local value. The null job
    // handle queries the current process's job; these APIs retain no pointers.
    unsafe {
        let mut groups = 0;
        GetProcessGroupAffinity(GetCurrentProcess(), &mut groups, std::ptr::null_mut());
        let multiple_groups = groups > 1;
        let mut process = 0;
        let mut system = 0;
        if !multiple_groups
            && (GetProcessAffinityMask(GetCurrentProcess(), &mut process, &mut system) == 0
                || process.count_ones() == 1)
        {
            return true;
        }
        let mut rate: JOBOBJECT_CPU_RATE_CONTROL_INFORMATION = std::mem::zeroed();
        if QueryInformationJobObject(
            std::ptr::null_mut(),
            JobObjectCpuRateControlInformation,
            (&raw mut rate).cast(),
            size_of_val(&rate) as u32,
            std::ptr::null_mut(),
        ) == 0
        {
            return false;
        }
        let max_rate = if rate.ControlFlags & JOB_OBJECT_CPU_RATE_CONTROL_ENABLE == 0 {
            0
        } else if rate.ControlFlags & JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP != 0 {
            rate.Anonymous.CpuRate
        } else if rate.ControlFlags & JOB_OBJECT_CPU_RATE_CONTROL_MIN_MAX_RATE != 0 {
            u32::from(rate.Anonymous.Anonymous.MaxRate)
        } else {
            0
        };
        let processors = if multiple_groups {
            GetActiveProcessorCount(ALL_PROCESSOR_GROUPS)
        } else {
            let mut info: SYSTEM_INFO = std::mem::zeroed();
            GetSystemInfo(&mut info);
            info.dwNumberOfProcessors
        };
        max_rate > 0
            && max_rate < FULL_CPU_RATE
            && u64::from(max_rate) * u64::from(processors) <= u64::from(FULL_CPU_RATE)
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
pub(super) fn is_single_processor() -> bool {
    std::thread::available_parallelism().is_ok_and(|count| count.get() == 1)
}
