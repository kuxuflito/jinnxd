//! Host thread priorities. Windows sets the thread priority; Linux threads stay
//! at nice 0 under SCHED_OTHER, except through `lower_current_thread`.

/// Lowers the calling thread: the lowest thread priority on Windows, nice 19
/// on Linux. A refused change keeps the current priority.
#[cfg_attr(
    any(windows, target_os = "linux"),
    expect(unsafe_code, reason = "the host thread priority calls")
)]
pub fn lower_current_thread() {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_LOWEST,
        };
        // SAFETY: the pseudo handle names the calling thread and needs no closing.
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST) };
    }
    #[cfg(target_os = "linux")]
    {
        // SAFETY: gettid has no inputs; setpriority changes only the calling
        // thread's nice value.
        unsafe {
            let thread = libc::gettid();
            libc::setpriority(libc::PRIO_PROCESS, thread as libc::id_t, 19);
        }
    }
}
/// Raises the calling thread to the above-normal priority on Windows; other
/// hosts keep the default. A refused change keeps the default priority.
pub fn set_current_above_normal() {
    #[cfg(windows)]
    #[expect(
        unsafe_code,
        reason = "SetThreadPriority operates on the current native thread handle"
    )]
    {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
        };
        // SAFETY: the pseudo handle names the calling thread and needs no closing.
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
    }
}
