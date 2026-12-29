//! Ending the process while threads it could not stop still run.

/// The exit status when a session thread left behind may still be running.
const THREADS_LEFT_RUNNING: i32 = 1;

/// Ends the process at once after a teardown left a session thread behind
/// that may still use the renderer, the driver or the guest's memory, which
/// the usual cleanup would free under it.
pub(crate) fn exit_with_threads_left_running() -> ! {
    log::error!(
        target: "Application",
        "Exiting at once: a session thread left behind may still be running"
    );
    exit_at_once(THREADS_LEFT_RUNNING)
}

/// Flushes the log and ends the process with `code` at once. No exit
/// handler, static destructor or library unload routine runs: threads that
/// are still running would use what those free, and the process would
/// abort or hang instead of ending with `code`.
pub(crate) fn exit_at_once(code: i32) -> ! {
    // The flush waits only for the log's writer threads, which take no lock
    // a session thread holds.
    log::logger().flush();
    end_process(code)
}

/// `_exit` ends the process without the C library's exit handlers and static
/// destructors, which `exit` runs.
#[cfg(unix)]
fn end_process(code: i32) -> ! {
    // SAFETY: `_exit` ends the process and returns to no Rust code.
    unsafe { libc::_exit(code) }
}

/// `TerminateProcess` ends the process without the detach routines of its
/// libraries. `ExitProcess`, which `std::process::exit` calls, first ends the
/// other threads wherever they are, then runs those routines, which can wait
/// forever for a lock such a thread held.
#[cfg(windows)]
fn end_process(code: i32) -> ! {
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
    // SAFETY: the pseudo-handle of the current process is always valid, and
    // terminating the calling process returns to no Rust code.
    unsafe { TerminateProcess(GetCurrentProcess(), code.cast_unsigned()) };
    // The call ends this thread with the process; should it fail, aborting
    // is the other way out without the cleanup.
    std::process::abort()
}
