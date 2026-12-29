//! FFmpeg's log output, redirected to the `log` facade under the `FFmpeg`
//! target when the libraries first load.

use crate::ffmpeg::{Api, LogCallback, loaded_api};
use std::ffi::{CStr, c_char, c_int, c_void};

// FFmpeg's `AV_LOG_*` levels.
const PANIC: c_int = 0;
const FATAL: c_int = 8;
const ERROR: c_int = 16;
const WARNING: c_int = 24;
const INFO: c_int = 32;
const VERBOSE: c_int = 40;
const DEBUG: c_int = 48;
const TRACE: c_int = 56;
const MAX_OFFSET: c_int = 64;

/// Bytes of one formatted log line, terminator included; FFmpeg cuts longer
/// lines.
const LINE_SIZE: usize = 1024;

/// Lets FFmpeg report every level and routes its messages to [`callback`].
pub(crate) fn install(api: &Api) {
    // SAFETY: plain FFmpeg configuration calls; `callback` has `av_log`'s
    // callback signature.
    unsafe {
        (api.log_set_level)(MAX_OFFSET);
        (api.log_set_callback)(Some(callback as LogCallback));
    }
}

/// FFmpeg's log callback, called on any thread FFmpeg logs on. `args`
/// is the `va_list`, passed as a pointer on x86-64 System V and Windows.
unsafe extern "C" fn callback(
    object: *mut c_void,
    level: c_int,
    format: *const c_char,
    args: *mut c_void,
) {
    let Some(api) = loaded_api() else { return };
    // SAFETY: plain FFmpeg query.
    if level > unsafe { (api.log_get_level)() } {
        return;
    }
    let Some(log_level) = log_level(level) else {
        return;
    };
    let mut buffer = [0 as c_char; LINE_SIZE];
    let mut print_prefix: c_int = 1;
    // SAFETY: `object`, `format` and `args` are FFmpeg's own arguments to this
    // callback; FFmpeg writes at most `LINE_SIZE` bytes into `buffer` and
    // terminates them.
    let line = unsafe {
        (api.log_format_line)(
            object,
            level,
            format,
            args,
            buffer.as_mut_ptr(),
            LINE_SIZE as c_int,
            &mut print_prefix,
        );
        CStr::from_ptr(buffer.as_ptr())
    };
    log::log!(target: "FFmpeg", log_level, "Log: {}", line.to_string_lossy().trim());
}

/// The `log` level of an FFmpeg level; levels between the named ones are not
/// printed.
fn log_level(level: c_int) -> Option<log::Level> {
    match level {
        PANIC | FATAL | ERROR => Some(log::Level::Error),
        WARNING => Some(log::Level::Warn),
        INFO => Some(log::Level::Info),
        VERBOSE | DEBUG => Some(log::Level::Debug),
        TRACE => Some(log::Level::Trace),
        _ => None,
    }
}
