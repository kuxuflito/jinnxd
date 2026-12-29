//! The platform conventions of the native decoder libraries: their file
//! names, where packages keep them, and the error codes they return.

use std::ffi::c_int;
use std::path::PathBuf;

/// `-EAGAIN`, as FFmpeg's `AVERROR` and libdav1d's `DAV1D_ERR` report a
/// decoder with no picture ready or no room for input. `EAGAIN` is 11 on
/// Linux and in the Microsoft C runtime.
pub(crate) const NEGATIVE_EAGAIN: c_int = -11;

/// `-ENOMEM`, as the libraries report running out of memory; `ENOMEM` is
/// 12 on both platforms.
pub(crate) const NEGATIVE_ENOMEM: c_int = -12;

/// The file name of a shared library's API major on this platform, as the
/// platform's library search path finds it.
pub(crate) fn library_name(name: &str, major: u32) -> String {
    if cfg!(windows) {
        format!("{name}-{major}.dll")
    } else {
        format!("lib{name}.so.{major}")
    }
}

/// The directories a package keeps its decoder libraries in: the
/// executable's own and, on Linux, the AppImage's `usr/lib` beside its
/// `usr/bin`. Libraries found here are tried before the platform's search
/// path, so a newer system library does not override the one shipped with
/// the application.
pub(crate) fn bundled_directories() -> Vec<PathBuf> {
    let Ok(executable) = std::env::current_exe() else {
        return Vec::new();
    };
    let Some(directory) = executable.parent() else {
        return Vec::new();
    };
    let mut directories = vec![directory.to_path_buf()];
    if cfg!(target_os = "linux") {
        directories.push(directory.join("../lib"));
    }
    directories
}
