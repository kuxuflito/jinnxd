//! An X11 connection for one Vulkan surface.
//!
//! The driver presents over the connection its surface was created with, and
//! each reply it reads there also wakes whoever waits on that connection. On
//! SDL's own, that is the event thread, more than twenty times a frame under
//! gamescope.
use ash::vk;
use jinnxd_vulkan::Instance;
use raw_window_handle::{HasDisplayHandle, HasWindowHandle, RawDisplayHandle, RawWindowHandle};
use std::{
    ffi::{c_char, c_int, c_void},
    ptr::NonNull,
};

type DisplayString = unsafe extern "C" fn(*mut c_void) -> *mut c_char;
type OpenDisplay = unsafe extern "C" fn(*const c_char) -> *mut c_void;
type CloseDisplay = unsafe extern "C" fn(*mut c_void) -> c_int;

/// The connection of one surface, closed on drop. Whoever holds it destroys
/// the surface first.
pub(super) struct Connection {
    display: NonNull<c_void>,
    close: CloseDisplay,
    /// Keeps `close` loaded.
    _xlib: libloading::Library,
}
// SAFETY: nothing but the driver and the drop uses the display. SDL called
// `XInitThreads` when it loaded Xlib, before this display opened, so Xlib locks
// the display for calls from any thread.
unsafe impl Send for Connection {}

impl Connection {
    /// Opens another connection to the X server that shows `window` and
    /// creates a surface over it. None when the window is not an X11 window
    /// or a step fails; the window's own connection then serves the surface.
    pub(super) fn surface(
        instance: &Instance,
        window: &sdl3::video::Window,
    ) -> Option<(Self, vk::SurfaceKHR)> {
        let RawDisplayHandle::Xlib(shown_on) = window.display_handle().ok()?.as_raw() else {
            return None;
        };
        let RawWindowHandle::Xlib(shown) = window.window_handle().ok()?.as_raw() else {
            return None;
        };
        // SAFETY: SDL already runs on this library, and the signatures are
        // those of Xlib.h. The window's display stays open during this call.
        let connection = unsafe {
            let xlib = libloading::Library::new("libX11.so.6").ok()?;
            let name = *xlib.get::<DisplayString>(b"XDisplayString\0").ok()?;
            let open = *xlib.get::<OpenDisplay>(b"XOpenDisplay\0").ok()?;
            let close = *xlib.get::<CloseDisplay>(b"XCloseDisplay\0").ok()?;
            Self {
                display: NonNull::new(open(name(shown_on.display?.as_ptr())))?,
                close,
                _xlib: xlib,
            }
        };
        let api = ash::khr::xlib_surface::Instance::new(instance.entry(), instance.raw());
        let info = vk::XlibSurfaceCreateInfoKHR::default()
            .dpy(connection.display.as_ptr().cast())
            .window(shown.window);
        // SAFETY: SDL names VK_KHR_xlib_surface for the instance wherever the
        // loader has it, and otherwise the function is missing, which
        // `has_xlib_surface` tells. The connection outlives the surface.
        let surface = has_xlib_surface(instance)
            .then(|| unsafe { api.create_xlib_surface(&info, None) }.ok())??;
        Some((connection, surface))
    }
}
impl Drop for Connection {
    fn drop(&mut self) {
        // SAFETY: `surface` opened the display, and only this closes it.
        unsafe { (self.close)(self.display.as_ptr()) };
    }
}

/// Whether the instance was created with `VK_KHR_xlib_surface`.
fn has_xlib_surface(instance: &Instance) -> bool {
    // SAFETY: the name is null-terminated and the instance is live.
    unsafe {
        instance
            .entry()
            .get_instance_proc_addr(instance.raw().handle(), c"vkCreateXlibSurfaceKHR".as_ptr())
    }
    .is_some()
}
