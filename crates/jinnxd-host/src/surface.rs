#[cfg(target_os = "linux")]
#[expect(unsafe_code, reason = "Xlib is a C library")]
mod x11;

use ash::vk;
use jinnxd_vulkan::{Error, Instance, RenderDocCapture, Result, SurfaceRef};
use raw_window_handle::{HasWindowHandle, RawWindowHandle, WindowHandle};
use std::{ffi::CString, sync::Arc};

/// A Vulkan surface of an SDL window, with the instance created for it.
///
/// The surface is created on the window's event thread and may then move to
/// a render thread. Whoever owns the window keeps it open until this surface
/// and every swapchain borrowed from it are dropped.
pub struct WindowSurface {
    instance: Arc<Instance>,
    api: ash::khr::surface::Instance,
    handle: vk::SurfaceKHR,
    /// The window's native handle, which RenderDoc takes as a capture key.
    native: NativeWindow,
    /// The surface's own connection, closed after the surface is destroyed.
    _connection: Option<OwnConnection>,
}
impl WindowSurface {
    /// Creates an instance with the extensions SDL's video driver needs and
    /// a surface for `window`; call it on the window's event thread.
    pub fn new(window: &sdl3::video::Window, validation: bool) -> Result<Self> {
        let message = |error: &dyn std::fmt::Display| Error::Message(error.to_string());
        let names = window
            .vulkan_instance_extensions()
            .map_err(|error| message(&error))?
            .into_iter()
            .map(CString::new)
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|error| message(&error))?;
        let names: Vec<_> = names.iter().map(CString::as_c_str).collect();
        let native = NativeWindow(
            window
                .window_handle()
                .map_err(|error| message(&error))?
                .as_raw(),
        );
        let instance = Instance::new(&names, validation)?;
        let api = ash::khr::surface::Instance::new(instance.entry(), instance.raw());
        let (connection, handle) = match surface_on_own_connection(&instance, window) {
            Some((connection, handle)) => (Some(connection), handle),
            None => {
                // SAFETY: the instance was created with SDL's surface extensions
                // and outlives the surface, which this wrapper destroys first.
                let handle = unsafe { window.vulkan_create_surface(instance.raw().handle()) }
                    .map_err(|error| message(&error))?;
                (None, handle)
            }
        };
        Ok(Self {
            instance,
            api,
            handle,
            native,
            _connection: connection,
        })
    }
    pub fn borrow(&self) -> SurfaceRef<'_> {
        unsafe { SurfaceRef::new(&self.instance, self.handle) }
    }
    pub fn instance(&self) -> &Arc<Instance> {
        &self.instance
    }
    pub fn renderdoc(&self) -> Result<RenderDocCapture<'_>> {
        // SAFETY: the window outlives this surface (see the type's contract),
        // and the capture borrows the surface.
        let window = unsafe { WindowHandle::borrow_raw(self.native.0) };
        RenderDocCapture::connect(self.instance.clone(), window)
    }
}
impl Drop for WindowSurface {
    fn drop(&mut self) {
        unsafe {
            self.api.destroy_surface(self.handle, None);
        }
    }
}

/// A display server connection that serves one surface; only X11 has one.
#[cfg(target_os = "linux")]
type OwnConnection = x11::Connection;
#[cfg(not(target_os = "linux"))]
type OwnConnection = std::convert::Infallible;

/// A surface of `window` over a connection of its own. None where the window's
/// own connection serves the surface.
#[cfg(target_os = "linux")]
fn surface_on_own_connection(
    instance: &Instance,
    window: &sdl3::video::Window,
) -> Option<(OwnConnection, vk::SurfaceKHR)> {
    x11::Connection::surface(instance, window)
}
#[cfg(not(target_os = "linux"))]
fn surface_on_own_connection(
    _: &Instance,
    _: &sdl3::video::Window,
) -> Option<(OwnConnection, vk::SurfaceKHR)> {
    None
}

/// A window's native handle, kept only as RenderDoc's capture key.
struct NativeWindow(RawWindowHandle);
// SAFETY: the handle is an opaque identifier that is never dereferenced on
// the render thread; RenderDoc compares it with the window it hooks.
unsafe impl Send for NativeWindow {}
