//! RenderDoc capture operations, attached to a live native window.
use crate::{Error, Instance, Result};
use libloading::Library;
use raw_window_handle::{RawWindowHandle, WindowHandle};
use renderdoc_sys as sys;
use std::{ffi::CString, os::raw::c_void, ptr, sync::Arc};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RenderDocStatus {
    pub api_version: Option<[u32; 3]>,
    pub capturing: bool,
}

/// The API library, Vulkan instance and borrowed native window outlive capture cleanup.
/// Detection only opens an already loaded library; launching under RenderDoc is optional.
pub struct RenderDocCapture<'a> {
    session: CaptureSession,
    _library: Option<Library>,
    _instance: Arc<Instance>,
    _window: WindowHandle<'a>,
}
impl<'a> RenderDocCapture<'a> {
    pub fn connect(instance: Arc<Instance>, window: WindowHandle<'a>) -> Result<Self> {
        let native = match window.as_raw() {
            RawWindowHandle::Win32(h) => h.hwnd.get() as *mut c_void,
            RawWindowHandle::Xlib(h) => usize::try_from(h.window)
                .map_err(|_| Error::Unsupported("RenderDoc native window handle"))?
                as *mut c_void,
            RawWindowHandle::Xcb(h) => h.window.get() as usize as *mut c_void,
            RawWindowHandle::Wayland(h) => h.surface.as_ptr(),
            _ => return Err(Error::Unsupported("RenderDoc native window handle")),
        };
        let library = loaded_library();
        let api = library.as_ref().map(CaptureApi::connect).transpose()?;
        Ok(Self {
            session: CaptureSession {
                api,
                native,
                owned: false,
            },
            _library: library,
            _instance: instance,
            _window: window,
        })
    }
    pub fn status(&self) -> RenderDocStatus {
        self.session.status()
    }
    /// Returns false when the tool is absent, another capture is active, or start fails.
    pub fn start(&mut self, title: &str) -> Result<bool> {
        self.session.start(title)
    }
    /// Only ends a capture started by this controller.
    pub fn end(&mut self) -> bool {
        self.session.finish(false)
    }
    /// Only discards a capture started by this controller. Drop also discards it.
    pub fn discard(&mut self) -> bool {
        self.session.finish(true)
    }
}

fn loaded_library() -> Option<Library> {
    #[cfg(windows)]
    {
        // GetModuleHandleEx retains a reference without loading or injecting the DLL.
        libloading::os::windows::Library::open_already_loaded("renderdoc.dll")
            .ok()
            .map(Into::into)
    }
    #[cfg(target_os = "linux")]
    {
        let names = ["librenderdoc.so", "librenderdoc.so.1"];
        names.into_iter().find_map(|name| unsafe {
            // NOLOAD prevents a PATH library from becoming an unsolicited injected tool.
            libloading::os::unix::Library::open(
                Some(name),
                libloading::os::unix::RTLD_LAZY | libc::RTLD_NOLOAD,
            )
            .ok()
            .map(Into::into)
        })
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        None
    }
}

struct CaptureApi {
    version: [u32; 3],
    start: unsafe extern "C" fn(*mut c_void, *mut c_void),
    capturing: unsafe extern "C" fn() -> u32,
    end: unsafe extern "C" fn(*mut c_void, *mut c_void) -> u32,
    discard: sys::pRENDERDOC_DiscardFrameCapture,
    title: sys::pRENDERDOC_SetCaptureTitle,
}
impl CaptureApi {
    fn connect(library: &Library) -> Result<Self> {
        let invalid = || Error::Message("loaded RenderDoc has an invalid capture API".into());
        unsafe {
            let get_api = library
                .get::<unsafe extern "C" fn(sys::RENDERDOC_Version, *mut *mut c_void) -> i32>(
                    b"RENDERDOC_GetAPI\0",
                )
                .map_err(|_| invalid())?;
            let mut raw = ptr::null_mut();
            if get_api(sys::eRENDERDOC_API_Version_1_0_0, &mut raw) == 0 || raw.is_null() {
                return Err(invalid());
            }
            let raw = raw.cast::<sys::RENDERDOC_API_1_6_0>();
            // API tables are append-only. Read prefix fields individually, never form a
            // reference to the full 1.6 table supplied by an older tool.
            let get_version = ptr::addr_of!((*raw).GetAPIVersion)
                .read()
                .ok_or_else(invalid)?;
            let mut parts = [0i32; 3];
            get_version(&mut parts[0], &mut parts[1], &mut parts[2]);
            let version = parts.map(|n| u32::try_from(n).unwrap_or(0));
            if version < [1, 0, 0] {
                return Err(invalid());
            }
            Ok(Self {
                version,
                start: ptr::addr_of!((*raw).StartFrameCapture)
                    .read()
                    .ok_or_else(invalid)?,
                capturing: ptr::addr_of!((*raw).IsFrameCapturing)
                    .read()
                    .ok_or_else(invalid)?,
                end: ptr::addr_of!((*raw).EndFrameCapture)
                    .read()
                    .ok_or_else(invalid)?,
                // Read discard and title entries only at API versions 1.4 and 1.6, respectively.
                discard: if version >= [1, 4, 0] {
                    ptr::addr_of!((*raw).DiscardFrameCapture).read()
                } else {
                    None
                },
                title: if version >= [1, 6, 0] {
                    ptr::addr_of!((*raw).SetCaptureTitle).read()
                } else {
                    None
                },
            })
        }
    }
    fn capturing(&self) -> bool {
        unsafe { (self.capturing)() != 0 }
    }
}
struct CaptureSession {
    api: Option<CaptureApi>,
    native: *mut c_void,
    owned: bool,
}
impl CaptureSession {
    fn status(&self) -> RenderDocStatus {
        RenderDocStatus {
            api_version: self.api.as_ref().map(|a| a.version),
            capturing: self.api.as_ref().is_some_and(CaptureApi::capturing),
        }
    }
    fn start(&mut self, title: &str) -> Result<bool> {
        let Some(api) = &self.api else {
            return Ok(false);
        };
        if api.capturing() {
            return Ok(false);
        }
        let set_title = api.title.ok_or(Error::Unsupported(
            "RenderDoc capture titles require API 1.6",
        ))?;
        if api.discard.is_none() {
            return Err(Error::Unsupported(
                "RenderDoc capture cleanup requires API 1.4",
            ));
        }
        let title = CString::new(title)
            .map_err(|_| Error::Message("RenderDoc capture title contains a NUL byte".into()))?;
        unsafe {
            // Pass the native window handle with a null device.
            (api.start)(ptr::null_mut(), self.native);
        }
        self.owned = api.capturing();
        if self.owned {
            unsafe { set_title(title.as_ptr()) };
        }
        Ok(self.owned)
    }
    fn finish(&mut self, discard: bool) -> bool {
        let Some(api) = &self.api else { return false };
        if !self.owned {
            return false;
        }
        if !api.capturing() {
            self.owned = false;
            return false;
        }
        let finish = if discard { api.discard } else { Some(api.end) };
        let success = finish.is_some_and(|f| unsafe { f(ptr::null_mut(), self.native) != 0 });
        if success || !api.capturing() {
            self.owned = false;
        }
        success
    }
}
impl Drop for CaptureSession {
    fn drop(&mut self) {
        let _ = self.finish(true);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{cell::RefCell, ffi::CStr};
    #[derive(Default)]
    struct Calls {
        events: Vec<&'static str>,
        title: String,
        selectors: Vec<(usize, usize)>,
        capturing: bool,
        reject_end: bool,
    }
    thread_local! { static CALLS: RefCell<Calls> = RefCell::new(Calls::default()); }
    unsafe extern "C" fn start(device: *mut c_void, window: *mut c_void) {
        CALLS.with_borrow_mut(|c| {
            c.events.push("start");
            c.selectors.push((device as usize, window as usize));
            c.capturing = true;
        });
    }
    unsafe extern "C" fn capturing() -> u32 {
        CALLS.with_borrow(|c| if c.capturing { 7 } else { 0 })
    }
    unsafe extern "C" fn end(device: *mut c_void, window: *mut c_void) -> u32 {
        CALLS.with_borrow_mut(|c| {
            c.events.push("end");
            c.selectors.push((device as usize, window as usize));
            if c.reject_end {
                0
            } else {
                c.capturing = false;
                7
            }
        })
    }
    unsafe extern "C" fn discard(device: *mut c_void, window: *mut c_void) -> u32 {
        CALLS.with_borrow_mut(|c| {
            c.events.push("discard");
            c.selectors.push((device as usize, window as usize));
            c.capturing = false;
        });
        7
    }
    unsafe extern "C" fn title(text: *const std::os::raw::c_char) {
        let text = unsafe { CStr::from_ptr(text) }
            .to_string_lossy()
            .into_owned();
        CALLS.with_borrow_mut(|c| {
            c.events.push("title");
            c.title = text;
        });
    }
    fn session() -> CaptureSession {
        CALLS.with_borrow_mut(|c| *c = Calls::default());
        CaptureSession {
            api: Some(CaptureApi {
                version: [1, 6, 0],
                start,
                capturing,
                end,
                discard: Some(discard),
                title: Some(title),
            }),
            native: 42usize as *mut c_void,
            owned: false,
        }
    }
    #[test]
    fn renderdoc_request_preserves_title_and_window_and_ends_once() {
        let mut s = session();
        assert_eq!(
            s.status(),
            RenderDocStatus {
                api_version: Some([1, 6, 0]),
                capturing: false
            }
        );
        assert!(s.start("jinnxd — frame 1").unwrap());
        assert!(s.status().capturing);
        assert!(!s.start("duplicate").unwrap());
        assert!(s.finish(false));
        assert!(!s.finish(false));
        drop(s);
        CALLS.with_borrow(|c| {
            assert_eq!(c.events, ["start", "title", "end"]);
            assert_eq!(c.title, "jinnxd — frame 1");
            assert_eq!(c.selectors, [(0, 42), (0, 42)]);
        });
    }
    #[test]
    fn renderdoc_failure_cleanup_discards_only_the_owned_capture() {
        {
            let mut s = session();
            assert!(s.start("interrupted").unwrap());
            CALLS.with_borrow_mut(|c| c.reject_end = true);
            assert!(!s.finish(false));
        }
        CALLS.with_borrow(|c| {
            assert_eq!(c.events, ["start", "title", "end", "discard"]);
            assert_eq!(c.selectors, [(0, 42), (0, 42), (0, 42)]);
            assert!(!c.capturing);
        });
        {
            let mut s = session();
            CALLS.with_borrow_mut(|c| c.capturing = true);
            assert!(!s.start("external capture").unwrap());
            assert!(!s.finish(true));
        }
        CALLS.with_borrow(|c| {
            assert!(c.events.is_empty());
            assert!(c.capturing);
        });
    }
    #[test]
    fn absent_or_invalid_renderdoc_capture_stays_idle() {
        let mut s = session();
        assert!(s.start("bad\0title").is_err());
        s.api.as_mut().unwrap().version = [1, 0, 0];
        s.api.as_mut().unwrap().title = None;
        s.api.as_mut().unwrap().discard = None;
        assert!(s.start("requires 1.6").is_err());
        assert!(!s.status().capturing);
        CALLS.with_borrow(|c| assert!(c.events.is_empty()));
        s.api = None;
        assert_eq!(
            s.status(),
            RenderDocStatus {
                api_version: None,
                capturing: false
            }
        );
        assert!(!s.start("absent").unwrap());
        assert!(!s.finish(false));
    }
}
