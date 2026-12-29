//! Runtime binding to the bundled or system libdav1d (API 6 and 7, dav1d
//! 1.x) and one AV1 decoder per stream.
//!
//! AV1 is decoded here rather than through FFmpeg's libdav1d wrapper so a
//! picture held back by frame threading can be taken without new input:
//! libdav1d returns the oldest frame in flight when `dav1d_get_picture` is
//! called again with no data sent in between, and keeps its reference
//! frames. FFmpeg never asks again before the end of the stream.
//!
//! Only public dav1d functions are called. Structure fields are read and
//! written only at the leading offsets that API 6 and 7 share; dav1d writes
//! whole structures into buffers larger than either version's.

use crate::error::{CodecError, decoder_error};
use crate::library::{NEGATIVE_EAGAIN, bundled_directories, library_name};
use crate::surface::{FrameLayout, Surface};
use crate::whole_frame::{Received, Sent};
use libloading::Library;
use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// libdav1d sonames this binding knows, newest first; each is an API major.
const SONAMES: [u32; 2] = [7, 6];

/// The libdav1d file names to look for: one per API major, except on
/// Windows, where dav1d names its DLL without one.
fn library_names() -> Vec<String> {
    if cfg!(windows) {
        vec!["dav1d.dll".to_owned()]
    } else {
        SONAMES
            .iter()
            .map(|&soname| library_name("dav1d", soname))
            .collect()
    }
}

/// `INT64_MIN`: no timestamp.
const NO_TIMESTAMP: i64 = i64::MIN;

/// `DAV1D_PIXEL_LAYOUT_I400`: no chroma planes.
const LAYOUT_MONOCHROME: c_int = 0;

/// The leading `Dav1dSettings` fields, padded past the size of every
/// supported version's structure.
#[repr(C)]
struct Settings {
    n_threads: c_int,
    max_frame_delay: c_int,
    apply_grain: c_int,
    operating_point: c_int,
    all_layers: c_int,
    frame_size_limit: c_uint,
    allocator: [*mut c_void; 3],
    logger_cookie: *mut c_void,
    logger_callback: *mut c_void,
    rest: [u64; 32],
}

/// `Dav1dDataProps`.
#[repr(C)]
#[derive(Clone, Copy)]
struct DataProps {
    timestamp: i64,
    duration: i64,
    offset: i64,
    size: usize,
    user_data: [*mut c_void; 2],
}

/// `Dav1dData`.
#[repr(C)]
struct Data {
    data: *const u8,
    size: usize,
    reference: *mut c_void,
    props: DataProps,
}

/// The leading `Dav1dPicture` fields, padded past the size of every
/// supported version's structure.
#[repr(C)]
pub(crate) struct Picture {
    sequence_header: *mut c_void,
    frame_header: *mut c_void,
    planes: [*mut u8; 3],
    strides: [isize; 2],
    width: c_int,
    height: c_int,
    layout: c_int,
    bits_per_component: c_int,
    props: DataProps,
    rest: [usize; 32],
}

impl Picture {
    /// An empty picture, as `dav1d_get_picture` requires its output.
    pub(crate) fn empty() -> Self {
        // SAFETY: every field is a pointer or integer; all zeroes is the empty
        // picture libdav1d expects and `dav1d_picture_unref` leaves.
        unsafe { std::mem::zeroed() }
    }

    /// Releases the picture's buffers, leaving it empty.
    pub(crate) fn release(&mut self) {
        if self.planes[0].is_null() {
            return;
        }
        if let Some(Ok(api)) = API.get() {
            // SAFETY: a non-empty picture was filled by this binding's
            // `dav1d_get_picture`, so the library is loaded.
            unsafe { (api.picture_unref)(self) };
        }
    }

    /// The surface layout of an 8-bit planar picture.
    fn layout(&self) -> Result<FrameLayout, CodecError> {
        if self.bits_per_component != 8 || self.layout == LAYOUT_MONOCHROME {
            return Err(CodecError::UnsupportedAv1Format {
                layout: self.layout,
                bits_per_component: self.bits_per_component,
            });
        }
        // An AV1 row is at most 65536 pixels, so 8-bit strides fit in i32.
        Ok(FrameLayout {
            width: self.width,
            height: self.height,
            stride: self.strides[0] as i32,
            uv_stride: self.strides[1] as i32,
            planes: self.planes,
            interlaced: false,
        })
    }
}

// SAFETY: the picture's buffers are reference counted by libdav1d, which
// releases them from any thread.
unsafe impl Send for Picture {}

impl Drop for Picture {
    fn drop(&mut self) {
        self.release();
    }
}

struct Api {
    /// `dav1d_version()`, such as `1.5.4`.
    version: String,
    /// Where the library was loaded from.
    path: PathBuf,
    default_settings: unsafe extern "C" fn(*mut Settings),
    open: unsafe extern "C" fn(*mut *mut c_void, *const Settings) -> c_int,
    close: unsafe extern "C" fn(*mut *mut c_void),
    flush: unsafe extern "C" fn(*mut c_void),
    send_data: unsafe extern "C" fn(*mut c_void, *mut Data) -> c_int,
    get_picture: unsafe extern "C" fn(*mut c_void, *mut Picture) -> c_int,
    picture_unref: unsafe extern "C" fn(*mut Picture),
    data_create: unsafe extern "C" fn(*mut Data, usize) -> *mut u8,
    data_unref: unsafe extern "C" fn(*mut Data),
    _library: Library,
}

// SAFETY: the function pointers are thread-safe libdav1d entry points into
// the library `Api` owns.
unsafe impl Send for Api {}
// SAFETY: as for `Send`; `Api` has no interior mutability.
unsafe impl Sync for Api {}

static API: OnceLock<Result<Api, CodecError>> = OnceLock::new();

/// The process-wide binding, loaded on first use. A failure is kept.
fn api() -> Result<&'static Api, CodecError> {
    API.get_or_init(Api::load).as_ref().map_err(Clone::clone)
}

/// The libdav1d in use, loading it if needed: its version, such as `1.5.4`,
/// and the path it was loaded from, a bare file name when the platform's
/// search path found it.
///
/// # Errors
/// No supported libdav1d is loadable.
pub fn dav1d_library() -> Result<(&'static str, &'static Path), CodecError> {
    api().map(|api| (api.version.as_str(), api.path.as_path()))
}

impl Api {
    /// Loads the first library that binds: the bundled ones, then the
    /// platform's search path.
    fn load() -> Result<Self, CodecError> {
        let names = library_names();
        let bundled = bundled_directories()
            .into_iter()
            .flat_map(|directory| names.iter().map(move |name| directory.join(name)))
            .filter(|path| path.is_file());
        let mut tried = Vec::new();
        for path in bundled.chain(names.iter().map(PathBuf::from)) {
            // SAFETY: loading libdav1d runs only its library initializers.
            let error = match unsafe { Library::new(&path) } {
                Ok(library) => match Self::bind(library, &path) {
                    Ok(api) => return Ok(api),
                    Err(error) => error,
                },
                Err(error) => error.to_string(),
            };
            tried.push(format!("{} ({error})", path.display()));
        }
        Err(CodecError::Dav1dUnavailable(tried.join("; ")))
    }

    fn bind(library: Library, path: &Path) -> Result<Self, String> {
        /// # Safety
        /// `T` is the C signature of the symbol `name`.
        unsafe fn symbol<T: Copy>(library: &Library, name: &str) -> Result<T, String> {
            // SAFETY: the caller guarantees that `T` is the symbol's type.
            unsafe { library.get::<T>(name.as_bytes()) }
                .map(|symbol| *symbol)
                .map_err(|error| format!("{name}: {error}"))
        }
        // SAFETY: each symbol is declared with its libdav1d C signature, and
        // `dav1d_version` returns a static NUL-terminated string.
        unsafe {
            let version: unsafe extern "C" fn() -> *const c_char =
                symbol(&library, "dav1d_version")?;
            let version = CStr::from_ptr(version()).to_string_lossy().into_owned();
            if !version.starts_with("1.") {
                return Err(format!("unsupported dav1d {version}"));
            }
            Ok(Self {
                version,
                path: path.to_path_buf(),
                default_settings: symbol(&library, "dav1d_default_settings")?,
                open: symbol(&library, "dav1d_open")?,
                close: symbol(&library, "dav1d_close")?,
                flush: symbol(&library, "dav1d_flush")?,
                send_data: symbol(&library, "dav1d_send_data")?,
                get_picture: symbol(&library, "dav1d_get_picture")?,
                picture_unref: symbol(&library, "dav1d_picture_unref")?,
                data_create: symbol(&library, "dav1d_data_create")?,
                data_unref: symbol(&library, "dav1d_data_unref")?,
                _library: library,
            })
        }
    }
}

/// How a picture is asked for.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Wait {
    /// Only a picture ready after the last frame sent.
    Ready,
    /// The oldest frame in flight, waiting for it to finish.
    Held,
}

/// An open libdav1d decoder.
pub(crate) struct Decoder {
    api: &'static Api,
    context: *mut c_void,
    /// Set by [`Self::end_stream`] until the last picture is taken.
    ending: bool,
    /// Whether data was sent since the last `dav1d_get_picture`: without
    /// it, `dav1d_get_picture` waits for the oldest frame in flight.
    sent: bool,
}

// SAFETY: a libdav1d context may be used from any one thread at a time;
// `Decoder` owns it and `&mut self` serializes its use.
unsafe impl Send for Decoder {}

impl Decoder {
    /// Opens a decoder with `threads` threads over up to `frames` frames in
    /// flight, reporting one picture per temporal unit, the highest spatial
    /// layer, as FFmpeg's wrapper reports, and logging nothing.
    ///
    /// # Errors
    /// libdav1d is not loadable, or `dav1d_open` fails.
    pub(crate) fn open(threads: u32, frames: u32) -> Result<Self, CodecError> {
        let api = api()?;
        // SAFETY: `Settings` is all integers and pointers, so zeroes are a
        // valid value; `dav1d_default_settings` fills a version's structure,
        // which is smaller than `Settings`, and `dav1d_open` reads it.
        unsafe {
            let mut settings: Settings = std::mem::zeroed();
            (api.default_settings)(&mut settings);
            settings.n_threads = threads as c_int;
            settings.max_frame_delay = frames as c_int;
            settings.all_layers = 0;
            settings.logger_callback = std::ptr::null_mut();
            let mut context = std::ptr::null_mut();
            let result = (api.open)(&mut context, &settings);
            if result < 0 {
                return Err(CodecError::OpenFailed(result));
            }
            Ok(Self {
                api,
                context,
                ending: false,
                sent: false,
            })
        }
    }

    /// Sends one temporal unit; its picture carries `timestamp`. A unit
    /// libdav1d cannot decode is dropped and shows no picture.
    ///
    /// # Errors
    /// libdav1d is out of memory.
    pub(crate) fn send(&mut self, frame: &[u8], timestamp: i64) -> Result<Sent, CodecError> {
        if frame.is_empty() {
            return Ok(Sent::Accepted);
        }
        let api = self.api;
        // SAFETY: `data` is filled by `dav1d_data_create` with a buffer of
        // `frame.len()` bytes before the copy; on success the context takes
        // the reference, otherwise it is released here.
        unsafe {
            let mut data: Data = std::mem::zeroed();
            // A copy rather than `dav1d_data_wrap` of the session's buffer:
            // libdav1d would release that buffer later from its own threads,
            // which would then take the session's lock, to save a memcpy of
            // a few microseconds.
            let buffer = (api.data_create)(&mut data, frame.len());
            if buffer.is_null() {
                return Err(CodecError::OutOfMemory);
            }
            std::ptr::copy_nonoverlapping(frame.as_ptr(), buffer, frame.len());
            data.props.timestamp = timestamp;
            let result = (api.send_data)(self.context, &mut data);
            self.sent = true;
            if result != 0 {
                (api.data_unref)(&mut data);
            }
            Ok(match result {
                NEGATIVE_EAGAIN => Sent::Full,
                result => {
                    decoder_error("libdav1d", result)?;
                    Sent::Accepted
                }
            })
        }
    }

    /// Ends the stream: the pictures held back follow, then
    /// [`Received::Ended`]. The reference frames are kept.
    pub(crate) fn end_stream(&mut self) {
        self.ending = true;
    }

    /// Takes the picture ready after the last frame sent, or while the
    /// stream ends, the next held picture.
    pub(crate) fn receive(&mut self, output: &mut Surface) -> Result<Received, CodecError> {
        if self.ending {
            return match self.picture(output, Wait::Held)? {
                Received::NeedsInput => {
                    self.ending = false;
                    Ok(Received::Ended)
                }
                other => Ok(other),
            };
        }
        self.picture(output, Wait::Ready)
    }

    /// Waits for the oldest frame in flight and takes its picture;
    /// [`Received::NeedsInput`] when no frame is held.
    pub(crate) fn receive_held(&mut self, output: &mut Surface) -> Result<Received, CodecError> {
        self.picture(output, Wait::Held)
    }

    /// Forgets the stream and the frames in flight.
    pub(crate) fn reset(&mut self) {
        self.ending = false;
        self.sent = false;
        // SAFETY: the context is owned by `self`.
        unsafe { (self.api.flush)(self.context) };
    }

    fn picture(&mut self, output: &mut Surface, wait: Wait) -> Result<Received, CodecError> {
        let sent = std::mem::take(&mut self.sent);
        if wait == Wait::Ready && !sent {
            // Nothing was sent, as for an empty frame: no picture is ready,
            // and asking would wait for one held back.
            return Ok(Received::NeedsInput);
        }
        let picture = output.dav1d_picture();
        // SAFETY: the context is owned by `self` and `picture` is empty. A
        // second call with no data sent since the first returns the oldest
        // frame in flight.
        let mut result = unsafe { (self.api.get_picture)(self.context, picture) };
        if result == NEGATIVE_EAGAIN && wait == Wait::Held {
            // SAFETY: as above.
            result = unsafe { (self.api.get_picture)(self.context, picture) };
        }
        match result {
            0 => {}
            NEGATIVE_EAGAIN => return Ok(Received::NeedsInput),
            result => {
                decoder_error("libdav1d", result)?;
                return Ok(Received::Discarded);
            }
        }
        let layout = picture.layout();
        let timestamp = picture.props.timestamp;
        match layout {
            Ok(layout) => output.set_layout(layout),
            Err(error) => {
                picture.release();
                return Err(error);
            }
        }
        Ok(Received::Picture(
            (timestamp != NO_TIMESTAMP).then_some(timestamp),
        ))
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        // SAFETY: the context was opened by `open` and is closed once.
        unsafe { (self.api.close)(&mut self.context) };
    }
}
