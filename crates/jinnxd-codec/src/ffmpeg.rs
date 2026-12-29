//! Runtime binding to the system or bundled libavcodec/libavutil, and one
//! decoder context per stream.
//!
//! Only public FFmpeg functions are called. Structure fields are read only
//! from `AVFrame`, whose leading fields have kept their offsets since
//! FFmpeg 5, plus the interlacing marker, whose location is chosen by the
//! libavutil major version.

use crate::error::{CodecError, decoder_error};
use crate::library::{NEGATIVE_EAGAIN, bundled_directories, library_name};
use crate::log_redirect;
use crate::surface::{FrameLayout, Surface};
use crate::whole_frame::{Received, Sent};
use libloading::Library;
use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::path::PathBuf;
use std::sync::OnceLock;

/// libavcodec majors this binding knows, newest first (FFmpeg 9, 8, 7, 6, 5).
/// libavutil's major is always two lower.
const AVCODEC_MAJORS: [u32; 5] = [63, 62, 61, 60, 59];

/// FFmpeg's padding requirement after packet data (`AV_INPUT_BUFFER_PADDING_SIZE`).
const INPUT_PADDING: usize = 64;

/// `AVERROR_EOF`, `FFERRTAG('E', 'O', 'F', ' ')`: a drained decoder has no
/// more pictures.
const AVERROR_EOF: c_int = -0x2046_4f45;

/// `AV_NOPTS_VALUE`: no timestamp.
const NO_TIMESTAMP: i64 = i64::MIN;

/// `AV_OPT_SEARCH_CHILDREN`: also search the decoder's private options.
const OPT_SEARCH_CHILDREN: c_int = 1;

/// `FF_THREAD_SLICE`, the `thread_type` flag of slice threading.
const SLICE_THREADS: i64 = 2;

/// `AV_PKT_DATA_STRINGS_METADATA`: an empty dictionary carries no metadata.
const STRINGS_METADATA: c_int = 13;

/// FFmpeg's `av_log` callback type.
pub(crate) type LogCallback = unsafe extern "C" fn(*mut c_void, c_int, *const c_char, *mut c_void);

/// The leading `AVFrame` fields, at the same offsets in libavutil 57-61.
#[repr(C)]
struct FrameHead {
    data: [*mut u8; 8],
    linesize: [c_int; 8],
    extended_data: *mut *mut u8,
    width: c_int,
    height: c_int,
    nb_samples: c_int,
    format: c_int,
}

/// The leading `AVPacket` fields, at the same offsets in libavcodec 59-63.
#[repr(C)]
struct PacketHead {
    buf: *mut c_void,
    pts: i64,
}

/// Offset of `AVFrame.pts` in libavutil 57-61. `key_frame` precedes it
/// before 60 and its removal in 60 leaves `pts` 8-aligned at the same offset.
const FRAME_PTS_OFFSET: usize = 136;

/// 8-bit planar YUV formats whose three planes hold at least the rows the
/// NVDEC surface reads: YUV420P, YUV422P, YUV444P and their full-range forms.
const PLANAR_FORMATS: [c_int; 6] = [0, 4, 5, 12, 13, 14];

/// `av_log_format_line(ptr, level, fmt, vl, line, line_size, print_prefix)`.
pub(crate) type LogFormatLine = unsafe extern "C" fn(
    *mut c_void,
    c_int,
    *const c_char,
    *mut c_void,
    *mut c_char,
    c_int,
    *mut c_int,
);

pub(crate) struct Api {
    pub(crate) avcodec_major: u32,
    pub(crate) avutil_major: u32,
    frame_alloc: unsafe extern "C" fn() -> *mut c_void,
    frame_free: unsafe extern "C" fn(*mut *mut c_void),
    frame_unref: unsafe extern "C" fn(*mut c_void),
    mallocz: unsafe extern "C" fn(usize) -> *mut c_void,
    free: unsafe extern "C" fn(*mut c_void),
    opt_set_int: unsafe extern "C" fn(*mut c_void, *const c_char, i64, c_int) -> c_int,
    pub(crate) log_set_level: unsafe extern "C" fn(c_int),
    pub(crate) log_get_level: unsafe extern "C" fn() -> c_int,
    pub(crate) log_set_callback: unsafe extern "C" fn(Option<LogCallback>),
    pub(crate) log_format_line: LogFormatLine,
    find_decoder: unsafe extern "C" fn(c_int) -> *const c_void,
    find_decoder_by_name: unsafe extern "C" fn(*const c_char) -> *const c_void,
    get_name: unsafe extern "C" fn(c_int) -> *const c_char,
    alloc_context: unsafe extern "C" fn(*const c_void) -> *mut c_void,
    open: unsafe extern "C" fn(*mut c_void, *const c_void, *mut *mut c_void) -> c_int,
    free_context: unsafe extern "C" fn(*mut *mut c_void),
    packet_alloc: unsafe extern "C" fn() -> *mut c_void,
    packet_free: unsafe extern "C" fn(*mut *mut c_void),
    packet_from_data: unsafe extern "C" fn(*mut c_void, *mut u8, c_int) -> c_int,
    packet_unref: unsafe extern "C" fn(*mut c_void),
    packet_new_side_data: unsafe extern "C" fn(*mut c_void, c_int, usize) -> *mut u8,
    send_packet: unsafe extern "C" fn(*mut c_void, *const c_void) -> c_int,
    receive_frame: unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int,
    flush_buffers: unsafe extern "C" fn(*mut c_void),
    _avcodec: Library,
    _avutil: Library,
}

// SAFETY: the function pointers are thread-safe FFmpeg entry points, and the
// libraries they point into are owned by `Api` and stay loaded with it.
unsafe impl Send for Api {}
// SAFETY: as for `Send`; `Api` has no interior mutability.
unsafe impl Sync for Api {}

/// The `(libavcodec, libavutil)` names of a libavcodec major, found through
/// the platform's library search path.
fn candidate(avcodec_major: u32) -> (PathBuf, PathBuf) {
    (
        library_name("avcodec", avcodec_major).into(),
        library_name("avutil", avcodec_major - 2).into(),
    )
}

/// Complete bundled pairs precede every platform-search candidate.
fn default_candidates() -> Vec<(PathBuf, PathBuf)> {
    let mut candidates = Vec::new();
    for directory in bundled_directories() {
        for major in AVCODEC_MAJORS {
            let (codec, util) = candidate(major);
            let pair = (directory.join(codec), directory.join(util));
            if pair.0.is_file() && pair.1.is_file() {
                candidates.push(pair);
            }
        }
    }
    candidates.extend(AVCODEC_MAJORS.map(candidate));
    candidates
}

static API: OnceLock<Result<Api, CodecError>> = OnceLock::new();

/// The process-wide binding, loaded on first use with FFmpeg's log
/// redirected. A failure is kept: the libraries are not searched again.
pub(crate) fn api() -> Result<&'static Api, CodecError> {
    API.get_or_init(|| {
        let api = Api::load(&default_candidates())?;
        log_redirect::install(&api);
        Ok(api)
    })
    .as_ref()
    .map_err(Clone::clone)
}

/// The binding if it has loaded, without loading it.
pub(crate) fn loaded_api() -> Option<&'static Api> {
    API.get().and_then(|api| api.as_ref().ok())
}

/// The FFmpeg versions in use, loading the libraries if needed:
/// `(libavcodec major, libavutil major)`.
pub fn library_versions() -> Result<(u32, u32), CodecError> {
    api().map(|api| (api.avcodec_major, api.avutil_major))
}

/// # Safety
/// `T` is the C signature of the symbol `name`.
unsafe fn symbol<T: Copy>(library: &Library, name: &str) -> Result<T, CodecError> {
    // SAFETY: the caller guarantees that `T` is the symbol's type.
    unsafe { library.get::<T>(name.as_bytes()) }
        .map(|symbol| *symbol)
        .map_err(|error| CodecError::LibraryUnavailable(format!("{name}: {error}")))
}

impl Api {
    /// Loads the first candidate pair that opens.
    pub(crate) fn load(candidates: &[(PathBuf, PathBuf)]) -> Result<Self, CodecError> {
        let mut tried = Vec::new();
        for (avcodec_name, avutil_name) in candidates {
            // SAFETY: loading FFmpeg runs only its library initializers.
            let avutil = match unsafe { Library::new(avutil_name) } {
                Ok(library) => library,
                Err(error) => {
                    tried.push(format!("{} ({error})", avutil_name.display()));
                    continue;
                }
            };
            // SAFETY: as for libavutil.
            let avcodec = match unsafe { Library::new(avcodec_name) } {
                Ok(library) => library,
                Err(error) => {
                    tried.push(format!("{} ({error})", avcodec_name.display()));
                    continue;
                }
            };
            match Self::bind(avcodec, avutil) {
                Ok(api) => return Ok(api),
                Err(error) => {
                    tried.push(format!("{} ({error})", avcodec_name.display()));
                    continue;
                }
            }
        }
        Err(CodecError::LibraryUnavailable(tried.join("; ")))
    }

    fn bind(avcodec: Library, avutil: Library) -> Result<Self, CodecError> {
        // SAFETY: each symbol is declared with its FFmpeg C signature.
        unsafe {
            let avcodec_version: unsafe extern "C" fn() -> c_uint =
                symbol(&avcodec, "avcodec_version")?;
            let avutil_version: unsafe extern "C" fn() -> c_uint =
                symbol(&avutil, "avutil_version")?;
            let avcodec_major = avcodec_version() >> 16;
            let avutil_major = avutil_version() >> 16;
            if !AVCODEC_MAJORS.contains(&avcodec_major) || avutil_major + 2 != avcodec_major {
                return Err(CodecError::UnsupportedVersion {
                    avcodec: avcodec_major,
                    avutil: avutil_major,
                });
            }
            let api = Self {
                avcodec_major,
                avutil_major,
                frame_alloc: symbol(&avutil, "av_frame_alloc")?,
                frame_free: symbol(&avutil, "av_frame_free")?,
                frame_unref: symbol(&avutil, "av_frame_unref")?,
                mallocz: symbol(&avutil, "av_mallocz")?,
                free: symbol(&avutil, "av_free")?,
                opt_set_int: symbol(&avutil, "av_opt_set_int")?,
                log_set_level: symbol(&avutil, "av_log_set_level")?,
                log_get_level: symbol(&avutil, "av_log_get_level")?,
                log_set_callback: symbol(&avutil, "av_log_set_callback")?,
                log_format_line: symbol(&avutil, "av_log_format_line")?,
                find_decoder: symbol(&avcodec, "avcodec_find_decoder")?,
                find_decoder_by_name: symbol(&avcodec, "avcodec_find_decoder_by_name")?,
                get_name: symbol(&avcodec, "avcodec_get_name")?,
                alloc_context: symbol(&avcodec, "avcodec_alloc_context3")?,
                open: symbol(&avcodec, "avcodec_open2")?,
                free_context: symbol(&avcodec, "avcodec_free_context")?,
                packet_alloc: symbol(&avcodec, "av_packet_alloc")?,
                packet_free: symbol(&avcodec, "av_packet_free")?,
                packet_from_data: symbol(&avcodec, "av_packet_from_data")?,
                packet_unref: symbol(&avcodec, "av_packet_unref")?,
                packet_new_side_data: symbol(&avcodec, "av_packet_new_side_data")?,
                send_packet: symbol(&avcodec, "avcodec_send_packet")?,
                receive_frame: symbol(&avcodec, "avcodec_receive_frame")?,
                flush_buffers: symbol(&avcodec, "avcodec_flush_buffers")?,
                _avcodec: avcodec,
                _avutil: avutil,
            };
            // The codec ids are hard-coded; confirm this build numbers them the same.
            for codec in [Codec::H264, Codec::Vp8, Codec::Vp9, Codec::Av1] {
                let Lookup::Id(id) = codec.lookup(avcodec_major) else {
                    continue;
                };
                let name = (api.get_name)(id);
                if name.is_null() || CStr::from_ptr(name).to_bytes() != codec.name().as_bytes() {
                    return Err(CodecError::UnsupportedVersion {
                        avcodec: avcodec_major,
                        avutil: avutil_major,
                    });
                }
            }
            Ok(api)
        }
    }

    pub(crate) fn frame_alloc(&self) -> Result<*mut c_void, CodecError> {
        // SAFETY: plain allocation.
        let frame = unsafe { (self.frame_alloc)() };
        if frame.is_null() {
            Err(CodecError::OutOfMemory)
        } else {
            Ok(frame)
        }
    }

    /// Frees a frame from [`Api::frame_alloc`].
    ///
    /// # Safety
    /// `frame` comes from this binding's `frame_alloc` and is not used again.
    pub(crate) unsafe fn frame_free(&self, mut frame: *mut c_void) {
        // SAFETY: guaranteed by the caller.
        unsafe { (self.frame_free)(&mut frame) };
    }

    /// Whether the decoder marked the frame interlaced: `interlaced_frame`
    /// before libavutil 60 (offset 188 with the picture numbers of 57-58, 180
    /// without them in 59), `AV_FRAME_FLAG_INTERLACED` of `flags` from 60.
    ///
    /// # Safety
    /// `frame` points to an `AVFrame` allocated by this binding's libavutil.
    unsafe fn interlaced(&self, frame: *const c_void) -> bool {
        // SAFETY: each offset read is that of an `int` field of the `AVFrame`
        // of the loaded libavutil major, inside the frame the caller passes.
        let at = |offset: usize| unsafe { frame.cast::<u8>().add(offset).cast::<c_int>().read() };
        match self.avutil_major {
            57 | 58 => at(188) != 0,
            59 => at(180) != 0,
            _ => at(276) & (1 << 3) != 0,
        }
    }

    /// Sets the integer option `name` of a codec context or its decoder's
    /// private options; false, logged at debug, when FFmpeg refuses it.
    ///
    /// # Safety
    /// `context` is an `AVCodecContext` allocated by this binding.
    pub(crate) unsafe fn set_option(&self, context: *mut c_void, name: &CStr, value: i64) -> bool {
        // SAFETY: an AVOptions-enabled object and a NUL-terminated name.
        let result =
            unsafe { (self.opt_set_int)(context, name.as_ptr(), value, OPT_SEARCH_CHILDREN) };
        if result < 0 {
            log::debug!(target: "FFmpeg", "option {name:?} = {value} refused: error {result}");
        }
        result >= 0
    }

    /// The surface layout of a decoded frame.
    ///
    /// # Safety
    /// `frame` points to an `AVFrame` allocated by this binding's libavutil.
    unsafe fn layout(&self, frame: *const c_void) -> Result<FrameLayout, CodecError> {
        // SAFETY: `FrameHead` repeats the leading `AVFrame` fields of every
        // supported libavutil major.
        let head = unsafe { &*frame.cast::<FrameHead>() };
        if !PLANAR_FORMATS.contains(&head.format)
            || head.data[..3].iter().any(|plane| plane.is_null())
            || head.linesize[..2].iter().any(|&stride| stride <= 0)
            || head.linesize[2] <= 0
            || head.width <= 0
            || head.height <= 0
        {
            return Err(CodecError::UnsupportedPixelFormat(head.format));
        }
        Ok(FrameLayout {
            width: head.width,
            height: head.height,
            stride: head.linesize[0],
            uv_stride: head.linesize[1],
            planes: [head.data[0], head.data[1], head.data[2]],
            // SAFETY: the caller's frame, as above.
            interlaced: unsafe { self.interlaced(frame) },
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Codec {
    H264,
    Vp8,
    Vp9,
    Av1,
}

/// How a codec's decoder is found.
enum Lookup {
    /// The decoder FFmpeg registers first for this `AVCodecID`.
    Id(c_int),
    /// The decoder of this name.
    Name(&'static CStr),
}

impl Codec {
    /// H.264 and VP8 keep the same `AVCodecID` values across every libavcodec
    /// this binding loads (`59` to `63`); VP9 is `167` in `59` to `62` and
    /// `166` from `63`. Every numeric id is checked against `avcodec_get_name`
    /// at load. AV1's differs between them (`226` in `59` and `60`, `225` in
    /// `61` and `62`, `222` in `63`), so AV1 is found by decoder name. It is
    /// decoded only by libdav1d, so that another AV1 decoder registered ahead
    /// of it is not chosen; FFmpeg's own AV1 decoder needs a hardware
    /// accelerator.
    fn lookup(self, avcodec_major: u32) -> Lookup {
        match self {
            Codec::H264 => Lookup::Id(27),
            Codec::Vp8 => Lookup::Id(139),
            Codec::Vp9 => Lookup::Id(if avcodec_major >= 63 { 166 } else { 167 }),
            Codec::Av1 => Lookup::Name(c"libdav1d"),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Codec::H264 => "h264",
            Codec::Vp8 => "vp8",
            Codec::Vp9 => "vp9",
            Codec::Av1 => "av1",
        }
    }
}

/// How a packet that produced no frame is followed up; see
/// [`Context::decode_frame`], which NVDEC's H.264 and VP8 decoders use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Retry {
    /// FFmpeg's native H.264 decoder: a packet with only empty metadata.
    EmptyMetadata,
    /// FFmpeg's native VP8 decoder: nothing.
    None,
    /// Any other decoder: drain with an empty packet, then flush.
    Drain,
}

/// An opened FFmpeg decoder and the packet it reuses for input.
pub(crate) struct Context {
    api: &'static Api,
    retry: Retry,
    context: *mut c_void,
    packet: *mut c_void,
    decoder_name: String,
}

// SAFETY: an FFmpeg decoder context and its packet may move between threads;
// `Context` owns both and `&mut self` serializes their use.
unsafe impl Send for Context {}

impl Context {
    /// Opens the decoder FFmpeg registers first for the codec
    /// (`avcodec_find_decoder`), or libdav1d for AV1, with default options:
    /// one thread, no flags, and one frame in flight, so each packet's
    /// picture returns with it.
    pub(crate) fn open(codec: Codec) -> Result<Self, CodecError> {
        Self::open_with_threads(codec, 1, 1)
    }

    /// As [`Self::open`], with `threads` slice threads and no frame threads.
    /// libdav1d instead runs `threads` threads over up to `frames` frames in
    /// flight, so a picture returns up to `frames - 1` packets late.
    pub(crate) fn open_with_threads(
        codec: Codec,
        threads: u32,
        frames: u32,
    ) -> Result<Self, CodecError> {
        let api = api()?;
        // SAFETY: FFmpeg calls with pointers it returned; each failure path
        // frees what was allocated.
        unsafe {
            let decoder = match codec.lookup(api.avcodec_major) {
                Lookup::Id(id) => (api.find_decoder)(id),
                Lookup::Name(name) => (api.find_decoder_by_name)(name.as_ptr()),
            };
            if decoder.is_null() {
                return Err(CodecError::DecoderUnavailable(codec.name()));
            }
            // `AVCodec.name` is the first field.
            let name = decoder.cast::<*const c_char>().read();
            let decoder_name = if name.is_null() {
                String::new()
            } else {
                CStr::from_ptr(name).to_string_lossy().into_owned()
            };
            let mut context = (api.alloc_context)(decoder);
            if context.is_null() {
                return Err(CodecError::OutOfMemory);
            }
            if codec == Codec::Av1
                && !api.set_option(context, c"max_frame_delay", i64::from(frames))
            {
                (api.free_context)(&mut context);
                return Err(CodecError::DecoderUnavailable(codec.name()));
            }
            // The thread type is set first, so frame threads never start. A
            // refused option leaves FFmpeg's default of one thread, which
            // decodes the same pictures more slowly.
            if threads > 1 && api.set_option(context, c"thread_type", SLICE_THREADS) {
                api.set_option(context, c"threads", i64::from(threads));
            }
            let result = (api.open)(context, decoder, std::ptr::null_mut());
            if result != 0 {
                (api.free_context)(&mut context);
                return Err(CodecError::OpenFailed(result));
            }
            let packet = (api.packet_alloc)();
            if packet.is_null() {
                (api.free_context)(&mut context);
                return Err(CodecError::OutOfMemory);
            }
            let retry = match (codec, decoder_name.as_str()) {
                (Codec::H264, "h264") => Retry::EmptyMetadata,
                (Codec::Vp8, "vp8") => Retry::None,
                _ => Retry::Drain,
            };
            Ok(Self {
                api,
                retry,
                context,
                packet,
                decoder_name,
            })
        }
    }

    pub(crate) fn decoder_name(&self) -> &str {
        &self.decoder_name
    }

    /// Decodes one packet into `output`: 0 for a frame, -1 for no frame, or
    /// the FFmpeg error code of the decode that produced the frame.
    ///
    /// When a packet yields no frame (an H.264 picture waiting in the reorder
    /// buffer, a hidden VP8 frame), the decoder is asked once more with an
    /// empty packet, which returns the next delayed picture without ending
    /// the stream, and `has_b_frames` is reset. That is the result of calling
    /// the codec's decode callback directly; through the public API an empty
    /// packet starts draining, which only `avcodec_flush_buffers` ends, and
    /// that also runs the decoder's own flush. A packet containing only side
    /// data is accepted as input instead: FFmpeg gives the decoder a padded
    /// zero-length buffer without entering drain mode. The retry depends on
    /// the native decoder:
    ///
    /// - FFmpeg's H.264 decoder receives a zero-length packet with an empty
    ///   metadata dictionary. It takes the decoder's `send_next_delayed_frame`
    ///   path, including ending a pending first field, and keeps reference
    ///   pictures.
    /// - FFmpeg's VP8 decoder rejects the empty packet before changing any
    ///   state, so no second call is made.
    /// - Other decoders (`libopenh264`, `libvpx`) have no flush of their own:
    ///   draining and then flushing gives them the same empty-packet call.
    ///
    /// `has_b_frames` is reset through its AVOption.
    pub(crate) fn decode_frame(
        &mut self,
        output: &mut Surface,
        data: &[u8],
    ) -> Result<c_int, CodecError> {
        let api = self.api;
        let frame = output.frame(api)?;
        // SAFETY: `frame` is an AVFrame owned by `output`, the context and
        // packet are owned by `self`.
        unsafe {
            (api.frame_unref)(frame);
            let mut result = self.send(data, NO_TIMESTAMP)?;
            let mut got_frame = self.receive(frame, &mut result);
            if !got_frame {
                (api.frame_unref)(frame);
                match self.retry {
                    Retry::EmptyMetadata => {
                        result = self.send_empty_metadata()?;
                        got_frame = self.receive(frame, &mut result);
                    }
                    Retry::Drain => {
                        result = (api.send_packet)(self.context, std::ptr::null());
                        got_frame = self.receive(frame, &mut result);
                        (api.flush_buffers)(self.context);
                    }
                    Retry::None => {}
                }
                // A refused reset keeps the decoder's reorder delay, so a
                // later packet may return its picture one call late.
                api.set_option(self.context, c"has_b_frames", 0);
            }
            if !got_frame {
                (api.frame_unref)(frame);
                return Ok(-1);
            }
            match api.layout(frame) {
                Ok(layout) => output.set_layout(layout),
                Err(error) => {
                    (api.frame_unref)(frame);
                    return Err(error);
                }
            }
            Ok(if result < 0 { result } else { 0 })
        }
    }

    /// Sends a padded copy of `data` with the presentation timestamp
    /// `timestamp`; returns the decoder's result.
    unsafe fn send(&mut self, data: &[u8], timestamp: i64) -> Result<c_int, CodecError> {
        let api = self.api;
        let size = c_int::try_from(data.len()).map_err(|_| CodecError::OutOfMemory)?;
        // SAFETY: the buffer is allocated with `data.len()` bytes plus
        // FFmpeg's padding before the copy; on success the packet owns it.
        // The context and packet are owned by `self`.
        unsafe {
            let buffer = (api.mallocz)(data.len() + INPUT_PADDING).cast::<u8>();
            if buffer.is_null() {
                return Err(CodecError::OutOfMemory);
            }
            std::ptr::copy_nonoverlapping(data.as_ptr(), buffer, data.len());
            if (api.packet_from_data)(self.packet, buffer, size) < 0 {
                (api.free)(buffer.cast());
                return Err(CodecError::OutOfMemory);
            }
            (*self.packet.cast::<PacketHead>()).pts = timestamp;
            let result = (api.send_packet)(self.context, self.packet);
            (api.packet_unref)(self.packet);
            Ok(result)
        }
    }

    /// Sends one packet for decoding ahead: `timestamp` returns with its
    /// picture from [`Self::receive_picture`]. A packet the decoder rejects
    /// is consumed and yields no picture.
    ///
    /// # Errors
    /// FFmpeg is out of memory.
    pub(crate) fn send_packet(&mut self, data: &[u8], timestamp: i64) -> Result<Sent, CodecError> {
        // SAFETY: the context and packet are owned by `self`.
        Ok(match unsafe { self.send(data, timestamp)? } {
            NEGATIVE_EAGAIN => Sent::Full,
            result => {
                decoder_error("FFmpeg", result)?;
                Sent::Accepted
            }
        })
    }

    /// Ends the stream: the pictures the decoder holds back follow from
    /// [`Self::receive_picture`], then [`Received::Ended`], after which the
    /// decoder is flushed and takes the next stream.
    pub(crate) fn send_end(&mut self) {
        // SAFETY: the context is owned by `self`; a null packet is FFmpeg's
        // end of stream. Its only failure, a second end, changes nothing.
        unsafe { (self.api.send_packet)(self.context, std::ptr::null()) };
    }

    /// Takes the next decoded picture into `output`.
    ///
    /// # Errors
    /// The picture has an unsupported pixel format; it is dropped.
    pub(crate) fn receive_picture(&mut self, output: &mut Surface) -> Result<Received, CodecError> {
        let api = self.api;
        let frame = output.frame(api)?;
        // SAFETY: `frame` is an AVFrame owned by `output`, the context is
        // owned by `self`, and the timestamp is read inside the frame.
        unsafe {
            match (api.receive_frame)(self.context, frame) {
                0 => {}
                NEGATIVE_EAGAIN => return Ok(Received::NeedsInput),
                AVERROR_EOF => {
                    (api.flush_buffers)(self.context);
                    return Ok(Received::Ended);
                }
                result => {
                    decoder_error("FFmpeg", result)?;
                    return Ok(Received::Discarded);
                }
            }
            let timestamp = frame
                .cast::<u8>()
                .add(FRAME_PTS_OFFSET)
                .cast::<i64>()
                .read();
            match api.layout(frame) {
                Ok(layout) => output.set_layout(layout),
                Err(error) => {
                    (api.frame_unref)(frame);
                    return Err(error);
                }
            }
            Ok(Received::Picture(
                (timestamp != NO_TIMESTAMP).then_some(timestamp),
            ))
        }
    }

    /// A side-data-only packet does not start public-API draining. Its empty
    /// dictionary has no effect on frame metadata or decoder parameters.
    unsafe fn send_empty_metadata(&mut self) -> Result<c_int, CodecError> {
        let api = self.api;
        // SAFETY: the context and packet are owned by `self`.
        unsafe {
            if (api.packet_new_side_data)(self.packet, STRINGS_METADATA, 0).is_null() {
                return Err(CodecError::OutOfMemory);
            }
            let result = (api.send_packet)(self.context, self.packet);
            (api.packet_unref)(self.packet);
            Ok(result)
        }
    }

    /// Takes the decoded frame, if any. An error other than "no frame yet"
    /// replaces `result`.
    unsafe fn receive(&mut self, frame: *mut c_void, result: &mut c_int) -> bool {
        // SAFETY: the context is owned by `self`; the caller passes the
        // output surface's frame.
        match unsafe { (self.api.receive_frame)(self.context, frame) } {
            0 => true,
            NEGATIVE_EAGAIN => false,
            error => {
                *result = error;
                false
            }
        }
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: both were allocated by `open` and are freed once.
        unsafe {
            (self.api.packet_free)(&mut self.packet);
            (self.api.free_context)(&mut self.context);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_libraries_are_reported() {
        let candidates = [(
            library_name("avcodec-missing", 62).into(),
            library_name("avutil-missing", 60).into(),
        )];
        match Api::load(&candidates) {
            Err(CodecError::LibraryUnavailable(detail)) => {
                assert!(detail.contains("avutil-missing"), "{detail}")
            }
            Err(other) => panic!("unexpected error {other}"),
            Ok(_) => panic!("a missing library loaded"),
        }
    }

    type DecodeCallback =
        unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_int, *mut c_void) -> c_int;

    /// The codec's private decode callback at the FFmpeg 8 layout of `FFCodec`:
    /// a 96-byte `AVCodec`, a word of bitfields (`is_decoder` bit 24, `cb_type`
    /// bits 29-31), the private data size and four pointers, then `cb`.
    unsafe fn private_callback(api: &Api, codec: Codec) -> DecodeCallback {
        assert_eq!(api.avcodec_major, 62, "layout known for FFmpeg 8 only");
        unsafe {
            let Lookup::Id(id) = codec.lookup(api.avcodec_major) else {
                panic!("{codec:?} is found by name");
            };
            let decoder = (api.find_decoder)(id).cast::<u8>();
            let bits = decoder.add(96).cast::<u32>().read();
            assert_eq!(bits >> 24 & 1, 1, "is_decoder");
            assert_eq!(bits >> 29, 0, "FF_CODEC_CB_TYPE_DECODE");
            decoder.add(136).cast::<DecodeCallback>().read()
        }
    }

    /// Decodes one padded packet through the private callback, calling it again
    /// with an empty packet when the first call yields no frame: the result
    /// [`Context::decode_frame`] gives through the public API.
    unsafe fn callback_decode_frame(
        context: &mut Context,
        callback: DecodeCallback,
        output: &mut Surface,
        data: &[u8],
    ) -> c_int {
        let api = context.api;
        unsafe {
            let frame = output.frame(api).unwrap();
            (api.frame_unref)(frame);
            let buffer = (api.mallocz)(data.len() + INPUT_PADDING).cast::<u8>();
            std::ptr::copy_nonoverlapping(data.as_ptr(), buffer, data.len());
            assert!((api.packet_from_data)(context.packet, buffer, data.len() as c_int) >= 0);
            let mut got_frame = 0;
            let mut result = callback(context.context, frame, &mut got_frame, context.packet);
            if got_frame == 0 {
                (api.frame_unref)(frame);
                (api.packet_unref)(context.packet);
                result = callback(context.context, frame, &mut got_frame, context.packet);
                assert!(api.set_option(context.context, c"has_b_frames", 0));
            }
            (api.packet_unref)(context.packet);
            if got_frame == 0 {
                (api.frame_unref)(frame);
                return -1;
            }
            output.set_layout(api.layout(frame).unwrap());
            if result < 0 { result } else { 0 }
        }
    }

    fn compare_paths(codec: Codec, packets: &[Vec<u8>]) -> usize {
        let api = api().unwrap();
        let callback = unsafe { private_callback(api, codec) };
        let mut direct = Context::open(codec).unwrap();
        let mut public = Context::open(codec).unwrap();
        let mut direct_surface = Surface::new(0, 0);
        let mut public_surface = Surface::new(0, 0);
        let mut frames = 0;
        let mut results = Vec::new();
        for (index, packet) in packets.iter().enumerate() {
            let expected = unsafe {
                callback_decode_frame(&mut direct, callback, &mut direct_surface, packet)
            };
            let result = public.decode_frame(&mut public_surface, packet).unwrap();
            assert_eq!(result, expected, "{codec:?} packet {index}");
            results.push(result);
            if result == 0 {
                use crate::host_tests::cropped;
                assert!(
                    cropped(&public_surface) == cropped(&direct_surface),
                    "{codec:?} packet {index}"
                );
                frames += 1;
            }
        }
        eprintln!("{codec:?} via {}: {results:?}", public.decoder_name());
        frames
    }

    #[test]
    #[ignore = "needs FFmpeg 8 libraries and the ffmpeg CLI"]
    fn public_api_matches_the_private_callback() {
        use crate::host_tests::{h264_sample, h264_sample_info, vp8_sample};
        // VP8 with hidden frames (no frame from the first call), plus a
        // truncated frame and an empty one.
        let (mut frames, _, _) = vp8_sample();
        let hidden = frames.iter().filter(|f| f[0] & 0x10 == 0).count();
        assert!(hidden > 0);
        frames.insert(3, frames[2][..frames[2].len() / 3].to_vec());
        frames.insert(5, vec![0x9d]);
        let decoded = compare_paths(Codec::Vp8, &frames);
        assert!(decoded >= frames.len() - hidden - 2);

        // H.264 through whichever decoder the build has, with the packets the
        // H.264 decoder builds.
        let (units, _, _) = h264_sample();
        let headers = crate::h264::parameter_sets(&h264_sample_info()).unwrap();
        let packets: Vec<Vec<u8>> = units
            .iter()
            .map(|unit| [&headers[..], unit].concat())
            .collect();
        assert_eq!(compare_paths(Codec::H264, &packets), packets.len());
    }

    /// Run with `LD_LIBRARY_PATH` pointing to an FFmpeg 8 build with the
    /// native H.264 decoder and libx264.
    #[test]
    #[ignore = "needs FFmpeg 8 with the native h264 decoder and libx264"]
    fn native_h264_reordering_matches_the_private_callback() {
        use crate::host_tests::x264_sample;
        let (units, info) = x264_sample();
        let headers = crate::h264::parameter_sets(&info).unwrap();
        let packets: Vec<Vec<u8>> = units
            .iter()
            .map(|unit| [&headers[..], unit].concat())
            .collect();
        let context = Context::open(Codec::H264).unwrap();
        assert_eq!(
            context.decoder_name(),
            "h264",
            "not FFmpeg's native H.264 decoder"
        );
        drop(context);
        let frames = compare_paths(Codec::H264, &packets);
        eprintln!("{frames} frames from {} packets", packets.len());
        assert!(frames > 0);
    }

    /// Loads the binding for the libavcodec major in
    /// `JINNXD_CODEC_TEST_AVCODEC_MAJOR`, if set, so a reference capture can
    /// select an older installed library pair. Only the first load in the
    /// test process can choose; a different binding loaded earlier fails.
    fn load_selected_major() {
        let Ok(major) = std::env::var("JINNXD_CODEC_TEST_AVCODEC_MAJOR") else {
            return;
        };
        let major = major.parse::<u32>().expect("test libavcodec major");
        let api = API
            .get_or_init(|| Api::load(&[candidate(major)]))
            .as_ref()
            .unwrap();
        assert_eq!(api.avcodec_major, major, "another libavcodec loaded first");
    }

    #[test]
    #[ignore = "needs FFmpeg 5-9 with the native h264 decoder"]
    fn native_h264_fields_match_the_recording() {
        load_selected_major();
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/h264-fields.json")).unwrap();
        let mut context = Context::open(Codec::H264).unwrap();
        assert_eq!(context.decoder_name(), "h264");
        let mut surface = Surface::new(16, 32);
        for (index, step) in fixture["steps"].as_array().unwrap().iter().enumerate() {
            let hex = step["packet"].as_str().unwrap();
            let packet: Vec<u8> = (0..hex.len())
                .step_by(2)
                .map(|offset| u8::from_str_radix(&hex[offset..offset + 2], 16).unwrap())
                .collect();
            assert_eq!(
                context.decode_frame(&mut surface, &packet).unwrap(),
                step["result"].as_i64().unwrap() as c_int,
                "field {index}"
            );
            assert_eq!((surface.width(), surface.height()), (0, 0));
            assert!(surface.y_plane().is_empty());
        }
    }
}
