use crate::library::NEGATIVE_ENOMEM;
use std::fmt;

/// Why a decode could not run or its result cannot be used. A decoder error
/// inside FFmpeg is not one of these: it is reported as no frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CodecError {
    /// No supported libavcodec/libavutil pair could be loaded; lists the
    /// library names tried and the last loader error.
    LibraryUnavailable(String),
    /// No supported libdav1d could be loaded; lists the libraries tried and
    /// why each failed.
    Dav1dUnavailable(String),
    /// The loaded libraries are not a supported, matching pair.
    UnsupportedVersion { avcodec: u32, avutil: u32 },
    /// The FFmpeg build has no decoder for the codec.
    DecoderUnavailable(&'static str),
    /// `avcodec_open2` or `dav1d_open` failed with this error code.
    OpenFailed(i32),
    /// An FFmpeg or libdav1d allocation failed.
    OutOfMemory,
    /// The decoded frame is not 8-bit planar YUV (FFmpeg pixel format id).
    UnsupportedPixelFormat(i32),
    /// The decoded AV1 picture is monochrome or not 8-bit (libdav1d pixel
    /// layout and bit depth).
    UnsupportedAv1Format {
        layout: i32,
        bits_per_component: i32,
    },
    /// The rebuilt H.264 parameter sets exceed the 512-byte work buffer. Every
    /// setup with in-range fields fits; out-of-range guest fields lengthen
    /// the Exp-Golomb codes past it.
    ParameterSetOverflow,
}

impl fmt::Display for CodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LibraryUnavailable(detail) => write!(f, "FFmpeg libraries unavailable: {detail}"),
            Self::Dav1dUnavailable(detail) => write!(f, "libdav1d unavailable: {detail}"),
            Self::UnsupportedVersion { avcodec, avutil } => write!(
                f,
                "unsupported FFmpeg libraries: libavcodec {avcodec}, libavutil {avutil}"
            ),
            Self::DecoderUnavailable(codec) => {
                write!(f, "the FFmpeg libraries have no {codec} decoder")
            }
            Self::OpenFailed(code) => write!(f, "the decoder failed to open ({code})"),
            Self::OutOfMemory => write!(f, "a decoder allocation failed"),
            Self::UnsupportedPixelFormat(format) => {
                write!(f, "unsupported decoded pixel format {format}")
            }
            Self::UnsupportedAv1Format {
                layout,
                bits_per_component,
            } => write!(
                f,
                "unsupported AV1 picture: pixel layout {layout}, {bits_per_component}-bit"
            ),
            Self::ParameterSetOverflow => {
                write!(f, "H.264 parameter sets exceed the 512-byte work buffer")
            }
        }
    }
}

impl std::error::Error for CodecError {}

/// Handles an error code of the decoder library `library` other than
/// `EAGAIN` and the end of the stream: out of memory is an error; any other
/// is a frame the library could not decode, which shows no picture.
pub(crate) fn decoder_error(library: &str, code: i32) -> Result<(), CodecError> {
    if code == NEGATIVE_ENOMEM {
        return Err(CodecError::OutOfMemory);
    }
    if code < 0 {
        log_undecodable(library, code);
    }
    Ok(())
}

#[cold]
fn log_undecodable(library: &str, code: i32) {
    log::debug!(target: "FFmpeg", "{library} could not decode a frame: error {code}");
}
