//! H.264 and VP8 decoding for NVDEC and whole-frame VP8, VP9 and AV1
//! decoding for the Switch 2 video decoder, through a shared libavcodec: the
//! decoder contexts, the rebuilt H.264 parameter sets and VP8 frame headers,
//! and the decoded picture written to guest memory.
//!
//! FFmpeg is loaded at run time (libavcodec 59-63 with the matching
//! libavutil), and so is libdav1d for AV1; nothing links against them at
//! build time. The libraries shipped beside the executable are tried before
//! the system's. Without the libraries or the codec's decoder, decoding
//! returns an error.
//!
//! A leaf crate without workspace dependencies.

mod dav1d;
mod error;
mod ffmpeg;
mod h264;
mod library;
mod log_redirect;
mod surface;
mod vp8;
mod whole_frame;

pub use dav1d::dav1d_library;
pub use error::CodecError;
pub use ffmpeg::library_versions;
pub use h264::{H264Decoder, H264GuestPictureInfo, H264PictureInfo};
pub use surface::{FrameField, Surface};
pub use vp8::{Vp8Decoder, Vp8GuestPictureInfo, Vp8PictureInfo};
pub use whole_frame::{FrameCodec, FrameDecoder, Received, Sent};

#[cfg(test)]
mod host_tests;
#[cfg(test)]
mod test_fixture;
