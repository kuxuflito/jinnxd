//! The decoded picture as NVDEC's surface writer reads it: FFmpeg's or
//! libdav1d's planes in place, without a copy.

use crate::dav1d::Picture;
use crate::error::CodecError;
use crate::ffmpeg::{Api, api};
use std::ffi::c_void;

/// Whether the picture is written to guest memory as one frame or as two
/// fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameField {
    Progressive,
    Interlaced,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct FrameLayout {
    pub(crate) width: i32,
    pub(crate) height: i32,
    pub(crate) stride: i32,
    pub(crate) uv_stride: i32,
    pub(crate) planes: [*mut u8; 3],
    pub(crate) interlaced: bool,
}

/// An output picture. The decoder fills it; the accessors describe the last
/// successful decode and are empty (zero sizes, empty planes) otherwise.
///
/// The plane lengths are `stride * height` for Y and `uv_stride * uv_height`
/// for U and V. NVDEC writes 4:2:0 surfaces using only the first `uv_height`
/// chroma rows and `uv_width` columns, each half the luma dimension rounded
/// up. Higher chroma resolutions are truncated, not resampled.
pub struct Surface {
    requested_width: i32,
    requested_height: i32,
    /// The `AVFrame`, allocated by the first FFmpeg decode.
    frame: *mut c_void,
    /// The picture of the last libdav1d decode, allocated by the first.
    picture: Option<Box<Picture>>,
    layout: Option<FrameLayout>,
}

// SAFETY: the frame's buffers are owned by the surface; FFmpeg keeps no
// reference to them that it would touch from another thread.
unsafe impl Send for Surface {}

impl Surface {
    /// A surface for a picture of the given size. The H.264 decoder reopens
    /// its FFmpeg context when this size changes between decodes.
    pub fn new(requested_width: i32, requested_height: i32) -> Self {
        Self {
            requested_width,
            requested_height,
            frame: std::ptr::null_mut(),
            picture: None,
            layout: None,
        }
    }

    pub(crate) fn requested_width(&self) -> i32 {
        self.requested_width
    }

    pub(crate) fn requested_height(&self) -> i32 {
        self.requested_height
    }

    pub(crate) fn frame(&mut self, api: &Api) -> Result<*mut c_void, CodecError> {
        self.layout = None;
        if self.frame.is_null() {
            self.frame = api.frame_alloc()?;
        }
        Ok(self.frame)
    }

    /// The empty libdav1d picture to decode into.
    pub(crate) fn dav1d_picture(&mut self) -> &mut Picture {
        self.layout = None;
        let picture = self
            .picture
            .get_or_insert_with(|| Box::new(Picture::empty()));
        picture.release();
        picture
    }

    pub(crate) fn set_layout(&mut self, layout: FrameLayout) {
        self.layout = Some(layout);
    }

    /// Width of the decoded picture, which may differ from the requested one.
    pub fn width(&self) -> i32 {
        self.layout.map_or(0, |l| l.width)
    }

    pub fn height(&self) -> i32 {
        self.layout.map_or(0, |l| l.height)
    }

    /// Bytes between Y rows.
    pub fn stride(&self) -> i32 {
        self.layout.map_or(0, |l| l.stride)
    }

    pub fn uv_width(&self) -> i32 {
        (self.width() + 1) >> 1
    }

    pub fn uv_height(&self) -> i32 {
        (self.height() + 1) >> 1
    }

    /// Bytes between U rows; V uses the same stride.
    pub fn uv_stride(&self) -> i32 {
        self.layout.map_or(0, |l| l.uv_stride)
    }

    pub fn field(&self) -> FrameField {
        match self.layout {
            Some(layout) if layout.interlaced => FrameField::Interlaced,
            _ => FrameField::Progressive,
        }
    }

    fn plane(&self, index: usize, length: i32) -> &[u8] {
        match self.layout {
            // SAFETY: FFmpeg and libdav1d allocate each plane with at least
            // its stride in bytes for every row of the picture (`stride *
            // height` for Y and `uv_stride * uv_height` for the chroma planes
            // of the accepted 4:2:0, 4:2:2 and 4:4:4 formats). The frame or
            // picture stays referenced until the next decode, which needs
            // `&mut self`.
            Some(layout) => unsafe {
                std::slice::from_raw_parts(layout.planes[index], length as usize)
            },
            None => &[],
        }
    }

    pub fn y_plane(&self) -> &[u8] {
        self.plane(0, self.stride() * self.height())
    }

    pub fn u_plane(&self) -> &[u8] {
        self.plane(1, self.uv_stride() * self.uv_height())
    }

    pub fn v_plane(&self) -> &[u8] {
        self.plane(2, self.uv_stride() * self.uv_height())
    }
}

impl Drop for Surface {
    fn drop(&mut self) {
        if !self.frame.is_null() {
            // A frame exists only if the libraries loaded.
            if let Ok(api) = api() {
                // SAFETY: allocated by `frame` and freed once.
                unsafe { api.frame_free(self.frame) };
            }
        }
    }
}
