//! Decoded pictures as NVDEC reads and writes them.

use crate::error::NvdecError;
pub use jinnxd_codec::FrameField;

/// A decoded 4:2:0 picture: Y rows `stride` bytes apart, U and V rows
/// `uv_stride` apart, each plane starting at its first visible pixel.
pub trait PlanarSurface {
    fn width(&self) -> i32;
    fn height(&self) -> i32;
    fn stride(&self) -> i32;
    fn uv_width(&self) -> i32;
    fn uv_height(&self) -> i32;
    fn uv_stride(&self) -> i32;
    fn field(&self) -> FrameField;
    /// The Y, U and V planes.
    fn planes(&self) -> [&[u8]; 3];
}

/// A surface whose planes NVDEC can fill from guest memory.
pub trait PlanarSurfaceMut: PlanarSurface {
    fn planes_mut(&mut self) -> [&mut [u8]; 3];
}

impl PlanarSurface for jinnxd_vp9::surface::Surface {
    fn width(&self) -> i32 {
        self.width
    }
    fn height(&self) -> i32 {
        self.height
    }
    fn stride(&self) -> i32 {
        self.stride
    }
    fn uv_width(&self) -> i32 {
        self.uv_width
    }
    fn uv_height(&self) -> i32 {
        self.uv_height
    }
    fn uv_stride(&self) -> i32 {
        self.uv_stride
    }
    fn field(&self) -> FrameField {
        FrameField::Progressive
    }
    fn planes(&self) -> [&[u8]; 3] {
        [self.y_plane(), self.u_plane(), self.v_plane()]
    }
}

impl PlanarSurfaceMut for jinnxd_vp9::surface::Surface {
    fn planes_mut(&mut self) -> [&mut [u8]; 3] {
        jinnxd_vp9::surface::Surface::planes_mut(self)
    }
}

impl PlanarSurface for jinnxd_codec::Surface {
    fn width(&self) -> i32 {
        jinnxd_codec::Surface::width(self)
    }
    fn height(&self) -> i32 {
        jinnxd_codec::Surface::height(self)
    }
    fn stride(&self) -> i32 {
        jinnxd_codec::Surface::stride(self)
    }
    fn uv_width(&self) -> i32 {
        jinnxd_codec::Surface::uv_width(self)
    }
    fn uv_height(&self) -> i32 {
        jinnxd_codec::Surface::uv_height(self)
    }
    fn uv_stride(&self) -> i32 {
        jinnxd_codec::Surface::uv_stride(self)
    }
    fn field(&self) -> FrameField {
        jinnxd_codec::Surface::field(self)
    }
    fn planes(&self) -> [&[u8]; 3] {
        [self.y_plane(), self.u_plane(), self.v_plane()]
    }
}

/// The surfaces of NVDEC's shared cache: VP9 frames and FFmpeg pictures.
pub enum NvdecSurface {
    Vp9(jinnxd_vp9::surface::Surface),
    Ffmpeg(jinnxd_codec::Surface),
}

impl NvdecSurface {
    /// A VP9 frame surface. Frames whose allocation would exceed `i32::MAX`
    /// bytes, and negative sizes, are rejected.
    pub fn vp9(width: i32, height: i32) -> Result<Self, NvdecError> {
        if width < 0 || height < 0 {
            return Err(NvdecError::InvalidSurfaceSize);
        }
        let aligned_width = (i64::from(width) + 7) & !7;
        let aligned_height = (i64::from(height) + 7) & !7;
        let y_stride = (aligned_width + 64 + 31) & !31;
        let y_size = (aligned_height + 64) * y_stride;
        let uv_size = ((aligned_height >> 1) + 32) * (y_stride >> 1);
        if y_size + 2 * uv_size > i64::from(i32::MAX) {
            return Err(NvdecError::InvalidSurfaceSize);
        }
        Ok(Self::Vp9(jinnxd_vp9::surface::Surface::new(width, height)))
    }

    /// An H.264 or VP8 picture, allocated by the first decode.
    pub fn ffmpeg(width: i32, height: i32) -> Self {
        Self::Ffmpeg(jinnxd_codec::Surface::new(width, height))
    }

    fn inner(&self) -> &dyn PlanarSurface {
        match self {
            Self::Vp9(surface) => surface,
            Self::Ffmpeg(surface) => surface,
        }
    }
}

impl PlanarSurface for NvdecSurface {
    fn width(&self) -> i32 {
        self.inner().width()
    }
    fn height(&self) -> i32 {
        self.inner().height()
    }
    fn stride(&self) -> i32 {
        self.inner().stride()
    }
    fn uv_width(&self) -> i32 {
        self.inner().uv_width()
    }
    fn uv_height(&self) -> i32 {
        self.inner().uv_height()
    }
    fn uv_stride(&self) -> i32 {
        self.inner().uv_stride()
    }
    fn field(&self) -> FrameField {
        self.inner().field()
    }
    fn planes(&self) -> [&[u8]; 3] {
        self.inner().planes()
    }
}

impl PlanarSurfaceMut for NvdecSurface {
    /// FFmpeg pictures have no writable planes here: the H.264 and VP8
    /// decoders request their surfaces at offset 0, which never reads guest
    /// memory.
    fn planes_mut(&mut self) -> [&mut [u8]; 3] {
        match self {
            Self::Vp9(surface) => surface.planes_mut(),
            Self::Ffmpeg(_) => [&mut [], &mut [], &mut []],
        }
    }
}
