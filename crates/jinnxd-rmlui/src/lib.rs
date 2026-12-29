//! Thread-confined RmlUi documents with owned, immutable CPU draw snapshots.
//!
//! The `native` feature compiles RmlUi, FreeType, LunaSVG and PlutoVG from
//! `vendor/` with the target's C and C++ compilers and links them statically.
use std::{fmt, sync::Arc};
mod raster;

#[derive(Debug)]
pub struct Error(String);
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}
impl std::error::Error for Error {}
pub type Result<T> = std::result::Result<T, Error>;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vertex {
    pub position: [f32; 2],
    /// Premultiplied sRGB bytes, including the alpha channel.
    pub color: [u8; 4],
    pub tex_coord: [f32; 2],
}
#[derive(Debug)]
pub struct Mesh {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}
#[derive(Debug)]
pub struct Texture {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}
#[derive(Clone, Debug)]
pub struct Draw {
    pub mesh: Arc<Mesh>,
    pub texture: Option<Arc<Texture>>,
    pub translation: [f32; 2],
    /// Column-major matrix, applied after the draw translation.
    pub transform: [f32; 16],
    /// Window coordinates: x, y, width, height.
    pub scissor: Option<[i32; 4]>,
}
#[derive(Clone, Debug, Default)]
pub struct Frame {
    pub draws: Vec<Draw>,
    /// Empty means draw every mesh in order (the ordinary rendering path).
    pub commands: Vec<Command>,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Filter {
    Blur { sigma: f32 },
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlendMode {
    Blend,
    Replace,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClipOperation {
    Set,
    SetInverse,
    Intersect,
}
#[derive(Clone, Debug)]
pub enum Command {
    Draw(usize),
    PushLayer {
        id: u32,
        scissor: Option<[i32; 4]>,
    },
    PopLayer,
    Composite {
        source: u32,
        destination: u32,
        blend: BlendMode,
        filters: Vec<Filter>,
        scissor: Option<[i32; 4]>,
    },
    EnableClip(bool),
    Clip {
        operation: ClipOperation,
        draw: usize,
    },
}

#[cfg(feature = "native")]
mod native;
#[cfg(feature = "inspect")]
pub use native::ElementBox;
#[cfg(feature = "native")]
pub use native::{FocusScroll, Pick, Session, rasterize_svg};
