use std::fmt;

/// Failures of NVDEC's surface handling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NvdecError {
    /// Every surface cache slot is in use.
    NoFreeSlot,
    /// A surface or plane larger than `i32::MAX` bytes, a negative size, or
    /// an interlaced surface whose planes are shorter than one row.
    InvalidSurfaceSize,
    /// The host could not allocate a guest-sized buffer.
    OutOfMemory,
}

impl fmt::Display for NvdecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::NoFreeSlot => "no free slot on the surface pool",
            Self::InvalidSurfaceSize => "surface size out of range",
            Self::OutOfMemory => "out of host memory for a surface buffer",
        })
    }
}

impl std::error::Error for NvdecError {}
